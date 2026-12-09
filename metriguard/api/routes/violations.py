"""The findings review queue and inspector decisions."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from ...core.database import session_scope
from ...core.enums import ViolationStatus
from ...core.models import Inspection, Violation
from ...core.repository import add_manual_evidence, record_review_decision, violations_df
from ..deps import CurrentUser, require
from ..serialize import violation_dict
from ..util import records

router = APIRouter(prefix="/violations", tags=["violations"])

ACTIONS = {
    "confirm": (ViolationStatus.CONFIRMED, "Confirmed by inspector"),
    "dismiss": (ViolationStatus.DISMISSED, "Dismissed by inspector"),
    "field": (ViolationStatus.REQUIRES_FIELD_VERIFICATION, "Referred for field verification"),
}


@router.get("")
def list_violations(
    include_demo: bool = True, _: CurrentUser = Depends(require("inspection.view")),
) -> list[dict]:
    df = violations_df(include_demo)
    return records(df, [
        "id", "violation_ref", "created_at", "rule_id", "rule_title", "category", "severity",
        "status", "field", "detected", "reason", "confidence", "legal_reference",
        "inspection_id", "inspection_ref", "product", "manufacturer", "inspector", "is_demo",
    ])


@router.get("/{violation_id}")
def get_violation(violation_id: int, _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    with session_scope() as session:
        v = session.execute(
            select(Violation).where(Violation.id == violation_id).options(
                selectinload(Violation.evidence), selectinload(Violation.decisions),
                selectinload(Violation.inspection).selectinload(Inspection.product),
                selectinload(Violation.inspection).selectinload(Inspection.inspector),
            )
        ).scalar_one_or_none()
        if v is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Finding not found.")
        return violation_dict(v, with_inspection=True)


class DecisionBody(BaseModel):
    action: str
    comment: str = ""


@router.post("/{violation_id}/decision")
def decide(
    violation_id: int, body: DecisionBody, user: CurrentUser = Depends(require("violation.review")),
) -> dict:
    comment = body.comment.strip()[:2000]
    with session_scope() as session:
        v = session.get(Violation, violation_id)
        if v is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Finding not found.")
        current = ViolationStatus(v.status)
    if body.action == "comment":
        if not comment:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Enter a comment first.")
        new_status, text = current, "Comment recorded"
    elif body.action in ACTIONS:
        new_status, text = ACTIONS[body.action]
    else:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Unknown action.")
    record_review_decision(
        violation_id, decision=text, new_status=new_status, reviewer_id=user.id,
        reviewer_name=user.full_name, comment=comment,
    )
    return get_violation(violation_id, user)


@router.post("/{violation_id}/evidence")
def attach_evidence(
    violation_id: int,
    file: UploadFile = File(...),
    caption: str = Form(""),
    user: CurrentUser = Depends(require("violation.review")),
) -> dict:
    from ...pipeline import ImageValidationError, UploadedImage, validate_upload

    data = file.file.read()
    try:
        validate_upload(UploadedImage(filename=file.filename or "evidence", data=data))
    except ImageValidationError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    add_manual_evidence(violation_id, caption=caption[:300], data=data, uploaded_by=user.full_name)
    return get_violation(violation_id, user)
