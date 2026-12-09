"""Run, list, open, simulate and discard inspections."""

from __future__ import annotations

import io
import json
import zipfile

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from ...core.config import get_settings
from ...core.database import session_scope
from ...core.enums import ImageCategory
from ...core.models import Evidence, Inspection, InspectionImage, Report, ReviewDecision, Violation
from ...core.repository import delete_inspection
from ...pipeline import (
    Calibration, ImageValidationError, UploadedImage, persist_inspection, run_inspection,
    validate_upload,
)
from ...vision.font_analysis import PackageShape
from ..deps import CurrentUser, current_user, require
from ..engines import engine_key, ocr_engine
from ..serialize import (
    field_label, inspection_detail, inspection_summary, outcome_from_db, rule_brief, sniff_mime,
)

router = APIRouter(prefix="/inspections", tags=["inspections"])

MAX_IMAGES = 8


@router.get("")
def list_inspections(
    include_demo: bool = True,
    verdict: str | None = None,
    q: str | None = None,
    limit: int = Query(200, le=1000),
    _: CurrentUser = Depends(require("inspection.view")),
) -> list[dict]:
    with session_scope() as session:
        stmt = (
            select(Inspection)
            .options(selectinload(Inspection.product), selectinload(Inspection.inspector))
            .order_by(Inspection.created_at.desc())
        )
        if not include_demo:
            stmt = stmt.where(Inspection.is_demo.is_(False))
        if verdict:
            stmt = stmt.where(Inspection.verdict == verdict)
        rows = [inspection_summary(i) for i in session.execute(stmt).scalars()]
    if q:
        needle = q.lower()
        rows = [
            r for r in rows
            if needle in " ".join(
                str(r.get(k) or "") for k in ("reference", "product", "manufacturer", "location", "inspector")
            ).lower()
        ]
    return rows[:limit]


def _calibration(raw: str) -> Calibration:
    if not raw:
        return Calibration()
    try:
        spec = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Calibration is not valid JSON.") from exc
    if not spec or not spec.get("enabled"):
        return Calibration()
    try:
        return Calibration(
            enabled=True,
            package_width_mm=float(spec.get("package_width_mm") or 0),
            shape=PackageShape(spec.get("shape") or "RECTANGULAR"),
            width_cm=float(spec.get("width_cm") or 0),
            height_cm=float(spec.get("height_cm") or 0),
            diameter_cm=float(spec.get("diameter_cm") or 0),
            total_surface_sqcm=float(spec.get("total_surface_sqcm") or 0),
            is_moulded=bool(spec.get("is_moulded")),
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Invalid calibration: {exc}") from exc


@router.post("/analyze", status_code=201)
def analyze(
    files: list[UploadFile] = File(...),
    categories: list[str] = Form(default=[]),
    location: str = Form(""),
    remarks: str = Form(""),
    engine: str = Form(""),
    use_llm: bool = Form(False),
    calibration: str = Form(""),
    demo_scenario: str = Form(""),
    user: CurrentUser = Depends(require("inspection.create")),
) -> dict:
    """Run the full pipeline on the uploaded photographs and record the inspection."""
    if not files:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Add at least one photograph.")
    if len(files) > MAX_IMAGES:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"At most {MAX_IMAGES} photographs per inspection.")

    settings = get_settings()
    uploads: list[UploadedImage] = []
    for i, f in enumerate(files):
        data = f.file.read(settings.max_upload_bytes + 1)
        cat_raw = categories[i] if i < len(categories) else "OTHER"
        try:
            category = ImageCategory(cat_raw)
        except ValueError:
            category = ImageCategory.OTHER
        upload = UploadedImage(filename=(f.filename or f"image_{i + 1}")[:120], data=data, category=category)
        try:
            validate_upload(upload, settings)
        except ImageValidationError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"{upload.filename}: {exc}") from exc
        uploads.append(upload)

    cal = _calibration(calibration)
    use_llm = bool(use_llm and settings.llm_enabled)
    with ocr_engine(engine) as eng:
        outcome = run_inspection(
            uploads, ocr_engine=eng, settings=settings, calibration=cal,
            use_llm=use_llm, demo_scenario=demo_scenario[:64],
        )
    if not outcome.pages:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "; ".join(outcome.warnings) or "No images could be analysed.",
        )
    inspection_id, reference = persist_inspection(
        outcome, user_id=user.id, username=user.username,
        location=location[:200], remarks=remarks[:4000], is_demo=bool(demo_scenario),
    )
    return {"id": inspection_id, "reference": reference, "engine": engine_key(engine)}


@router.get("/{inspection_id}")
def get_inspection(inspection_id: int, _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    detail = inspection_detail(inspection_id)
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
    return detail


@router.delete("/{inspection_id}")
def remove_inspection(inspection_id: int, user: CurrentUser = Depends(current_user)) -> dict:
    """Delete an inspection.

    Senior inspectors and administrators may delete any record. The officer who
    ran an inspection may discard it while nothing depends on it yet (no review
    decisions, no issued reports) - the web equivalent of not saving a draft.
    """
    with session_scope() as session:
        insp = session.get(Inspection, inspection_id)
        if insp is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
        if not user.can("inspection.delete"):
            reviewed = session.execute(
                select(ReviewDecision.id).join(Violation)
                .where(Violation.inspection_id == inspection_id).limit(1)
            ).first()
            reported = session.execute(
                select(Report.id).where(Report.inspection_id == inspection_id).limit(1)
            ).first()
            if insp.inspector_id != user.id or reviewed or reported:
                raise HTTPException(
                    status.HTTP_403_FORBIDDEN,
                    "Only the officer who ran it can discard an inspection, and only "
                    "before findings are reviewed or a report is issued.",
                )
    delete_inspection(inspection_id, username=user.username)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Images and evidence
# --------------------------------------------------------------------------- #
@router.get("/{inspection_id}/images/{image_id}")
def image(
    inspection_id: int, image_id: int, variant: str = "original",
    _: CurrentUser = Depends(require("inspection.view")),
) -> Response:
    with session_scope() as session:
        img = session.get(InspectionImage, image_id)
        if img is None or img.inspection_id != inspection_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found.")
        data = img.processed_data if variant == "processed" and img.processed_data else img.image_data
    return Response(data, media_type=sniff_mime(data), headers={"Cache-Control": "private, max-age=86400"})


@router.get("/{inspection_id}/evidence/{evidence_id}")
def evidence_image(
    inspection_id: int, evidence_id: int, _: CurrentUser = Depends(require("inspection.view")),
) -> Response:
    with session_scope() as session:
        ev = session.get(Evidence, evidence_id)
        if ev is None or ev.crop_data is None or ev.violation.inspection_id != inspection_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Evidence image not found.")
        data = ev.crop_data
    return Response(data, media_type=sniff_mime(data), headers={"Cache-Control": "private, max-age=86400"})


# --------------------------------------------------------------------------- #
# Fix-it simulator
# --------------------------------------------------------------------------- #
class SimulateBody(BaseModel):
    fixed: list[str] = []


def _score_dict(score) -> dict:
    return {
        "overall": round(float(score.overall), 1),
        "completeness": round(float(score.completeness), 1),
        "content": round(float(score.content), 1),
        "readability": round(float(score.readability), 1),
        "consistency": round(float(score.consistency), 1),
        "verdict": score.verdict.value,
        "verdict_label": score.verdict.label,
    }


@router.get("/{inspection_id}/remediation")
def remediation(inspection_id: int, _: CurrentUser = Depends(require("inspection.view"))) -> dict:
    """Findings with corrective wording, per-finding score gains and a draft block."""
    from ...compliance.remediation import draft_declaration_block, score_gains, suggest_fix
    from ...core.enums import CheckResult

    outcome = outcome_from_db(inspection_id)
    if outcome is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
    gains = dict(score_gains(outcome))
    findings = []
    for ev in outcome.engine_result.findings:
        findings.append({
            "rule_id": ev.rule_id,
            "title": ev.title,
            "severity": ev.severity.value,
            "result": ev.result.value,
            "field": ev.outcome.field.value if ev.outcome.field else "",
            "field_label": field_label(ev.outcome.field.value) if ev.outcome.field else "",
            "reason": ev.outcome.reason,
            "fix": suggest_fix(ev, outcome),
            "gain": gains.get(ev.rule_id, 0.0),
            "legal_reference": rule_brief(ev.rule_id)["legal_reference"],
        })
    check_by_field: dict[str, CheckResult] = {}
    worst = {CheckResult.FAIL: 0, CheckResult.REQUIRES_HUMAN_REVIEW: 1, CheckResult.WARNING: 2,
             CheckResult.PASS: 3, CheckResult.NOT_APPLICABLE: 4}
    for ev in outcome.engine_result.evaluations:
        if not ev.outcome.field:
            continue
        key = ev.outcome.field.value
        if key not in check_by_field or worst[ev.result] < worst[check_by_field[key]]:
            check_by_field[key] = ev.result
    draft = draft_declaration_block(outcome, check_by_field)
    return {
        "baseline": _score_dict(outcome.score),
        "all_fixed": _score_dict(_simulate(outcome, {f["rule_id"] for f in findings})),
        "findings": findings,
        "draft": [{"field": d.field.value, "label": d.field.label, "text": d.text, "source": d.source}
                  for d in draft],
    }


def _simulate(outcome, fixed: set[str]):
    from ...compliance.remediation import simulate

    return simulate(outcome, fixed)


@router.post("/{inspection_id}/simulate")
def simulate_fixes(
    inspection_id: int, body: SimulateBody, _: CurrentUser = Depends(require("inspection.view")),
) -> dict:
    outcome = outcome_from_db(inspection_id)
    if outcome is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
    return {
        "baseline": _score_dict(outcome.score),
        "projected": _score_dict(_simulate(outcome, set(body.fixed))),
    }


@router.get("/{inspection_id}/draft.png")
def draft_png(inspection_id: int, _: CurrentUser = Depends(require("inspection.view"))) -> Response:
    from ...compliance.remediation import DraftLine, render_draft_png
    from ...core.enums import DeclarationField

    data = remediation(inspection_id, _)
    lines = [DraftLine(DeclarationField(d["field"]), d["text"], d["source"]) for d in data["draft"]]
    png = render_draft_png(lines)
    return Response(png, media_type="image/png", headers={
        "Content-Disposition": f'attachment; filename="draft_declaration_{inspection_id}.png"'
    })


@router.get("/{inspection_id}/ocr.zip")
def ocr_export(inspection_id: int, _: CurrentUser = Depends(require("inspection.view"))) -> Response:
    """OCR text of every image (repaired and raw) as a zip of text files."""
    detail = inspection_detail(inspection_id)
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Inspection not found.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for img in detail["images"]:
            lines = [f"{l['index']:03d}\t{l['confidence']:.2f}\t{l['text']}"
                     + (f"\t[raw: {l['raw_text']}]" if l["raw_text"] else "") for l in img["ocr"]]
            zf.writestr(f"{img['key']}.txt", "\n".join(lines))
    return Response(buf.getvalue(), media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{detail["reference"]}_ocr.zip"'
    })
