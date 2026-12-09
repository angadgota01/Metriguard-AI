"""Administration: users, audit trail, system configuration and demo data."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from ...core.config import get_settings
from ...core.database import session_scope
from ...core.enums import ROLE_PERMISSIONS, Role
from ...core.models import User
from ...core.repository import audit_df, users_df
from ...core.security import audit, create_user
from ..deps import CurrentUser, current_user, require
from ..util import records

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/users")
def users(_: CurrentUser = Depends(require("users.manage"))) -> list[dict]:
    return records(users_df())


class NewUser(BaseModel):
    username: str
    password: str
    full_name: str
    role: str
    email: str = ""
    designation: str = ""
    jurisdiction: str = ""


@router.post("/users", status_code=201)
def add_user(body: NewUser, user: CurrentUser = Depends(require("users.manage"))) -> dict:
    try:
        role = Role(body.role)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Unknown role.") from exc
    with session_scope() as session:
        try:
            created = create_user(
                session, username=body.username, password=body.password, full_name=body.full_name,
                role=role, email=body.email, designation=body.designation, jurisdiction=body.jurisdiction,
            )
        except ValueError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        audit(session, action="USER_CREATED", username=user.username, user_id=user.id,
              entity_type="user", entity_id=created.id, detail=f"{created.username} ({role.value})")
        return {"id": created.id, "username": created.username}


class ActiveBody(BaseModel):
    is_active: bool


@router.patch("/users/{user_id}")
def set_active(user_id: int, body: ActiveBody, user: CurrentUser = Depends(require("users.manage"))) -> dict:
    if user_id == user.id and not body.is_active:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "You cannot deactivate your own account.")
    with session_scope() as session:
        target = session.get(User, user_id)
        if target is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found.")
        target.is_active = body.is_active
        audit(session, action="USER_UPDATED", username=user.username, user_id=user.id,
              entity_type="user", entity_id=user_id,
              detail=f"{target.username} {'activated' if body.is_active else 'deactivated'}")
    return {"ok": True}


@router.get("/audit")
def audit_trail(limit: int = 500, _: CurrentUser = Depends(require("audit.view"))) -> list[dict]:
    return records(audit_df(min(limit, 5000)))


@router.get("/roles")
def roles(_: CurrentUser = Depends(current_user)) -> list[dict]:
    return [{"role": r.value, "label": r.label, "permissions": sorted(ROLE_PERMISSIONS[r])} for r in Role]


@router.get("/system")
def system(_: CurrentUser = Depends(current_user)) -> dict:
    from ...perception.ocr_engine import available_engines

    s = get_settings()
    return {
        "environment": s.app_env,
        "database": s.database_url.split("///")[0] + "///…" if "///" in s.database_url else "configured",
        "max_upload_mb": s.max_upload_mb,
        "allowed_image_types": list(s.allowed_image_types),
        "ocr_engine": s.ocr_engine,
        "available_engines": list(available_engines()),
        "ocr_min_confidence": s.ocr_min_confidence,
        "ocr_max_side_px": s.ocr_max_side_px,
        "ocr_correction": s.ocr_correction,
        "ocr_plausibility_min": s.ocr_plausibility_min,
        "llm_enabled": s.llm_enabled,
        "provider": s.provider,
        "model": s.model,
        "seed_demo_data": s.seed_demo_data,
    }


@router.post("/demo/reseed")
def reseed(user: CurrentUser = Depends(require("settings.manage"))) -> dict:
    from ...demo.seed import seed_demo_data

    created = seed_demo_data(force=True)
    with session_scope() as session:
        audit(session, action="DEMO_RESEEDED", username=user.username, user_id=user.id,
              detail=f"{created} inspection(s)")
    return {"created": created}


@router.delete("/demo")
def clear_demo(user: CurrentUser = Depends(require("settings.manage"))) -> dict:
    from ...demo.seed import clear_demo_data

    removed = clear_demo_data()
    with session_scope() as session:
        audit(session, action="DEMO_CLEARED", username=user.username, user_id=user.id,
              detail=f"{removed} inspection(s)")
    return {"removed": removed}
