"""Sign-in, sign-out and the current session."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel

from ...core.database import session_scope
from ...core.security import DEMO_ACCOUNTS, audit, authenticate
from ..deps import SESSION_KEY, CurrentUser, current_user

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginBody(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(body: LoginBody, request: Request) -> dict:
    if not body.username or not body.password:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Enter both a username and a password.")
    with session_scope() as session:
        user = authenticate(session, body.username, body.password)
        if user is None:
            audit(session, action="LOGIN_FAILED", username=body.username,
                  entity_type="user", detail="Invalid credentials")
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password.")
        audit(session, action="LOGIN", username=user.username, user_id=user.id,
              entity_type="user", entity_id=user.id, detail=f"Role {user.role} (web)")
        uid = user.id
    request.session.clear()
    request.session[SESSION_KEY] = uid
    return current_user(request).as_dict()


@router.post("/logout")
def logout(request: Request) -> dict:
    uid = request.session.get(SESSION_KEY)
    if uid:
        with session_scope() as session:
            audit(session, action="LOGOUT", user_id=int(uid), entity_type="user", entity_id=uid)
    request.session.clear()
    return {"ok": True}


@router.get("/me")
def me(user: CurrentUser = Depends(current_user)) -> dict:
    return user.as_dict()


@router.get("/demo-accounts")
def demo_accounts() -> list[dict]:
    """Seeded demonstration accounts (their passwords are published in the README)."""
    return [
        {
            "username": a["username"],
            "password": a["password"],
            "full_name": a["full_name"],
            "role": a["role"].value,
            "role_label": a["role"].label,
            "designation": a["designation"],
        }
        for a in DEMO_ACCOUNTS
    ]
