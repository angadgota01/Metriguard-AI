"""Authentication and authorisation dependencies.

Sessions are signed, HTTP-only cookies (Starlette ``SessionMiddleware``)
holding only the user id; the user row is re-read on every request so a
deactivated account or changed role takes effect immediately.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status

from ..core.database import session_scope
from ..core.enums import ROLE_PERMISSIONS, Role
from ..core.models import User

SESSION_KEY = "uid"


@dataclass(frozen=True)
class CurrentUser:
    id: int
    username: str
    full_name: str
    email: str
    role: str
    designation: str
    jurisdiction: str

    @property
    def permissions(self) -> set[str]:
        try:
            return set(ROLE_PERMISSIONS.get(Role(self.role), set()))
        except ValueError:
            return set()

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    def as_dict(self) -> dict:
        try:
            role_label = Role(self.role).label
        except ValueError:
            role_label = self.role
        return {
            "id": self.id,
            "username": self.username,
            "full_name": self.full_name,
            "email": self.email,
            "role": self.role,
            "role_label": role_label,
            "designation": self.designation,
            "jurisdiction": self.jurisdiction,
            "permissions": sorted(self.permissions),
        }


def _load(user_id: int) -> CurrentUser | None:
    with session_scope() as session:
        user = session.get(User, user_id)
        if user is None or not user.is_active:
            return None
        return CurrentUser(
            id=user.id, username=user.username, full_name=user.full_name,
            email=user.email or "", role=user.role, designation=user.designation or "",
            jurisdiction=user.jurisdiction or "",
        )


def current_user(request: Request) -> CurrentUser:
    uid = request.session.get(SESSION_KEY)
    user = _load(int(uid)) if uid else None
    if user is None:
        request.session.clear()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in to continue.")
    return user


def require(permission: str):
    """Dependency factory: the signed-in user must hold ``permission``."""

    def checker(user: CurrentUser = Depends(current_user)) -> CurrentUser:
        if not user.can(permission):
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"Your role does not include the '{permission}' permission.",
            )
        return user

    return checker
