import secrets
from dataclasses import dataclass
from typing import Optional

from fastapi import Header, HTTPException

from app.core.config import settings


@dataclass(frozen=True)
class OperatorContext:
    actor: str
    role: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def _extract_token(x_api_key: Optional[str], authorization: Optional[str]) -> str:
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return ""


def require_mlops_operator(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
    x_role: Optional[str] = Header(default="mlops_operator", alias="X-Role"),
    x_operator: Optional[str] = Header(default="local-operator", alias="X-Operator"),
) -> OperatorContext:
    """
    Validate API key authentication and role-based authorization for state-mutating endpoints.
    Supports roles 'mlops_operator' and 'admin'; read-only/unrecognized roles receive 403.
    """
    token = _extract_token(x_api_key, authorization)
    expected = settings.API_ADMIN_KEY or ""
    if not token or not expected or not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail="Authentication required: supply valid X-API-Key or Authorization Bearer token.",
        )

    role = (x_role or "mlops_operator").strip().lower()
    if role not in settings.ALLOWED_MUTATION_ROLES:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{role}' is not authorized for mutation operations.",
        )

    actor = (x_operator or "local-operator").strip() or "local-operator"
    return OperatorContext(actor=actor, role=role)
