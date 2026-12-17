"""Native RS256/JWKS authentication for FastAPI routes."""

import logging
from functools import lru_cache

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import ExpiredSignatureError, InvalidTokenError, PyJWKClient
from pydantic import BaseModel, ConfigDict, ValidationError

from app.core.config import get_settings

logger = logging.getLogger(__name__)
bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized_detail(error_code: str, message: str) -> dict[str, str]:
    return {
        "error_source": "backend_jwt",
        "error_code": error_code,
        "error_message": message,
    }


class TokenPayload(BaseModel):
    """Validated native access-token claims."""

    model_config = ConfigDict(extra="ignore")

    sub: str
    sid: str
    role: str
    aud: str | list[str] | None = None
    iss: str | None = None
    exp: int | None = None
    email: str | None = None

    @property
    def resolved_user_id(self) -> str:
        return self.sub


@lru_cache(maxsize=4)
def _jwks_client(jwks_url: str) -> PyJWKClient:
    return PyJWKClient(
        jwks_url,
        cache_jwk_set=True,
        lifespan=300,
        timeout=5,
    )


def decode_jwt_token(token: str) -> TokenPayload:
    settings = get_settings()
    if settings.auth_algorithm != "RS256" or not settings.resolved_auth_jwks_url or not settings.auth_issuer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=_unauthorized_detail("auth_not_configured", "Native authentication is not configured"),
        )

    try:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != "RS256" or not header.get("kid"):
            raise InvalidTokenError("Unexpected algorithm or missing kid")
        signing_key = _jwks_client(settings.resolved_auth_jwks_url).get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=settings.auth_audience,
            issuer=settings.auth_issuer,
            options={"require": ["sub", "sid", "role", "iss", "aud", "exp", "jti"]},
        )
    except ExpiredSignatureError as exc:
        raise HTTPException(status_code=401, detail=_unauthorized_detail("token_expired", "Token expired")) from exc
    except InvalidTokenError as exc:
        logger.info("Native JWT rejected", extra={"error": "invalid_token"})
        raise HTTPException(status_code=401, detail=_unauthorized_detail("invalid_token", "Invalid token")) from exc
    except Exception as exc:
        logger.info("Native JWKS verification failed", extra={"error": "jwks_unavailable"})
        raise HTTPException(status_code=503, detail=_unauthorized_detail("auth_provider_unavailable", "Authentication key service unavailable")) from exc

    try:
        return TokenPayload.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=401, detail=_unauthorized_detail("invalid_token_payload", "Invalid token payload")) from exc


def _assert_session_active(payload: TokenPayload) -> None:
    """Check DB-backed session state so logout/revocation is effective immediately."""
    try:
        import psycopg

        settings = get_settings()
        with psycopg.connect(settings.postgres_dsn, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1
                    FROM auth_session AS s
                    JOIN \"user\" AS u ON u.id = s.user_id
                    WHERE s.id = %s::uuid
                      AND s.user_id = %s
                      AND s.revoked_at IS NULL
                      AND s.expires_at > now()
                      AND u.status = 'ACTIVE'::\"UserStatus\"
                    """,
                    (payload.sid, payload.sub),
                )
                if cur.fetchone() is None:
                    raise HTTPException(status_code=401, detail=_unauthorized_detail("token_revoked", "Session revoked or expired"))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Native auth session lookup failed", extra={"error": str(exc)})
        raise HTTPException(status_code=503, detail=_unauthorized_detail("auth_database_unavailable", "Authentication state unavailable")) from exc


def verify_native_jwt(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail=_unauthorized_detail("missing_bearer", "Not authenticated"))
    payload = decode_jwt_token(credentials.credentials)
    _assert_session_active(payload)
    return payload.resolved_user_id


# Kept only as a short-lived import compatibility alias while routes are moved.
verify_supabase_jwt = verify_native_jwt
