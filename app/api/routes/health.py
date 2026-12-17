import logging

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.database import GraphError, get_driver

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])
limiter = Limiter(key_func=get_remote_address)


class HealthResponse(BaseModel):
    """Response payload for health checks.

    Attributes:
        status: Overall service status.
        db: Database connectivity status.
    """

    status: str
    db: str


def _ping_arcadedb() -> None:
    """Ping ArcadeDB using the active configured graph transport.

    Args:
        None.

    Raises:
        HTTPException: When ArcadeDB is unavailable or credentials are invalid.
    """
    try:
        backend = get_driver()
        backend.verify_connectivity()
        logger.info("ArcadeDB ping succeeded", extra={"db": "arcadedb", "transport": backend.transport})
    except GraphError as exc:
        logger.info("ArcadeDB ping failed", extra={"db": "arcadedb"})
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ArcadeDB unavailable",
        ) from exc


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
)
@limiter.exempt
def health_check() -> HealthResponse:
    """Return service health status and database connectivity.

    Args:
        None.

    Returns:
        HealthResponse: Health status payload.

    Raises:
        HTTPException: When ArcadeDB is unavailable.
    """
    _ping_arcadedb()
    return HealthResponse(status="ok", db="connected")
