"""Health-check routes."""

import sqlite3

from fastapi import APIRouter

from backend.app.api.schemas import HealthResponse
from backend.app.core.config import settings
from backend.app.database import get_default_database


router = APIRouter()


def check_database_health() -> str:
    """Check whether the application database is accessible."""

    try:
        database = get_default_database()

        with database.connect() as conn:
            result = conn.execute(
                "PRAGMA integrity_check"
            ).fetchone()

            if result is None or result[0] != "ok":
                return "unhealthy"

        return "healthy"

    except (sqlite3.Error, OSError, Exception):
        return "unhealthy"


def build_health_response() -> HealthResponse:
    """Build a health response using current application status."""

    database_status = check_database_health()

    application_status = (
        "healthy"
        if database_status == "healthy"
        else "unhealthy"
    )

    return HealthResponse(
        status=application_status,
        application=settings.app_name,
        version=settings.app_version,
        database=database_status,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
)
def health_check():
    """Check application and database health."""

    return build_health_response()


@router.get(
    "/api/v1/health",
    response_model=HealthResponse,
    tags=["Health"],
)
def versioned_health_check():
    """Versioned health-check endpoint."""

    return build_health_response()