"""Shared API response schemas."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


def utc_timestamp() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str = Field(
        description="Overall application health status."
    )

    application: str = Field(
        description="Application name."
    )

    version: str = Field(
        description="Application version."
    )

    database: str = Field(
        description="Application database health."
    )

    timestamp: datetime = Field(
        default_factory=utc_timestamp
    )


class APIResponse(BaseModel):
    """Standard successful API response."""

    success: bool = True

    message: str

    data: Any = None

    timestamp: datetime = Field(
        default_factory=utc_timestamp
    )


class ErrorResponse(BaseModel):
    """Standardized API error response."""

    success: bool = False

    error: str

    message: str

    details: Any = None

    timestamp: datetime = Field(
        default_factory=utc_timestamp
    )