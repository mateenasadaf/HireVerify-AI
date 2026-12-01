"""Request and response schemas for candidates and job descriptions."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


# ============================================================
# CANDIDATE SCHEMAS
# ============================================================

class CandidateCreate(BaseModel):
    full_name: str = Field(min_length=1, max_length=200)
    email: str | None = Field(default=None, max_length=320)
    phone: str | None = Field(default=None, max_length=50)
    location: str | None = Field(default=None, max_length=200)
    status: str = Field(default="registered", max_length=50)
    notes: str | None = None

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Full name cannot be blank.")
        return value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        if value is None:
            return value

        value = value.strip()

        if value == "":
            return None

        if "@" not in value or "." not in value.split("@")[-1]:
            raise ValueError("Invalid email address.")

        return value


class CandidateUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=200)
    email: str | None = Field(default=None, max_length=320)
    phone: str | None = Field(default=None, max_length=50)
    location: str | None = Field(default=None, max_length=200)
    status: str | None = Field(default=None, max_length=50)
    notes: str | None = None

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, value):
        if value is None:
            return value

        value = value.strip()

        if not value:
            raise ValueError("Full name cannot be blank.")

        return value

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        if value is None:
            return value

        value = value.strip()

        if value == "":
            return None

        if "@" not in value or "." not in value.split("@")[-1]:
            raise ValueError("Invalid email address.")

        return value


class CandidateResponse(BaseModel):
    candidate_id: str
    full_name: str
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    status: str
    notes: str | None = None
    created_at: str
    updated_at: str


# ============================================================
# JOB DESCRIPTION SCHEMAS
# ============================================================

class JobCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    company: str | None = Field(default=None, max_length=200)
    description_text: str | None = None
    file_path: str | None = None
    requirements: Any = None
    status: str = Field(default="active", max_length=50)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value):
        value = value.strip()

        if not value:
            raise ValueError("Job title cannot be blank.")

        return value


class JobUpdate(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    company: str | None = Field(default=None, max_length=200)
    description_text: str | None = None
    file_path: str | None = None
    requirements: Any = None
    status: str | None = Field(default=None, max_length=50)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value):
        if value is None:
            return value

        value = value.strip()

        if not value:
            raise ValueError("Job title cannot be blank.")

        return value


class JobResponse(BaseModel):
    job_id: str
    title: str
    company: str | None = None
    description_text: str | None = None
    file_path: str | None = None
    requirements_json: str | None = None
    status: str
    created_at: str
    updated_at: str


# ============================================================
# PAGINATION
# ============================================================

class PaginationMetadata(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int


class PaginatedResponse(BaseModel):
    items: list[Any]
    pagination: PaginationMetadata