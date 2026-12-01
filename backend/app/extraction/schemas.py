
from typing import Optional
import re

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


# =========================================================
# BASE EXTRACTION SCHEMA
# =========================================================

class BaseExtraction(BaseModel):
    """Common validation rules for all extracted documents."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    @field_validator("*", mode="before")
    @classmethod
    def clean_empty_strings(cls, value):
        """Convert empty strings into None."""

        if isinstance(value, str):
            value = value.strip()
            return value if value else None

        return value


# =========================================================
# RESUME SCHEMA
# =========================================================

class EducationRecord(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    degree: Optional[str] = None
    institution: Optional[str] = None

    graduation_year: Optional[int] = Field(
        default=None,
        ge=1950,
        le=2100,
    )

    cgpa: Optional[float] = Field(
        default=None,
        ge=0,
        le=10,
    )


class ProjectRecord(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    title: Optional[str] = None
    description: Optional[str] = None

    technologies: list[str] = Field(
        default_factory=list
    )

    @field_validator("technologies", mode="before")
    @classmethod
    def handle_null_technologies(cls, value):
        """Convert null technologies into an empty list."""

        return value if value is not None else []


class ExperienceRecord(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    role: Optional[str] = None
    company: Optional[str] = None
    duration: Optional[str] = None

    responsibilities: list[str] = Field(
        default_factory=list
    )

    @field_validator("responsibilities", mode="before")
    @classmethod
    def handle_null_responsibilities(cls, value):
        """Convert null responsibilities into an empty list."""

        return value if value is not None else []


class ResumeExtraction(BaseExtraction):

    candidate_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    professional_summary: Optional[str] = None

    skills: list[str] = Field(
        default_factory=list
    )

    education: list[EducationRecord] = Field(
        default_factory=list
    )

    projects: list[ProjectRecord] = Field(
        default_factory=list
    )

    experience: list[ExperienceRecord] = Field(
        default_factory=list
    )

    certifications: list[str] = Field(
        default_factory=list
    )

    @field_validator(
        "skills",
        "education",
        "projects",
        "experience",
        "certifications",
        mode="before",
    )
    @classmethod
    def handle_null_collections(cls, value):
        """Convert null collection fields into empty lists."""

        return value if value is not None else []

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        """Validate email format when an email is provided."""

        if value is None:
            return value

        pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

        if not re.match(pattern, value):
            raise ValueError("Invalid email format")

        return value


# =========================================================
# TRANSCRIPT SCHEMA
# =========================================================

class SemesterResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    semester: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
    )

    sgpa: Optional[float] = Field(
        default=None,
        ge=0,
        le=10,
    )

    total_credits: Optional[float] = Field(
        default=None,
        ge=0,
    )


class TranscriptExtraction(BaseExtraction):

    candidate_name: Optional[str] = None
    institution: Optional[str] = None
    degree: Optional[str] = None

    graduation_year: Optional[int] = Field(
        default=None,
        ge=1950,
        le=2100,
    )

    cgpa: Optional[float] = Field(
        default=None,
        ge=0,
        le=10,
    )

    cgpa_scale: Optional[float] = Field(
        default=10,
        gt=0,
    )

    semester_results: list[SemesterResult] = Field(
        default_factory=list
    )

    @field_validator("semester_results", mode="before")
    @classmethod
    def handle_null_semester_results(cls, value):
        """Convert null semester results into an empty list."""

        return value if value is not None else []


# =========================================================
# DEGREE CERTIFICATE SCHEMA
# =========================================================

class CertificateExtraction(BaseExtraction):

    candidate_name: Optional[str] = None
    institution: Optional[str] = None
    degree: Optional[str] = None

    graduation_year: Optional[int] = Field(
        default=None,
        ge=1950,
        le=2100,
    )

    certificate_id: Optional[str] = None


# =========================================================
# DOCUMENT TYPE -> PYDANTIC SCHEMA MAPPING
# =========================================================

SCHEMA_BY_TYPE = {
    "resume": ResumeExtraction,
    "transcript": TranscriptExtraction,
    "certificate": CertificateExtraction,
}
