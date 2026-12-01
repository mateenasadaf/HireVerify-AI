
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class NormalizationStatus(str, Enum):
    NORMALIZED = "normalized"
    PARTIALLY_NORMALIZED = "partially_normalized"
    UNRECOGNIZED = "unrecognized"
    MISSING = "missing"


class SourceOrigin(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    document_type: str
    field_path: str
    source_file: Optional[str] = None
    page_number: Optional[int] = Field(
        default=None,
        ge=1,
    )
    source_text: Optional[str] = None


class NormalizedEducation(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    original_degree: Optional[str] = None
    normalized_degree: Optional[str] = None
    degree_level: Optional[str] = None
    degree_status: NormalizationStatus = NormalizationStatus.MISSING

    original_specialization: Optional[str] = None
    normalized_specialization: Optional[str] = None
    specialization_status: NormalizationStatus = NormalizationStatus.MISSING

    institution: Optional[str] = None

    graduation_year: Optional[int] = Field(
        default=None,
        ge=1950,
        le=2100,
    )

    sources: list[SourceOrigin] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )


class NormalizedSkill(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    original_name: str
    normalized_name: str
    status: NormalizationStatus
    source: SourceOrigin

    warnings: list[str] = Field(
        default_factory=list
    )


class NormalizedAcademicScore(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    original_value: str
    metric: str

    value: Optional[float] = Field(
        default=None,
        ge=0,
    )

    scale_maximum: Optional[float] = Field(
        default=None,
        gt=0,
    )

    normalized_ratio: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )

    semester: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
    )

    status: NormalizationStatus
    source: SourceOrigin

    warnings: list[str] = Field(
        default_factory=list
    )


class NormalizedExperience(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    role: Optional[str] = None
    company: Optional[str] = None

    original_duration: Optional[str] = None

    minimum_years: Optional[float] = Field(
        default=None,
        ge=0,
    )

    maximum_years: Optional[float] = Field(
        default=None,
        ge=0,
    )

    is_at_least: bool = False

    status: NormalizationStatus
    source: SourceOrigin

    warnings: list[str] = Field(
        default_factory=list
    )


class NormalizedCertification(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    original_name: str
    normalized_name: str
    status: NormalizationStatus
    source: SourceOrigin

    warnings: list[str] = Field(
        default_factory=list
    )


class CandidateQualificationProfile(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    candidate_id: Optional[str] = None
    candidate_name: Optional[str] = None

    education: list[NormalizedEducation] = Field(
        default_factory=list
    )

    skills: list[NormalizedSkill] = Field(
        default_factory=list
    )

    academic_scores: list[NormalizedAcademicScore] = Field(
        default_factory=list
    )

    experience: list[NormalizedExperience] = Field(
        default_factory=list
    )

    certifications: list[NormalizedCertification] = Field(
        default_factory=list
    )

    source_document_types: list[str] = Field(
        default_factory=list
    )

    warnings: list[str] = Field(
        default_factory=list
    )
