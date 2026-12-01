from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .consistency_schemas import ComparedValue
from ..qualification_schemas import SourceOrigin

class DiscrepancyCategory(str, Enum):
    """
    Categories of discrepancies identified during
    candidate document verification.
    """

    NAME_MISMATCH = "name_mismatch"
    DEGREE_MISMATCH = "degree_mismatch"
    INSTITUTION_MISMATCH = "institution_mismatch"
    GRADUATION_YEAR_MISMATCH = "graduation_year_mismatch"
    CGPA_MISMATCH = "cgpa_mismatch"
    MISSING_DOCUMENT = "missing_document"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class DiscrepancySeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ReviewPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class DiscrepancyRecord(BaseModel):
    """
    One classified discrepancy identified from
    an existing cross-document consistency result.

    Severity and review priority provide category-specific
    classification for review.
    """

    model_config = ConfigDict(
        extra="forbid",
        use_enum_values=True,
    )

    category: DiscrepancyCategory

    field_name: Optional[str] = None

    document_type: Optional[str] = None

    compared_values: list[ComparedValue] = Field(
        default_factory=list
    )

    explanation: str = Field(
        ...,
        min_length=1,
    )
    source_references: list[SourceOrigin] = Field(default_factory=list)

    warnings: list[str] = Field(
        default_factory=list
    )

    severity: DiscrepancySeverity = DiscrepancySeverity.LOW

    review_priority: ReviewPriority = ReviewPriority.MEDIUM


class DiscrepancyDetectionResult(BaseModel):
    """
    Complete discrepancy detection output for one candidate.
    """

    model_config = ConfigDict(
        extra="forbid",
        use_enum_values=True,
    )

    candidate_id: Optional[str] = None

    candidate_name: Optional[str] = None

    discrepancies: list[DiscrepancyRecord] = Field(
        default_factory=list
    )

    total_discrepancies: int = Field(
        default=0,
        ge=0,
    )

    mismatch_count: int = Field(
        default=0,
        ge=0,
    )

    missing_document_count: int = Field(
        default=0,
        ge=0,
    )

    insufficient_evidence_count: int = Field(
        default=0,
        ge=0,
    )

    warnings: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_discrepancy_counts(self):
        if self.total_discrepancies != len(self.discrepancies):
            raise ValueError(
                "total_discrepancies must equal "
                "the number of discrepancy records."
            )

        mismatch_categories = {
            DiscrepancyCategory.NAME_MISMATCH.value,
            DiscrepancyCategory.DEGREE_MISMATCH.value,
            DiscrepancyCategory.INSTITUTION_MISMATCH.value,
            DiscrepancyCategory.GRADUATION_YEAR_MISMATCH.value,
            DiscrepancyCategory.CGPA_MISMATCH.value,
        }

        expected_mismatches = sum(
            item.category in mismatch_categories
            for item in self.discrepancies
        )

        expected_missing = sum(
            item.category == DiscrepancyCategory.MISSING_DOCUMENT.value
            for item in self.discrepancies
        )

        expected_insufficient = sum(
            item.category == DiscrepancyCategory.INSUFFICIENT_EVIDENCE.value
            for item in self.discrepancies
        )

        if self.mismatch_count != expected_mismatches:
            raise ValueError(
                "mismatch_count does not match discrepancy records."
            )

        if self.missing_document_count != expected_missing:
            raise ValueError(
                "missing_document_count does not match discrepancy records."
            )

        if self.insufficient_evidence_count != expected_insufficient:
            raise ValueError(
                "insufficient_evidence_count does not match discrepancy records."
            )

        return self
