
from enum import Enum
from typing import List, Optional, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..qualification_schemas import SourceOrigin


# --------------------------------------------------
# 1. REQUIREMENT CATEGORIES
# --------------------------------------------------

class RequirementCategory(str, Enum):
    EDUCATION = "education"
    DEGREE = "degree"
    ACADEMIC = "academic"
    MANDATORY_SKILL = "mandatory_skill"
    PREFERRED_SKILL = "preferred_skill"
    CERTIFICATION = "certification"
    EXPERIENCE = "experience"


# --------------------------------------------------
# 2. REQUIREMENT PRIORITY
# --------------------------------------------------

class RequirementPriority(str, Enum):
    MANDATORY = "mandatory"
    PREFERRED = "preferred"
    NOT_SPECIFIED = "not_specified"


# --------------------------------------------------
# 3. MATCHING STATUS
# --------------------------------------------------

class MatchStatus(str, Enum):
    MATCHED = "matched"
    PARTIALLY_MATCHED = "partially_matched"
    NOT_EVIDENCED = "not_evidenced"
    NEEDS_REVIEW = "needs_review"


# --------------------------------------------------
# 4. INDIVIDUAL REQUIREMENT MATCH
# --------------------------------------------------


class RequirementMatch(BaseModel):
    """
    Represents the result of comparing one job requirement
    against a candidate's normalized qualification profile.
    """

    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True
    )

    requirement_id: str = Field(
        ...,
        min_length=1,
        description="Unique identifier for this job requirement."
    )

    category: RequirementCategory

    requirement_text: str = Field(
        ...,
        min_length=1,
        description="Original requirement extracted from the job description."
    )

    normalized_requirement: Optional[str] = None

    priority: RequirementPriority = RequirementPriority.NOT_SPECIFIED

    status: MatchStatus

    matched_candidate_values: List[str] = Field(
        default_factory=list,
        description="Candidate values that satisfy the requirement."
    )

    # Candidate-side evidence
    candidate_sources: List[SourceOrigin] = Field(
        default_factory=list,
        description="Source references for the candidate information used."
    )

    # Job-description-side evidence
    requirement_sources: List[SourceOrigin] = Field(
        default_factory=list,
        description=(
            "Original job description references supporting "
            "this requirement, including source text and page."
        ),
    )

    # Evidence quality warnings
    evidence_warnings: List[str] = Field(
        default_factory=list,
        description=(
            "Records unavailable or incomplete source references "
            "without inventing evidence."
        ),
    )

    explanation: str = Field(
        ...,
        min_length=1,
        description="Reason for the matching decision."
    )

    warnings: List[str] = Field(default_factory=list)

    matching_method: Optional[
        Literal["exact", "alias", "semantic", "uncertain", "unmatched"]
    ] = None

    semantic_similarity: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Cosine similarity score for a potential semantic skill match. "
            "This score does not independently establish qualification."
        ),
    )

# --------------------------------------------------
# 5. MATCHING SUMMARY
# --------------------------------------------------

class MatchingSummary(BaseModel):
    """
    Aggregate statistics for all evaluated requirements.
    """

    total_requirements: int = Field(default=0, ge=0)

    matched: int = Field(default=0, ge=0)

    partially_matched: int = Field(default=0, ge=0)

    not_evidenced: int = Field(default=0, ge=0)

    needs_review: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_summary_counts(self):
        calculated_total = (
            self.matched
            + self.partially_matched
            + self.not_evidenced
            + self.needs_review
        )

        if calculated_total != self.total_requirements:
            raise ValueError(
                "total_requirements must equal the sum "
                "of all matching status counts."
            )

        return self


# --------------------------------------------------
# 6. COMPLETE CANDIDATE-JOB MATCHING RESULT
# --------------------------------------------------

class CandidateJobMatchingResult(BaseModel):
    """
    Complete qualification matching result for one
    candidate against one job description.
    """

    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True
    )

    candidate_id: str

    candidate_name: Optional[str] = None

    job_id: str

    job_title: Optional[str] = None

    requirement_matches: List[RequirementMatch] = Field(
        default_factory=list
    )

    summary: MatchingSummary = Field(
        default_factory=MatchingSummary
    )

    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_requirement_summary(self):
        matches = self.requirement_matches

        expected = {
            "matched": 0,
            "partially_matched": 0,
            "not_evidenced": 0,
            "needs_review": 0,
        }

        for match in matches:
            expected[match.status] += 1

        actual = self.summary

        if (
            actual.total_requirements != len(matches)
            or actual.matched != expected["matched"]
            or actual.partially_matched != expected["partially_matched"]
            or actual.not_evidenced != expected["not_evidenced"]
            or actual.needs_review != expected["needs_review"]
        ):
            raise ValueError(
                "Matching summary does not correspond "
                "to the individual requirement results."
            )

        return self
