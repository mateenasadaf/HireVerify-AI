
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .matching_schemas import (
    MatchStatus,
    RequirementMatch,
    RequirementPriority,
)


def _enum_value(value) -> str:
    """Normalize enum instances and serialized enum values."""
    return str(getattr(value, "value", value))


class PriorityGapBreakdown(BaseModel):
    """Gaps grouped by outcome for one requirement priority."""

    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True,
    )

    partially_matched: List[RequirementMatch] = Field(
        default_factory=list
    )
    unsupported: List[RequirementMatch] = Field(
        default_factory=list
    )
    cannot_assess: List[RequirementMatch] = Field(
        default_factory=list
    )
    total_gaps: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_priority_gap_counts(self):
        expected_statuses = [
            (
                "partially_matched",
                self.partially_matched,
                MatchStatus.PARTIALLY_MATCHED.value,
            ),
            (
                "unsupported",
                self.unsupported,
                MatchStatus.NOT_EVIDENCED.value,
            ),
            (
                "cannot_assess",
                self.cannot_assess,
                MatchStatus.NEEDS_REVIEW.value,
            ),
        ]

        all_ids = set()
        actual_total = 0

        for field_name, requirements, expected_status in expected_statuses:
            for requirement in requirements:
                actual_status = _enum_value(requirement.status)

                if actual_status != expected_status:
                    raise ValueError(
                        f"{field_name} contains {requirement.requirement_id} "
                        f"with status {actual_status!r}; "
                        f"expected {expected_status!r}."
                    )

                if requirement.requirement_id in all_ids:
                    raise ValueError(
                        "A requirement cannot appear more than once "
                        "inside a priority gap breakdown: "
                        f"{requirement.requirement_id}"
                    )

                all_ids.add(requirement.requirement_id)
                actual_total += 1

        if self.total_gaps != actual_total:
            raise ValueError(
                "total_gaps must equal the number of requirements "
                "in this priority breakdown."
            )

        return self


class GapAnalysisSummary(BaseModel):
    """Deterministic candidate-level qualification gap summary."""

    model_config = ConfigDict(
        validate_assignment=True,
    )

    total_requirements: int = Field(default=0, ge=0)
    matched_count: int = Field(default=0, ge=0)
    partially_matched_count: int = Field(default=0, ge=0)
    unsupported_count: int = Field(default=0, ge=0)
    cannot_assess_count: int = Field(default=0, ge=0)

    total_gaps: int = Field(default=0, ge=0)

    mandatory_gap_count: int = Field(default=0, ge=0)
    preferred_gap_count: int = Field(default=0, ge=0)
    unspecified_priority_gap_count: int = Field(default=0, ge=0)

    review_required: bool = False
    summary_text: str = Field(..., min_length=1)
    recommendations: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_summary_counts(self):
        expected_total = (
            self.matched_count
            + self.partially_matched_count
            + self.unsupported_count
            + self.cannot_assess_count
        )

        if self.total_requirements != expected_total:
            raise ValueError(
                "Summary total_requirements must equal the sum "
                "of all four requirement outcome counts."
            )

        expected_gaps = (
            self.partially_matched_count
            + self.unsupported_count
            + self.cannot_assess_count
        )

        if self.total_gaps != expected_gaps:
            raise ValueError(
                "Summary total_gaps must equal partially matched, "
                "unsupported, and cannot-assess counts."
            )

        priority_total = (
            self.mandatory_gap_count
            + self.preferred_gap_count
            + self.unspecified_priority_gap_count
        )

        if self.total_gaps != priority_total:
            raise ValueError(
                "Priority gap counts must add up to total_gaps."
            )

        if self.review_required != (self.cannot_assess_count > 0):
            raise ValueError(
                "review_required must be true exactly when at least "
                "one requirement cannot be assessed."
            )

        return self


class QualificationGapAnalysis(BaseModel):
    """
    Categorized qualification matching results for one candidate
    against one job.

    Every evaluated requirement appears in exactly one outcome
    category. Every gap also appears in exactly one priority group.
    """

    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True,
    )

    candidate_id: str = Field(..., min_length=1)
    candidate_name: Optional[str] = None

    job_id: str = Field(..., min_length=1)
    job_title: Optional[str] = None

    total_requirements: int = Field(default=0, ge=0)

    # 3.6.1
    matched_requirements: List[RequirementMatch] = Field(
        default_factory=list
    )

    # 3.6.2
    partially_matched_requirements: List[RequirementMatch] = Field(
        default_factory=list
    )

    # 3.6.3
    unsupported_requirements: List[RequirementMatch] = Field(
        default_factory=list
    )

    # 3.6.4
    cannot_assess_requirements: List[RequirementMatch] = Field(
        default_factory=list
    )

    # 3.6.5
    mandatory_gaps: PriorityGapBreakdown = Field(
        default_factory=PriorityGapBreakdown
    )
    preferred_gaps: PriorityGapBreakdown = Field(
        default_factory=PriorityGapBreakdown
    )
    unspecified_priority_gaps: PriorityGapBreakdown = Field(
        default_factory=PriorityGapBreakdown
    )

    # 3.6.6
    summary: GapAnalysisSummary

    warnings: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_gap_analysis(self):
        outcome_categories = [
            (
                "matched_requirements",
                self.matched_requirements,
                MatchStatus.MATCHED.value,
            ),
            (
                "partially_matched_requirements",
                self.partially_matched_requirements,
                MatchStatus.PARTIALLY_MATCHED.value,
            ),
            (
                "unsupported_requirements",
                self.unsupported_requirements,
                MatchStatus.NOT_EVIDENCED.value,
            ),
            (
                "cannot_assess_requirements",
                self.cannot_assess_requirements,
                MatchStatus.NEEDS_REVIEW.value,
            ),
        ]

        all_requirements = []
        seen_ids = set()

        for category_name, requirements, expected_status in outcome_categories:
            for requirement in requirements:
                actual_status = _enum_value(requirement.status)

                if actual_status != expected_status:
                    raise ValueError(
                        f"{category_name} contains requirement "
                        f"{requirement.requirement_id} with status "
                        f"{actual_status!r}; expected {expected_status!r}."
                    )

                requirement_id = requirement.requirement_id

                if requirement_id in seen_ids:
                    raise ValueError(
                        "A requirement must appear in exactly one "
                        "outcome category. Duplicate ID: "
                        f"{requirement_id}"
                    )

                seen_ids.add(requirement_id)
                all_requirements.append(requirement)

        if len(all_requirements) != self.total_requirements:
            raise ValueError(
                "total_requirements must equal the number of "
                "requirements across all outcome categories."
            )

        # Matched requirements are not gaps.
        gap_requirements = (
            self.partially_matched_requirements
            + self.unsupported_requirements
            + self.cannot_assess_requirements
        )

        # Build the expected priority grouping from the outcome lists.
        expected_priority_ids = {
            RequirementPriority.MANDATORY.value: set(),
            RequirementPriority.PREFERRED.value: set(),
            RequirementPriority.NOT_SPECIFIED.value: set(),
        }

        for requirement in gap_requirements:
            priority = _enum_value(requirement.priority)

            if priority not in expected_priority_ids:
                raise ValueError(
                    f"Unsupported requirement priority: {priority}"
                )

            expected_priority_ids[priority].add(
                requirement.requirement_id
            )

        priority_groups = [
            (
                "mandatory_gaps",
                self.mandatory_gaps,
                RequirementPriority.MANDATORY.value,
            ),
            (
                "preferred_gaps",
                self.preferred_gaps,
                RequirementPriority.PREFERRED.value,
            ),
            (
                "unspecified_priority_gaps",
                self.unspecified_priority_gaps,
                RequirementPriority.NOT_SPECIFIED.value,
            ),
        ]

        for group_name, group, expected_priority in priority_groups:
            group_requirements = (
                group.partially_matched
                + group.unsupported
                + group.cannot_assess
            )

            actual_ids = set()

            for requirement in group_requirements:
                actual_priority = _enum_value(requirement.priority)

                if actual_priority != expected_priority:
                    raise ValueError(
                        f"{group_name} contains requirement "
                        f"{requirement.requirement_id} with priority "
                        f"{actual_priority!r}; expected "
                        f"{expected_priority!r}."
                    )

                actual_ids.add(requirement.requirement_id)

            if actual_ids != expected_priority_ids[expected_priority]:
                raise ValueError(
                    f"{group_name} does not contain exactly the "
                    "requirements belonging to its priority."
                )

        # Ensure the summary agrees with the actual requirement lists.
        expected_summary = {
            "total_requirements": self.total_requirements,
            "matched_count": len(self.matched_requirements),
            "partially_matched_count": len(
                self.partially_matched_requirements
            ),
            "unsupported_count": len(self.unsupported_requirements),
            "cannot_assess_count": len(self.cannot_assess_requirements),
            "total_gaps": len(gap_requirements),
            "mandatory_gap_count": self.mandatory_gaps.total_gaps,
            "preferred_gap_count": self.preferred_gaps.total_gaps,
            "unspecified_priority_gap_count": (
                self.unspecified_priority_gaps.total_gaps
            ),
            "review_required": bool(self.cannot_assess_requirements),
        }

        for field_name, expected_value in expected_summary.items():
            actual_value = getattr(self.summary, field_name)

            if actual_value != expected_value:
                raise ValueError(
                    f"Summary field {field_name!r} is inconsistent: "
                    f"expected {expected_value}, got {actual_value}."
                )

        return self
