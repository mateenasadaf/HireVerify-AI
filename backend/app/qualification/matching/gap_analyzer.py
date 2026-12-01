
from typing import Union

from .matching_schemas import (
    CandidateJobMatchingResult,
    MatchStatus,
    RequirementPriority,
)

from .gap_analysis_schemas import (
    GapAnalysisSummary,
    PriorityGapBreakdown,
    QualificationGapAnalysis,
)


def _enum_value(value) -> str:
    """Return a consistent string representation of an enum value."""
    return str(getattr(value, "value", value))


def _build_priority_breakdown(requirements, priority):
    """Separate gaps by outcome for a specific requirement priority."""

    selected = [
        requirement
        for requirement in requirements
        if _enum_value(requirement.priority) == priority
    ]

    partially_matched = [
        requirement
        for requirement in selected
        if _enum_value(requirement.status)
        == MatchStatus.PARTIALLY_MATCHED.value
    ]

    unsupported = [
        requirement
        for requirement in selected
        if _enum_value(requirement.status)
        == MatchStatus.NOT_EVIDENCED.value
    ]

    cannot_assess = [
        requirement
        for requirement in selected
        if _enum_value(requirement.status)
        == MatchStatus.NEEDS_REVIEW.value
    ]

    return PriorityGapBreakdown(
        partially_matched=partially_matched,
        unsupported=unsupported,
        cannot_assess=cannot_assess,
        total_gaps=(
            len(partially_matched)
            + len(unsupported)
            + len(cannot_assess)
        ),
    )


def _build_gap_summary(
    total_requirements,
    matched,
    partially_matched,
    unsupported,
    cannot_assess,
    mandatory_gaps,
    preferred_gaps,
    unspecified_priority_gaps,
):
    """Generate a deterministic summary from categorized results."""

    matched_count = len(matched)
    partial_count = len(partially_matched)
    unsupported_count = len(unsupported)
    cannot_assess_count = len(cannot_assess)

    total_gaps = (
        partial_count
        + unsupported_count
        + cannot_assess_count
    )

    mandatory_count = mandatory_gaps.total_gaps
    preferred_count = preferred_gaps.total_gaps
    unspecified_count = unspecified_priority_gaps.total_gaps

    summary_parts = [
        f"{matched_count} of {total_requirements} requirements are matched.",
        f"{partial_count} are partially matched.",
        f"{unsupported_count} have no supporting evidence.",
        f"{cannot_assess_count} cannot currently be assessed.",
    ]

    if mandatory_count:
        summary_parts.append(
            f"{mandatory_count} gaps are mandatory requirements."
        )

    if preferred_count:
        summary_parts.append(
            f"{preferred_count} gaps are preferred requirements."
        )

    if unspecified_count:
        summary_parts.append(
            f"{unspecified_count} gaps have unspecified priority."
        )

    if total_gaps == 0:
        summary_parts.append(
            "No qualification gaps were identified."
        )

    if cannot_assess_count:
        summary_parts.append(
            "Human review is required for requirements that cannot "
            "be assessed."
        )

    recommendations = []

    if unsupported_count:
        recommendations.append(
            "Review unsupported requirements and determine whether "
            "additional candidate documentation is needed."
        )

    if partial_count:
        recommendations.append(
            "Review partially matched requirements to determine "
            "which qualification details remain unmet or unclear."
        )

    if cannot_assess_count:
        recommendations.append(
            "Route requirements that cannot be assessed for human review."
        )

    if mandatory_count:
        recommendations.append(
            "Prioritize review of mandatory qualification gaps."
        )

    if preferred_count:
        recommendations.append(
            "Review preferred qualification gaps separately from "
            "mandatory requirements."
        )

    if unspecified_count:
        recommendations.append(
            "Clarify the priority of requirements marked as unspecified."
        )

    if not recommendations:
        recommendations.append(
            "No qualification-gap follow-up is currently indicated."
        )

    return GapAnalysisSummary(
        total_requirements=total_requirements,
        matched_count=matched_count,
        partially_matched_count=partial_count,
        unsupported_count=unsupported_count,
        cannot_assess_count=cannot_assess_count,
        total_gaps=total_gaps,
        mandatory_gap_count=mandatory_count,
        preferred_gap_count=preferred_count,
        unspecified_priority_gap_count=unspecified_count,
        review_required=cannot_assess_count > 0,
        summary_text=" ".join(summary_parts),
        recommendations=recommendations,
    )


def analyze_qualification_gaps(
    matching_result: Union[CandidateJobMatchingResult, dict],
) -> QualificationGapAnalysis:
    """
    Categorize requirement-level matching results into:

    1. Matched requirements.
    2. Partially matched requirements.
    3. Requirements without supporting evidence.
    4. Requirements that cannot be assessed.

    Additionally:
    - Separate gaps by mandatory, preferred, and unspecified priority.
    - Generate a deterministic qualification gap summary.
    - Validate all categories, priorities, IDs, and summary counts.

    This function consumes the existing matching engine output.
    It does not perform qualification matching again.
    """

    if isinstance(matching_result, dict):
        matching_result = CandidateJobMatchingResult.model_validate(
            matching_result
        )

    elif not isinstance(
        matching_result,
        CandidateJobMatchingResult,
    ):
        raise TypeError(
            "matching_result must be a CandidateJobMatchingResult "
            "or a compatible dictionary."
        )

    matched = []
    partially_matched = []
    unsupported = []
    cannot_assess = []

    for requirement in matching_result.requirement_matches:
        status = _enum_value(requirement.status)

        if status == MatchStatus.MATCHED.value:
            matched.append(requirement)

        elif status == MatchStatus.PARTIALLY_MATCHED.value:
            partially_matched.append(requirement)

        elif status == MatchStatus.NOT_EVIDENCED.value:
            unsupported.append(requirement)

        elif status == MatchStatus.NEEDS_REVIEW.value:
            cannot_assess.append(requirement)

        else:
            raise ValueError(
                f"Unsupported requirement status: {status}"
            )

    # 3.6.5 — Separate gaps by requirement priority.
    all_gaps = (
        partially_matched
        + unsupported
        + cannot_assess
    )

    mandatory_gaps = _build_priority_breakdown(
        all_gaps,
        RequirementPriority.MANDATORY.value,
    )

    preferred_gaps = _build_priority_breakdown(
        all_gaps,
        RequirementPriority.PREFERRED.value,
    )

    unspecified_priority_gaps = _build_priority_breakdown(
        all_gaps,
        RequirementPriority.NOT_SPECIFIED.value,
    )

    total_requirements = len(
        matching_result.requirement_matches
    )

    # 3.6.6 — Generate the candidate-level gap summary.
    summary = _build_gap_summary(
        total_requirements=total_requirements,
        matched=matched,
        partially_matched=partially_matched,
        unsupported=unsupported,
        cannot_assess=cannot_assess,
        mandatory_gaps=mandatory_gaps,
        preferred_gaps=preferred_gaps,
        unspecified_priority_gaps=unspecified_priority_gaps,
    )

    # 3.6.7 — Pydantic validators check the complete result.
    return QualificationGapAnalysis(
        candidate_id=matching_result.candidate_id,
        candidate_name=matching_result.candidate_name,
        job_id=matching_result.job_id,
        job_title=matching_result.job_title,
        total_requirements=total_requirements,
        matched_requirements=matched,
        partially_matched_requirements=partially_matched,
        unsupported_requirements=unsupported,
        cannot_assess_requirements=cannot_assess,
        mandatory_gaps=mandatory_gaps,
        preferred_gaps=preferred_gaps,
        unspecified_priority_gaps=unspecified_priority_gaps,
        summary=summary,
        warnings=list(matching_result.warnings),
    )
