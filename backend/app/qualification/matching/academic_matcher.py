
"""
HireVerify AI
Phase 3.5.4 - Academic Performance Matching

Compares explicit CGPA, GPA and percentage thresholds
against normalized candidate academic scores.

Important:
- CGPA is compared with CGPA, GPA with GPA, and percentage
  with percentage.
- Semester SGPA is never treated as overall CGPA.
- Different scales are compared only when both scales
  are known or a valid normalized ratio is available.
- Conflicting candidate scores require human review.
"""

from typing import Any

from ..qualification_schemas import CandidateQualificationProfile
from .matching_schemas import (
    MatchStatus,
    RequirementCategory,
    RequirementMatch,
    RequirementPriority,
)
from .evidence_attachment import build_requirement_source


# --------------------------------------------------
# METRIC NORMALIZATION
# --------------------------------------------------

def normalize_academic_metric(value: Any) -> str | None:
    """Normalize supported academic metric names."""

    if value is None:
        return None

    value = str(value).strip().casefold()

    aliases = {
        "cgpa": "CGPA",
        "cumulative grade point average": "CGPA",
        "gpa": "GPA",
        "grade point average": "GPA",
        "percentage": "percentage",
        "percent": "percentage",
        "%": "percentage",
    }

    return aliases.get(value)


def _normalize_priority(value: Any) -> str:
    value = str(value or "").strip().lower()

    if value in {"mandatory", "preferred"}:
        return value

    return "not_specified"


# --------------------------------------------------
# SCORE COMPARISON
# --------------------------------------------------

def _compare_score(
    candidate_score,
    required_value: float,
    required_scale: float | None,
) -> tuple[str, float | None, float | None]:
    """
    Returns:
        outcome: passed, failed, or uncertain
        candidate_comparable_value
        required_comparable_value
    """

    candidate_value = candidate_score.value
    candidate_scale = candidate_score.scale_maximum

    if candidate_value is None:
        return "uncertain", None, None

    if candidate_value < 0 or required_value < 0:
        return "uncertain", None, None

    # If the requirement specifies a scale, the candidate score
    # must be comparable using that scale or a valid ratio.
    if required_scale is not None:

        if required_scale <= 0 or required_value > required_scale:
            return "uncertain", None, None

        required_ratio = required_value / required_scale

        if candidate_scale is not None:

            if candidate_scale <= 0 or candidate_value > candidate_scale:
                return "uncertain", None, None

            candidate_ratio = candidate_value / candidate_scale

        elif candidate_score.normalized_ratio is not None:

            candidate_ratio = candidate_score.normalized_ratio

        else:
            return "uncertain", None, None

        return (
            "passed" if candidate_ratio >= required_ratio else "failed",
            candidate_ratio,
            required_ratio,
        )

    # If the requirement has no stated scale, compare the
    # actual values of the same academic metric.
    if candidate_scale is not None:
        if candidate_scale <= 0 or candidate_value > candidate_scale:
            return "uncertain", None, None

    return (
        "passed" if candidate_value >= required_value else "failed",
        candidate_value,
        required_value,
    )


# --------------------------------------------------
# ACADEMIC REQUIREMENT MATCHER
# --------------------------------------------------

def match_academic_requirements(
    candidate_profile: CandidateQualificationProfile | dict,
    academic_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """
    Compare extracted academic thresholds against candidate scores.

    Supports:
        CGPA
        GPA
        Percentage

    Returns one RequirementMatch per extracted threshold.
    """

    profile = CandidateQualificationProfile.model_validate(
        candidate_profile
    )

    if not isinstance(academic_extraction, dict):
        raise TypeError("academic_extraction must be a dictionary.")

    requirements = academic_extraction.get("requirements", [])

    if not isinstance(requirements, list):
        raise ValueError(
            "Academic extraction requirements must be a list."
        )

    extraction_status = academic_extraction.get("status")

    if extraction_status in {"not_specified", "no_source_text"}:
        return []

    results = []

    job_id = academic_extraction.get("job_id") or "JOB"

    for index, requirement in enumerate(requirements, start=1):

        if not isinstance(requirement, dict):
            continue

        requirement_sources, evidence_warnings = build_requirement_source(
            requirement,
            field_path=f"requirements[{index - 1}].evidence",
        )

        metric = normalize_academic_metric(
            requirement.get("metric")
        )

        original_text = (
            requirement.get("original_text")
            or "Unspecified academic threshold"
        )

        requirement_id = (
            f"{profile.candidate_id or 'CANDIDATE'}_"
            f"{job_id}_ACADEMIC_{index:03d}"
        )

        priority = _normalize_priority(
            requirement.get("priority")
        )

        if metric is None:
            results.append(
                RequirementMatch(
                    requirement_id=requirement_id,
                    category=RequirementCategory.ACADEMIC,
                    requirement_text=original_text,
                    priority=priority,
                    status=MatchStatus.NEEDS_REVIEW,
                    requirement_sources=requirement_sources,
                    evidence_warnings=evidence_warnings,
                    explanation=(
                        "The academic metric could not be identified "
                        "as CGPA, GPA or percentage."
                    ),
                    warnings=[
                        "Manual review of the academic requirement "
                        "is necessary."
                    ],
                )
            )
            continue

        required_value = requirement.get("minimum_value")
        required_scale = requirement.get("scale_maximum")

        if (
            not isinstance(required_value, (int, float))
            or required_value < 0
            or (
                required_scale is not None
                and (
                    not isinstance(required_scale, (int, float))
                    or required_scale <= 0
                    or required_value > required_scale
                )
            )
        ):
            results.append(
                RequirementMatch(
                    requirement_id=requirement_id,
                    category=RequirementCategory.ACADEMIC,
                    requirement_text=original_text,
                    normalized_requirement=metric,
                    priority=priority,
                    status=MatchStatus.NEEDS_REVIEW,
                    requirement_sources=requirement_sources,
                    evidence_warnings=evidence_warnings,
                    explanation=(
                        "The academic threshold contains an invalid "
                        "or incomplete numeric value."
                    ),
                    warnings=[
                        "Verify the threshold and its scale in "
                        "the original job description."
                    ],
                )
            )
            continue

        # Only compare the exact academic metric.
        # In particular, SGPA must not be substituted for CGPA.
        candidate_scores = [
            score
            for score in profile.academic_scores
            if normalize_academic_metric(score.metric) == metric
            and score.semester is None
        ]

        if not candidate_scores:
            results.append(
                RequirementMatch(
                    requirement_id=requirement_id,
                    category=RequirementCategory.ACADEMIC,
                    requirement_text=original_text,
                    normalized_requirement=(
                        f"{metric} >= {required_value}"
                        + (
                            f"/{required_scale}"
                            if required_scale is not None
                            else ""
                        )
                    ),
                    priority=priority,
                    status=MatchStatus.NOT_EVIDENCED,
                    requirement_sources=requirement_sources,
                    evidence_warnings=evidence_warnings,
                    explanation=(
                        f"No overall {metric} score is available "
                        "in the candidate profile."
                    ),
                    warnings=[
                        "Semester scores and different academic "
                        "metrics are not substituted for this score."
                    ],
                )
            )
            continue

        comparisons = [
            _compare_score(
                score,
                float(required_value),
                float(required_scale) if required_scale is not None else None,
            )
            for score in candidate_scores
        ]

        outcomes = [item[0] for item in comparisons]

        # Conflicting duplicate sources must not be resolved by
        # simply selecting the highest candidate score.
        if (
            "uncertain" in outcomes
            or len(set(outcomes)) > 1
        ):
            status = MatchStatus.NEEDS_REVIEW

            explanation = (
                "Candidate academic records are incomplete, "
                "incomparable or conflicting. Human review is required."
            )

            warnings = [
                "The matcher did not select the highest score "
                "to resolve conflicting records automatically."
            ]

        elif outcomes[0] == "passed":
            status = MatchStatus.MATCHED

            explanation = (
                f"The candidate's documented {metric} satisfies "
                f"the required minimum of {required_value}."
            )

            warnings = []

        else:
            status = MatchStatus.NOT_EVIDENCED

            explanation = (
                f"The documented {metric} is below the required "
                f"minimum of {required_value}."
            )

            warnings = [
                "The available academic evidence does not satisfy "
                "the stated threshold. This is not an automatic "
                "hiring rejection."
            ]

        sources = [
            score.source
            for score in candidate_scores
        ]

        candidate_values = list(
            dict.fromkeys(
                score.original_value
                for score in candidate_scores
            )
        )

        results.append(
            RequirementMatch(
                requirement_id=requirement_id,
                category=RequirementCategory.ACADEMIC,
                requirement_text=original_text,
                normalized_requirement=(
                    f"{metric} >= {required_value}"
                    + (
                        f"/{required_scale}"
                        if required_scale is not None
                        else ""
                    )
                ),
                priority=priority,
                status=status,
                matched_candidate_values=candidate_values,
                candidate_sources=sources,
                requirement_sources=requirement_sources,
                evidence_warnings=evidence_warnings,
                explanation=explanation,
                warnings=warnings,
            )
        )

    return results
