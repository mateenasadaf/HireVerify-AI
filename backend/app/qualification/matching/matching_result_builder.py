
"""
HireVerify AI
Phase 3.5.10 - Requirement-Level Outcome Classification

Combines requirement-level matching results from the seven
qualification categories and builds a validated candidate-job result.
"""

from collections import Counter
from typing import Iterable, Optional

from .matching_schemas import (
    CandidateJobMatchingResult,
    MatchStatus,
    MatchingSummary,
    RequirementMatch,
)


def _status_value(status) -> str:
    """Return the string value of an enum or string status."""
    return str(getattr(status, "value", status))


def build_matching_summary(
    requirement_matches: Iterable[RequirementMatch],
) -> MatchingSummary:
    """
    Calculate aggregate counts from individual requirement outcomes.

    Each requirement contributes to exactly one status count.
    """

    matches = [
        RequirementMatch.model_validate(match)
        for match in requirement_matches
    ]

    counts = Counter(
        _status_value(match.status)
        for match in matches
    )

    valid_statuses = {
        MatchStatus.MATCHED.value,
        MatchStatus.PARTIALLY_MATCHED.value,
        MatchStatus.NOT_EVIDENCED.value,
        MatchStatus.NEEDS_REVIEW.value,
    }

    unknown_statuses = set(counts) - valid_statuses

    if unknown_statuses:
        raise ValueError(
            f"Unsupported matching statuses: {sorted(unknown_statuses)}"
        )

    return MatchingSummary(
        total_requirements=len(matches),
        matched=counts[MatchStatus.MATCHED.value],
        partially_matched=counts[
            MatchStatus.PARTIALLY_MATCHED.value
        ],
        not_evidenced=counts[
            MatchStatus.NOT_EVIDENCED.value
        ],
        needs_review=counts[
            MatchStatus.NEEDS_REVIEW.value
        ],
    )


def build_candidate_job_matching_result(
    candidate_id: str,
    job_id: str,
    requirement_matches: Iterable[RequirementMatch],
    candidate_name: Optional[str] = None,
    job_title: Optional[str] = None,
    warnings: Optional[list[str]] = None,
) -> CandidateJobMatchingResult:
    """
    Build a complete candidate-job qualification matching result.

    Inputs:
        candidate_id:
            Candidate identifier.

        job_id:
            Job description identifier.

        requirement_matches:
            Combined outputs from the education, degree, academic,
            mandatory skill, preferred skill, certification and
            experience matchers.

        candidate_name:
            Optional candidate name.

        job_title:
            Optional job title.

        warnings:
            Optional workflow-level warnings.

    The summary is always calculated from the individual results.
    Requirement priority and evidence are preserved.
    """

    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id must be a non-empty string.")

    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be a non-empty string.")

    if requirement_matches is None:
        raise ValueError("requirement_matches cannot be None.")

    matches = [
        RequirementMatch.model_validate(match)
        for match in requirement_matches
    ]

    summary = build_matching_summary(matches)

    return CandidateJobMatchingResult(
        candidate_id=candidate_id.strip(),
        candidate_name=candidate_name,
        job_id=job_id.strip(),
        job_title=job_title,
        requirement_matches=matches,
        summary=summary,
        warnings=warnings or [],
    )
