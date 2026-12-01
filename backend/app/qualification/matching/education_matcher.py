
"""
HireVerify AI
Phase 3.5.2 - Educational Qualification Matching

Compares education-level requirements extracted from a job
description against a candidate's normalized education profile.
"""

from typing import Any

from .matching_schemas import (
    MatchStatus,
    RequirementCategory,
    RequirementMatch,
    RequirementPriority,
)
from ..qualification_schemas import CandidateQualificationProfile
from .evidence_attachment import build_requirement_source

# --------------------------------------------------
# EDUCATION LEVEL ALIASES
# --------------------------------------------------

EDUCATION_LEVEL_ALIASES = {
    "bachelor": {
        "bachelor",
        "undergraduate",
        "bachelors",
    },
    "master": {
        "master",
        "postgraduate",
        "masters",
    },
    "doctoral": {
        "doctoral",
        "doctorate",
        "phd",
    },
    "associate": {
        "associate",
    },
    "diploma": {
        "diploma",
    },
    "high_school": {
        "high_school",
        "secondary",
    },
}


# --------------------------------------------------
# NORMALIZATION HELPERS
# --------------------------------------------------

def normalize_education_level(value: Any) -> str | None:
    """Normalize an education-level value using explicit aliases."""

    if value is None:
        return None

    normalized = str(value).strip().lower().replace(" ", "_")

    for canonical, aliases in EDUCATION_LEVEL_ALIASES.items():
        if normalized == canonical or normalized in aliases:
            return canonical

    return None


def normalize_priority(value: Any) -> RequirementPriority:
    """Convert the Phase 3.2 priority into the matching priority."""

    value = str(value or "").strip().lower()

    if value == "mandatory":
        return RequirementPriority.MANDATORY

    if value == "preferred":
        return RequirementPriority.PREFERRED

    return RequirementPriority.NOT_SPECIFIED


# --------------------------------------------------
# EDUCATION MATCHER
# --------------------------------------------------

def match_education_requirements(
    candidate_profile: CandidateQualificationProfile | dict,
    education_extraction: dict,
) -> list[RequirementMatch]:
    """
    Compare extracted education-level requirements against
    the candidate's normalized education records.

    Returns one RequirementMatch per extracted requirement.

    An absent job requirement produces no match record.
    """

    profile = CandidateQualificationProfile.model_validate(
        candidate_profile
    )

    if not isinstance(education_extraction, dict):
        raise TypeError("education_extraction must be a dictionary.")

    requirements = education_extraction.get("requirements", [])

    if not isinstance(requirements, list):
        raise ValueError(
            "Education extraction requirements must be a list."
        )

    extraction_status = education_extraction.get("status")

    # No education requirement means nothing should be evaluated.
    if extraction_status == "not_specified" or not requirements:
        return []

    results = []

    for index, requirement in enumerate(requirements, start=1):

        if not isinstance(requirement, dict):
            continue
        requirement_sources, evidence_warnings = build_requirement_source(
            requirement,
            field_path=f"requirements[{index - 1}].evidence",
        )

        required_level = normalize_education_level(
            requirement.get("education_level")
        )

        original_text = (
            requirement.get("original_text")
            or requirement.get("matched_text")
            or requirement.get("education_level")
            or "Unspecified education requirement"
        )

        priority = normalize_priority(
            requirement.get("priority")
        )

        requirement_id = (
            f"{profile.candidate_id or 'CANDIDATE'}_"
            f"{education_extraction.get('job_id', 'JOB')}_"
            f"EDUCATION_{index:03d}"
        )

        if required_level is None:

            results.append(
                RequirementMatch(
                    requirement_id=requirement_id,
                    category=RequirementCategory.EDUCATION,
                    requirement_text=original_text,
                    normalized_requirement=None,
                    priority=priority,
                    status=MatchStatus.NEEDS_REVIEW,
                    explanation=(
                        "The education requirement could not be "
                        "normalized to a supported education level."
                    ),
                    warnings=[
                        "Manual review is required to interpret "
                        "the job's education requirement."
                    ],
                    requirement_sources=requirement_sources,
                    evidence_warnings=evidence_warnings,
                    
                )
            )

            continue

        matched_records = []
        uncertain_records = []

        for education in profile.education:

            candidate_level = normalize_education_level(
                education.degree_level
            )

            if candidate_level == required_level:
                matched_records.append(education)

            elif candidate_level is None:
                # Do not guess the level of an unrecognized degree.
                if education.original_degree or education.normalized_degree:
                    uncertain_records.append(education)

        if matched_records:

            sources = [
                source
                for education in matched_records
                for source in education.sources
            ]

            candidate_values = list(
                dict.fromkeys(
                    education.normalized_degree
                    or education.original_degree
                    for education in matched_records
                    if education.normalized_degree
                    or education.original_degree
                )
            )

            status = MatchStatus.MATCHED

            explanation = (
                f"The candidate has documented education at the "
                f"required {required_level} level."
            )

            warnings = []

        elif uncertain_records:

            sources = [
                source
                for education in uncertain_records
                for source in education.sources
            ]

            candidate_values = list(
                dict.fromkeys(
                    education.original_degree
                    for education in uncertain_records
                    if education.original_degree
                )
            )

            status = MatchStatus.NEEDS_REVIEW

            explanation = (
                "The candidate has education records, but their "
                "education level could not be normalized reliably."
            )

            warnings = [
                "Do not assume that an unrecognized degree "
                "satisfies or fails the requirement."
            ]

        else:

            sources = []
            candidate_values = []

            status = MatchStatus.NOT_EVIDENCED

            explanation = (
                f"The candidate profile does not contain documented "
                f"education at the required {required_level} level."
            )

            warnings = [
                "This means the requirement is not evidenced in "
                "the available profile; it does not establish that "
                "the candidate lacks the qualification."
            ]

        results.append(
            RequirementMatch(
                requirement_id=requirement_id,
                category=RequirementCategory.EDUCATION,
                requirement_text=original_text,
                normalized_requirement=required_level,
                priority=priority,
                status=status,
                matched_candidate_values=candidate_values,
                candidate_sources=sources,
                explanation=explanation,
                warnings=warnings,
                requirement_sources=requirement_sources,
                evidence_warnings=evidence_warnings,
            )
        )

    return results
