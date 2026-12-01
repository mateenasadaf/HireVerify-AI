
"""
HireVerify AI
Phase 3.5.3 - Degree and Specialization Matching

Compares eligible degree-program alternatives from a job
description against a candidate's normalized education profile.

The eligible degree list is treated as OR logic:
matching at least one eligible program satisfies the list.
"""

import re
from typing import Any

from ..qualification_schemas import CandidateQualificationProfile
from ..normalization_rules import (
    SPECIALIZATION_ALIASES,
    clean_lookup_text,
)
from .matching_schemas import (
    MatchStatus,
    RequirementCategory,
    RequirementMatch,
    RequirementPriority,
)
from .evidence_attachment import build_requirement_source


# --------------------------------------------------
# DEGREE TYPE NORMALIZATION
# --------------------------------------------------

DEGREE_TYPE_MAP = {
    "b.e.": "Bachelor of Engineering",
    "be": "Bachelor of Engineering",
    "b.tech": "Bachelor of Technology",
    "btech": "Bachelor of Technology",
    "b.sc.": "Bachelor of Science",
    "bsc": "Bachelor of Science",
    "bca": "Bachelor of Computer Applications",
    "m.e.": "Master of Engineering",
    "me": "Master of Engineering",
    "m.tech": "Master of Technology",
    "mtech": "Master of Technology",
    "m.sc.": "Master of Science",
    "msc": "Master of Science",
    "mca": "Master of Computer Applications",
    "mba": "Master of Business Administration",
}


def normalize_degree_type(value: Any) -> str | None:
    """Normalize a degree abbreviation to its canonical degree name."""

    if value is None:
        return None

    cleaned = re.sub(
        r"\s+",
        " ",
        str(value).strip().casefold(),
    )

    if cleaned in DEGREE_TYPE_MAP:
        return DEGREE_TYPE_MAP[cleaned]

    # Also accept already-normalized degree names.
    canonical_names = set(DEGREE_TYPE_MAP.values())

    for canonical in canonical_names:
        if cleaned == canonical.casefold():
            return canonical

    return None


# --------------------------------------------------
# SPECIALIZATION NORMALIZATION
# --------------------------------------------------

def normalize_specialization(value: Any) -> str | None:
    """Normalize known specialization aliases without fuzzy guessing."""

    if value is None:
        return None

    cleaned = clean_lookup_text(str(value))

    if not cleaned or cleaned == "not specified":
        return None

    return SPECIALIZATION_ALIASES.get(
        cleaned,
        cleaned,
    )


# --------------------------------------------------
# PRIORITY NORMALIZATION
# --------------------------------------------------

def _normalize_priority(value: Any) -> RequirementPriority:
    value = str(value or "").strip().lower()

    if value == "mandatory":
        return RequirementPriority.MANDATORY

    if value == "preferred":
        return RequirementPriority.PREFERRED

    return RequirementPriority.NOT_SPECIFIED


# --------------------------------------------------
# REQUIREMENT NORMALIZATION
# --------------------------------------------------

def _normalize_degree_requirement(
    requirement: dict,
) -> dict:
    return {
        "degree_type": normalize_degree_type(
            requirement.get("degree_type")
        ),
        "degree_level": (
            str(requirement.get("degree_level")).strip().lower()
            if requirement.get("degree_level")
            else None
        ),
        "specialization": normalize_specialization(
            requirement.get("specialization")
        ),
        "original_text": (
            requirement.get("original_text")
            or "Unspecified degree program"
        ),
    }


# --------------------------------------------------
# CANDIDATE EDUCATION COMPARISON
# --------------------------------------------------

def _compare_education_record(
    education,
    requirement: dict,
) -> str:
    """
    Return one of:
    matched, partial, uncertain, or no_match.

    Degree type must match exactly after normalization.
    A specialization of 'not_specified' is a wildcard.
    """

    required_degree = requirement["degree_type"]
    required_specialization = requirement["specialization"]

    candidate_degree = normalize_degree_type(
        education.normalized_degree
    )

    candidate_specialization = normalize_specialization(
        education.normalized_specialization
    )

    degree_status = str(education.degree_status)
    specialization_status = str(education.specialization_status)

    degree_unrecognized = (
        candidate_degree is None
        and education.original_degree
    )

    specialization_unrecognized = (
        candidate_specialization is None
        and required_specialization is not None
        and education.original_specialization
    )

    # Unknown candidate data must not be treated as a definite mismatch.
    if degree_unrecognized or specialization_unrecognized:
        return "uncertain"

    if candidate_degree != required_degree:
        return "no_match"

    # The job accepts any specialization under this degree type.
    if required_specialization is None:
        return "matched"

    # The degree matches, but the candidate specialization is absent.
    if candidate_specialization is None:
        return "uncertain"

    if candidate_specialization == required_specialization:
        return "matched"

    # Degree type matches but specialization does not.
    return "partial"


# --------------------------------------------------
# DEGREE MATCHER
# --------------------------------------------------

def match_degree_requirements(
    candidate_profile: CandidateQualificationProfile | dict,
    degree_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """
    Match candidate education against eligible degree alternatives.

    Returns one aggregate result for the eligible-degree list.

    MATCHED:
        At least one eligible degree and specialization match.

    PARTIALLY_MATCHED:
        A degree type matches but its required specialization does not.

    NEEDS_REVIEW:
        Candidate or requirement degree information is ambiguous.

    NOT_EVIDENCED:
        No eligible degree match is present in the supplied profile.
    """

    profile = CandidateQualificationProfile.model_validate(
        candidate_profile
    )

    if not isinstance(degree_extraction, dict):
        raise TypeError("degree_extraction must be a dictionary.")

    requirements = degree_extraction.get("requirements", [])

    if not isinstance(requirements, list):
        raise ValueError(
            "Degree extraction requirements must be a list."
        )

    requirement_sources = []
    evidence_warnings = []

    for index, requirement in enumerate(requirements):
        if not isinstance(requirement, dict):
            continue

        sources, warnings = build_requirement_source(
            requirement,
            field_path=f"requirements[{index}].evidence",
        )

        requirement_sources.extend(sources)
        evidence_warnings.extend(warnings)

    # Remove duplicate source references while preserving order.
    unique_sources = []
    seen_sources = set()

    for source in requirement_sources:
        source_key = (
            source.document_type,
            source.field_path,
            source.source_file,
            source.page_number,
            source.source_text,
        )

        if source_key not in seen_sources:
            seen_sources.add(source_key)
            unique_sources.append(source)

    requirement_sources = unique_sources
    evidence_warnings = list(dict.fromkeys(evidence_warnings))

    extraction_status = degree_extraction.get("status")

    if extraction_status == "not_specified" or not requirements:
        return []

    if extraction_status == "no_source_text":
        return []

    normalized_requirements = []
    unrecognized_requirements = []

    for requirement in requirements:
        if not isinstance(requirement, dict):
            continue

        normalized = _normalize_degree_requirement(requirement)

        # Keep track of requirements that cannot be interpreted.
        # Do not silently discard them.
        if normalized["degree_type"] is None:
            unrecognized_requirements.append(requirement)
            continue

        normalized_requirements.append(normalized)

    job_id = degree_extraction.get("job_id") or "JOB"
    requirement_id = (
        f"{profile.candidate_id or 'CANDIDATE'}_"
        f"{job_id}_DEGREE_001"
    )
    requirement_text = "; ".join(
        item["original_text"]
        for item in requirements
        if isinstance(item, dict)
    ) or "Eligible degree programs"
    priority_values = {
        str(item.get("priority", "unspecified")).lower()
        for item in requirements
        if isinstance(item, dict)
    }

    if priority_values == {"mandatory"}:
        priority = RequirementPriority.MANDATORY
    elif priority_values == {"preferred"}:
        priority = RequirementPriority.PREFERRED
    else:
        priority = RequirementPriority.NOT_SPECIFIED

    matched_records = []
    partial_records = []
    uncertain_records = []

    for education in profile.education:

        record_outcomes = [
            _compare_education_record(education, requirement)
            for requirement in normalized_requirements
        ]

        if "matched" in record_outcomes:
            matched_records.append(education)

        elif "partial" in record_outcomes:
            partial_records.append(education)

        elif "uncertain" in record_outcomes:
            uncertain_records.append(education)

    # Keep the original source references for the records used.
    if matched_records:
        selected_records = matched_records
        status = MatchStatus.MATCHED
        explanation = (
            "At least one of the eligible degree programs matches "
            "the candidate's normalized education."
        )
        warnings = []
    elif uncertain_records or unrecognized_requirements:
        selected_records = uncertain_records
        status = MatchStatus.NEEDS_REVIEW
        explanation = (
            "The available degree information is insufficient to "
            "determine whether the candidate satisfies all eligible "
            "degree alternatives. One or more candidate or job "
            "degree values could not be interpreted reliably."
        )
        warnings = [
            "Manual review is required.",
            "Unrecognized degree alternatives must not be treated "
            "as definite mismatches.",
        ]
    elif partial_records:
        selected_records = partial_records
        status = MatchStatus.PARTIALLY_MATCHED
        explanation = (
            "The candidate has a matching degree type, but the "
            "recorded specialization does not match the listed "
            "eligible specialization."
        )
        warnings = [
            "The candidate should not be treated as fully matching "
            "this degree requirement without further review."
        ]
    else:
        selected_records = []
        status = MatchStatus.NOT_EVIDENCED
        explanation = (
            "No eligible degree program is evidenced in the "
            "candidate's normalized education profile."
        )
        warnings = [
            "This result describes the supplied profile only; "
            "it does not prove that the candidate lacks the degree."
        ]

    candidate_values = list(
        dict.fromkeys(
            education.normalized_degree
            or education.original_degree
            for education in selected_records
            if education.normalized_degree
            or education.original_degree
        )
    )

    sources = [
        source
        for education in selected_records
        for source in education.sources
    ]

    normalized_text = " OR ".join(
        (
            item["degree_type"]
            + (
                f" in {item['specialization']}"
                if item["specialization"]
                else ""
            )
        )
        for item in normalized_requirements
    )

    return [
        RequirementMatch(
            requirement_id=requirement_id,
            category=RequirementCategory.DEGREE,
            requirement_text=requirement_text,
            normalized_requirement=normalized_text,
            priority=priority,
            status=status,
            matched_candidate_values=candidate_values,
            candidate_sources=sources,
            requirement_sources=requirement_sources,
            evidence_warnings=evidence_warnings,
            explanation=explanation,
            warnings=warnings,
        )
    ]
