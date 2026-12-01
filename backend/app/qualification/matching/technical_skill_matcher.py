
"""
HireVerify AI
Phase 3.5.4 to 3.5.8
Mandatory, Preferred and Semantic Technical Skill Matching

Uses the actual output structure of technical_skill_extractor.py.

Matching order:
1. Exact normalized matching.
2. Existing skill alias matching.
3. Semantic similarity for unresolved requirements.

Semantic matches are advisory and always require human review.
"""

from typing import Any

from ..qualification_schemas import CandidateQualificationProfile
from ..normalization_rules import (
    SKILL_ALIASES,
    clean_lookup_text,
)

from .matching_schemas import (
    MatchStatus,
    RequirementCategory,
    RequirementMatch,
    RequirementPriority,
)
from .evidence_attachment import build_requirement_source

from .semantic_skill_matcher import (
    find_semantic_skill_match,
)


# --------------------------------------------------
# SKILL NORMALIZATION
# --------------------------------------------------

def normalize_skill_name(value: Any) -> str | None:
    if value is None:
        return None

    cleaned = clean_lookup_text(str(value))

    if not cleaned:
        return None

    normalized = SKILL_ALIASES.get(cleaned, cleaned)

    # Canonical lowercase only for PyTorch.
    if normalized.casefold() == "pytorch":
        return "pytorch"

    return normalized


# --------------------------------------------------
# PRIORITY NORMALIZATION
# --------------------------------------------------

def _priority(value: Any) -> RequirementPriority:
    value = str(value or "").strip().lower()

    if value == "mandatory":
        return RequirementPriority.MANDATORY

    if value == "preferred":
        return RequirementPriority.PREFERRED

    return RequirementPriority.NOT_SPECIFIED


# --------------------------------------------------
# MATCHING METHOD IDENTIFICATION
# --------------------------------------------------

def _matching_method(
    original_requirement: Any,
    candidate_records: list,
) -> str:
    """
    Distinguish exact textual matches from alias-based matches.
    """

    requirement_text = clean_lookup_text(
        str(original_requirement or "")
    )

    for record in candidate_records:
        candidate_text = clean_lookup_text(
            record.original_name
        )

        if candidate_text == requirement_text:
            return "exact"

    return "alias"


# --------------------------------------------------
# SEMANTIC FALLBACK
# --------------------------------------------------

def _semantic_fallback(
    normalized_requirement: str,
    original_text: str,
    requirement_id: str,
    category: RequirementCategory,
    requirement_priority: RequirementPriority,
    reliable_candidate_records: list,
    requirement_sources: list,
    evidence_warnings: list[str],
) -> RequirementMatch:
    """
    Compare an unresolved job skill against documented,
    reliably normalized candidate skills.

    A semantic similarity result never produces MATCHED.
    High and moderate similarity require human review.
    """

    best_result = None
    best_record = None
    warnings = []

    for candidate_record in reliable_candidate_records:

        try:
            semantic_result = find_semantic_skill_match(
                job_skill=normalized_requirement,
                candidate_skill=candidate_record.normalized_name,
            )

        except Exception as exc:
            warnings.append(
                "Semantic comparison could not be completed: "
                f"{type(exc).__name__}."
            )

            continue

        if (
            best_result is None
            or semantic_result["similarity"]
            > best_result["similarity"]
        ):
            best_result = semantic_result
            best_record = candidate_record

    # If semantic evaluation failed for every candidate skill,
    # do not silently report that the requirement is absent.
    if reliable_candidate_records and best_result is None:

        return RequirementMatch(
            requirement_id=requirement_id,
            category=category,
            requirement_text=original_text,
            normalized_requirement=normalized_requirement,
            priority=requirement_priority,
            status=MatchStatus.NEEDS_REVIEW,
            requirement_sources=requirement_sources,
            evidence_warnings=evidence_warnings,
            explanation=(
                "Semantic skill comparison was unavailable. "
                "The requirement could not be reliably assessed."
            ),
            warnings=warnings + [
                "Review the candidate's documented skills manually."
            ],
            matching_method="uncertain",
        )

    # No reliable candidate skills are available.
    if best_result is None:

        return RequirementMatch(
            requirement_id=requirement_id,
            category=category,
            requirement_text=original_text,
            normalized_requirement=normalized_requirement,
            priority=requirement_priority,
            status=MatchStatus.NOT_EVIDENCED,
            requirement_sources=requirement_sources,
            evidence_warnings=evidence_warnings,
            explanation=(
                f"The candidate profile does not contain documented "
                f"evidence of {normalized_requirement}."
            ),
            warnings=[
                "Not evidenced does not prove that the candidate "
                "does not possess this skill."
            ],
            matching_method="unmatched",
        )

    similarity = best_result["similarity"]
    classification = best_result["classification"]

    # High and moderate similarity are possible matches,
    # not confirmed qualifications.
    if classification in {"high", "moderate"}:

        return RequirementMatch(
            requirement_id=requirement_id,
            category=category,
            requirement_text=original_text,
            normalized_requirement=normalized_requirement,
            priority=requirement_priority,
            status=MatchStatus.NEEDS_REVIEW,
            matched_candidate_values=[
                best_record.normalized_name
            ],
            candidate_sources=[
                best_record.source
            ],
            requirement_sources=requirement_sources,
            evidence_warnings=evidence_warnings,
            explanation=(
                f"Potential semantic relationship identified between "
                f"the job requirement '{normalized_requirement}' and "
                f"the candidate skill "
                f"'{best_record.normalized_name}'. "
                f"Cosine similarity: {similarity:.4f}. "
                "This is not a confirmed qualification."
            ),
            warnings=[
                "Semantic similarity does not establish skill "
                "equivalence or candidate proficiency.",
                "Human review is required before treating this "
                "skill as satisfying the requirement."
            ],
            matching_method="semantic",
            semantic_similarity=similarity,
        )

    # Low similarity does not provide sufficient evidence.
    return RequirementMatch(
        requirement_id=requirement_id,
        category=category,
        requirement_text=original_text,
        normalized_requirement=normalized_requirement,
        priority=requirement_priority,
        status=MatchStatus.NOT_EVIDENCED,
        requirement_sources=requirement_sources,
        evidence_warnings=evidence_warnings,
        explanation=(
            f"No sufficiently similar documented candidate skill "
            f"was identified for {normalized_requirement}. "
            f"Highest semantic similarity: {similarity:.4f}."
        ),
        warnings=[
            "Not evidenced does not prove that the candidate "
            "does not possess this skill."
        ],
        matching_method="semantic",
        semantic_similarity=similarity,
    )


# --------------------------------------------------
# SHARED SKILL MATCHING ENGINE
# --------------------------------------------------

def _match_skills(
    candidate_profile: CandidateQualificationProfile | dict,
    skill_extraction: dict[str, Any],
    skill_type: str,
) -> list[RequirementMatch]:
    """
    Shared implementation for mandatory and preferred skills.

    skill_type:
        mandatory
        preferred

    Produces one RequirementMatch for each job skill requirement.
    """

    profile = CandidateQualificationProfile.model_validate(
        candidate_profile
    )

    if not isinstance(skill_extraction, dict):
        raise TypeError("skill_extraction must be a dictionary.")

    if skill_type not in {"mandatory", "preferred"}:
        raise ValueError(
            "skill_type must be 'mandatory' or 'preferred'."
        )

    extraction_status = skill_extraction.get("status")

    if extraction_status in {"not_specified", "no_source_text"}:
        return []

    extraction_key = (
        "mandatory_skills"
        if skill_type == "mandatory"
        else "preferred_skills"
    )

    extracted_skills = skill_extraction.get(extraction_key, [])

    if not isinstance(extracted_skills, list):
        raise ValueError(
            f"{extraction_key} must be a list."
        )

    if not extracted_skills:
        return []

    job_id = skill_extraction.get("job_id") or "JOB"

    if skill_type == "mandatory":
        category = RequirementCategory.MANDATORY_SKILL
        priority = RequirementPriority.MANDATORY
        id_prefix = "MANDATORY_SKILL"
    else:
        category = RequirementCategory.PREFERRED_SKILL
        priority = RequirementPriority.PREFERRED
        id_prefix = "PREFERRED_SKILL"

    results = []

    # Prepare candidate skill lookup while preserving
    # source-backed records for provenance.
    candidate_lookup = {}

    for candidate_skill in profile.skills:

        normalized_name = normalize_skill_name(
            candidate_skill.normalized_name
        )

        if normalized_name is None:
            continue

        candidate_lookup.setdefault(
            normalized_name,
            [],
        ).append(candidate_skill)

    # Retain reliably normalized candidate skills for
    # semantic comparison.
    reliable_candidate_records = [
        skill
        for records in candidate_lookup.values()
        for skill in records
        if str(skill.status) in {
            "normalized",
            "NormalizationStatus.NORMALIZED",
        }
    ]

    # Compare each extracted job requirement separately.
    for index, requirement in enumerate(
        extracted_skills,
        start=1,
    ):

        if not isinstance(requirement, dict):
            continue

        requirement_sources, evidence_warnings = build_requirement_source(
            requirement,
            field_path=f"{extraction_key}[{index - 1}].evidence",
        )

        original_skill = requirement.get("skill_name")

        normalized_requirement = normalize_skill_name(
            original_skill
        )

        original_text = (
            requirement.get("original_text")
            or original_skill
            or "Unspecified technical skill"
        )

        requirement_priority = _priority(
            requirement.get("priority")
        )

        requirement_id = (
            f"{profile.candidate_id or 'CANDIDATE'}_"
            f"{job_id}_{id_prefix}_{index:03d}"
        )

        if normalized_requirement is None:

            results.append(
                RequirementMatch(
                    requirement_id=requirement_id,
                    category=category,
                    requirement_text=original_text,
                    priority=requirement_priority,
                    status=MatchStatus.NEEDS_REVIEW,
                    requirement_sources=requirement_sources,
                    evidence_warnings=evidence_warnings,
                    explanation=(
                        "The job skill requirement is empty or "
                        "could not be normalized."
                    ),
                    warnings=[
                        "Review the original job description "
                        "to identify the intended skill."
                    ],
                    matching_method="uncertain",
                )
            )

            continue

        matched_records = candidate_lookup.get(
            normalized_requirement,
            [],
        )

        # A normalized name alone does not establish a reliable
        # match if the candidate record itself is unrecognized.
        reliable_records = [
            item
            for item in matched_records
            if str(item.status) in {
                "normalized",
                "NormalizationStatus.NORMALIZED",
            }
        ]

        uncertain_records = [
            item
            for item in matched_records
            if item not in reliable_records
        ]

        # --------------------------------------------------
        # 1. EXACT OR ALIAS MATCHING
        # --------------------------------------------------

        if reliable_records:

            candidate_values = list(
                dict.fromkeys(
                    item.normalized_name
                    for item in reliable_records
                )
            )

            sources = [
                item.source
                for item in reliable_records
            ]

            method = _matching_method(
                original_skill,
                reliable_records,
            )

            results.append(
                RequirementMatch(
                    requirement_id=requirement_id,
                    category=category,
                    requirement_text=original_text,
                    normalized_requirement=normalized_requirement,
                    priority=requirement_priority,
                    status=MatchStatus.MATCHED,
                    matched_candidate_values=candidate_values,
                    candidate_sources=sources,
                    requirement_sources=requirement_sources,
                    evidence_warnings=evidence_warnings,
                    explanation=(
                        f"The candidate's documented skills include "
                        f"{normalized_requirement}."
                    ),
                    warnings=[],
                    matching_method=method,
                )
            )

            continue

        # --------------------------------------------------
        # 2. UNCERTAIN NORMALIZATION
        # --------------------------------------------------

        if uncertain_records:

            candidate_values = list(
                dict.fromkeys(
                    item.original_name
                    for item in uncertain_records
                )
            )

            sources = [
                item.source
                for item in uncertain_records
            ]

            results.append(
                RequirementMatch(
                    requirement_id=requirement_id,
                    category=category,
                    requirement_text=original_text,
                    normalized_requirement=normalized_requirement,
                    priority=requirement_priority,
                    status=MatchStatus.NEEDS_REVIEW,
                    matched_candidate_values=candidate_values,
                    candidate_sources=sources,
                    requirement_sources=requirement_sources,
                    evidence_warnings=evidence_warnings,
                    explanation=(
                        f"A possible match for {normalized_requirement} "
                        "exists, but its normalization status requires review."
                    ),
                    warnings=[
                        "The candidate skill was not treated as a "
                        "confirmed match because its normalization "
                        "is uncertain."
                    ],
                    matching_method="uncertain",
                )
            )

            continue

        # --------------------------------------------------
        # 3. SEMANTIC FALLBACK
        # --------------------------------------------------

        results.append(
            _semantic_fallback(
                normalized_requirement=normalized_requirement,
                original_text=original_text,
                requirement_id=requirement_id,
                category=category,
                requirement_priority=requirement_priority,
                reliable_candidate_records=reliable_candidate_records,
                requirement_sources=requirement_sources,
                evidence_warnings=evidence_warnings,
            )
        )

    return results


# --------------------------------------------------
# 3.5.5 MANDATORY SKILL MATCHING
# --------------------------------------------------

def match_mandatory_skills(
    candidate_profile: CandidateQualificationProfile | dict,
    skill_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """
    Match all mandatory technical skills.

    Each mandatory skill is evaluated independently.
    """

    return _match_skills(
        candidate_profile=candidate_profile,
        skill_extraction=skill_extraction,
        skill_type="mandatory",
    )


# --------------------------------------------------
# 3.5.6 PREFERRED SKILL MATCHING
# --------------------------------------------------

def match_preferred_skills(
    candidate_profile: CandidateQualificationProfile | dict,
    skill_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """
    Match all preferred technical skills.

    Preferred skills are reported separately and do not
    become mandatory requirements.
    """

    return _match_skills(
        candidate_profile=candidate_profile,
        skill_extraction=skill_extraction,
        skill_type="preferred",
    )
