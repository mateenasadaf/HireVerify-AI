from typing import Any

from backend.app.qualification.normalization_rules import (
    CERTIFICATION_ALIASES,
    clean_lookup_text,
)
from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizationStatus,
)
from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
    RequirementCategory,
    RequirementMatch,
    RequirementPriority,
)
from backend.app.qualification.matching.evidence_attachment import (
    build_requirement_source,
)


def normalize_certification_name(value: Any) -> str | None:
    """
    Normalize certification names using Phase 3.3 aliases.

    Also recognizes canonical display names, making normalization
    idempotent for already-normalized candidate certifications.
    """
    if value is None:
        return None

    cleaned = clean_lookup_text(str(value))

    if not cleaned:
        return None

    canonical = CERTIFICATION_ALIASES.get(cleaned)

    if canonical:
        return canonical

    # Recognize values that are already canonical.
    for canonical_name in CERTIFICATION_ALIASES.values():
        if clean_lookup_text(canonical_name) == cleaned:
            return canonical_name

    # Preserve unknown names in cleaned form.
    return cleaned


def _get_value(item: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dictionary or a Pydantic model."""
    if isinstance(item, dict):
        return item.get(key, default)

    return getattr(item, key, default)


def _enum_value(value: Any) -> str:
    """Return an enum's value or a string representation."""
    return str(getattr(value, "value", value))


def match_certification_requirements(
    candidate_profile: CandidateQualificationProfile,
    certification_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """
    Compare candidate professional certifications with job
    certification requirements.

    Recognized canonical names can be matched automatically.
    Unrecognized candidate certification names require review.
    """
    if not isinstance(certification_extraction, dict):
        raise ValueError(
            "Certification extraction must be a dictionary."
        )

    extraction_status = certification_extraction.get("status")

    if extraction_status != "extracted":
        return []

    requirements = certification_extraction.get("requirements")

    if not isinstance(requirements, list):
        raise ValueError(
            "Certification requirements must be provided as a list."
        )

    if not isinstance(candidate_profile, CandidateQualificationProfile):
        candidate_profile = CandidateQualificationProfile.model_validate(
            candidate_profile
        )

    candidate_certifications = candidate_profile.certifications
    results: list[RequirementMatch] = []

    for index, requirement in enumerate(requirements, start=1):
        if not isinstance(requirement, dict):
            raise ValueError(
                f"Certification requirement at index {index - 1} "
                "must be a dictionary."
            )

        requirement_sources, evidence_warnings = build_requirement_source(
            requirement,
            field_path=f"requirements[{index - 1}].evidence",
        )

        original_name = requirement.get("certification_name")

        if not isinstance(original_name, str) or not original_name.strip():
            raise ValueError(
                f"Certification requirement {index} has no valid "
                "certification_name."
            )

        normalized_requirement = normalize_certification_name(
            original_name
        )

        if normalized_requirement is None:
            raise ValueError(
                f"Certification requirement {index} could not be normalized."
            )

        priority_value = requirement.get("priority", "unspecified")

        try:
            priority = RequirementPriority(priority_value)
        except ValueError:
            priority = RequirementPriority.NOT_SPECIFIED

        matched_certifications = []
        uncertain_certifications = []

        for certification in candidate_certifications:
            candidate_name = _get_value(
                certification,
                "normalized_name",
            )

            candidate_status = _enum_value(
                _get_value(certification, "status", "")
            )

            if not candidate_name:
                continue

            candidate_normalized = normalize_certification_name(
                candidate_name
            )

            if candidate_normalized != normalized_requirement:
                continue

            if candidate_status == NormalizationStatus.NORMALIZED.value:
                matched_certifications.append(certification)

            else:
                uncertain_certifications.append(certification)

        matched_values = []
        candidate_sources = []
        warnings = []

        if matched_certifications:
            status = MatchStatus.MATCHED

            for certification in matched_certifications:
                matched_values.append(
                    _get_value(certification, "original_name")
                    or _get_value(certification, "normalized_name")
                )

                source = _get_value(certification, "source")

                if source is not None:
                    candidate_sources.append(source)

            explanation = (
                "A recognized candidate certification matches the "
                "job requirement after canonical normalization."
            )

        elif uncertain_certifications:
            status = MatchStatus.NEEDS_REVIEW

            for certification in uncertain_certifications:
                matched_values.append(
                    _get_value(certification, "original_name")
                    or _get_value(certification, "normalized_name")
                )

                source = _get_value(certification, "source")

                if source is not None:
                    candidate_sources.append(source)

                warnings.extend(
                    _get_value(certification, "warnings", []) or []
                )

            explanation = (
                "A candidate certification has a similar normalized "
                "name, but its certification identity is unrecognized "
                "and requires manual review."
            )

            warnings.append(
                "Do not treat an unrecognized certification as a "
                "confirmed match without verification."
            )

        else:
            status = MatchStatus.NOT_EVIDENCED

            explanation = (
                "No matching professional certification was found "
                "in the candidate qualification profile."
            )

        results.append(
            RequirementMatch(
                requirement_id=f"CERT-{index:03d}",
                category=RequirementCategory.CERTIFICATION,
                requirement_text=requirement.get(
                    "original_text",
                    original_name,
                ),
                normalized_requirement=normalized_requirement,
                priority=priority,
                status=status,
                matched_candidate_values=matched_values,
                candidate_sources=candidate_sources,
                requirement_sources=requirement_sources,
                evidence_warnings=evidence_warnings,
                explanation=explanation,
                warnings=warnings,
            )
        )

    return results


def match_mandatory_certifications(
    candidate_profile: CandidateQualificationProfile,
    certification_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """Return only mandatory certification requirement matches."""
    return [
        result
        for result in match_certification_requirements(
            candidate_profile,
            certification_extraction,
        )
        if _enum_value(result.priority) == RequirementPriority.MANDATORY.value
    ]


def match_preferred_certifications(
    candidate_profile: CandidateQualificationProfile,
    certification_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """Return only preferred certification requirement matches."""
    return [
        result
        for result in match_certification_requirements(
            candidate_profile,
            certification_extraction,
        )
        if _enum_value(result.priority) == RequirementPriority.PREFERRED.value
    ]
