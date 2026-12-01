
from typing import Any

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


def _get_value(item: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a dictionary or a Pydantic model."""
    if isinstance(item, dict):
        return item.get(key, default)

    return getattr(item, key, default)


def _enum_value(value: Any) -> str:
    """Return an enum's value or a string representation."""
    return str(getattr(value, "value", value))


def _candidate_duration_label(experience: Any) -> str:
    """Return the original candidate duration for reporting."""
    original = _get_value(experience, "original_duration")

    if original:
        return str(original)

    minimum = _get_value(experience, "minimum_years")

    if minimum is not None:
        return f"{minimum} years"

    return "Unspecified duration"


def match_experience_requirements(
    candidate_profile: CandidateQualificationProfile,
    experience_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """
    Compare candidate experience records with explicit job
    experience-duration requirements.

    The matcher does not sum multiple experience records because
    employment dates and possible overlaps are not available.
    """
    if not isinstance(experience_extraction, dict):
        raise ValueError(
            "Experience extraction must be a dictionary."
        )

    if experience_extraction.get("status") != "extracted":
        return []

    requirements = experience_extraction.get("requirements")

    if not isinstance(requirements, list):
        raise ValueError(
            "Experience requirements must be provided as a list."
        )

    if not isinstance(candidate_profile, CandidateQualificationProfile):
        candidate_profile = CandidateQualificationProfile.model_validate(
            candidate_profile
        )

    candidate_experiences = candidate_profile.experience
    results: list[RequirementMatch] = []

    for index, requirement in enumerate(requirements, start=1):
        if not isinstance(requirement, dict):
            raise ValueError(
                f"Experience requirement at index {index - 1} "
                "must be a dictionary."
            )

        requirement_sources, evidence_warnings = build_requirement_source(
            requirement,
            field_path=f"requirements[{index - 1}].evidence",
        )

        minimum_years = requirement.get("minimum_years")

        if (
            not isinstance(minimum_years, (int, float))
            or isinstance(minimum_years, bool)
            or minimum_years < 0
        ):
            raise ValueError(
                f"Experience requirement {index} has an invalid "
                "minimum_years value."
            )

        experience_type = str(
            requirement.get("experience_type", "general")
        ).strip().casefold()

        if not experience_type:
            experience_type = "general"

        priority_value = requirement.get(
            "priority",
            "unspecified",
        )

        try:
            priority = RequirementPriority(priority_value)
        except ValueError:
            priority = RequirementPriority.NOT_SPECIFIED

        normalized_records = []
        uncertain_records = []
        unrecognized_records = []

        for experience in candidate_experiences:
            candidate_status = _enum_value(
                _get_value(experience, "status", "")
            )

            if candidate_status == NormalizationStatus.MISSING.value:
                continue

            if candidate_status == NormalizationStatus.UNRECOGNIZED.value:
                unrecognized_records.append(experience)
                continue

            if candidate_status != NormalizationStatus.NORMALIZED.value:
                uncertain_records.append(experience)
                continue

            candidate_minimum = _get_value(
                experience,
                "minimum_years",
            )
            candidate_maximum = _get_value(
                experience,
                "maximum_years",
            )

            if candidate_minimum is None:
                uncertain_records.append(experience)
                continue

            normalized_records.append(
                (
                    experience,
                    float(candidate_minimum),
                    (
                        float(candidate_maximum)
                        if candidate_maximum is not None
                        else None
                    ),
                )
            )

        confirmed_records = []
        threshold_uncertain_records = []
        below_threshold_records = []

        for experience, candidate_minimum, candidate_maximum in normalized_records:

            if candidate_minimum >= float(minimum_years):
                confirmed_records.append(experience)

            elif (
                candidate_maximum is not None
                and candidate_maximum >= float(minimum_years)
            ):
                threshold_uncertain_records.append(experience)

            elif _get_value(experience, "is_at_least", False):
                # For example, 2+ years may satisfy a 3-year
                # requirement, but the available evidence does
                # not confirm that it does.
                threshold_uncertain_records.append(experience)

            else:
                below_threshold_records.append(experience)

        relevant_records = (
            confirmed_records
            or threshold_uncertain_records
            or unrecognized_records
            or uncertain_records
        )

        matched_values = []
        candidate_sources = []
        warnings = []

        for experience in relevant_records:
            matched_values.append(
                _candidate_duration_label(experience)
            )

            source = _get_value(experience, "source")

            if source is not None:
                candidate_sources.append(source)

            warnings.extend(
                _get_value(experience, "warnings", []) or []
            )

        if confirmed_records and experience_type == "general":
            status = MatchStatus.MATCHED

            explanation = (
                "The candidate has a normalized experience duration "
                "whose confirmed lower bound meets the job's minimum "
                "experience requirement."
            )

        elif confirmed_records and experience_type != "general":
            status = MatchStatus.NEEDS_REVIEW

            explanation = (
                "The candidate's experience duration meets the "
                "minimum threshold, but the job requires "
                f"{experience_type} experience. The current candidate "
                "profile does not explicitly verify experience relevance."
            )

            warnings.append(
                "Experience relevance cannot be confirmed from duration "
                "and role metadata alone."
            )

        elif threshold_uncertain_records:
            status = MatchStatus.NEEDS_REVIEW

            explanation = (
                "The candidate's recorded experience range or minimum "
                "duration could meet the job's threshold, but the "
                "available evidence does not guarantee it."
            )

        elif unrecognized_records or uncertain_records:
            status = MatchStatus.NEEDS_REVIEW

            explanation = (
                "Candidate experience evidence exists, but its duration "
                "could not be reliably normalized."
            )

        elif len(below_threshold_records) > 1:
            status = MatchStatus.NEEDS_REVIEW

            for experience in below_threshold_records:
                matched_values.append(
                    _candidate_duration_label(experience)
                )

                source = _get_value(experience, "source")

                if source is not None:
                    candidate_sources.append(source)

            explanation = (
                "Multiple candidate experience records were found, "
                "but their durations cannot safely be added because "
                "employment dates and overlapping periods are unavailable."
            )

            warnings.append(
                "Manual review is required to determine total "
                "non-overlapping work experience."
            )

        else:
            status = MatchStatus.NOT_EVIDENCED

            explanation = (
                "No candidate experience evidence was found that "
                "meets the required minimum duration."
            )

            if below_threshold_records:
                for experience in below_threshold_records:
                    matched_values.append(
                        _candidate_duration_label(experience)
                    )

                    source = _get_value(experience, "source")

                    if source is not None:
                        candidate_sources.append(source)

                explanation = (
                    "The available candidate experience records have "
                    "durations below the job's minimum requirement."
                )

        requirement_text = requirement.get(
            "original_text",
            f"Minimum {minimum_years} years of experience",
        )

        results.append(
            RequirementMatch(
                requirement_id=f"EXP-{index:03d}",
                category=RequirementCategory.EXPERIENCE,
                requirement_text=requirement_text,
                normalized_requirement=(
                    f"Minimum {float(minimum_years):g} years; "
                    f"type: {experience_type}"
                ),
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


def match_mandatory_experience(
    candidate_profile: CandidateQualificationProfile,
    experience_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """Return only mandatory experience requirement matches."""
    return [
        result
        for result in match_experience_requirements(
            candidate_profile,
            experience_extraction,
        )
        if _enum_value(result.priority) == RequirementPriority.MANDATORY.value
    ]


def match_preferred_experience(
    candidate_profile: CandidateQualificationProfile,
    experience_extraction: dict[str, Any],
) -> list[RequirementMatch]:
    """Return only preferred experience requirement matches."""
    return [
        result
        for result in match_experience_requirements(
            candidate_profile,
            experience_extraction,
        )
        if _enum_value(result.priority) == RequirementPriority.PREFERRED.value
    ]
