
import pytest

from backend.app.qualification.matching.experience_matcher import (
    match_experience_requirements,
    match_mandatory_experience,
    match_preferred_experience,
)
from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
    RequirementPriority,
)
from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedExperience,
    NormalizationStatus,
    SourceOrigin,
)


def make_source(index=0):
    return SourceOrigin(
        document_type="resume",
        field_path=f"data.experience[{index}].duration",
        source_file="CAND0001_resume.pdf",
        page_number=2,
        source_text="3 years",
    )


def make_experience(
    duration="3 years",
    minimum=3.0,
    maximum=3.0,
    status=NormalizationStatus.NORMALIZED,
    is_at_least=False,
    index=0,
):
    return NormalizedExperience(
        role="Software Engineer",
        company="Example Company",
        original_duration=duration,
        minimum_years=minimum,
        maximum_years=maximum,
        is_at_least=is_at_least,
        status=status,
        source=make_source(index),
    )


def make_candidate(experiences=None):
    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        experience=experiences or [],
    )


def make_extraction(
    minimum_years=3.0,
    priority="mandatory",
    experience_type="general",
    maximum_years=None,
    threshold_type="minimum",
):
    return {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "category": "experience",
                "minimum_value": minimum_years,
                "maximum_value": maximum_years,
                "minimum_years": minimum_years,
                "maximum_years": maximum_years,
                "experience_type": experience_type,
                "threshold_type": threshold_type,
                "priority": priority,
                "original_text": (
                    f"Minimum {minimum_years} years of experience"
                ),
                "evidence": {
                    "page_number": 1,
                    "source_text": (
                        f"Minimum {minimum_years} years of experience"
                    ),
                    "source_type": "job_description_pdf",
                },
            }
        ],
    }


def test_candidate_meets_minimum_experience():
    candidate = make_candidate([
        make_experience("4 years", 4.0, 4.0)
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert len(results) == 1
    assert results[0].status == MatchStatus.MATCHED


def test_candidate_exactly_meets_minimum_experience():
    candidate = make_candidate([
        make_experience("3 years", 3.0, 3.0)
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert results[0].status == MatchStatus.MATCHED


def test_candidate_below_minimum_experience():
    candidate = make_candidate([
        make_experience("2 years", 2.0, 2.0)
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert results[0].status == MatchStatus.NOT_EVIDENCED


def test_candidate_range_needs_review_when_threshold_is_uncertain():
    candidate = make_candidate([
        make_experience("2-3 years", 2.0, 3.0)
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW


def test_candidate_plus_duration_needs_review_when_threshold_is_uncertain():
    candidate = make_candidate([
        make_experience(
            "2+ years",
            2.0,
            None,
            is_at_least=True,
        )
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW


def test_unrecognized_experience_needs_review():
    candidate = make_candidate([
        make_experience(
            duration="several years",
            minimum=None,
            maximum=None,
            status=NormalizationStatus.UNRECOGNIZED,
        )
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW


def test_multiple_experience_records_are_not_blindly_added():
    candidate = make_candidate([
        make_experience("2 years", 2.0, 2.0, index=0),
        make_experience("2 years", 2.0, 2.0, index=1),
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert len(results[0].matched_candidate_values) == 2
    assert results[0].warnings


def test_relevant_experience_requires_manual_review():
    candidate = make_candidate([
        make_experience("4 years", 4.0, 4.0)
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(
            minimum_years=3.0,
            experience_type="relevant",
        ),
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert results[0].warnings


def test_candidate_experience_source_is_preserved():
    candidate = make_candidate([
        make_experience("4 years", 4.0, 4.0)
    ])

    results = match_experience_requirements(
        candidate,
        make_extraction(3.0),
    )

    assert len(results[0].candidate_sources) == 1

    source = results[0].candidate_sources[0]

    assert source.document_type == "resume"
    assert source.page_number == 2
    assert source.source_file == "CAND0001_resume.pdf"


def test_mandatory_and_preferred_experience_remain_separate():
    candidate = make_candidate([
        make_experience("4 years", 4.0, 4.0)
    ])

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "minimum_years": 3.0,
                "experience_type": "general",
                "priority": "mandatory",
                "original_text": "3 years mandatory experience",
            },
            {
                "minimum_years": 5.0,
                "experience_type": "general",
                "priority": "preferred",
                "original_text": "5 years preferred experience",
            },
        ],
    }

    mandatory = match_mandatory_experience(
        candidate,
        extraction,
    )

    preferred = match_preferred_experience(
        candidate,
        extraction,
    )

    assert len(mandatory) == 1
    assert mandatory[0].priority == RequirementPriority.MANDATORY
    assert mandatory[0].status == MatchStatus.MATCHED

    assert len(preferred) == 1
    assert preferred[0].priority == RequirementPriority.PREFERRED
    assert preferred[0].status == MatchStatus.NOT_EVIDENCED


def test_not_specified_experience_returns_empty():
    candidate = make_candidate([
        make_experience("4 years", 4.0, 4.0)
    ])

    extraction = {
        "job_id": "JOB001",
        "status": "not_specified",
        "requirements": [],
    }

    assert match_experience_requirements(
        candidate,
        extraction,
    ) == []


def test_invalid_requirement_container_raises_error():
    candidate = make_candidate()

    with pytest.raises(ValueError):
        match_experience_requirements(
            candidate,
            {
                "job_id": "JOB001",
                "status": "extracted",
                "requirements": "3 years",
            },
        )


def test_invalid_minimum_years_raises_error():
    candidate = make_candidate()

    with pytest.raises(ValueError):
        match_experience_requirements(
            candidate,
            {
                "job_id": "JOB001",
                "status": "extracted",
                "requirements": [
                    {
                        "minimum_years": "three",
                        "priority": "mandatory",
                    }
                ],
            },
        )
