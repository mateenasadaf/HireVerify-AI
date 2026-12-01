
import pytest

from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedEducation,
    NormalizationStatus,
    SourceOrigin,
)

from backend.app.qualification.matching.degree_matcher import (
    match_degree_requirements,
    normalize_degree_type,
    normalize_specialization,
)

from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
)


@pytest.fixture
def candidate_profile():
    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        education=[
            NormalizedEducation(
                original_degree=(
                    "B.E. Artificial Intelligence and Machine Learning"
                ),
                normalized_degree="Bachelor of Engineering",
                degree_level="bachelor",
                degree_status=NormalizationStatus.NORMALIZED,
                original_specialization=(
                    "Artificial Intelligence and Machine Learning"
                ),
                normalized_specialization=(
                    "Artificial Intelligence and Machine Learning"
                ),
                specialization_status=NormalizationStatus.NORMALIZED,
                institution="Westlake University",
                graduation_year=2023,
                sources=[
                    SourceOrigin(
                        document_type="resume",
                        field_path="data.education[0].degree",
                        source_file="CAND0001_resume.json",
                    )
                ],
            )
        ],
        source_document_types=["resume"],
    )


def test_degree_type_normalization():
    assert normalize_degree_type("B.E.") == "Bachelor of Engineering"
    assert normalize_degree_type("B.Tech") == "Bachelor of Technology"
    assert normalize_degree_type("M.Sc.") == "Master of Science"
    assert normalize_degree_type("unknown") is None


def test_specialization_normalization():
    assert (
        normalize_specialization("AI ML")
        == "Artificial Intelligence and Machine Learning"
    )
    assert (
        normalize_specialization("Computer Science")
        == "Computer Science"
    )
    assert normalize_specialization("Data Science") == "Data Science"


def test_exact_degree_and_specialization_match(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "B.E.",
                "degree_level": "bachelor",
                "specialization": (
                    "Artificial Intelligence and Machine Learning"
                ),
                "original_text": (
                    "B.E. Artificial Intelligence and Machine Learning"
                ),
                "priority": "unspecified",
                "evidence": {
                    "page_number": 1,
                    "source_text": (
                        "B.E. Artificial Intelligence and Machine Learning"
                    ),
                    "source_type": "job_description_pdf",
                },
            }
        ],
    }

    results = match_degree_requirements(
        candidate_profile,
        extraction,
    )

    assert len(results) == 1
    assert results[0].status == MatchStatus.MATCHED
    assert results[0].matched_candidate_values == [
        "Bachelor of Engineering"
    ]
    assert len(results[0].candidate_sources) == 1


def test_any_one_eligible_degree_is_sufficient(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "B.E.",
                "degree_level": "bachelor",
                "specialization": "Computer Science",
                "original_text": "B.E. Computer Science",
                "priority": "unspecified",
            },
            {
                "degree_type": "B.Tech",
                "degree_level": "bachelor",
                "specialization": "Information Technology",
                "original_text": "B.Tech Information Technology",
                "priority": "unspecified",
            },
            {
                "degree_type": "B.E.",
                "degree_level": "bachelor",
                "specialization": (
                    "Artificial Intelligence and Machine Learning"
                ),
                "original_text": (
                    "B.E. Artificial Intelligence and Machine Learning"
                ),
                "priority": "unspecified",
            },
        ],
    }

    results = match_degree_requirements(
        candidate_profile,
        extraction,
    )

    # Eligible programs are alternatives, not cumulative requirements.
    assert results[0].status == MatchStatus.MATCHED


def test_matching_degree_but_different_specialization_is_partial(
    candidate_profile,
):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "B.E.",
                "degree_level": "bachelor",
                "specialization": "Computer Science",
                "original_text": "B.E. Computer Science",
                "priority": "unspecified",
            }
        ],
    }

    results = match_degree_requirements(
        candidate_profile,
        extraction,
    )

    assert results[0].status == MatchStatus.PARTIALLY_MATCHED


def test_no_eligible_degree_is_not_evidenced(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "M.Sc.",
                "degree_level": "master",
                "specialization": "Data Science",
                "original_text": "M.Sc. Data Science",
                "priority": "unspecified",
            }
        ],
    }

    results = match_degree_requirements(
        candidate_profile,
        extraction,
    )

    assert results[0].status == MatchStatus.NOT_EVIDENCED


def test_unknown_candidate_degree_needs_review():
    profile = CandidateQualificationProfile(
        candidate_id="CAND0002",
        education=[
            NormalizedEducation(
                original_degree="Unclassified Qualification",
                normalized_degree="Unclassified Qualification",
                degree_level=None,
                degree_status=NormalizationStatus.UNRECOGNIZED,
                original_specialization=None,
                normalized_specialization=None,
                specialization_status=NormalizationStatus.MISSING,
                sources=[
                    SourceOrigin(
                        document_type="resume",
                        field_path="data.education[0].degree",
                    )
                ],
            )
        ],
    )

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "B.E.",
                "degree_level": "bachelor",
                "specialization": "Computer Science",
                "original_text": "B.E. Computer Science",
                "priority": "unspecified",
            }
        ],
    }

    results = match_degree_requirements(profile, extraction)

    assert results[0].status == MatchStatus.NEEDS_REVIEW


def test_not_specified_degree_returns_empty(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "not_specified",
        "requirements": [],
    }

    results = match_degree_requirements(
        candidate_profile,
        extraction,
    )

    assert results == []


def test_invalid_requirements_container(candidate_profile):
    with pytest.raises(ValueError):
        match_degree_requirements(
            candidate_profile,
            {
                "job_id": "JOB001",
                "status": "extracted",
                "requirements": "invalid",
            },
        )

def test_unrecognized_job_degree_alternative_needs_review(
    candidate_profile,
):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "M.Sc.",
                "specialization": "Data Science",
                "original_text": "M.Sc. Data Science",
                "priority": "mandatory",
            },
            {
                "degree_type": "Unknown Professional Degree",
                "specialization": None,
                "original_text": "Unknown Professional Degree",
                "priority": "mandatory",
            },
        ],
    }

    results = match_degree_requirements(
        candidate_profile,
        extraction,
    )

    assert len(results) == 1
    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert any(
        "Unrecognized degree alternatives" in warning
        for warning in results[0].warnings
    )


def test_recognized_degree_match_satisfies_or_list_even_with_unknown_alternative(
    candidate_profile,
):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "degree_type": "B.E.",
                "specialization": (
                    "Artificial Intelligence and Machine Learning"
                ),
                "original_text": (
                    "B.E. Artificial Intelligence and Machine Learning"
                ),
                "priority": "mandatory",
            },
            {
                "degree_type": "Unknown Professional Degree",
                "specialization": None,
                "original_text": "Unknown Professional Degree",
                "priority": "mandatory",
            },
        ],
    }

    results = match_degree_requirements(
        candidate_profile,
        extraction,
    )

    # A confirmed match to one eligible alternative is sufficient.
    assert len(results) == 1
    assert results[0].status == MatchStatus.MATCHED
