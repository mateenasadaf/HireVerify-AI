
import pytest

from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedEducation,
    NormalizationStatus,
    SourceOrigin,
)

from backend.app.qualification.matching.education_matcher import (
    match_education_requirements,
    normalize_education_level,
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


def test_normalize_education_level():
    assert normalize_education_level("bachelor") == "bachelor"
    assert normalize_education_level("undergraduate") == "bachelor"
    assert normalize_education_level("master") == "master"
    assert normalize_education_level("postgraduate") == "master"
    assert normalize_education_level("doctoral") == "doctoral"
    assert normalize_education_level("unknown") is None


def test_bachelor_requirement_matches(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "education_level": "bachelor",
                "original_text": "Bachelor's degree required",
                "priority": "mandatory",
            }
        ],
    }

    results = match_education_requirements(
        candidate_profile,
        extraction,
    )

    assert len(results) == 1
    assert results[0].status == MatchStatus.MATCHED
    assert results[0].normalized_requirement == "bachelor"
    assert results[0].matched_candidate_values == [
        "Bachelor of Engineering"
    ]
    assert len(results[0].candidate_sources) == 1


def test_master_requirement_not_evidenced(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "education_level": "master",
                "original_text": "Master's degree required",
                "priority": "mandatory",
            }
        ],
    }

    results = match_education_requirements(
        candidate_profile,
        extraction,
    )

    assert results[0].status == MatchStatus.NOT_EVIDENCED
    assert results[0].candidate_sources == []


def test_not_specified_requirement_returns_empty(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "not_specified",
        "requirements": [],
    }

    results = match_education_requirements(
        candidate_profile,
        extraction,
    )

    assert results == []


def test_unrecognized_candidate_degree_needs_review():
    profile = CandidateQualificationProfile(
        candidate_id="CAND0002",
        education=[
            NormalizedEducation(
                original_degree="Unclassified Professional Qualification",
                normalized_degree="Unclassified Professional Qualification",
                degree_level=None,
                degree_status=NormalizationStatus.UNRECOGNIZED,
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
                "education_level": "bachelor",
                "original_text": "Bachelor's degree",
                "priority": "mandatory",
            }
        ],
    }

    results = match_education_requirements(profile, extraction)

    assert results[0].status == MatchStatus.NEEDS_REVIEW
    assert len(results[0].candidate_sources) == 1


def test_invalid_requirement_container(candidate_profile):
    with pytest.raises(ValueError):
        match_education_requirements(
            candidate_profile,
            {
                "job_id": "JOB001",
                "status": "extracted",
                "requirements": "invalid",
            },
        )
