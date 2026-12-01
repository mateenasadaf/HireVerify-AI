
import pytest

from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedAcademicScore,
    NormalizationStatus,
    SourceOrigin,
)

from backend.app.qualification.matching.academic_matcher import (
    match_academic_requirements,
    normalize_academic_metric,
)

from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
)


def make_score(
    value,
    metric="CGPA",
    scale=10.0,
    semester=None,
    source_file="transcript.json",
):
    return NormalizedAcademicScore(
        original_value=str(value),
        metric=metric,
        value=value,
        scale_maximum=scale,
        normalized_ratio=value / scale if scale else None,
        semester=semester,
        status=NormalizationStatus.NORMALIZED,
        source=SourceOrigin(
            document_type="transcript",
            field_path="data.academic_scores",
            source_file=source_file,
        ),
    )


@pytest.fixture
def candidate_profile():
    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        academic_scores=[
            make_score(
                6.96,
                source_file="CAND0001_resume.json",
            ),
            make_score(
                6.96,
                source_file="CAND0001_transcript.json",
            ),
            make_score(
                9.01,
                metric="SGPA",
                semester=1,
            ),
        ],
        source_document_types=["resume", "transcript"],
    )


def test_metric_normalization():
    assert normalize_academic_metric("CGPA") == "CGPA"
    assert normalize_academic_metric("GPA") == "GPA"
    assert normalize_academic_metric("percentage") == "percentage"
    assert normalize_academic_metric("%") == "percentage"
    assert normalize_academic_metric("unknown") is None


def test_cgpa_meets_threshold(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "metric": "CGPA",
                "minimum_value": 6.5,
                "scale_maximum": 10.0,
                "priority": "mandatory",
                "original_text": "Minimum CGPA of 6.5/10",
            }
        ],
    }

    results = match_academic_requirements(
        candidate_profile,
        extraction,
    )

    assert len(results) == 1
    assert results[0].status == MatchStatus.MATCHED
    assert len(results[0].candidate_sources) == 2


def test_cgpa_below_threshold(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "metric": "CGPA",
                "minimum_value": 7.5,
                "scale_maximum": 10.0,
                "priority": "mandatory",
                "original_text": "Minimum CGPA of 7.5/10",
            }
        ],
    }

    results = match_academic_requirements(
        candidate_profile,
        extraction,
    )

    assert results[0].status == MatchStatus.NOT_EVIDENCED


def test_semester_sgpa_is_not_used_as_cgpa(candidate_profile):
    profile = CandidateQualificationProfile(
        candidate_id="CAND0003",
        academic_scores=[
            make_score(
                9.5,
                metric="SGPA",
                semester=1,
            )
        ],
    )

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "metric": "CGPA",
                "minimum_value": 7.0,
                "scale_maximum": 10.0,
                "priority": "mandatory",
                "original_text": "Minimum CGPA 7.0/10",
            }
        ],
    }

    results = match_academic_requirements(profile, extraction)

    assert results[0].status == MatchStatus.NOT_EVIDENCED


def test_different_scales_are_compared_by_ratio():
    profile = CandidateQualificationProfile(
        candidate_id="CAND0004",
        academic_scores=[
            make_score(
                3.2,
                metric="GPA",
                scale=4.0,
            )
        ],
    )

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "metric": "GPA",
                "minimum_value": 7.0,
                "scale_maximum": 10.0,
                "priority": "mandatory",
                "original_text": "Minimum GPA 7.0/10",
            }
        ],
    }

    results = match_academic_requirements(profile, extraction)

    assert results[0].status == MatchStatus.MATCHED


def test_not_specified_requirement_returns_empty(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "not_specified",
        "requirements": [],
    }

    results = match_academic_requirements(
        candidate_profile,
        extraction,
    )

    assert results == []


def test_conflicting_candidate_scores_need_review():
    profile = CandidateQualificationProfile(
        candidate_id="CAND0005",
        academic_scores=[
            make_score(
                8.0,
                source_file="resume.json",
            ),
            make_score(
                6.0,
                source_file="transcript.json",
            ),
        ],
    )

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "metric": "CGPA",
                "minimum_value": 7.0,
                "scale_maximum": 10.0,
                "priority": "mandatory",
                "original_text": "Minimum CGPA 7.0/10",
            }
        ],
    }

    results = match_academic_requirements(profile, extraction)

    assert results[0].status == MatchStatus.NEEDS_REVIEW


def test_unknown_metric_needs_review(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "requirements": [
            {
                "metric": "UNKNOWN",
                "minimum_value": 7.0,
                "priority": "mandatory",
                "original_text": "Minimum academic score 7.0",
            }
        ],
    }

    results = match_academic_requirements(
        candidate_profile,
        extraction,
    )

    assert results[0].status == MatchStatus.NEEDS_REVIEW


def test_invalid_requirements_container(candidate_profile):
    with pytest.raises(ValueError):
        match_academic_requirements(
            candidate_profile,
            {
                "job_id": "JOB001",
                "status": "extracted",
                "requirements": "invalid",
            },
        )
