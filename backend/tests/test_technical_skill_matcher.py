
import pytest

from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
    NormalizedSkill,
    NormalizationStatus,
    SourceOrigin,
)

from backend.app.qualification.matching.technical_skill_matcher import (
    normalize_skill_name,
    match_mandatory_skills,
    match_preferred_skills,
)

from backend.app.qualification.matching.matching_schemas import (
    MatchStatus,
    RequirementCategory,
)


def make_skill(
    name,
    normalized_name=None,
    status=NormalizationStatus.NORMALIZED,
    field_path="data.skills[0]",
):
    return NormalizedSkill(
        original_name=name,
        normalized_name=normalized_name or name,
        status=status,
        source=SourceOrigin(
            document_type="resume",
            field_path=field_path,
            source_file="CAND0001_resume.json",
        ),
    )


@pytest.fixture
def candidate_profile():
    return CandidateQualificationProfile(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        skills=[
            make_skill("Python"),
            make_skill("Machine Learning"),
            make_skill("SQL"),
            make_skill("Natural Language Processing", field_path="data.skills[6]"),
            make_skill("Data Analysis", field_path="data.skills[1]"),
        ],
        source_document_types=["resume"],
    )


def test_skill_alias_normalization():
    assert normalize_skill_name("ML") == "Machine Learning"
    assert normalize_skill_name("NLP") == "Natural Language Processing"
    assert normalize_skill_name("sklearn") == "scikit-learn"
    assert normalize_skill_name("PowerBI") == "Power BI"
    assert normalize_skill_name("PyTorch") == "pytorch"


def test_mandatory_skills_match_individually(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "Python",
                "original_text": "Python",
                "priority": "mandatory",
            },
            {
                "skill_name": "Machine Learning",
                "original_text": "Machine Learning",
                "priority": "mandatory",
            },
            {
                "skill_name": "Scikit-learn",
                "original_text": "Scikit-learn",
                "priority": "mandatory",
            },
            {
                "skill_name": "SQL",
                "original_text": "SQL",
                "priority": "mandatory",
            },
        ],
        "preferred_skills": [],
    }

    results = match_mandatory_skills(
        candidate_profile,
        extraction,
    )

    assert len(results) == 4

    assert results[0].status == MatchStatus.MATCHED
    assert results[1].status == MatchStatus.MATCHED
    assert results[2].status == MatchStatus.NOT_EVIDENCED
    assert results[3].status == MatchStatus.MATCHED

    assert all(
        item.category == RequirementCategory.MANDATORY_SKILL
        for item in results
    )


def test_candidate_alias_matches_requirement(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "NLP",
                "original_text": "NLP",
                "priority": "mandatory",
            }
        ],
        "preferred_skills": [],
    }

    results = match_mandatory_skills(
        candidate_profile,
        extraction,
    )

    assert results[0].status == MatchStatus.MATCHED
    assert results[0].normalized_requirement == (
        "Natural Language Processing"
    )


def test_mandatory_skill_source_is_preserved(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "Python",
                "original_text": "Python",
                "priority": "mandatory",
                "evidence": {
                    "page_number": 1,
                    "source_text": "Python",
                    "source_type": "job_description_pdf",
                },
            }
        ],
        "preferred_skills": [],
    }

    results = match_mandatory_skills(
        candidate_profile,
        extraction,
    )

    assert len(results[0].candidate_sources) == 1
    assert (
        results[0].candidate_sources[0].source_file
        == "CAND0001_resume.json"
    )


def test_preferred_skills_remain_separate(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "Python",
                "priority": "mandatory",
            }
        ],
        "preferred_skills": [
            {
                "skill_name": "NLP",
                "original_text": "NLP",
                "priority": "preferred",
            },
            {
                "skill_name": "PyTorch",
                "original_text": "PyTorch",
                "priority": "preferred",
            },
        ],
    }

    results = match_preferred_skills(
        candidate_profile,
        extraction,
    )

    assert len(results) == 2

    assert results[0].status == MatchStatus.MATCHED
    assert results[1].status == MatchStatus.NOT_EVIDENCED

    assert all(
        item.category == RequirementCategory.PREFERRED_SKILL
        for item in results
    )


def test_unrecognized_candidate_skill_needs_review():
    profile = CandidateQualificationProfile(
        candidate_id="CAND0002",
        skills=[
            make_skill(
                "Python",
                status=NormalizationStatus.UNRECOGNIZED,
            )
        ],
    )

    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "Python",
                "priority": "mandatory",
            }
        ],
        "preferred_skills": [],
    }

    results = match_mandatory_skills(profile, extraction)

    assert results[0].status == MatchStatus.NEEDS_REVIEW


def test_not_specified_skills_return_empty(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "not_specified",
        "mandatory_skills": [],
        "preferred_skills": [],
    }

    assert match_mandatory_skills(
        candidate_profile,
        extraction,
    ) == []

    assert match_preferred_skills(
        candidate_profile,
        extraction,
    ) == []


def test_invalid_skill_container_raises_error(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": "invalid",
        "preferred_skills": [],
    }

    with pytest.raises(ValueError):
        match_mandatory_skills(
            candidate_profile,
            extraction,
        )


def test_missing_candidate_skill_is_not_evidenced(candidate_profile):
    extraction = {
        "job_id": "JOB001",
        "status": "extracted",
        "mandatory_skills": [
            {
                "skill_name": "Kubernetes",
                "priority": "mandatory",
            }
        ],
        "preferred_skills": [],
    }

    results = match_mandatory_skills(
        candidate_profile,
        extraction,
    )

    assert results[0].status == MatchStatus.NOT_EVIDENCED
    assert results[0].candidate_sources == []
