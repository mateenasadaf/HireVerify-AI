import pytest
from pydantic import ValidationError

from backend.app.qualification.matching.matching_schemas import (
    RequirementCategory,
    RequirementPriority,
    MatchStatus,
    RequirementMatch,
    MatchingSummary,
    CandidateJobMatchingResult,
)


def create_match(status=MatchStatus.MATCHED):
    return RequirementMatch(
        requirement_id="JOB001_SKILL_001",
        category=RequirementCategory.MANDATORY_SKILL,
        requirement_text="Python",
        normalized_requirement="Python",
        priority=RequirementPriority.MANDATORY,
        status=status,
        matched_candidate_values=["Python"],
        explanation="Python is present in the candidate profile.",
    )


def test_requirement_match_creation():
    result = create_match()

    assert result.requirement_id == "JOB001_SKILL_001"
    assert result.category == "mandatory_skill"
    assert result.priority == "mandatory"
    assert result.status == "matched"


def test_matching_summary_valid_counts():
    summary = MatchingSummary(
        total_requirements=4,
        matched=2,
        partially_matched=1,
        not_evidenced=1,
        needs_review=0,
    )

    assert summary.total_requirements == 4


def test_matching_summary_rejects_invalid_counts():
    with pytest.raises(ValidationError):
        MatchingSummary(
            total_requirements=5,
            matched=2,
            partially_matched=1,
            not_evidenced=1,
            needs_review=0,
        )


def test_candidate_job_matching_result():
    match = create_match()

    result = CandidateJobMatchingResult(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        job_id="JOB001",
        job_title="Machine Learning Engineer",
        requirement_matches=[match],
        summary=MatchingSummary(
            total_requirements=1,
            matched=1,
        ),
    )

    assert result.candidate_id == "CAND0001"
    assert result.job_id == "JOB001"
    assert len(result.requirement_matches) == 1


def test_candidate_result_rejects_inconsistent_summary():
    match = create_match()

    with pytest.raises(ValidationError):
        CandidateJobMatchingResult(
            candidate_id="CAND0001",
            job_id="JOB001",
            requirement_matches=[match],
            summary=MatchingSummary(
                total_requirements=1,
                matched=0,
                not_evidenced=1,
            ),
        )