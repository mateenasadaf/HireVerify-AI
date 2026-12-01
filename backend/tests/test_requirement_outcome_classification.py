
import pytest
from pydantic import ValidationError

from backend.app.qualification.matching.matching_schemas import (
    CandidateJobMatchingResult,
    MatchStatus,
    MatchingSummary,
    RequirementCategory,
    RequirementMatch,
    RequirementPriority,
)
from backend.app.qualification.matching.matching_result_builder import (
    build_matching_summary,
    build_candidate_job_matching_result,
)


def make_match(
    requirement_id,
    category,
    status,
    priority=RequirementPriority.MANDATORY,
):
    return RequirementMatch(
        requirement_id=requirement_id,
        category=category,
        requirement_text=f"Requirement {requirement_id}",
        normalized_requirement=f"Normalized {requirement_id}",
        priority=priority,
        status=status,
        matched_candidate_values=[],
        explanation=f"Classification for {requirement_id}.",
    )


def test_summary_counts_all_four_outcomes():
    matches = [
        make_match(
            "R1",
            RequirementCategory.EDUCATION,
            MatchStatus.MATCHED,
        ),
        make_match(
            "R2",
            RequirementCategory.DEGREE,
            MatchStatus.PARTIALLY_MATCHED,
        ),
        make_match(
            "R3",
            RequirementCategory.ACADEMIC,
            MatchStatus.NOT_EVIDENCED,
        ),
        make_match(
            "R4",
            RequirementCategory.MANDATORY_SKILL,
            MatchStatus.NEEDS_REVIEW,
        ),
    ]

    summary = build_matching_summary(matches)

    assert summary.total_requirements == 4
    assert summary.matched == 1
    assert summary.partially_matched == 1
    assert summary.not_evidenced == 1
    assert summary.needs_review == 1


def test_summary_for_empty_results():
    summary = build_matching_summary([])

    assert summary.total_requirements == 0
    assert summary.matched == 0
    assert summary.partially_matched == 0
    assert summary.not_evidenced == 0
    assert summary.needs_review == 0


def test_builder_combines_all_seven_categories():
    matches = [
        make_match(
            "R1",
            RequirementCategory.EDUCATION,
            MatchStatus.MATCHED,
        ),
        make_match(
            "R2",
            RequirementCategory.DEGREE,
            MatchStatus.PARTIALLY_MATCHED,
        ),
        make_match(
            "R3",
            RequirementCategory.ACADEMIC,
            MatchStatus.MATCHED,
        ),
        make_match(
            "R4",
            RequirementCategory.MANDATORY_SKILL,
            MatchStatus.MATCHED,
        ),
        make_match(
            "R5",
            RequirementCategory.PREFERRED_SKILL,
            MatchStatus.NOT_EVIDENCED,
            RequirementPriority.PREFERRED,
        ),
        make_match(
            "R6",
            RequirementCategory.CERTIFICATION,
            MatchStatus.NEEDS_REVIEW,
            RequirementPriority.PREFERRED,
        ),
        make_match(
            "R7",
            RequirementCategory.EXPERIENCE,
            MatchStatus.NOT_EVIDENCED,
        ),
    ]

    result = build_candidate_job_matching_result(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        job_id="JOB001",
        job_title="Machine Learning Engineer",
        requirement_matches=matches,
    )

    assert isinstance(result, CandidateJobMatchingResult)

    assert result.candidate_id == "CAND0001"
    assert result.job_id == "JOB001"
    assert len(result.requirement_matches) == 7

    assert result.summary.total_requirements == 7
    assert result.summary.matched == 3
    assert result.summary.partially_matched == 1
    assert result.summary.not_evidenced == 2
    assert result.summary.needs_review == 1


def test_builder_preserves_mandatory_and_preferred_priority():
    matches = [
        make_match(
            "R1",
            RequirementCategory.MANDATORY_SKILL,
            MatchStatus.MATCHED,
            RequirementPriority.MANDATORY,
        ),
        make_match(
            "R2",
            RequirementCategory.PREFERRED_SKILL,
            MatchStatus.NOT_EVIDENCED,
            RequirementPriority.PREFERRED,
        ),
    ]

    result = build_candidate_job_matching_result(
        candidate_id="CAND0001",
        job_id="JOB001",
        requirement_matches=matches,
    )

    assert result.requirement_matches[0].priority == "mandatory"
    assert result.requirement_matches[1].priority == "preferred"


def test_builder_preserves_requirement_evidence():
    match = RequirementMatch(
        requirement_id="R1",
        category=RequirementCategory.MANDATORY_SKILL,
        requirement_text="Python",
        normalized_requirement="Python",
        priority=RequirementPriority.MANDATORY,
        status=MatchStatus.MATCHED,
        matched_candidate_values=["Python"],
        explanation="Python is documented.",
        warnings=[],
    )

    result = build_candidate_job_matching_result(
        candidate_id="CAND0001",
        job_id="JOB001",
        requirement_matches=[match],
    )

    stored_match = result.requirement_matches[0]

    assert stored_match.matched_candidate_values == ["Python"]
    assert stored_match.requirement_text == "Python"
    assert stored_match.status == "matched"


def test_builder_preserves_workflow_warnings():
    result = build_candidate_job_matching_result(
        candidate_id="CAND0001",
        job_id="JOB001",
        requirement_matches=[],
        warnings=["One document was unavailable."],
    )

    assert result.warnings == ["One document was unavailable."]


def test_builder_rejects_empty_candidate_id():
    with pytest.raises(ValueError):
        build_candidate_job_matching_result(
            candidate_id=" ",
            job_id="JOB001",
            requirement_matches=[],
        )


def test_builder_rejects_empty_job_id():
    with pytest.raises(ValueError):
        build_candidate_job_matching_result(
            candidate_id="CAND0001",
            job_id=" ",
            requirement_matches=[],
        )


def test_builder_rejects_none_matches():
    with pytest.raises(ValueError):
        build_candidate_job_matching_result(
            candidate_id="CAND0001",
            job_id="JOB001",
            requirement_matches=None,
        )


def test_existing_summary_validator_rejects_inconsistent_counts():
    with pytest.raises(ValidationError):
        MatchingSummary(
            total_requirements=3,
            matched=2,
            partially_matched=0,
            not_evidenced=0,
            needs_review=0,
        )


def test_existing_candidate_result_validator_rejects_wrong_summary():
    match = make_match(
        "R1",
        RequirementCategory.EDUCATION,
        MatchStatus.MATCHED,
    )

    with pytest.raises(ValidationError):
        CandidateJobMatchingResult(
            candidate_id="CAND0001",
            job_id="JOB001",
            requirement_matches=[match],
            summary=MatchingSummary(
                total_requirements=1,
                matched=0,
                partially_matched=0,
                not_evidenced=1,
                needs_review=0,
            ),
        )


def test_builder_handles_multiple_requirements_with_same_status():
    matches = [
        make_match(
            f"R{i}",
            RequirementCategory.MANDATORY_SKILL,
            MatchStatus.MATCHED,
        )
        for i in range(1, 6)
    ]

    result = build_candidate_job_matching_result(
        candidate_id="CAND0001",
        job_id="JOB001",
        requirement_matches=matches,
    )

    assert result.summary.total_requirements == 5
    assert result.summary.matched == 5
    assert result.summary.partially_matched == 0
    assert result.summary.not_evidenced == 0
    assert result.summary.needs_review == 0
