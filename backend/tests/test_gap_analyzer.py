import pytest
from pydantic import ValidationError

from backend.app.qualification.matching.matching_schemas import (
    CandidateJobMatchingResult,
    MatchingSummary,
    RequirementMatch,
    RequirementCategory,
    RequirementPriority,
    MatchStatus,
)

from backend.app.qualification.matching.gap_analysis_schemas import (
    QualificationGapAnalysis,
)

from backend.app.qualification.matching.gap_analyzer import (
    analyze_qualification_gaps,
)

def make_valid_summary(
    total=1,
    matched=1,
    partial=0,
    unsupported=0,
    cannot_assess=0,
    mandatory=0,
    preferred=0,
    unspecified=0,
):
    return GapAnalysisSummary(
        total_requirements=total,
        matched_count=matched,
        partially_matched_count=partial,
        unsupported_count=unsupported,
        cannot_assess_count=cannot_assess,
        total_gaps=partial + unsupported + cannot_assess,
        mandatory_gap_count=mandatory,
        preferred_gap_count=preferred,
        unspecified_priority_gap_count=unspecified,
        review_required=cannot_assess > 0,
        summary_text="Test summary.",
        recommendations=[],
    )



def make_match(
    requirement_id,
    status,
    category=RequirementCategory.MANDATORY_SKILL,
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
        explanation=f"Result for {requirement_id}",
        warnings=[],
    )


def make_matching_result(matches, warnings=None):
    counts = {
        "matched": 0,
        "partially_matched": 0,
        "not_evidenced": 0,
        "needs_review": 0,
    }

    for match in matches:
        counts[str(match.status)] += 1

    summary = MatchingSummary(
        total_requirements=len(matches),
        **counts,
    )

    return CandidateJobMatchingResult(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        job_id="JOB001",
        job_title="Machine Learning Engineer",
        requirement_matches=matches,
        summary=summary,
        warnings=warnings or [],
    )


def test_identifies_matched_requirements():
    result = make_matching_result([
        make_match("REQ001", MatchStatus.MATCHED),
    ])

    gaps = analyze_qualification_gaps(result)

    assert len(gaps.matched_requirements) == 1
    assert gaps.matched_requirements[0].requirement_id == "REQ001"


def test_identifies_partially_matched_requirements():
    result = make_matching_result([
        make_match("REQ002", MatchStatus.PARTIALLY_MATCHED),
    ])

    gaps = analyze_qualification_gaps(result)

    assert len(gaps.partially_matched_requirements) == 1
    assert (
        gaps.partially_matched_requirements[0].requirement_id
        == "REQ002"
    )


def test_identifies_requirements_without_evidence():
    result = make_matching_result([
        make_match("REQ003", MatchStatus.NOT_EVIDENCED),
    ])

    gaps = analyze_qualification_gaps(result)

    assert len(gaps.unsupported_requirements) == 1
    assert gaps.unsupported_requirements[0].requirement_id == "REQ003"


def test_identifies_requirements_that_cannot_be_assessed():
    result = make_matching_result([
        make_match("REQ004", MatchStatus.NEEDS_REVIEW),
    ])

    gaps = analyze_qualification_gaps(result)

    assert len(gaps.cannot_assess_requirements) == 1
    assert (
        gaps.cannot_assess_requirements[0].requirement_id
        == "REQ004"
    )


def test_categorizes_all_four_outcomes_together():
    matches = [
        make_match("REQ001", MatchStatus.MATCHED),
        make_match("REQ002", MatchStatus.PARTIALLY_MATCHED),
        make_match("REQ003", MatchStatus.NOT_EVIDENCED),
        make_match("REQ004", MatchStatus.NEEDS_REVIEW),
    ]

    result = make_matching_result(matches)
    gaps = analyze_qualification_gaps(result)

    assert gaps.total_requirements == 4
    assert len(gaps.matched_requirements) == 1
    assert len(gaps.partially_matched_requirements) == 1
    assert len(gaps.unsupported_requirements) == 1
    assert len(gaps.cannot_assess_requirements) == 1


def test_preserves_candidate_and_job_information():
    result = make_matching_result([
        make_match("REQ001", MatchStatus.MATCHED),
    ])

    gaps = analyze_qualification_gaps(result)

    assert gaps.candidate_id == "CAND0001"
    assert gaps.candidate_name == "Rohan Sharma"
    assert gaps.job_id == "JOB001"
    assert gaps.job_title == "Machine Learning Engineer"


def test_preserves_requirement_priority_and_explanation():
    match = make_match(
        "REQ001",
        MatchStatus.PARTIALLY_MATCHED,
        priority=RequirementPriority.PREFERRED,
    )

    result = make_matching_result([match])
    gaps = analyze_qualification_gaps(result)

    categorized = gaps.partially_matched_requirements[0]

    assert categorized.priority == RequirementPriority.PREFERRED
    assert categorized.explanation == "Result for REQ001"


def test_preserves_all_requirement_categories():
    categories = [
        RequirementCategory.EDUCATION,
        RequirementCategory.DEGREE,
        RequirementCategory.ACADEMIC,
        RequirementCategory.MANDATORY_SKILL,
        RequirementCategory.PREFERRED_SKILL,
        RequirementCategory.CERTIFICATION,
        RequirementCategory.EXPERIENCE,
    ]

    matches = [
        make_match(
            f"REQ00{i + 1}",
            MatchStatus.MATCHED,
            category=category,
        )
        for i, category in enumerate(categories)
    ]

    gaps = analyze_qualification_gaps(
        make_matching_result(matches)
    )

    assert len(gaps.matched_requirements) == 7
    assert {
        match.category
        for match in gaps.matched_requirements
    } == {category.value for category in categories}


def test_preserves_matching_warnings():
    result = make_matching_result(
        [make_match("REQ001", MatchStatus.NEEDS_REVIEW)],
        warnings=["One or more results require manual review."],
    )

    gaps = analyze_qualification_gaps(result)

    assert gaps.warnings == [
        "One or more results require manual review."
    ]


def test_accepts_matching_result_dictionary():
    result = make_matching_result([
        make_match("REQ001", MatchStatus.MATCHED),
        make_match("REQ002", MatchStatus.NOT_EVIDENCED),
    ])

    gaps = analyze_qualification_gaps(
        result.model_dump(mode="json")
    )

    assert gaps.total_requirements == 2
    assert len(gaps.matched_requirements) == 1
    assert len(gaps.unsupported_requirements) == 1


def test_handles_empty_matching_results():
    result = make_matching_result([])

    gaps = analyze_qualification_gaps(result)

    assert gaps.total_requirements == 0
    assert gaps.matched_requirements == []
    assert gaps.partially_matched_requirements == []
    assert gaps.unsupported_requirements == []
    assert gaps.cannot_assess_requirements == []


def test_rejects_invalid_input():
    with pytest.raises(TypeError):
        analyze_qualification_gaps("invalid input")


def test_schema_rejects_wrong_status_category():
    with pytest.raises(ValidationError):
        QualificationGapAnalysis(
            candidate_id="CAND0001",
            job_id="JOB001",
            total_requirements=1,
            matched_requirements=[
                make_match(
                    "REQ001",
                    MatchStatus.NOT_EVIDENCED,
                )
            ],
        )


def test_schema_rejects_duplicate_requirement_ids():
    with pytest.raises(ValidationError):
        QualificationGapAnalysis(
            candidate_id="CAND0001",
            job_id="JOB001",
            total_requirements=2,
            matched_requirements=[
                make_match("REQ001", MatchStatus.MATCHED),
            ],
            unsupported_requirements=[
                make_match("REQ001", MatchStatus.NOT_EVIDENCED),
            ],
        )


def test_schema_rejects_incorrect_total():
    with pytest.raises(ValidationError):
        QualificationGapAnalysis(
            candidate_id="CAND0001",
            job_id="JOB001",
            total_requirements=2,
            matched_requirements=[
                make_match("REQ001", MatchStatus.MATCHED),
            ],
        )

def test_separates_mandatory_and_preferred_gaps():
    matches = [
        make_match(
            "REQ001",
            MatchStatus.PARTIALLY_MATCHED,
            priority=RequirementPriority.MANDATORY,
        ),
        make_match(
            "REQ002",
            MatchStatus.NOT_EVIDENCED,
            priority=RequirementPriority.PREFERRED,
        ),
        make_match(
            "REQ003",
            MatchStatus.NEEDS_REVIEW,
            priority=RequirementPriority.MANDATORY,
        ),
        make_match(
            "REQ004",
            MatchStatus.MATCHED,
            priority=RequirementPriority.PREFERRED,
        ),
    ]

    gaps = analyze_qualification_gaps(
        make_matching_result(matches)
    )

    assert gaps.mandatory_gaps.total_gaps == 2
    assert gaps.preferred_gaps.total_gaps == 1

    assert [
        item.requirement_id
        for item in gaps.mandatory_gaps.partially_matched
    ] == ["REQ001"]

    assert [
        item.requirement_id
        for item in gaps.mandatory_gaps.cannot_assess
    ] == ["REQ003"]

    assert [
        item.requirement_id
        for item in gaps.preferred_gaps.unsupported
    ] == ["REQ002"]

    # A matched preferred requirement must not be treated as a gap.
    assert all(
        item.requirement_id != "REQ004"
        for item in (
            gaps.mandatory_gaps.partially_matched
            + gaps.mandatory_gaps.unsupported
            + gaps.mandatory_gaps.cannot_assess
            + gaps.preferred_gaps.partially_matched
            + gaps.preferred_gaps.unsupported
            + gaps.preferred_gaps.cannot_assess
        )
    )


def test_separates_unspecified_priority_gaps():
    matches = [
        make_match(
            "REQ001",
            MatchStatus.NOT_EVIDENCED,
            priority=RequirementPriority.NOT_SPECIFIED,
        ),
    ]

    gaps = analyze_qualification_gaps(
        make_matching_result(matches)
    )

    assert gaps.unspecified_priority_gaps.total_gaps == 1
    assert gaps.mandatory_gaps.total_gaps == 0
    assert gaps.preferred_gaps.total_gaps == 0

    assert (
        gaps.unspecified_priority_gaps.unsupported[0].requirement_id
        == "REQ001"
    )


def test_generates_gap_summary_counts():
    matches = [
        make_match("REQ001", MatchStatus.MATCHED),
        make_match(
            "REQ002",
            MatchStatus.PARTIALLY_MATCHED,
            priority=RequirementPriority.MANDATORY,
        ),
        make_match(
            "REQ003",
            MatchStatus.NOT_EVIDENCED,
            priority=RequirementPriority.PREFERRED,
        ),
        make_match(
            "REQ004",
            MatchStatus.NEEDS_REVIEW,
            priority=RequirementPriority.MANDATORY,
        ),
    ]

    gaps = analyze_qualification_gaps(
        make_matching_result(matches)
    )

    summary = gaps.summary

    assert summary.total_requirements == 4
    assert summary.matched_count == 1
    assert summary.partially_matched_count == 1
    assert summary.unsupported_count == 1
    assert summary.cannot_assess_count == 1

    assert summary.total_gaps == 3
    assert summary.mandatory_gap_count == 2
    assert summary.preferred_gap_count == 1
    assert summary.unspecified_priority_gap_count == 0

    assert summary.review_required is True
    assert summary.summary_text
    assert len(summary.recommendations) > 0


def test_summary_does_not_require_review_when_all_requirements_are_assessed():
    matches = [
        make_match("REQ001", MatchStatus.MATCHED),
        make_match(
            "REQ002",
            MatchStatus.NOT_EVIDENCED,
            priority=RequirementPriority.MANDATORY,
        ),
    ]

    gaps = analyze_qualification_gaps(
        make_matching_result(matches)
    )

    assert gaps.summary.review_required is False
    assert gaps.summary.cannot_assess_count == 0


def test_empty_results_generate_valid_empty_summary():
    gaps = analyze_qualification_gaps(
        make_matching_result([])
    )

    assert gaps.summary.total_requirements == 0
    assert gaps.summary.total_gaps == 0
    assert gaps.summary.matched_count == 0
    assert gaps.summary.review_required is False
    assert gaps.summary.recommendations


def test_all_gap_priorities_are_accounted_for():
    matches = [
        make_match(
            "REQ001",
            MatchStatus.PARTIALLY_MATCHED,
            priority=RequirementPriority.MANDATORY,
        ),
        make_match(
            "REQ002",
            MatchStatus.NOT_EVIDENCED,
            priority=RequirementPriority.PREFERRED,
        ),
        make_match(
            "REQ003",
            MatchStatus.NEEDS_REVIEW,
            priority=RequirementPriority.NOT_SPECIFIED,
        ),
    ]

    gaps = analyze_qualification_gaps(
        make_matching_result(matches)
    )

    priority_total = (
        gaps.mandatory_gaps.total_gaps
        + gaps.preferred_gaps.total_gaps
        + gaps.unspecified_priority_gaps.total_gaps
    )

    assert priority_total == gaps.summary.total_gaps == 3


def test_summary_preserves_candidate_and_job_context():
    gaps = analyze_qualification_gaps(
        make_matching_result([
            make_match("REQ001", MatchStatus.MATCHED),
        ])
    )

    assert gaps.candidate_id == "CAND0001"
    assert gaps.job_id == "JOB001"
    assert gaps.summary.total_requirements == 1


def test_priority_breakdown_rejects_wrong_status():
    from backend.app.qualification.matching.gap_analysis_schemas import (
        PriorityGapBreakdown,
    )

    with pytest.raises(ValidationError):
        PriorityGapBreakdown(
            partially_matched=[
                make_match("REQ001", MatchStatus.MATCHED)
            ],
            total_gaps=1,
        )


def test_priority_breakdown_rejects_incorrect_count():
    from backend.app.qualification.matching.gap_analysis_schemas import (
        PriorityGapBreakdown,
    )

    with pytest.raises(ValidationError):
        PriorityGapBreakdown(
            unsupported=[
                make_match("REQ001", MatchStatus.NOT_EVIDENCED)
            ],
            total_gaps=2,
        )


def test_summary_rejects_inconsistent_gap_count():
    from backend.app.qualification.matching.gap_analysis_schemas import (
        GapAnalysisSummary,
    )

    with pytest.raises(ValidationError):
        GapAnalysisSummary(
            total_requirements=2,
            matched_count=1,
            partially_matched_count=1,
            unsupported_count=0,
            cannot_assess_count=0,
            total_gaps=0,
            mandatory_gap_count=1,
            preferred_gap_count=0,
            unspecified_priority_gap_count=0,
            review_required=False,
            summary_text="Test summary.",
        )
