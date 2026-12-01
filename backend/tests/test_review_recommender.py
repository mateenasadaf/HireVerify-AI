
from types import SimpleNamespace

from backend.app.qualification.verification.review_recommender import (
    generate_review_recommendations,
)
from backend.app.qualification.verification.default_verification_rules import (
    build_default_verification_rule_set,
)
from backend.app.qualification.verification.verification_rule_schemas import (
    VerificationAction,
    VerificationPriority,
)


def make_consistency_finding(field_name, status, explanation="Test finding"):
    return SimpleNamespace(
        field_name=field_name,
        status=status,
        explanation=explanation,
        compared_values=[],
        warnings=[],
    )


def make_discrepancy(
    category,
    field_name=None,
    document_type=None,
    explanation="Test discrepancy",
    severity="medium",
):
    return SimpleNamespace(
        category=category,
        field_name=field_name,
        document_type=document_type,
        explanation=explanation,
        severity=severity,
        compared_values=[],
        source_references=[],
        warnings=[],
    )


def make_consistency_report(field_results):
    return SimpleNamespace(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        field_results=field_results,
    )


def make_discrepancy_result(discrepancies):
    return SimpleNamespace(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        discrepancies=discrepancies,
    )


def test_no_findings_generate_empty_recommendations():
    result = generate_review_recommendations(
        consistency_report=make_consistency_report([]),
        discrepancy_result=make_discrepancy_result([]),
    )

    assert result.total_recommendations == 0
    assert result.recommendations == []
    assert result.review_required is False
    assert result.candidate_id == "CAND0001"


def test_inconsistent_candidate_name_generates_review_recommendation():
    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent")
    ])

    result = generate_review_recommendations(
        consistency_report=report
    )

    assert result.total_recommendations == 1

    recommendation = result.recommendations[0]

    assert recommendation.related_field == "candidate_name"
    assert recommendation.action == VerificationAction.FLAG_FOR_REVIEW
    assert recommendation.priority == VerificationPriority.HIGH
    assert recommendation.requires_human_review is True


def test_inconsistent_degree_generates_review_recommendation():
    report = make_consistency_report([
        make_consistency_finding("degree", "inconsistent")
    ])

    result = generate_review_recommendations(
        consistency_report=report
    )

    assert result.total_recommendations == 1
    assert result.recommendations[0].related_field == "degree"
    assert result.recommendations[0].action == (
        VerificationAction.FLAG_FOR_REVIEW
    )


def test_not_assessed_cgpa_requests_additional_evidence():
    report = make_consistency_report([
        make_consistency_finding("cgpa", "not_assessed")
    ])

    result = generate_review_recommendations(
        consistency_report=report
    )

    assert result.total_recommendations == 1

    recommendation = result.recommendations[0]

    assert recommendation.related_field == "cgpa"
    assert recommendation.action == (
        VerificationAction.REQUEST_ADDITIONAL_EVIDENCE
    )


def test_needs_review_consistency_finding_generates_recommendation():
    report = make_consistency_report([
        make_consistency_finding("institution", "needs_review")
    ])

    result = generate_review_recommendations(
        consistency_report=report
    )

    assert result.total_recommendations == 1
    assert result.recommendations[0].action == (
        VerificationAction.FLAG_FOR_REVIEW
    )


def test_missing_transcript_recommends_requesting_document():
    discrepancy = make_discrepancy(
        category="missing_document",
        document_type="transcript",
    )

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result([discrepancy])
    )

    assert result.total_recommendations == 1

    recommendation = result.recommendations[0]

    assert recommendation.action == VerificationAction.REQUEST_DOCUMENT
    assert recommendation.priority == VerificationPriority.HIGH
    assert recommendation.related_category == "missing_document"


def test_name_mismatch_generates_high_priority_review():
    discrepancy = make_discrepancy(
        category="name_mismatch",
        field_name="candidate_name",
        severity="high",
    )

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result([discrepancy])
    )

    assert result.total_recommendations == 1

    recommendation = result.recommendations[0]

    assert recommendation.action == VerificationAction.FLAG_FOR_REVIEW
    assert recommendation.priority == VerificationPriority.HIGH
    assert recommendation.related_category == "name_mismatch"


def test_degree_mismatch_generates_high_priority_review():
    discrepancy = make_discrepancy(
        category="degree_mismatch",
        field_name="degree",
        severity="high",
    )

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result([discrepancy])
    )

    assert result.total_recommendations == 1
    assert result.recommendations[0].priority == (
        VerificationPriority.HIGH
    )


def test_graduation_year_mismatch_generates_medium_priority_review():
    discrepancy = make_discrepancy(
        category="graduation_year_mismatch",
        field_name="graduation_year",
    )

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result([discrepancy])
    )

    assert result.total_recommendations == 1
    assert result.recommendations[0].priority == (
        VerificationPriority.MEDIUM
    )


def test_insufficient_evidence_requests_additional_evidence():
    discrepancy = make_discrepancy(
        category="insufficient_evidence",
        field_name="cgpa",
    )

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result([discrepancy])
    )

    assert result.total_recommendations == 1
    assert result.recommendations[0].action == (
        VerificationAction.REQUEST_ADDITIONAL_EVIDENCE
    )


def test_multiple_findings_generate_multiple_recommendations():
    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent"),
        make_consistency_finding("cgpa", "not_assessed"),
    ])

    discrepancies = [
        make_discrepancy(
            category="missing_document",
            document_type="transcript",
        ),
        make_discrepancy(
            category="degree_mismatch",
            field_name="degree",
        ),
    ]

    result = generate_review_recommendations(
        consistency_report=report,
        discrepancy_result=make_discrepancy_result(discrepancies),
    )

    assert result.total_recommendations == 4
    assert result.review_required is True
    assert result.high_priority_count >= 1
    assert result.medium_priority_count >= 1


def test_disabled_rule_does_not_generate_recommendation():
    rule_set = build_default_verification_rule_set()

    target_rule = next(
        rule for rule in rule_set.rules
        if rule.target_field == "candidate_name"
    )
    target_rule.enabled = False

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent")
    ])

    result = generate_review_recommendations(
        consistency_report=report,
        rule_set=rule_set,
    )

    assert result.total_recommendations == 0


def test_recommendations_include_rule_ids():
    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent")
    ])

    result = generate_review_recommendations(
        consistency_report=report
    )

    assert result.recommendations[0].rule_id.startswith("VC")


def test_recommendation_ids_are_unique():
    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent"),
        make_consistency_finding("degree", "inconsistent"),
    ])

    result = generate_review_recommendations(
        consistency_report=report
    )

    ids = [
        item.recommendation_id
        for item in result.recommendations
    ]

    assert len(ids) == len(set(ids))


def test_result_summary_contains_priority_counts():
    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent"),
        make_consistency_finding("graduation_year", "inconsistent"),
    ])

    result = generate_review_recommendations(
        consistency_report=report
    )

    assert result.total_recommendations == 2
    assert result.high_priority_count == 2
    assert result.medium_priority_count == 0
    assert result.low_priority_count == 0
    assert "2 high" in result.summary

def test_candidate_identity_is_taken_from_consistency_report():
    report = make_consistency_report([])

    result = generate_review_recommendations(
        consistency_report=report
    )

    assert result.candidate_id == "CAND0001"
    assert result.candidate_name == "Rohan Sharma"


def test_discrepancy_result_can_supply_candidate_identity():
    discrepancy = make_discrepancy(
        category="name_mismatch",
        field_name="candidate_name",
    )

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result([discrepancy])
    )

    assert result.candidate_id == "CAND0001"
    assert result.candidate_name == "Rohan Sharma"


def test_custom_empty_rule_set_generates_no_recommendations():
    default_rules = build_default_verification_rule_set()

    empty_rule_set = default_rules.model_copy(
        update={"rules": []}
    )

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent")
    ])

    result = generate_review_recommendations(
        consistency_report=report,
        rule_set=empty_rule_set,
    )

    assert result.total_recommendations == 0
    assert result.review_required is False
