
from types import SimpleNamespace

from backend.app.qualification.verification.default_verification_rules import (
    build_default_verification_rule_set,
)
from backend.app.qualification.verification.review_recommender import (
    generate_review_recommendations,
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


def make_consistency_report(field_results):
    return SimpleNamespace(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        field_results=field_results,
    )


def make_discrepancy(
    category,
    field_name=None,
    document_type=None,
    explanation="Test discrepancy",
):
    return SimpleNamespace(
        category=category,
        field_name=field_name,
        document_type=document_type,
        explanation=explanation,
        compared_values=[],
        source_references=[],
        warnings=[],
    )


def make_discrepancy_result(discrepancies):
    return SimpleNamespace(
        candidate_id="CAND0001",
        candidate_name="Rohan Sharma",
        discrepancies=discrepancies,
    )


def test_default_rule_set_integrates_with_consistency_and_discrepancies():
    rule_set = build_default_verification_rule_set()

    consistency_report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent"),
        make_consistency_finding("cgpa", "not_assessed"),
    ])

    discrepancy_result = make_discrepancy_result([
        make_discrepancy(
            category="degree_mismatch",
            field_name="degree",
        ),
        make_discrepancy(
            category="missing_document",
            document_type="transcript",
        ),
        make_discrepancy(
            category="insufficient_evidence",
            field_name="cgpa",
        ),
    ])

    result = generate_review_recommendations(
        consistency_report=consistency_report,
        discrepancy_result=discrepancy_result,
        rule_set=rule_set,
    )

    assert result.total_recommendations == 5
    assert result.review_required is True

    actions = [
        item.action for item in result.recommendations
    ]

    assert actions.count(VerificationAction.FLAG_FOR_REVIEW) == 2
    assert actions.count(VerificationAction.REQUEST_DOCUMENT) == 1
    assert (
        actions.count(
            VerificationAction.REQUEST_ADDITIONAL_EVIDENCE
        )
        == 2
    )


def test_integrated_recommendations_preserve_candidate_identity():
    rule_set = build_default_verification_rule_set()

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent")
    ])

    result = generate_review_recommendations(
        consistency_report=report,
        rule_set=rule_set,
    )

    assert result.candidate_id == "CAND0001"
    assert result.candidate_name == "Rohan Sharma"


def test_matched_consistency_fields_do_not_generate_recommendations():
    rule_set = build_default_verification_rule_set()

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "consistent"),
        make_consistency_finding("degree", "consistent"),
        make_consistency_finding("institution", "consistent"),
        make_consistency_finding("graduation_year", "consistent"),
        make_consistency_finding("cgpa", "consistent"),
    ])

    result = generate_review_recommendations(
        consistency_report=report,
        rule_set=rule_set,
    )

    assert result.total_recommendations == 0
    assert result.review_required is False


def test_multiple_discrepancy_categories_use_correct_actions():
    rule_set = build_default_verification_rule_set()

    discrepancies = [
        make_discrepancy(
            category="name_mismatch",
            field_name="candidate_name",
        ),
        make_discrepancy(
            category="institution_mismatch",
            field_name="institution",
        ),
        make_discrepancy(
            category="graduation_year_mismatch",
            field_name="graduation_year",
        ),
        make_discrepancy(
            category="cgpa_mismatch",
            field_name="cgpa",
        ),
        make_discrepancy(
            category="missing_document",
            document_type="certificate",
        ),
        make_discrepancy(
            category="insufficient_evidence",
            field_name="degree",
        ),
    ]

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result(discrepancies),
        rule_set=rule_set,
    )

    assert result.total_recommendations == 6

    action_by_category = {
        item.related_category: item.action
        for item in result.recommendations
    }

    assert action_by_category["name_mismatch"] == (
        VerificationAction.FLAG_FOR_REVIEW
    )
    assert action_by_category["institution_mismatch"] == (
        VerificationAction.FLAG_FOR_REVIEW
    )
    assert action_by_category["graduation_year_mismatch"] == (
        VerificationAction.FLAG_FOR_REVIEW
    )
    assert action_by_category["cgpa_mismatch"] == (
        VerificationAction.FLAG_FOR_REVIEW
    )
    assert action_by_category["missing_document"] == (
        VerificationAction.REQUEST_DOCUMENT
    )
    assert action_by_category["insufficient_evidence"] == (
        VerificationAction.REQUEST_ADDITIONAL_EVIDENCE
    )


def test_disabled_rule_is_respected_in_combined_workflow():
    rule_set = build_default_verification_rule_set()

    updated_rules = [
        rule.model_copy(update={"enabled": False})
        if rule.target_field == "candidate_name"
        else rule
        for rule in rule_set.rules
    ]

    custom_rule_set = rule_set.model_copy(
        update={"rules": updated_rules}
    )

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent"),
        make_consistency_finding("degree", "inconsistent"),
    ])

    result = generate_review_recommendations(
        consistency_report=report,
        rule_set=custom_rule_set,
    )

    related_fields = [
        item.related_field for item in result.recommendations
    ]

    assert "candidate_name" not in related_fields
    assert "degree" in related_fields
    assert result.total_recommendations == 1


def test_missing_document_and_insufficient_evidence_are_distinguished():
    rule_set = build_default_verification_rule_set()

    discrepancies = [
        make_discrepancy(
            category="missing_document",
            document_type="transcript",
        ),
        make_discrepancy(
            category="insufficient_evidence",
            field_name="cgpa",
        ),
    ]

    result = generate_review_recommendations(
        discrepancy_result=make_discrepancy_result(discrepancies),
        rule_set=rule_set,
    )

    assert result.total_recommendations == 2

    document_request = next(
        item for item in result.recommendations
        if item.related_category == "missing_document"
    )

    evidence_request = next(
        item for item in result.recommendations
        if item.related_category == "insufficient_evidence"
    )

    assert document_request.action == VerificationAction.REQUEST_DOCUMENT

    assert evidence_request.action == (
        VerificationAction.REQUEST_ADDITIONAL_EVIDENCE
    )


def test_integrated_priority_summary_is_correct():
    rule_set = build_default_verification_rule_set()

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
            category="graduation_year_mismatch",
            field_name="graduation_year",
        ),
    ]

    result = generate_review_recommendations(
        consistency_report=report,
        discrepancy_result=make_discrepancy_result(discrepancies),
        rule_set=rule_set,
    )

    assert result.total_recommendations == 4
    assert result.high_priority_count == 2
    assert result.medium_priority_count == 2
    assert result.low_priority_count == 0


def test_all_generated_review_actions_require_human_oversight():
    rule_set = build_default_verification_rule_set()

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
        rule_set=rule_set,
    )

    for recommendation in result.recommendations:
        assert recommendation.requires_human_review is True


def test_no_automatic_rejection_in_integrated_workflow():
    rule_set = build_default_verification_rule_set()

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent"),
        make_consistency_finding("degree", "inconsistent"),
    ])

    discrepancies = [
        make_discrepancy(
            category="name_mismatch",
            field_name="candidate_name",
        ),
        make_discrepancy(
            category="degree_mismatch",
            field_name="degree",
        ),
        make_discrepancy(
            category="missing_document",
            document_type="transcript",
        ),
    ]

    result = generate_review_recommendations(
        consistency_report=report,
        discrepancy_result=make_discrepancy_result(discrepancies),
        rule_set=rule_set,
    )

    prohibited_actions = {
        "reject",
        "reject_candidate",
        "auto_reject",
        "automatically_reject",
        "disqualify",
    }

    for recommendation in result.recommendations:
        assert recommendation.action not in prohibited_actions

    assert result.review_required is True


def test_empty_rule_set_produces_no_integrated_recommendations():
    default_rule_set = build_default_verification_rule_set()

    empty_rule_set = default_rule_set.model_copy(
        update={"rules": []}
    )

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent")
    ])

    discrepancies = [
        make_discrepancy(
            category="missing_document",
            document_type="transcript",
        )
    ]

    result = generate_review_recommendations(
        consistency_report=report,
        discrepancy_result=make_discrepancy_result(discrepancies),
        rule_set=empty_rule_set,
    )

    assert result.total_recommendations == 0
    assert result.review_required is False


def test_recommendation_ids_remain_unique_in_integrated_workflow():
    rule_set = build_default_verification_rule_set()

    report = make_consistency_report([
        make_consistency_finding("candidate_name", "inconsistent"),
        make_consistency_finding("degree", "inconsistent"),
        make_consistency_finding("cgpa", "not_assessed"),
    ])

    result = generate_review_recommendations(
        consistency_report=report,
        rule_set=rule_set,
    )

    recommendation_ids = [
        item.recommendation_id
        for item in result.recommendations
    ]

    assert len(recommendation_ids) == len(set(recommendation_ids))
