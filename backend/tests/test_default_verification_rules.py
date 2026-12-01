
import pytest
from pydantic import ValidationError

from backend.app.qualification.verification.default_verification_rules import (
    build_default_verification_rule_set,
)
from backend.app.qualification.verification.verification_rule_schemas import (
    VerificationAction,
    VerificationRule,
    VerificationRuleCategory,
    VerificationRuleSet,
    VerificationTrigger,
)


def test_default_rule_set_is_created():
    rule_set = build_default_verification_rule_set()

    assert rule_set.name == "HireVerify Default Verification Rules"
    assert rule_set.version == "1.0.0"


def test_default_rule_set_contains_fourteen_rules():
    rule_set = build_default_verification_rule_set()

    assert len(rule_set.rules) == 14


def test_default_rule_ids_are_unique():
    rule_set = build_default_verification_rule_set()

    rule_ids = [rule.rule_id for rule in rule_set.rules]

    assert len(rule_ids) == len(set(rule_ids))


# ============================================================
# 3.9.2 — AUTOMATIC CONSISTENCY CHECKS
# ============================================================

def test_all_five_consistency_fields_have_rules():
    rule_set = build_default_verification_rule_set()

    consistency_rules = [
        rule
        for rule in rule_set.rules
        if rule.category == VerificationRuleCategory.CONSISTENCY
        and rule.target_field is not None
    ]

    fields = {
        rule.target_field
        for rule in consistency_rules
    }

    assert fields == {
        "candidate_name",
        "degree",
        "institution",
        "graduation_year",
        "cgpa",
    }


def test_consistency_rules_flag_inconsistent_values():
    rule_set = build_default_verification_rule_set()

    consistency_rules = [
        rule
        for rule in rule_set.rules
        if rule.target_field is not None
    ]

    for rule in consistency_rules:
        assert (
            rule.trigger
            == VerificationTrigger.CONSISTENCY_INCONSISTENT
        )
        assert rule.action == VerificationAction.FLAG_FOR_REVIEW


# ============================================================
# 3.9.3 — DISCREPANCY REVIEW RULES
# ============================================================

def test_all_five_mismatch_categories_have_rules():
    rule_set = build_default_verification_rule_set()

    discrepancy_rules = [
        rule
        for rule in rule_set.rules
        if rule.category == VerificationRuleCategory.DISCREPANCY
    ]

    categories = {
        rule.target_discrepancy_category
        for rule in discrepancy_rules
    }

    assert categories == {
        "name_mismatch",
        "degree_mismatch",
        "institution_mismatch",
        "graduation_year_mismatch",
        "cgpa_mismatch",
    }


def test_name_degree_and_institution_discrepancies_are_high_priority():
    rule_set = build_default_verification_rule_set()

    high_priority_categories = {
        rule.target_discrepancy_category
        for rule in rule_set.rules
        if rule.target_discrepancy_category is not None
        and rule.priority == "high"
    }

    assert high_priority_categories == {
        "name_mismatch",
        "degree_mismatch",
        "institution_mismatch",
    }


def test_graduation_year_and_cgpa_are_medium_priority():
    rule_set = build_default_verification_rule_set()

    medium_priority_categories = {
        rule.target_discrepancy_category
        for rule in rule_set.rules
        if rule.target_discrepancy_category is not None
        and rule.priority == "medium"
    }

    assert medium_priority_categories == {
        "graduation_year_mismatch",
        "cgpa_mismatch",
    }


# ============================================================
# 3.9.4 — MISSING DOCUMENT HANDLING
# ============================================================

def test_default_required_documents_are_configured():
    rule_set = build_default_verification_rule_set()

    assert rule_set.required_document_types == [
        "resume",
        "transcript",
        "certificate",
    ]


def test_missing_document_rule_requests_document():
    rule_set = build_default_verification_rule_set()

    missing_rules = [
        rule
        for rule in rule_set.rules
        if rule.category == VerificationRuleCategory.MISSING_DOCUMENT
    ]

    assert len(missing_rules) == 1

    rule = missing_rules[0]

    assert (
        rule.trigger
        == VerificationTrigger.MISSING_DOCUMENT_DETECTED
    )
    assert rule.action == VerificationAction.REQUEST_DOCUMENT
    assert rule.priority == "high"


def test_required_document_configuration_can_be_customized():
    rule_set = VerificationRuleSet(
        required_document_types=["resume", "transcript"],
    )

    assert rule_set.required_document_types == [
        "resume",
        "transcript",
    ]


def test_unsupported_required_document_type_is_rejected():
    with pytest.raises(ValidationError, match="Unsupported"):
        VerificationRuleSet(
            required_document_types=[
                "resume",
                "passport",
            ],
        )


def test_duplicate_required_document_types_are_rejected():
    with pytest.raises(ValidationError, match="unique"):
        VerificationRuleSet(
            required_document_types=[
                "resume",
                "resume",
            ],
        )


# ============================================================
# 3.9.5 — INSUFFICIENT EVIDENCE HANDLING
# ============================================================

def test_not_assessed_consistency_rule_requests_more_evidence():
    rule_set = build_default_verification_rule_set()

    rule = next(
        rule
        for rule in rule_set.rules
        if rule.rule_id == "VE001"
    )

    assert (
        rule.trigger
        == VerificationTrigger.CONSISTENCY_NOT_ASSESSED
    )
    assert (
        rule.action
        == VerificationAction.REQUEST_ADDITIONAL_EVIDENCE
    )


def test_needs_review_consistency_rule_flags_for_review():
    rule_set = build_default_verification_rule_set()

    rule = next(
        rule
        for rule in rule_set.rules
        if rule.rule_id == "VE002"
    )

    assert (
        rule.trigger
        == VerificationTrigger.CONSISTENCY_NEEDS_REVIEW
    )
    assert rule.action == VerificationAction.FLAG_FOR_REVIEW


def test_insufficient_evidence_rule_requests_additional_evidence():
    rule_set = build_default_verification_rule_set()

    rule = next(
        rule
        for rule in rule_set.rules
        if rule.rule_id == "VE003"
    )

    assert (
        rule.category
        == VerificationRuleCategory.INSUFFICIENT_EVIDENCE
    )
    assert (
        rule.trigger
        == VerificationTrigger.INSUFFICIENT_EVIDENCE_DETECTED
    )
    assert (
        rule.action
        == VerificationAction.REQUEST_ADDITIONAL_EVIDENCE
    )


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def test_consistency_rule_rejects_unsupported_field():
    with pytest.raises(ValidationError, match="Unsupported"):
        VerificationRule(
            rule_id="VC999",
            name="Invalid Field Rule",
            description="Test unsupported field.",
            category="consistency",
            trigger="consistency_inconsistent",
            action="flag_for_review",
            target_field="date_of_birth",
        )


def test_discrepancy_rule_rejects_unsupported_category():
    with pytest.raises(ValidationError, match="Unsupported"):
        VerificationRule(
            rule_id="VD999",
            name="Invalid Discrepancy Rule",
            description="Test unsupported category.",
            category="discrepancy",
            trigger="discrepancy_detected",
            action="flag_for_review",
            target_discrepancy_category="address_mismatch",
        )


def test_target_field_is_not_allowed_for_missing_document_rule():
    with pytest.raises(ValidationError, match="target_field"):
        VerificationRule(
            rule_id="VM999",
            name="Invalid Missing Document Rule",
            description="Test invalid selector.",
            category="missing_document",
            trigger="missing_document_detected",
            action="request_document",
            target_field="cgpa",
        )
