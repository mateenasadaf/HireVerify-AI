
import pytest
from pydantic import ValidationError

from backend.app.qualification.verification.verification_rule_schemas import (
    VerificationAction,
    VerificationPriority,
    VerificationRule,
    VerificationRuleCategory,
    VerificationRuleSet,
    VerificationTrigger,
)


def make_rule(**overrides):
    data = {
        "rule_id": "VR001",
        "name": "Candidate Name Mismatch",
        "description": "Flag candidate name differences across documents.",
        "category": VerificationRuleCategory.CONSISTENCY,
        "trigger": VerificationTrigger.CONSISTENCY_INCONSISTENT,
        "action": VerificationAction.FLAG_FOR_REVIEW,
        "priority": VerificationPriority.HIGH,
        "enabled": True,
    }

    data.update(overrides)
    return VerificationRule(**data)


def test_create_valid_verification_rule():
    rule = make_rule()

    assert rule.rule_id == "VR001"
    assert rule.category == "consistency"
    assert rule.trigger == "consistency_inconsistent"
    assert rule.action == "flag_for_review"
    assert rule.priority == "high"
    assert rule.enabled is True


def test_create_valid_verification_rule_set():
    rule = make_rule()

    rule_set = VerificationRuleSet(
        name="Recruitment Verification Rules",
        version="1.0.0",
        rules=[rule],
    )

    assert rule_set.name == "Recruitment Verification Rules"
    assert rule_set.version == "1.0.0"
    assert len(rule_set.rules) == 1


def test_rule_set_allows_empty_rules():
    rule_set = VerificationRuleSet()

    assert rule_set.rules == []


def test_duplicate_rule_ids_are_rejected():
    first_rule = make_rule(rule_id="VR001")
    second_rule = make_rule(
        rule_id="VR001",
        name="Another Rule",
    )

    with pytest.raises(ValidationError, match="unique rule_id"):
        VerificationRuleSet(
            rules=[first_rule, second_rule]
        )


def test_invalid_category_trigger_combination_is_rejected():
    with pytest.raises(ValidationError, match="not valid"):
        make_rule(
            category=VerificationRuleCategory.MISSING_DOCUMENT,
            trigger=VerificationTrigger.CONSISTENCY_INCONSISTENT,
        )


def test_invalid_action_is_rejected():
    with pytest.raises(ValidationError):
        make_rule(action="reject_candidate")


def test_invalid_priority_is_rejected():
    with pytest.raises(ValidationError):
        make_rule(priority="critical")


def test_rule_can_be_disabled():
    rule = make_rule(enabled=False)

    assert rule.enabled is False


def test_missing_document_rule_is_valid():
    rule = make_rule(
        rule_id="VR002",
        name="Missing Transcript",
        category=VerificationRuleCategory.MISSING_DOCUMENT,
        trigger=VerificationTrigger.MISSING_DOCUMENT_DETECTED,
        action=VerificationAction.REQUEST_DOCUMENT,
        priority=VerificationPriority.HIGH,
    )

    assert rule.category == "missing_document"
    assert rule.trigger == "missing_document_detected"
    assert rule.action == "request_document"


def test_insufficient_evidence_rule_is_valid():
    rule = make_rule(
        rule_id="VR003",
        name="Insufficient CGPA Evidence",
        category=VerificationRuleCategory.INSUFFICIENT_EVIDENCE,
        trigger=VerificationTrigger.INSUFFICIENT_EVIDENCE_DETECTED,
        action=VerificationAction.REQUEST_ADDITIONAL_EVIDENCE,
    )

    assert rule.category == "insufficient_evidence"
    assert rule.action == "request_additional_evidence"


def test_rule_id_cannot_contain_spaces():
    with pytest.raises(ValidationError):
        make_rule(rule_id="VR 001")


def test_required_rule_fields_are_validated():
    with pytest.raises(ValidationError):
        VerificationRule(
            rule_id="VR004",
            name="",
            description="A test rule.",
            category="consistency",
            trigger="consistency_inconsistent",
            action="flag_for_review",
        )


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        make_rule(unexpected_field="not allowed")


def test_rule_set_default_values():
    rule_set = VerificationRuleSet()

    assert rule_set.name == "Default Verification Rules"
    assert rule_set.version == "1.0.0"
    assert rule_set.rules == []


def test_multiple_unique_rules_are_allowed():
    first_rule = make_rule(rule_id="VR001")

    second_rule = make_rule(
        rule_id="VR002",
        name="Degree Mismatch",
    )

    rule_set = VerificationRuleSet(
        rules=[first_rule, second_rule]
    )

    assert len(rule_set.rules) == 2
