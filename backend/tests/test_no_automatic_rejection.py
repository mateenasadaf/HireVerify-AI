
import pytest
from pydantic import ValidationError

from backend.app.qualification.verification.verification_rule_schemas import (
    VerificationAction,
    VerificationPriority,
    VerificationRule,
    VerificationRuleCategory,
)
from backend.app.qualification.verification.review_recommender import (
    ReviewRecommendation,
    generate_review_recommendations,
)


def make_rule(action=VerificationAction.FLAG_FOR_REVIEW):
    return VerificationRule(
        rule_id="SAFE001",
        name="Candidate verification review",
        description="Flag findings for human review",
        category=VerificationRuleCategory.CONSISTENCY,
        trigger="consistency_inconsistent",
        action=action,
        priority=VerificationPriority.HIGH,
        enabled=True,
    )


@pytest.mark.parametrize(
    "prohibited_action",
    [
        "reject",
        "reject_candidate",
        "auto_reject",
        "automatically_reject",
        "disqualify",
        "permanently_reject",
    ],
)
def test_verification_rule_rejects_prohibited_actions(prohibited_action):
    with pytest.raises(ValidationError, match="Automatic candidate rejection"):
        make_rule(action=prohibited_action)


def test_valid_review_action_is_allowed():
    rule = make_rule()

    assert rule.action == VerificationAction.FLAG_FOR_REVIEW


def test_continue_verification_action_is_allowed():
    rule = make_rule(
        action=VerificationAction.CONTINUE_VERIFICATION
    )

    assert rule.action == VerificationAction.CONTINUE_VERIFICATION


def test_review_recommendation_cannot_use_rejection_action():
    with pytest.raises(ValidationError, match="cannot reject candidates"):
        ReviewRecommendation(
            recommendation_id="REC-TEST001",
            rule_id="SAFE001",
            action="reject_candidate",
            priority=VerificationPriority.HIGH,
            title="Reject candidate",
            message="This action must not be allowed.",
            requires_human_review=True,
        )


def test_review_recommendation_requires_human_oversight():
    with pytest.raises(
        ValidationError,
        match="must retain human review",
    ):
        ReviewRecommendation(
            recommendation_id="REC-TEST002",
            rule_id="SAFE001",
            action=VerificationAction.FLAG_FOR_REVIEW,
            priority=VerificationPriority.HIGH,
            title="Review discrepancy",
            message="A discrepancy requires human review.",
            requires_human_review=False,
        )


def test_document_request_requires_human_oversight():
    with pytest.raises(
        ValidationError,
        match="must retain human review",
    ):
        ReviewRecommendation(
            recommendation_id="REC-TEST003",
            rule_id="SAFE001",
            action=VerificationAction.REQUEST_DOCUMENT,
            priority=VerificationPriority.HIGH,
            title="Request transcript",
            message="A transcript is missing.",
            requires_human_review=False,
        )


def test_evidence_request_requires_human_oversight():
    with pytest.raises(
        ValidationError,
        match="must retain human review",
    ):
        ReviewRecommendation(
            recommendation_id="REC-TEST004",
            rule_id="SAFE001",
            action=VerificationAction.REQUEST_ADDITIONAL_EVIDENCE,
            priority=VerificationPriority.MEDIUM,
            title="Request additional evidence",
            message="Additional evidence is required.",
            requires_human_review=False,
        )


def test_continue_verification_can_be_non_review_action():
    recommendation = ReviewRecommendation(
        recommendation_id="REC-TEST005",
        rule_id="SAFE001",
        action=VerificationAction.CONTINUE_VERIFICATION,
        priority=VerificationPriority.LOW,
        title="Continue verification",
        message="No blocking verification issue was identified.",
        requires_human_review=False,
    )

    assert recommendation.action == (
        VerificationAction.CONTINUE_VERIFICATION
    )
    assert recommendation.requires_human_review is False


def test_recommendation_result_has_no_automatic_hiring_decision():
    result = generate_review_recommendations()

    assert not hasattr(result, "rejected")
    assert not hasattr(result, "accepted")
    assert not hasattr(result, "hiring_decision")
