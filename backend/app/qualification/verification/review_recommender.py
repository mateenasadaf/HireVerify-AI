
from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..qualification_schemas import SourceOrigin
from ..consistency.consistency_schemas import (
    ConsistencyStatus,
    CandidateConsistencyReport,
)
from ..consistency.discrepancy_schemas import (
    DiscrepancyCategory,
    DiscrepancyDetectionResult,
)
from .verification_rule_schemas import (
    VerificationAction,
    VerificationPriority,
    VerificationRule,
    VerificationRuleCategory,
    VerificationRuleSet,
    VerificationTrigger,
    PROHIBITED_VERIFICATION_ACTIONS,
)
from .default_verification_rules import build_default_verification_rule_set


class ReviewRecommendation(BaseModel):
    """A rule-based recommendation for a human reviewer."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    recommendation_id: str
    rule_id: str
    action: VerificationAction
    priority: VerificationPriority

    title: str
    message: str

    related_field: Optional[str] = None
    related_category: Optional[str] = None

    source_references: list[SourceOrigin] = Field(default_factory=list)
    requires_human_review: bool = True

    @field_validator("action", mode="before")
    @classmethod
    def prevent_rejection_actions(cls, value):
        action = str(getattr(value, "value", value)).strip().lower()
        if action in PROHIBITED_VERIFICATION_ACTIONS:
            raise ValueError(
                "Review recommendations cannot reject candidates. "
                "All candidate decisions must remain under human control."
            )
        return value

    @model_validator(mode="after")
    def validate_human_oversight(self):
        action = str(getattr(self.action, "value", self.action))
        if (
            action != VerificationAction.CONTINUE_VERIFICATION.value
            and not self.requires_human_review
        ):
            raise ValueError(
                "Actions other than continuing verification must retain "
                "human review."
            )
        return self


class ReviewRecommendationResult(BaseModel):
    """All review recommendations for one candidate."""

    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    candidate_id: Optional[str] = None
    candidate_name: Optional[str] = None

    recommendations: list[ReviewRecommendation] = Field(
        default_factory=list
    )

    total_recommendations: int = 0
    high_priority_count: int = 0
    medium_priority_count: int = 0
    low_priority_count: int = 0

    review_required: bool = False
    summary: str

    @classmethod
    def from_recommendations(
        cls,
        candidate_id: Optional[str],
        candidate_name: Optional[str],
        recommendations: list[ReviewRecommendation],
    ) -> "ReviewRecommendationResult":

        high_count = sum(
            item.priority == VerificationPriority.HIGH.value
            for item in recommendations
        )
        medium_count = sum(
            item.priority == VerificationPriority.MEDIUM.value
            for item in recommendations
        )
        low_count = sum(
            item.priority == VerificationPriority.LOW.value
            for item in recommendations
        )

        review_required = any(
            item.requires_human_review for item in recommendations
        )

        if not recommendations:
            summary = (
                "No review recommendations were generated. "
                "Continue the verification workflow."
            )
        else:
            summary = (
                f"{len(recommendations)} review recommendation(s) generated: "
                f"{high_count} high, {medium_count} medium, "
                f"{low_count} low priority."
            )

        return cls(
            candidate_id=candidate_id,
            candidate_name=candidate_name,
            recommendations=recommendations,
            total_recommendations=len(recommendations),
            high_priority_count=high_count,
            medium_priority_count=medium_count,
            low_priority_count=low_count,
            review_required=review_required,
            summary=summary,
        )


def _get_value(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from either a Pydantic model or a dictionary."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _enum_value(value: Any) -> Optional[str]:
    """Return the string value of an enum or string."""
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _extract_sources(item: Any) -> list[SourceOrigin]:
    """Preserve source references already attached to a finding."""
    sources: list[SourceOrigin] = []

    direct_sources = _get_value(item, "source_references", []) or []

    for source in direct_sources:
        if isinstance(source, SourceOrigin):
            sources.append(source)
        elif isinstance(source, dict):
            sources.append(SourceOrigin.model_validate(source))

    compared_values = _get_value(item, "compared_values", []) or []

    for compared_value in compared_values:
        source = _get_value(compared_value, "source")

        if source is None:
            continue

        if isinstance(source, SourceOrigin):
            sources.append(source)
        elif isinstance(source, dict):
            sources.append(SourceOrigin.model_validate(source))

    # Deduplicate without changing the original source information.
    unique_sources: list[SourceOrigin] = []
    seen: set[str] = set()

    for source in sources:
        key = str(source.model_dump(mode="json"))
        if key not in seen:
            seen.add(key)
            unique_sources.append(source)

    return unique_sources


def _rule_matches(
    rule: VerificationRule,
    category: VerificationRuleCategory,
    trigger: VerificationTrigger,
    target_field: Optional[str] = None,
    target_discrepancy_category: Optional[str] = None,
) -> bool:
    """Check whether an enabled rule applies to a finding."""

    if not rule.enabled:
        return False

    if _enum_value(rule.category) != _enum_value(category):
        return False

    if _enum_value(rule.trigger) != _enum_value(trigger):
        return False

    configured_field = _get_value(rule, "target_field")
    if configured_field and configured_field != target_field:
        return False

    configured_category = _get_value(
        rule, "target_discrepancy_category"
    )
    if (
        configured_category
        and configured_category != target_discrepancy_category
    ):
        return False

    return True


def _build_recommendation(
    rule: VerificationRule,
    title: str,
    message: str,
    related_field: Optional[str] = None,
    related_category: Optional[str] = None,
    source_references: Optional[list[SourceOrigin]] = None,
) -> ReviewRecommendation:

    return ReviewRecommendation(
        recommendation_id=f"REC-{uuid4().hex[:12].upper()}",
        rule_id=rule.rule_id,
        action=rule.action,
        priority=rule.priority,
        title=title,
        message=message,
        related_field=related_field,
        related_category=related_category,
        source_references=source_references or [],
        requires_human_review=(
            _enum_value(rule.action)
            != VerificationAction.CONTINUE_VERIFICATION.value
        ),
    )


def _consistency_trigger(status: str) -> Optional[VerificationTrigger]:
    mapping = {
        ConsistencyStatus.INCONSISTENT.value:
            VerificationTrigger.CONSISTENCY_INCONSISTENT,
        ConsistencyStatus.NEEDS_REVIEW.value:
            VerificationTrigger.CONSISTENCY_NEEDS_REVIEW,
        ConsistencyStatus.NOT_ASSESSED.value:
            VerificationTrigger.CONSISTENCY_NOT_ASSESSED,
    }
    return mapping.get(status)


def _consistency_message(field_name: str, status: str) -> tuple[str, str]:
    field_label = field_name.replace("_", " ").title()

    if status == ConsistencyStatus.INCONSISTENT.value:
        return (
            f"Review {field_label} mismatch",
            f"The candidate's {field_label.lower()} information "
            "differs across submitted documents. A reviewer should "
            "inspect the available source documents.",
        )

    if status == ConsistencyStatus.NEEDS_REVIEW.value:
        return (
            f"Manually review {field_label}",
            f"The {field_label.lower()} comparison requires manual "
            "verification before the finding can be resolved.",
        )

    return (
        f"Obtain evidence for {field_label}",
        f"The {field_label.lower()} could not be adequately assessed. "
        "Request or inspect additional supporting evidence.",
    )


def _discrepancy_rule_target(
    category: str,
) -> tuple[VerificationRuleCategory, VerificationTrigger]:
    if category == DiscrepancyCategory.MISSING_DOCUMENT.value:
        return (
            VerificationRuleCategory.MISSING_DOCUMENT,
            VerificationTrigger.MISSING_DOCUMENT_DETECTED,
        )

    if category == DiscrepancyCategory.INSUFFICIENT_EVIDENCE.value:
        return (
            VerificationRuleCategory.INSUFFICIENT_EVIDENCE,
            VerificationTrigger.INSUFFICIENT_EVIDENCE_DETECTED,
        )

    return (
        VerificationRuleCategory.DISCREPANCY,
        VerificationTrigger.DISCREPANCY_DETECTED,
    )


def _discrepancy_message(
    category: str,
    discrepancy: Any,
) -> tuple[str, str]:
    field_name = _get_value(discrepancy, "field_name")
    explanation = _get_value(discrepancy, "explanation")

    if category == DiscrepancyCategory.MISSING_DOCUMENT.value:
        document_type = _get_value(discrepancy, "document_type")
        label = (document_type or "required document").replace("_", " ")
        return (
            f"Request missing {label}",
            explanation or (
                f"The required {label} was not identified among the "
                "submitted documents. Request it from the candidate."
            ),
        )

    if category == DiscrepancyCategory.INSUFFICIENT_EVIDENCE.value:
        return (
            "Request additional supporting evidence",
            explanation or (
                "The available documents do not provide sufficient "
                "evidence to verify this information."
            ),
        )

    label = (field_name or category).replace("_", " ").title()
    return (
        f"Review {label} discrepancy",
        explanation or (
            f"A {label.lower()} discrepancy was detected. "
            "A human reviewer should compare the source documents."
        ),
    )


def generate_review_recommendations(
    consistency_report: Optional[CandidateConsistencyReport] = None,
    discrepancy_result: Optional[DiscrepancyDetectionResult] = None,
    rule_set: Optional[VerificationRuleSet] = None,
) -> ReviewRecommendationResult:
    """
    Generate human review recommendations from consistency and
    discrepancy findings using the configured verification rules.

    This function does not reject candidates or make hiring decisions.
    """

    active_rule_set = rule_set or build_default_verification_rule_set()
    rules = active_rule_set.rules

    candidate_id = (
        _get_value(consistency_report, "candidate_id")
        if consistency_report is not None
        else None
    )
    candidate_name = (
        _get_value(consistency_report, "candidate_name")
        if consistency_report is not None
        else None
    )

    if discrepancy_result is not None:
        candidate_id = candidate_id or _get_value(
            discrepancy_result, "candidate_id"
        )
        candidate_name = candidate_name or _get_value(
            discrepancy_result, "candidate_name"
        )

    recommendations: list[ReviewRecommendation] = []

    # Evaluate consistency findings.
    if consistency_report is not None:
        field_results = _get_value(
            consistency_report, "field_results", []
        ) or []

        # CandidateConsistencyReport.field_results is keyed by field name.
        # Also accept list-based inputs for compatibility.
        if isinstance(field_results, dict):
            field_findings = list(field_results.items())
        else:
            field_findings = [
                (_get_value(finding, "field_name"), finding)
                for finding in field_results
            ]

        for field_name, finding in field_findings:
            status = _enum_value(_get_value(finding, "status"))

            trigger = _consistency_trigger(status)
            if trigger is None:
                continue

            for rule in rules:
                if not _rule_matches(
                    rule=rule,
                    category=VerificationRuleCategory.CONSISTENCY,
                    trigger=trigger,
                    target_field=field_name,
                ):
                    continue

                title, message = _consistency_message(
                    field_name or "field", status
                )

                recommendations.append(
                    _build_recommendation(
                        rule=rule,
                        title=title,
                        message=message,
                        related_field=field_name,
                        source_references=_extract_sources(finding),
                    )
                )

    # Evaluate discrepancy findings.
    if discrepancy_result is not None:
        discrepancies = _get_value(
            discrepancy_result, "discrepancies", []
        ) or []

        for discrepancy in discrepancies:
            category = _enum_value(
                _get_value(discrepancy, "category")
            )

            if category is None:
                continue

            rule_category, trigger = _discrepancy_rule_target(category)

            for rule in rules:
                if not _rule_matches(
                    rule=rule,
                    category=rule_category,
                    trigger=trigger,
                    target_discrepancy_category=category,
                ):
                    continue

                title, message = _discrepancy_message(
                    category, discrepancy
                )

                recommendations.append(
                    _build_recommendation(
                        rule=rule,
                        title=title,
                        message=message,
                        related_field=_get_value(
                            discrepancy, "field_name"
                        ),
                        related_category=category,
                        source_references=_extract_sources(discrepancy),
                    )
                )

    return ReviewRecommendationResult.from_recommendations(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        recommendations=recommendations,
    )
