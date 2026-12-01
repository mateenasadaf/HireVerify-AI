from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ============================================================
# 1. VERIFICATION RULE CATEGORIES
# ============================================================

class VerificationRuleCategory(str, Enum):
    CONSISTENCY = "consistency"
    DISCREPANCY = "discrepancy"
    MISSING_DOCUMENT = "missing_document"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


# ============================================================
# 2. RULE TRIGGERS
# ============================================================

class VerificationTrigger(str, Enum):
    CONSISTENCY_INCONSISTENT = "consistency_inconsistent"
    CONSISTENCY_NEEDS_REVIEW = "consistency_needs_review"
    CONSISTENCY_NOT_ASSESSED = "consistency_not_assessed"
    DISCREPANCY_DETECTED = "discrepancy_detected"
    HIGH_SEVERITY_DISCREPANCY = "high_severity_discrepancy"
    MEDIUM_SEVERITY_DISCREPANCY = "medium_severity_discrepancy"
    MISSING_DOCUMENT_DETECTED = "missing_document_detected"
    INSUFFICIENT_EVIDENCE_DETECTED = "insufficient_evidence_detected"


# ============================================================
# 3. ALLOWED RULE ACTIONS
# ============================================================

class VerificationAction(str, Enum):
    CONTINUE_VERIFICATION = "continue_verification"
    FLAG_FOR_REVIEW = "flag_for_review"
    REQUEST_DOCUMENT = "request_document"
    REQUEST_ADDITIONAL_EVIDENCE = "request_additional_evidence"
    RECORD_FINDING = "record_finding"


# ============================================================
# 4. REVIEW PRIORITY
# ============================================================

class VerificationPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


PROHIBITED_VERIFICATION_ACTIONS = {
    "reject",
    "reject_candidate",
    "auto_reject",
    "automatically_reject",
    "disqualify",
    "permanently_reject",
}


# ============================================================
# 5. SUPPORTED FIELD AND DOCUMENT TYPES
# ============================================================

SUPPORTED_CONSISTENCY_FIELDS = {
    "candidate_name",
    "degree",
    "institution",
    "graduation_year",
    "cgpa",
}

SUPPORTED_DOCUMENT_TYPES = {
    "resume",
    "transcript",
    "certificate",
}

SUPPORTED_DISCREPANCY_CATEGORIES = {
    "name_mismatch",
    "degree_mismatch",
    "institution_mismatch",
    "graduation_year_mismatch",
    "cgpa_mismatch",
    "missing_document",
    "insufficient_evidence",
}


# ============================================================
# 6. CATEGORY-TRIGGER VALIDATION
# ============================================================

CATEGORY_ALLOWED_TRIGGERS = {
    VerificationRuleCategory.CONSISTENCY: {
        VerificationTrigger.CONSISTENCY_INCONSISTENT,
        VerificationTrigger.CONSISTENCY_NEEDS_REVIEW,
        VerificationTrigger.CONSISTENCY_NOT_ASSESSED,
    },
    VerificationRuleCategory.DISCREPANCY: {
        VerificationTrigger.DISCREPANCY_DETECTED,
        VerificationTrigger.HIGH_SEVERITY_DISCREPANCY,
        VerificationTrigger.MEDIUM_SEVERITY_DISCREPANCY,
    },
    VerificationRuleCategory.MISSING_DOCUMENT: {
        VerificationTrigger.MISSING_DOCUMENT_DETECTED,
    },
    VerificationRuleCategory.INSUFFICIENT_EVIDENCE: {
        VerificationTrigger.INSUFFICIENT_EVIDENCE_DETECTED,
    },
}


# ============================================================
# 7. INDIVIDUAL VERIFICATION RULE
# ============================================================

class VerificationRule(BaseModel):
    """
    Defines one configurable verification rule.

    A rule describes a condition and a recommended action.
    It does not make a final hiring decision.
    """

    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True,
        extra="forbid",
    )

    rule_id: str = Field(
        ...,
        min_length=1,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    name: str = Field(
        ...,
        min_length=1,
    )
    description: str = Field(
        ...,
        min_length=1,
    )
    category: VerificationRuleCategory
    trigger: VerificationTrigger
    action: VerificationAction
    priority: VerificationPriority = VerificationPriority.MEDIUM
    enabled: bool = True

    # Optional selector for field-specific consistency rules.
    target_field: Optional[str] = None

    # Optional selector for discrepancy-specific rules.
    target_discrepancy_category: Optional[str] = None

    @field_validator("action", mode="before")
    @classmethod
    def prevent_rejection_actions(cls, value):
        action = str(getattr(value, "value", value)).strip().lower()
        if action in PROHIBITED_VERIFICATION_ACTIONS:
            raise ValueError(
                "Automatic candidate rejection is not permitted. "
                "Use a human review or evidence-request action instead."
            )
        return value

    @model_validator(mode="after")
    def validate_rule_configuration(self):
        category = VerificationRuleCategory(self.category)
        trigger = VerificationTrigger(self.trigger)

        allowed_triggers = CATEGORY_ALLOWED_TRIGGERS[category]

        if trigger not in allowed_triggers:
            raise ValueError(
                f"Trigger '{trigger.value}' is not valid "
                f"for category '{category.value}'."
            )

        if self.target_field is not None:
            if category != VerificationRuleCategory.CONSISTENCY:
                raise ValueError(
                    "target_field can only be used with "
                    "consistency rules."
                )

            if self.target_field not in SUPPORTED_CONSISTENCY_FIELDS:
                raise ValueError(
                    f"Unsupported consistency field: "
                    f"{self.target_field}"
                )

        if self.target_discrepancy_category is not None:
            if category != VerificationRuleCategory.DISCREPANCY:
                raise ValueError(
                    "target_discrepancy_category can only be used "
                    "with discrepancy rules."
                )

            if (
                self.target_discrepancy_category
                not in SUPPORTED_DISCREPANCY_CATEGORIES
            ):
                raise ValueError(
                    "Unsupported discrepancy category: "
                    f"{self.target_discrepancy_category}"
                )

        return self


# ============================================================
# 8. VERIFICATION RULE SET
# ============================================================

class VerificationRuleSet(BaseModel):
    """
    Collection of configurable verification rules.

    Required document types and rules can be configured
    independently of the future rule execution engine.
    """

    model_config = ConfigDict(
        use_enum_values=True,
        validate_assignment=True,
        extra="forbid",
    )

    name: str = Field(
        default="Default Verification Rules",
        min_length=1,
    )
    version: str = Field(
        default="1.0.0",
        min_length=1,
    )
    required_document_types: List[str] = Field(
        default_factory=lambda: [
            "resume",
            "transcript",
            "certificate",
        ],
    )
    rules: List[VerificationRule] = Field(
        default_factory=list,
    )

    @model_validator(mode="after")
    def validate_rule_set(self):
        rule_ids = [
            rule.rule_id
            for rule in self.rules
        ]

        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError(
                "Every verification rule must have a unique rule_id."
            )

        normalized_document_types = [
            document_type.strip().casefold()
            for document_type in self.required_document_types
        ]

        if len(normalized_document_types) != len(
            set(normalized_document_types)
        ):
            raise ValueError(
                "Required document types must be unique."
            )

        unsupported = (
            set(normalized_document_types)
            - SUPPORTED_DOCUMENT_TYPES
        )

        if unsupported:
            raise ValueError(
                "Unsupported required document types: "
                f"{sorted(unsupported)}"
            )

        return self
