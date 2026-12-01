
from .verification_rule_schemas import (
    VerificationAction,
    VerificationPriority,
    VerificationRule,
    VerificationRuleCategory,
    VerificationRuleSet,
    VerificationTrigger,
)


# ============================================================
# 1. AUTOMATIC CONSISTENCY CHECKS — TASK 3.9.2
# ============================================================

def _build_consistency_rules() -> list[VerificationRule]:
    field_definitions = [
        ("candidate_name", "Candidate Name Consistency"),
        ("degree", "Degree Consistency"),
        ("institution", "Institution Consistency"),
        ("graduation_year", "Graduation Year Consistency"),
        ("cgpa", "CGPA Consistency"),
    ]

    rules = []

    for index, (field_name, display_name) in enumerate(
        field_definitions,
        start=1,
    ):
        rules.append(
            VerificationRule(
                rule_id=f"VC{index:03d}",
                name=display_name,
                description=(
                    f"Check the {field_name} field across "
                    "available candidate documents."
                ),
                category=VerificationRuleCategory.CONSISTENCY,
                trigger=VerificationTrigger.CONSISTENCY_INCONSISTENT,
                action=VerificationAction.FLAG_FOR_REVIEW,
                priority=VerificationPriority.HIGH,
                target_field=field_name,
            )
        )

    return rules


# ============================================================
# 2. DISCREPANCY REVIEW RULES — TASK 3.9.3
# ============================================================

def _build_discrepancy_rules() -> list[VerificationRule]:
    definitions = [
        (
            "name_mismatch",
            "Candidate Name Discrepancy",
            VerificationPriority.HIGH,
        ),
        (
            "degree_mismatch",
            "Degree Discrepancy",
            VerificationPriority.HIGH,
        ),
        (
            "institution_mismatch",
            "Institution Discrepancy",
            VerificationPriority.HIGH,
        ),
        (
            "graduation_year_mismatch",
            "Graduation Year Discrepancy",
            VerificationPriority.MEDIUM,
        ),
        (
            "cgpa_mismatch",
            "CGPA Discrepancy",
            VerificationPriority.MEDIUM,
        ),
    ]

    rules = []

    for index, (category, display_name, priority) in enumerate(
        definitions,
        start=1,
    ):
        rules.append(
            VerificationRule(
                rule_id=f"VD{index:03d}",
                name=display_name,
                description=(
                    f"Handle detected {category.replace('_', ' ')} "
                    "as a verification finding."
                ),
                category=VerificationRuleCategory.DISCREPANCY,
                trigger=VerificationTrigger.DISCREPANCY_DETECTED,
                action=VerificationAction.FLAG_FOR_REVIEW,
                priority=priority,
                target_discrepancy_category=category,
            )
        )

    return rules


# ============================================================
# 3. MISSING DOCUMENT HANDLING — TASK 3.9.4
# ============================================================

def _build_missing_document_rules() -> list[VerificationRule]:
    return [
        VerificationRule(
            rule_id="VM001",
            name="Missing Required Document",
            description=(
                "Identify a required candidate document that "
                "has not been submitted."
            ),
            category=VerificationRuleCategory.MISSING_DOCUMENT,
            trigger=VerificationTrigger.MISSING_DOCUMENT_DETECTED,
            action=VerificationAction.REQUEST_DOCUMENT,
            priority=VerificationPriority.HIGH,
        ),
    ]


# ============================================================
# 4. INSUFFICIENT EVIDENCE HANDLING — TASK 3.9.5
# ============================================================

def _build_insufficient_evidence_rules() -> list[VerificationRule]:
    return [
        VerificationRule(
            rule_id="VE001",
            name="Consistency Evidence Unavailable",
            description=(
                "Record a consistency field that cannot be "
                "assessed because sufficient document values "
                "are unavailable."
            ),
            category=VerificationRuleCategory.CONSISTENCY,
            trigger=VerificationTrigger.CONSISTENCY_NOT_ASSESSED,
            action=VerificationAction.REQUEST_ADDITIONAL_EVIDENCE,
            priority=VerificationPriority.MEDIUM,
        ),
        VerificationRule(
            rule_id="VE002",
            name="Consistency Requires Review",
            description=(
                "Record a consistency field with ambiguous or "
                "conflicting values within the available evidence."
            ),
            category=VerificationRuleCategory.CONSISTENCY,
            trigger=VerificationTrigger.CONSISTENCY_NEEDS_REVIEW,
            action=VerificationAction.FLAG_FOR_REVIEW,
            priority=VerificationPriority.MEDIUM,
        ),
        VerificationRule(
            rule_id="VE003",
            name="Insufficient Evidence Finding",
            description=(
                "Handle a finding explicitly classified as "
                "insufficient evidence."
            ),
            category=VerificationRuleCategory.INSUFFICIENT_EVIDENCE,
            trigger=VerificationTrigger.INSUFFICIENT_EVIDENCE_DETECTED,
            action=VerificationAction.REQUEST_ADDITIONAL_EVIDENCE,
            priority=VerificationPriority.MEDIUM,
        ),
    ]


# ============================================================
# 5. BUILD DEFAULT VERIFICATION RULE SET
# ============================================================

def build_default_verification_rule_set() -> VerificationRuleSet:
    """
    Build and validate HireVerify AI's default verification policy.

    The returned rule set is configuration only. Rule execution
    and human review routing are implemented in later tasks.
    """

    rules = []

    rules.extend(_build_consistency_rules())
    rules.extend(_build_discrepancy_rules())
    rules.extend(_build_missing_document_rules())
    rules.extend(_build_insufficient_evidence_rules())

    return VerificationRuleSet(
        name="HireVerify Default Verification Rules",
        version="1.0.0",
        required_document_types=[
            "resume",
            "transcript",
            "certificate",
        ],
        rules=rules,
    )
