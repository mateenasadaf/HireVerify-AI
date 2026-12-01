
from typing import Any, Optional

from .consistency_schemas import ConsistencyStatus
from .discrepancy_schemas import (
    DiscrepancyCategory,
    DiscrepancyRecord,
    DiscrepancyDetectionResult,
    DiscrepancySeverity,
    ReviewPriority,
)
from ..qualification_schemas import SourceOrigin


# Candidate documents expected by the current HireVerify dataset.
DEFAULT_REQUIRED_DOCUMENT_TYPES = (
    "resume",
    "transcript",
    "certificate",
)


# Maps Phase 3.7 comparison fields to Phase 3.8 discrepancy categories.
FIELD_CATEGORY_MAPPING = {
    "candidate_name": DiscrepancyCategory.NAME_MISMATCH,
    "degree": DiscrepancyCategory.DEGREE_MISMATCH,
    "institution": DiscrepancyCategory.INSTITUTION_MISMATCH,
    "graduation_year": DiscrepancyCategory.GRADUATION_YEAR_MISMATCH,
    "cgpa": DiscrepancyCategory.CGPA_MISMATCH,
}
DISCREPANCY_CLASSIFICATION = {
    DiscrepancyCategory.NAME_MISMATCH: {
        "severity": DiscrepancySeverity.HIGH,
        "review_priority": ReviewPriority.HIGH,
    },
    DiscrepancyCategory.DEGREE_MISMATCH: {
        "severity": DiscrepancySeverity.HIGH,
        "review_priority": ReviewPriority.HIGH,
    },
    DiscrepancyCategory.INSTITUTION_MISMATCH: {
        "severity": DiscrepancySeverity.HIGH,
        "review_priority": ReviewPriority.HIGH,
    },
    DiscrepancyCategory.GRADUATION_YEAR_MISMATCH: {
        "severity": DiscrepancySeverity.MEDIUM,
        "review_priority": ReviewPriority.MEDIUM,
    },
    DiscrepancyCategory.CGPA_MISMATCH: {
        "severity": DiscrepancySeverity.MEDIUM,
        "review_priority": ReviewPriority.MEDIUM,
    },
    DiscrepancyCategory.MISSING_DOCUMENT: {
        "severity": DiscrepancySeverity.MEDIUM,
        "review_priority": ReviewPriority.HIGH,
    },
    DiscrepancyCategory.INSUFFICIENT_EVIDENCE: {
        "severity": DiscrepancySeverity.LOW,
        "review_priority": ReviewPriority.MEDIUM,
    },
}
def _get_discrepancy_classification(category: DiscrepancyCategory) -> dict:
    return DISCREPANCY_CLASSIFICATION[category]


def _get_value(source: Any, field_name: str, default=None):
    """Read a value from either a Pydantic model or a dictionary."""

    if isinstance(source, dict):
        return source.get(field_name, default)

    return getattr(source, field_name, default)


def _extract_source_references(compared_values: list[Any]) -> list[SourceOrigin]:
    """
    Extract existing SourceOrigin references from compared values.
    Does not invent filenames, page numbers, source text, or field paths.
    """

    source_references = []

    for compared_value in compared_values:
        source = _get_value(compared_value, "source")

        if source is None:
            continue

        if isinstance(source, SourceOrigin):
            source_references.append(source)
        elif isinstance(source, dict):
            source_references.append(SourceOrigin.model_validate(source))

    return source_references


def _status_value(status: Any) -> Optional[str]:
    """Return a consistency status as its string value."""

    if status is None:
        return None

    return getattr(status, "value", status)


def _normalize_document_types(
    document_types: Optional[list[str]],
) -> set[str]:
    """Normalize submitted document type names."""

    if document_types is None:
        return set()

    return {
        str(document_type).strip().casefold()
        for document_type in document_types
        if document_type is not None and str(document_type).strip()
    }


def _build_mismatch_discrepancy(
    field_name: str,
    field_result: Any,
) -> DiscrepancyRecord:
    """Convert an inconsistent field result into a typed discrepancy."""

    category = FIELD_CATEGORY_MAPPING[field_name]

    compared_values = _get_value(
        field_result,
        "compared_values",
        [],
    ) or []

    source_references = _extract_source_references(compared_values)

    explanation = _get_value(
        field_result,
        "explanation",
        "",
    )

    warnings = _get_value(
        field_result,
        "warnings",
        [],
    ) or []

    classification = _get_discrepancy_classification(category)

    return DiscrepancyRecord(
        category=category,
        severity=classification["severity"],
        review_priority=classification["review_priority"],
        field_name=field_name,
        compared_values=compared_values,
        source_references=source_references,
        explanation=(
            explanation
            or f"Conflicting values were detected for {field_name}."
        ),
        warnings=list(warnings),
    )


def _build_insufficient_evidence_discrepancy(
    field_name: str,
    field_result: Any,
) -> DiscrepancyRecord:
    """Convert an unassessed or review-required field into a discrepancy."""

    compared_values = _get_value(
        field_result,
        "compared_values",
        [],
    ) or []

    source_references = _extract_source_references(compared_values)

    explanation = _get_value(
        field_result,
        "explanation",
        "",
    )

    warnings = _get_value(
        field_result,
        "warnings",
        [],
    ) or []

    if not explanation:
        explanation = (
            f"Insufficient evidence is available to verify {field_name}."
        )

    category = DiscrepancyCategory.INSUFFICIENT_EVIDENCE
    classification = _get_discrepancy_classification(category)

    return DiscrepancyRecord(
        category=category,
        severity=classification["severity"],
        review_priority=classification["review_priority"],
        field_name=field_name,
        compared_values=compared_values,
        source_references=source_references,
        explanation=explanation,
        warnings=list(warnings),
    )


def _detect_field_discrepancies(
    field_results: list[Any],
) -> list[DiscrepancyRecord]:
    """
    Classify existing consistency results.

    This function does not perform document comparisons.
    It reuses the outcomes produced by Phase 3.7.
    """

    discrepancies = []

    # CandidateConsistencyReport.field_results is a dictionary keyed by
    # field name. Accept that canonical shape as well as a list of records
    # for backward compatibility with callers using an earlier structure.
    if isinstance(field_results, dict):
        field_items = list(field_results.items())
    else:
        field_items = [
            (_get_value(item, "field_name"), item)
            for item in field_results
        ]

    for field_name, field_result in field_items:
        if field_name not in FIELD_CATEGORY_MAPPING:
            continue

        status = _status_value(
            _get_value(field_result, "status")
        )

        if status == ConsistencyStatus.INCONSISTENT.value:
            discrepancies.append(
                _build_mismatch_discrepancy(
                    field_name,
                    field_result,
                )
            )

        elif status in {
            ConsistencyStatus.NOT_ASSESSED.value,
            ConsistencyStatus.NEEDS_REVIEW.value,
        }:
            discrepancies.append(
                _build_insufficient_evidence_discrepancy(
                    field_name,
                    field_result,
                )
            )

    return discrepancies


def _detect_missing_documents(
    submitted_document_types: set[str],
    required_document_types: tuple[str, ...],
) -> list[DiscrepancyRecord]:
    """Identify required candidate documents that were not submitted."""

    discrepancies = []
    category = DiscrepancyCategory.MISSING_DOCUMENT
    classification = _get_discrepancy_classification(category)

    for document_type in required_document_types:
        normalized_type = document_type.strip().casefold()

        if normalized_type in submitted_document_types:
            continue

        discrepancies.append(
            DiscrepancyRecord(
                category=category,
                severity=classification["severity"],
                review_priority=classification["review_priority"],
                document_type=normalized_type,
                explanation=(
                    f"The required {normalized_type} document "
                    "was not submitted."
                ),
                warnings=[
                    "Document-level absence was supplied explicitly "
                    "to the discrepancy detector."
                ],
            )
        )

    return discrepancies


def detect_candidate_discrepancies(
    consistency_report: Any,
    submitted_document_types: list[str],
    required_document_types: tuple[str, ...] = (
        DEFAULT_REQUIRED_DOCUMENT_TYPES
    ),
) -> DiscrepancyDetectionResult:
    """
    Detect and classify candidate document discrepancies.

    Args:
        consistency_report:
            CandidateConsistencyReport generated by Phase 3.7.

        submitted_document_types:
            Document types actually submitted for this candidate.
            Example: ["resume", "transcript", "certificate"].

        required_document_types:
            Document types expected for this verification workflow.
            Defaults to the current HireVerify candidate dataset.

    Returns:
        DiscrepancyDetectionResult containing classified discrepancies.

    Important:
        This function does not make hiring decisions.
        All detected issues are verification findings for review.
    """

    if consistency_report is None:
        raise ValueError("consistency_report cannot be None.")

    if not isinstance(submitted_document_types, (list, tuple, set)):
        raise TypeError(
            "submitted_document_types must be a list, tuple or set."
        )

    if not isinstance(required_document_types, (list, tuple)):
        raise TypeError(
            "required_document_types must be a list or tuple."
        )

    if not required_document_types:
        raise ValueError(
            "required_document_types cannot be empty."
        )

    submitted_types = _normalize_document_types(
        list(submitted_document_types)
    )

    field_results = _get_value(
        consistency_report,
        "field_results",
        [],
    )

    if field_results is None:
        field_results = []

    discrepancies = _detect_field_discrepancies(
        field_results
    )

    discrepancies.extend(
        _detect_missing_documents(
            submitted_document_types=submitted_types,
            required_document_types=tuple(required_document_types),
        )
    )

    mismatch_categories = {
        DiscrepancyCategory.NAME_MISMATCH.value,
        DiscrepancyCategory.DEGREE_MISMATCH.value,
        DiscrepancyCategory.INSTITUTION_MISMATCH.value,
        DiscrepancyCategory.GRADUATION_YEAR_MISMATCH.value,
        DiscrepancyCategory.CGPA_MISMATCH.value,
    }

    mismatch_count = sum(
        item.category in mismatch_categories
        for item in discrepancies
    )

    missing_document_count = sum(
        item.category == DiscrepancyCategory.MISSING_DOCUMENT.value
        for item in discrepancies
    )

    insufficient_evidence_count = sum(
        item.category == DiscrepancyCategory.INSUFFICIENT_EVIDENCE.value
        for item in discrepancies
    )

    return DiscrepancyDetectionResult(
        candidate_id=_get_value(
            consistency_report,
            "candidate_id",
        ),
        candidate_name=_get_value(
            consistency_report,
            "candidate_name",
        ),
        discrepancies=discrepancies,
        total_discrepancies=len(discrepancies),
        mismatch_count=mismatch_count,
        missing_document_count=missing_document_count,
        insufficient_evidence_count=insufficient_evidence_count,
        warnings=list(
            _get_value(consistency_report, "warnings", []) or []
        ),
    )
