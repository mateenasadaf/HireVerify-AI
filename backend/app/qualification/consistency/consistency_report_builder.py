from typing import Optional

from .consistency_schemas import (
    CandidateConsistencyReport,
    ConsistencyReportSummary,
    ConsistencyStatus,
)

from .consistency_verifier import compare_candidate_documents


def _get_document_parts(document: Optional[dict]) -> tuple[dict, dict]:
    """Safely extract metadata and structured data."""

    if not isinstance(document, dict):
        return {}, {}

    metadata = document.get("metadata", {})
    data = document.get("data", document)

    if not isinstance(metadata, dict):
        metadata = {}

    if not isinstance(data, dict):
        data = {}

    return metadata, data


def _collect_candidate_identity(documents: dict) -> tuple[
    Optional[str],
    Optional[str],
    list[str],
]:
    """Collect candidate ID and name without silently resolving conflicts."""

    candidate_ids = set()
    candidate_names = []

    for document in documents.values():
        metadata, data = _get_document_parts(document)

        candidate_id = (
            metadata.get("candidate_id")
            or data.get("candidate_id")
        )

        if candidate_id is not None and str(candidate_id).strip():
            candidate_ids.add(str(candidate_id).strip())

        candidate_name = data.get("candidate_name")

        if candidate_name is not None and str(candidate_name).strip():
            candidate_names.append(str(candidate_name).strip())

    warnings = []

    if len(candidate_ids) > 1:
        warnings.append(
            "The supplied documents contain different candidate IDs. "
            "Candidate identity requires manual review."
        )

    candidate_id = (
        next(iter(candidate_ids))
        if len(candidate_ids) == 1
        else None
    )

    candidate_name = (
        candidate_names[0]
        if candidate_names
        else None
    )

    return candidate_id, candidate_name, warnings


def _build_summary(field_results: dict) -> ConsistencyReportSummary:
    """Calculate report counts from the field-level results."""

    counts = {
        status: sum(
            1
            for result in field_results.values()
            if result.status == status
        )
        for status in ConsistencyStatus
    }

    return ConsistencyReportSummary(
        total_fields=len(field_results),
        consistent_count=counts[ConsistencyStatus.CONSISTENT],
        inconsistent_count=counts[ConsistencyStatus.INCONSISTENT],
        not_assessed_count=counts[ConsistencyStatus.NOT_ASSESSED],
        needs_review_count=counts[ConsistencyStatus.NEEDS_REVIEW],
    )


def _determine_overall_status(field_results: dict) -> ConsistencyStatus:
    """Determine overall status using conservative precedence."""

    statuses = {
        result.status
        for result in field_results.values()
    }

    if ConsistencyStatus.INCONSISTENT in statuses:
        return ConsistencyStatus.INCONSISTENT

    if ConsistencyStatus.NEEDS_REVIEW in statuses:
        return ConsistencyStatus.NEEDS_REVIEW

    if ConsistencyStatus.NOT_ASSESSED in statuses:
        return ConsistencyStatus.NOT_ASSESSED

    return ConsistencyStatus.CONSISTENT


def generate_consistency_report(
    resume_document: Optional[dict] = None,
    transcript_document: Optional[dict] = None,
    certificate_document: Optional[dict] = None,
) -> CandidateConsistencyReport:
    """
    Generate a complete candidate-level consistency report.

    Uses the existing field comparison logic and preserves
    all compared values, source references, explanations,
    and warnings.
    """

    documents = {
        "resume": resume_document,
        "transcript": transcript_document,
        "certificate": certificate_document,
    }

    supplied_documents = {
        document_type: document
        for document_type, document in documents.items()
        if document is not None
    }

    field_results = compare_candidate_documents(
        resume_document=resume_document,
        transcript_document=transcript_document,
        certificate_document=certificate_document,
    )

    candidate_id, candidate_name, identity_warnings = (
        _collect_candidate_identity(supplied_documents)
    )

    report_warnings = list(identity_warnings)

    for result in field_results.values():
        report_warnings.extend(result.warnings)

    # Remove duplicate warnings while preserving their order.
    report_warnings = list(dict.fromkeys(report_warnings))

    return CandidateConsistencyReport(
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        field_results=field_results,
        summary=_build_summary(field_results),
        overall_status=_determine_overall_status(field_results),
        warnings=report_warnings,
    )