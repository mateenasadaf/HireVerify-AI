"""LangGraph document verification agent for HireVerify AI.

Reuses the existing Phase 3.7 consistency verifier, Phase 3.8 discrepancy
detector, and Phase 3.9 rule-based review recommender. This node records
verification findings; it never makes hiring decisions.
"""

from __future__ import annotations

from typing import Any

from backend.app.agents.state import HireVerifyState
from backend.app.agents.state_updates import (
    make_workflow_error,
    make_workflow_event,
    merge_state_section,
    require_human_review,
    update_workflow_metadata,
)
from backend.app.qualification.consistency.consistency_report_builder import (
    generate_consistency_report,
)
from backend.app.qualification.consistency.discrepancy_detector import (
    detect_candidate_discrepancies,
)
from backend.app.qualification.verification.default_verification_rules import (
    build_default_verification_rule_set,
)
from backend.app.qualification.verification.review_recommender import (
    generate_review_recommendations,
)
from backend.app.qualification.verification.verification_rule_schemas import (
    VerificationRuleSet,
)
from backend.app.qualification.qualification_schemas import SourceOrigin


NODE_NAME = "document_verification_agent"
SUPPORTED_DOCUMENT_TYPES = {"resume", "transcript", "certificate"}


def _to_plain_dict(value: Any) -> dict[str, Any]:
    """Convert a Pydantic extraction or dictionary to plain Python data."""

    if isinstance(value, dict):
        return dict(value)

    if hasattr(value, "model_dump"):
        result = value.model_dump(mode="python")
        return result if isinstance(result, dict) else {}

    if hasattr(value, "dict"):
        result = value.dict()
        return result if isinstance(result, dict) else {}

    return {}


def _document_key(document: dict[str, Any], index: int) -> str:
    """Use the same stable document identifier precedence as extraction."""

    return str(
        document.get("document_id")
        or document.get("file_name")
        or document.get("file_path")
        or f"document_{index + 1}"
    )


def _prepare_document(
    extraction: Any,
    declaration: dict[str, Any],
    candidate_id: str,
) -> dict[str, Any]:
    """Build the metadata/data envelope expected by Phase 3 verification."""

    raw = _to_plain_dict(extraction)
    if not raw:
        raise ValueError("A document extraction could not be converted to a dictionary.")

    declaration_metadata = declaration.get("metadata", {})
    if not isinstance(declaration_metadata, dict):
        declaration_metadata = {}

    extraction_metadata = raw.get("metadata", {})
    if not isinstance(extraction_metadata, dict):
        extraction_metadata = {}

    metadata = {**declaration_metadata, **extraction_metadata}
    raw_data = raw.get("data")
    if isinstance(raw_data, dict):
        data = dict(raw_data)
    else:
        data = {key: value for key, value in raw.items() if key != "metadata"}

    metadata.setdefault("candidate_id", candidate_id)
    source_file = declaration.get("file_name") or declaration.get("file_path")
    if source_file:
        metadata.setdefault("source_file", str(source_file))

    return {"metadata": metadata, "data": data}


def _resolve_documents(
    state: HireVerifyState,
) -> tuple[
    dict[str, dict[str, Any]],
    list[str],
    list[str],
    dict[str, Any],
]:
    """Resolve extracted documents and their page-level evidence reports."""

    candidate_state = state.get("candidate") or {}
    extraction_state = state.get("extraction") or {}
    candidate_id = candidate_state.get("candidate_id")

    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate.candidate_id is required for document verification.")

    extractions = extraction_state.get("document_extractions") or {}
    if not isinstance(extractions, dict):
        raise TypeError("extraction.document_extractions must be a dictionary.")

    evidence_reports = extraction_state.get("evidence_reports") or {}
    if not isinstance(evidence_reports, dict):
        raise TypeError("extraction.evidence_reports must be a dictionary.")

    declarations = candidate_state.get("documents") or []
    if not isinstance(declarations, list):
        raise TypeError("candidate.documents must be a list.")

    resolved: dict[str, dict[str, Any]] = {}
    evidence_by_type: dict[str, Any] = {}
    declared_types: list[str] = []
    warnings: list[str] = []

    for index, declaration in enumerate(declarations):
        if not isinstance(declaration, dict):
            warnings.append(f"Document declaration at index {index} is not a dictionary.")
            continue

        document_type = str(declaration.get("document_type") or "").strip().casefold()
        if document_type not in SUPPORTED_DOCUMENT_TYPES:
            continue

        if document_type not in declared_types:
            declared_types.append(document_type)

        document_id = _document_key(declaration, index)
        extraction = extractions.get(document_id)
        if extraction is None:
            warnings.append(
                f"No successful extraction is available for the declared "
                f"{document_type} document '{document_id}'."
            )
            continue

        prepared = _prepare_document(extraction, declaration, candidate_id)
        if document_type in resolved:
            warnings.append(
                f"Multiple extracted {document_type} documents were supplied; "
                "the first declared extraction was used for cross-document checks."
            )
            continue

        resolved[document_type] = prepared
        evidence_report = evidence_reports.get(document_id)
        if evidence_report is not None:
            evidence_by_type[document_type] = evidence_report
        else:
            warnings.append(
                f"No page-level evidence report is available for the "
                f"{document_type}; source references will use extraction metadata only."
            )

    # Support states where extraction metadata is the only source of document type.
    if not declarations:
        for document_id, extraction in extractions.items():
            raw = _to_plain_dict(extraction)
            metadata = raw.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            document_type = str(metadata.get("document_type") or "").strip().casefold()
            if document_type not in SUPPORTED_DOCUMENT_TYPES:
                continue
            declaration = {
                "document_id": document_id,
                "document_type": document_type,
                "metadata": metadata,
            }
            resolved.setdefault(
                document_type,
                _prepare_document(extraction, declaration, candidate_id),
            )
            evidence_report = evidence_reports.get(document_id)
            if evidence_report is not None:
                evidence_by_type.setdefault(document_type, evidence_report)
            else:
                warnings.append(
                    f"No page-level evidence report is available for the "
                    f"{document_type}; source references will use extraction metadata only."
                )
            if document_type not in declared_types:
                declared_types.append(document_type)

    # An empty submission is still a verifiable workflow condition:
    # the downstream discrepancy detector will flag all required documents
    # as missing and the consistency checker will report unassessed fields.

    for document_type in sorted(SUPPORTED_DOCUMENT_TYPES):
        if document_type not in resolved:
            warnings.append(
                f"No successfully extracted {document_type} is available "
                "for cross-document consistency checks."
            )

    return (
        resolved,
        declared_types,
        list(dict.fromkeys(warnings)),
        evidence_by_type,
    )


def _value_from_object(value: Any, key: str, default: Any = None) -> Any:
    """Read a field from a Pydantic model or mapping."""
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _normalized_field_path(value: Any) -> str:
    """Normalize verifier and evidence field paths to the same format."""
    path = str(value or "").strip()
    if path.startswith("data."):
        path = path[5:]
    return path.casefold()


def _normalized_value(value: Any) -> str:
    """Conservative value normalization for evidence-record matching."""
    return " ".join(str(value if value is not None else "").casefold().split())


def _attach_evidence_sources(
    consistency_report: Any,
    evidence_by_type: dict[str, Any],
) -> Any:
    """Attach page-level evidence references to compared field values.

    Phase 3 consistency comparisons remain authoritative. This helper only
    enriches their existing SourceOrigin records using the page-level evidence
    reports already generated by the extraction agent.
    """
    if not evidence_by_type:
        return consistency_report

    evidence_index: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    report_source_files: dict[str, str] = {}

    for document_type, report_value in evidence_by_type.items():
        report = _to_plain_dict(report_value)
        report_source_file = report.get("source_file")
        if report_source_file:
            report_source_files[document_type] = str(report_source_file)

        records = report.get("records") or []
        for record in records:
            field_name = _value_from_object(record, "field_name")
            field_value = _value_from_object(record, "value")
            references = _value_from_object(record, "evidence", []) or []
            key = (
                document_type,
                _normalized_field_path(field_name),
                _normalized_value(field_value),
            )
            evidence_index.setdefault(key, []).extend(
                _to_plain_dict(reference)
                for reference in references
            )

    field_results = _value_from_object(consistency_report, "field_results", {}) or {}
    for field_result in field_results.values() if isinstance(field_results, dict) else []:
        compared_values = _value_from_object(field_result, "compared_values", []) or []
        for compared_index, compared_value in enumerate(compared_values):
            document_type = str(
                _value_from_object(compared_value, "document_type", "") or ""
            ).casefold()
            value = _value_from_object(compared_value, "value")
            source = _value_from_object(compared_value, "source")
            field_path = _value_from_object(source, "field_path", "")
            key = (
                document_type,
                _normalized_field_path(field_path),
                _normalized_value(value),
            )
            references = evidence_index.get(key) or []
            if not references:
                continue

            # The consistency schema currently carries one SourceOrigin per
            # ComparedValue. Use the first deterministic page reference while
            # preserving the source text and file from the evidence generator.
            reference = references[0]
            source_file = (
                reference.get("source_file")
                or report_source_files.get(document_type)
                or _value_from_object(source, "source_file")
            )
            page_number = reference.get("page_number")
            source_text = reference.get("source_text")
            enriched_source = SourceOrigin(
                document_type=document_type,
                field_path=str(field_path or "data." + key[1]),
                source_file=source_file,
                page_number=page_number,
                source_text=source_text or _value_from_object(source, "source_text"),
            )

            if hasattr(compared_value, "model_copy"):
                replacement = compared_value.model_copy(
                    update={"source": enriched_source}
                )
                # Pydantic models are mutable; replace in the containing list.
                compared_values[compared_index] = replacement
            elif isinstance(compared_value, dict):
                compared_value["source"] = enriched_source

    return consistency_report


def _unique_warnings(*groups: Any) -> list[str]:
    """Flatten warning groups and preserve first-seen order."""

    result: list[str] = []
    for group in groups:
        if not group:
            continue
        if isinstance(group, str):
            values = [group]
        else:
            try:
                values = list(group)
            except TypeError:
                values = [str(group)]
        for value in values:
            if value is not None and str(value).strip():
                text = str(value).strip()
                if text not in result:
                    result.append(text)
    return result


def _combine_updates(*updates: dict[str, Any]) -> dict[str, Any]:
    combined: dict[str, Any] = {}
    for update in updates:
        for key, value in update.items():
            if key in {"events", "errors"}:
                combined.setdefault(key, [])
                combined[key].extend(value)
            elif key in combined and isinstance(value, dict):
                combined[key] = {**combined[key], **value}
            else:
                combined[key] = value
    return combined


def _failure_update(
    state: HireVerifyState,
    error: Exception,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Keep failure explicit and route the case to human review."""

    warning_list = _unique_warnings(
        (state.get("verification") or {}).get("warnings"),
        (state.get("discrepancies") or {}).get("warnings"),
        warnings,
        [str(error)],
    )
    verification_update = merge_state_section(
        state,
        "verification",
        {
            "status": "failed",
            "consistency_report": None,
            "review_recommendations": None,
            "warnings": warning_list,
        },
    )
    discrepancy_update = merge_state_section(
        state,
        "discrepancies",
        {
            "status": "failed",
            "discrepancy_result": None,
            "warnings": warning_list,
        },
    )
    review_state = {
        **state,
        "workflow": {
            **(state.get("workflow") or {}),
            "current_node": NODE_NAME,
        },
    }
    review_update = require_human_review(
        review_state,
        reason=(
            "Document verification could not be completed. "
            "Human review is required."
        ),
    )
    event_update = make_workflow_event(
        node=NODE_NAME,
        event_type="document_verification_failed",
        message="Document verification failed.",
        details={"error": str(error)},
    )
    error_update = make_workflow_error(
        node=NODE_NAME,
        error=error,
        recoverable=True,
    )
    return _combine_updates(
        verification_update,
        discrepancy_update,
        review_update,
        event_update,
        error_update,
    )


def document_verification_agent(
    state: HireVerifyState,
    *,
    rule_set: VerificationRuleSet | None = None,
) -> dict[str, Any]:
    """Execute cross-document verification and review recommendation generation.

    The returned mapping is a partial LangGraph state update. Existing Phase 3
    business logic remains the source of truth for comparisons, discrepancy
    classification, and review actions.
    """

    warnings: list[str] = []

    try:
        candidate_state = state.get("candidate") or {}
        candidate_id = candidate_state.get("candidate_id")
        if not candidate_id:
            raise ValueError("candidate.candidate_id is required.")

        updates = update_workflow_metadata(state, current_node=NODE_NAME)
        started_event = make_workflow_event(
            node=NODE_NAME,
            event_type="started",
            message="Document verification agent started.",
            details={"candidate_id": candidate_id},
        )

        (
            candidate_documents,
            submitted_document_types,
            document_warnings,
            evidence_by_type,
        ) = _resolve_documents(state)
        warnings.extend(document_warnings)
        warnings.extend(
            (state.get("extraction") or {}).get("warnings") or []
        )

        consistency_report = generate_consistency_report(
            resume_document=candidate_documents.get("resume"),
            transcript_document=candidate_documents.get("transcript"),
            certificate_document=candidate_documents.get("certificate"),
        )

        # The existing report builder derives identity from source metadata.
        # Preserve the authoritative workflow candidate ID when documents
        # do not contain one; never infer or overwrite conflicting source IDs.
        if consistency_report.candidate_id is None:
            consistency_report = consistency_report.model_copy(
                update={"candidate_id": str(candidate_id)}
            )

        consistency_report = _attach_evidence_sources(
            consistency_report,
            evidence_by_type,
        )

        active_rule_set = rule_set or build_default_verification_rule_set()
        discrepancy_result = detect_candidate_discrepancies(
            consistency_report=consistency_report,
            submitted_document_types=submitted_document_types,
            required_document_types=tuple(active_rule_set.required_document_types),
        )

        review_recommendations = generate_review_recommendations(
            consistency_report=consistency_report,
            discrepancy_result=discrepancy_result,
            rule_set=active_rule_set,
        )

        warnings = _unique_warnings(
            warnings,
            consistency_report.warnings,
            discrepancy_result.warnings,
        )

        review_required = bool(
            review_recommendations.review_required
            or discrepancy_result.total_discrepancies
        )

        verification_update = merge_state_section(
            state,
            "verification",
            {
                "consistency_report": consistency_report,
                "review_recommendations": review_recommendations,
                "status": "completed",
                "warnings": warnings,
            },
        )
        discrepancy_update = merge_state_section(
            state,
            "discrepancies",
            {
                "discrepancy_result": discrepancy_result,
                "status": "completed",
                "warnings": warnings,
            },
        )

        completion_event = make_workflow_event(
            node=NODE_NAME,
            event_type="document_verification_completed",
            message="Cross-document verification and discrepancy analysis completed.",
            details={
                "candidate_id": candidate_id,
                "documents_verified": sorted(candidate_documents),
                "consistency_status": consistency_report.overall_status.value,
                "total_discrepancies": discrepancy_result.total_discrepancies,
                "total_recommendations": review_recommendations.total_recommendations,
                "human_review_required": review_required,
            },
        )

        if review_required:
            review_state = {
                **state,
                "workflow": {
                    **(state.get("workflow") or {}),
                    "current_node": NODE_NAME,
                },
            }
            review_update = require_human_review(
                review_state,
                reason=(
                    "Document verification identified discrepancies, "
                    "insufficient evidence, or review recommendations."
                ),
            )
        else:
            review_update = {}

        return _combine_updates(
            updates,
            started_event,
            verification_update,
            discrepancy_update,
            completion_event,
            review_update,
        )

    except Exception as error:
        return _failure_update(state, error, warnings)
