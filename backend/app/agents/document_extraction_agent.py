
"""LangGraph document extraction agent for HireVerify AI.

Connects the existing document classifier, structured extractor,
and evidence generator to the shared HireVerify graph state.
"""

from pathlib import Path
from typing import Any

from backend.app.agents.state import HireVerifyState
from backend.app.agents.state_updates import (
    make_workflow_error,
    make_workflow_event,
    merge_state_section,
    require_human_review,
    update_workflow_metadata,
)

from backend.app.extraction.schemas import SCHEMA_BY_TYPE
from backend.app.extraction.structured_extractor import (
    StructuredDocumentExtractor,
    INGESTION_DIR,
    DOCUMENT_TYPES,
)
from backend.app.extraction.evidence_generator import EvidenceGenerator

from backend.app.ingestion.document_classifier import (
    MINIMUM_SCORE,
    DocumentClassifier,
    load_extracted_text,
)


NODE_NAME = "document_extraction_agent"


def _declared_type_is_uncontradicted(
    classification: dict[str, Any],
    declared_type: str,
    document_text: str,
) -> bool:
    """Decide whether an UNCERTAIN classification may defer to the
    document's explicitly declared type.

    The classifier is a phrase matcher. UNCERTAIN means it could not
    positively identify the document; it does not mean the document is
    a different type. The declared type (set by the uploader, or by the
    classifier at upload time) is therefore trusted only when:

    - the classifier explicitly reported UNCERTAIN (not an error),
    - there is real text to inspect, and
    - no *other* supported document type reached the classifier's
      minimum evidence score, i.e. nothing suggests a different type.

    Any contradicting evidence keeps the skip-and-review safeguard.
    """

    if classification.get("classification_status") != "UNCERTAIN":
        return False

    if not document_text or not document_text.strip():
        return False

    scores = classification.get("scores")

    if not isinstance(scores, dict) or not scores:
        return False

    rival_scores = [
        score
        for document_type, score in scores.items()
        if document_type != declared_type
        and isinstance(score, (int, float))
    ]

    return max(rival_scores, default=0) < MINIMUM_SCORE


def _document_id(document: dict[str, Any], index: int) -> str:
    """Build a stable document identifier."""

    return str(
        document.get("document_id")
        or document.get("file_name")
        or document.get("file_path")
        or f"document_{index + 1}"
    )


def _validate_extraction(data: Any, document_type: str):
    """Validate extracted data using the existing Pydantic schema."""

    schema = SCHEMA_BY_TYPE.get(document_type)

    if schema is None:
        raise ValueError(
            f"No extraction schema found for {document_type}."
        )

    if isinstance(data, schema):
        return data

    if not isinstance(data, dict):
        raise TypeError(
            "Extractor returned data that is not a dictionary."
        )

    return schema.model_validate(data)


def _validate_evidence_report(
    report,
    candidate_id: str,
    document_type: str,
) -> None:
    """Check evidence report identity and structure."""

    if report is None:
        raise ValueError("Evidence generator returned no report.")

    if report.candidate_id != candidate_id:
        raise ValueError(
            "Evidence report candidate ID does not match."
        )

    if report.document_type != document_type:
        raise ValueError(
            "Evidence report document type does not match."
        )

    if not hasattr(report, "records"):
        raise ValueError(
            "Evidence report has no field-level records."
        )

    if not hasattr(report, "summary"):
        raise ValueError(
            "Evidence report has no summary."
        )


def _evidence_requires_review(report) -> bool:
    """Detect evidence records requiring manual inspection."""

    for record in report.records:
        status = getattr(record.status, "value", record.status)

        if status == "AMBIGUOUS":
            return True

        # An extracted non-empty value without source support
        # should be inspected by a human.
        if status == "NOT_FOUND" and record.value is not None:
            return True

    return False


def run_document_extraction(
    state: HireVerifyState,
    *,
    classifier=None,
    extractor=None,
    evidence_generator=None,
    ingestion_dir: Path | None = None,
    text_loader=None,
) -> dict[str, Any]:
    """Execute extraction for all supported candidate documents.

    Dependencies are injectable to allow unit testing without OpenRouter.
    """

    candidate_state = state.get("candidate") or {}
    extraction_state = state.get("extraction") or {}

    candidate_id = candidate_state.get("candidate_id")
    documents = candidate_state.get("documents") or []

    if not candidate_id:
        raise ValueError(
            "candidate.candidate_id is required."
        )

    classifier = classifier or DocumentClassifier()
    ingestion_dir = Path(ingestion_dir or INGESTION_DIR)
    text_loader = text_loader or load_extracted_text

    document_extractions = dict(
        extraction_state.get("document_extractions") or {}
    )

    evidence_reports = dict(
        extraction_state.get("evidence_reports") or {}
    )

    failed_document_ids = list(
        extraction_state.get("failed_document_ids") or []
    )

    skipped_document_ids = list(
        extraction_state.get("skipped_document_ids") or []
    )

    warnings = list(
        extraction_state.get("warnings") or []
    )

    updated_documents = [
        dict(document) for document in documents
    ]

    successful_count = 0
    failed_count = 0
    skipped_count = 0

    review_reasons: list[str] = []
    event_records: list[dict[str, Any]] = []
    error_records: list[dict[str, Any]] = []

    def record_event(
        event_type: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        event_records.extend(
            make_workflow_event(
                node=NODE_NAME,
                event_type=event_type,
                message=message,
                details=details or {},
            )["events"]
        )

    def record_error(error: Exception | str) -> None:
        error_records.extend(
            make_workflow_error(
                node=NODE_NAME,
                error=error,
                recoverable=True,
            )["errors"]
        )

    updates = update_workflow_metadata(
        state,
        current_node=NODE_NAME,
    )

    record_event(
        "started",
        "Document extraction agent started.",
        {
            "candidate_id": candidate_id,
            "document_count": len(documents),
        },
    )

    # ---------------------------------------------------------
    # NO DOCUMENTS
    # ---------------------------------------------------------

    if not documents:
        reason = (
            "No candidate documents were supplied to the "
            "document extraction agent."
        )

        extraction_update = {
            "status": "failed",
            "warnings": warnings + [reason],
            "failed_document_ids": failed_document_ids,
            "skipped_document_ids": skipped_document_ids,
        }

        updates.update(
            merge_state_section(
                state,
                "extraction",
                extraction_update,
            )
        )

        review_update = require_human_review(
            {**state, "workflow": updates.get("workflow") or {}},
            reason=reason,
        )

        event_records.extend(review_update.pop("events", []))
        updates.update(review_update)

        record_error(reason)

        updates["errors"] = error_records
        updates["events"] = event_records

        return updates

    # ---------------------------------------------------------
    # PROCESS EACH DOCUMENT
    # ---------------------------------------------------------

    for index, document in enumerate(updated_documents):

        document_id = _document_id(document, index)
        declared_type = document.get("document_type")

        # Only resumes, transcripts and certificates are
        # handled by this agent.
        if declared_type not in DOCUMENT_TYPES:

            skipped_count += 1

            if document.get("status") == "missing":
                skipped_document_ids.append(document_id)

                reason = (
                    f"Document {document_id} is marked missing."
                )

                warnings.append(reason)
                review_reasons.append(reason)

                record_event(
                    "document_missing",
                    reason,
                    {"document_id": document_id},
                )

            else:
                record_event(
                    "document_skipped",
                    (
                        f"Document {document_id} is outside "
                        "the extraction agent's supported types."
                    ),
                    {
                        "document_id": document_id,
                        "document_type": declared_type,
                    },
                )

            continue

        try:
            # Resolve the existing ingestion JSON.
            ingestion_folder = ingestion_dir / declared_type

            if not ingestion_folder.exists():
                raise FileNotFoundError(
                    f"Ingestion folder does not exist: "
                    f"{ingestion_folder}"
                )

            matching_files = sorted(
                ingestion_folder.glob(
                    f"{candidate_id}*.json"
                )
            )

            if not matching_files:
                raise FileNotFoundError(
                    f"No ingestion JSON found for "
                    f"{candidate_id} ({declared_type})."
                )

            if len(matching_files) > 1:
                raise ValueError(
                    f"Multiple ingestion JSON files found for "
                    f"{candidate_id} ({declared_type}): "
                    f"{matching_files}"
                )

            ingestion_path = matching_files[0]

            document_text = text_loader(ingestion_path)

            # -------------------------------------------------
            # CLASSIFICATION
            # -------------------------------------------------

            classification = classifier.classify(
                document_text
            )

            predicted_type = classification.get(
                "predicted_type"
            )

            classification_status = classification.get(
                "classification_status"
            )

            classification_basis = "classifier"

            if (
                classification_status != "CLASSIFIED"
                or predicted_type not in DOCUMENT_TYPES
            ) and _declared_type_is_uncontradicted(
                classification,
                declared_type,
                document_text,
            ):
                # The classifier found no distinguishing phrases but
                # also no evidence of a different type. Proceed with
                # the explicitly declared type and record the basis.
                # No warning is added: warnings force human review,
                # and nothing here is wrong. Downstream evidence
                # validation still flags unsupported values.
                classification_basis = "declared_type"
                predicted_type = declared_type

                record_event(
                    "classification_unconfirmed",
                    (
                        f"Classifier could not confirm the type of "
                        f"{document_id}; using declared type "
                        f"'{declared_type}'."
                    ),
                    {
                        "document_id": document_id,
                        "declared_type": declared_type,
                        "classification": classification,
                    },
                )

            elif (
                classification_status != "CLASSIFIED"
                or predicted_type not in DOCUMENT_TYPES
            ):
                skipped_count += 1
                skipped_document_ids.append(document_id)

                reason = (
                    f"Classification uncertain for {document_id}: "
                    f"{classification.get('reason', 'Unknown reason')}"
                )

                warnings.append(reason)
                review_reasons.append(reason)

                record_event(
                    "classification_uncertain",
                    reason,
                    {
                        "document_id": document_id,
                        "classification": classification,
                    },
                )

                continue

            # Do not silently accept a conflict between the
            # declared document type and the classifier.
            if predicted_type != declared_type:

                skipped_count += 1
                skipped_document_ids.append(document_id)

                reason = (
                    f"Document type conflict for {document_id}. "
                    f"Declared: {declared_type}; "
                    f"classified: {predicted_type}."
                )

                warnings.append(reason)
                review_reasons.append(reason)

                record_event(
                    "document_type_conflict",
                    reason,
                    {
                        "document_id": document_id,
                        "declared_type": declared_type,
                        "predicted_type": predicted_type,
                    },
                )

                continue

            # -------------------------------------------------
            # STRUCTURED EXTRACTION
            # -------------------------------------------------

            if extractor is None:
                extractor = StructuredDocumentExtractor()

            result = extractor.process_document(
                candidate_id=candidate_id,
                document_type=predicted_type,
            )

            if not isinstance(result, dict):
                raise TypeError(
                    "Structured extractor returned an invalid result."
                )

            if result.get("status") != "SUCCESS":
                raise ValueError(
                    "Structured extraction did not return SUCCESS."
                )

            extracted_data = _validate_extraction(
                result.get("data"),
                predicted_type,
            )

            # -------------------------------------------------
            # EVIDENCE GENERATION
            # -------------------------------------------------

            if evidence_generator is None:
                evidence_generator = EvidenceGenerator()

            evidence_report = evidence_generator.generate(
                candidate_id=candidate_id,
                document_type=predicted_type,
                overwrite=True,
            )

            _validate_evidence_report(
                evidence_report,
                candidate_id,
                predicted_type,
            )

            # Store only after both extraction and evidence
            # generation have succeeded.
            document_extractions[document_id] = extracted_data
            evidence_reports[document_id] = evidence_report

            document["status"] = "extracted"

            successful_count += 1

            record_event(
                "document_extracted",
                (
                    f"Successfully extracted {predicted_type} "
                    f"for candidate {candidate_id}."
                ),
                {
                    "document_id": document_id,
                    "document_type": predicted_type,
                    "input_file": result.get("input_file"),
                    "output_file": result.get("output_file"),
                    "classification_confidence": (
                        classification.get("confidence")
                    ),
                    "classification_basis": classification_basis,
                },
            )

            if _evidence_requires_review(evidence_report):
                reason = (
                    f"Evidence review required for {document_id}: "
                    "one or more extracted values are ambiguous "
                    "or lack supporting source evidence."
                )

                warnings.append(reason)
                review_reasons.append(reason)

        except Exception as error:

            failed_count += 1
            failed_document_ids.append(document_id)

            document["status"] = "failed"

            reason = (
                f"Document processing failed for "
                f"{document_id}: {error}"
            )

            warnings.append(reason)
            review_reasons.append(reason)

            record_error(error)

            record_event(
                "document_failed",
                reason,
                {
                    "document_id": document_id,
                    "document_type": declared_type,
                },
            )

    # ---------------------------------------------------------
    # OVERALL EXTRACTION STATUS
    # ---------------------------------------------------------

    failed_document_ids = list(
        dict.fromkeys(failed_document_ids)
    )

    skipped_document_ids = list(
        dict.fromkeys(skipped_document_ids)
    )

    if successful_count == 0 and failed_count > 0:
        overall_status = "failed"

    elif failed_count > 0 or skipped_count > 0:
        overall_status = "partial"

    else:
        overall_status = "completed"

    extraction_update = {
        "document_extractions": document_extractions,
        "evidence_reports": evidence_reports,
        "status": overall_status,
        "failed_document_ids": failed_document_ids,
        "skipped_document_ids": skipped_document_ids,
        "warnings": warnings,
    }

    updates.update(
        merge_state_section(
            state,
            "extraction",
            extraction_update,
        )
    )

    updates.update(
        merge_state_section(
            state,
            "candidate",
            {"documents": updated_documents},
        )
    )

    # ---------------------------------------------------------
    # HUMAN REVIEW
    # ---------------------------------------------------------

    if review_reasons:
        review_reason = " ".join(
            dict.fromkeys(review_reasons)
        )

        # Build the review update from the already-updated workflow
        # section. Using the original `state` would copy the stale
        # workflow (including current_node) over this node's update.
        review_update = require_human_review(
            {**state, "workflow": updates.get("workflow") or {}},
            reason=review_reason,
        )

        event_records.extend(
            review_update.pop("events", [])
        )

        updates.update(review_update)

    # ---------------------------------------------------------
    # FINAL EVENTS AND ERRORS
    # ---------------------------------------------------------

    record_event(
        "completed",
        "Document extraction agent finished.",
        {
            "successful": successful_count,
            "failed": failed_count,
            "skipped": skipped_count,
            "status": overall_status,
        },
    )

    if error_records:
        updates["errors"] = error_records

    updates["events"] = event_records

    return updates


def document_extraction_agent(
    state: HireVerifyState,
) -> dict[str, Any]:
    """LangGraph-compatible node entry point."""

    return run_document_extraction(state)
