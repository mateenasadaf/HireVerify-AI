"""Run Phase 5.5 document verification against saved candidate artifacts.

Run from the HireVerify-AI project root:
    python -m backend.scripts.run_document_verification --candidate-id CAND0001
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.app.agents.document_verification_agent import document_verification_agent
from backend.app.agents.state_updates import create_initial_state
from backend.app.extraction.evidence_schemas import DocumentEvidenceReport
from backend.app.extraction.schemas import SCHEMA_BY_TYPE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENT_TYPES = ("resume", "transcript", "certificate")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required Phase 5.5 input file not found: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def build_candidate_state(candidate_id: str):
    """Load structured extraction and evidence artifacts into shared state."""
    documents = []
    extractions = {}
    evidence_reports = {}

    for document_type in DOCUMENT_TYPES:
        extraction_path = (
            PROJECT_ROOT
            / "data" / "processed" / "extraction" / document_type
            / f"{candidate_id}_{document_type}_structured.json"
        )
        evidence_path = (
            PROJECT_ROOT
            / "data" / "processed" / "evidence" / document_type
            / f"{candidate_id}_{document_type}_evidence.json"
        )

        extraction_payload = _read_json(extraction_path)
        metadata = extraction_payload.get("metadata") or {}
        extracted_data = extraction_payload.get("data")
        if not isinstance(metadata, dict) or not isinstance(extracted_data, dict):
            raise ValueError(
                f"{extraction_path} must contain object-valued 'metadata' and 'data'."
            )
        if metadata.get("candidate_id") != candidate_id:
            raise ValueError(
                f"Candidate ID mismatch in {extraction_path}: "
                f"expected {candidate_id!r}, got {metadata.get('candidate_id')!r}."
            )
        if metadata.get("document_type") != document_type:
            raise ValueError(
                f"Document type mismatch in {extraction_path}: "
                f"expected {document_type!r}, got {metadata.get('document_type')!r}."
            )

        extraction_model = SCHEMA_BY_TYPE[document_type].model_validate(extracted_data)
        if not evidence_path.exists():
            # Evidence generation is deterministic and already part of the
            # extraction pipeline. Generate a missing report from the saved
            # ingestion + extraction artifacts rather than silently dropping
            # page-level source references.
            from backend.app.extraction.evidence_generator import EvidenceGenerator

            print(f"Generating missing page-level evidence: {evidence_path}")
            EvidenceGenerator().generate(
                candidate_id=candidate_id,
                document_type=document_type,
                overwrite=False,
            )

        evidence_payload = _read_json(evidence_path)
        evidence_report = DocumentEvidenceReport.model_validate(evidence_payload)
        if evidence_report.candidate_id != candidate_id:
            raise ValueError(f"Candidate ID mismatch in {evidence_path}.")
        if evidence_report.document_type != document_type:
            raise ValueError(f"Document type mismatch in {evidence_path}.")

        document_id = f"{candidate_id}_{document_type}"
        source_file = (
            metadata.get("source_file")
            or evidence_report.source_file
            or f"{candidate_id}_{document_type}.pdf"
        )
        documents.append({
            "document_id": document_id,
            "candidate_id": candidate_id,
            "file_name": source_file,
            "document_type": document_type,
            "status": "extracted",
            "page_count": evidence_report.page_count,
        })
        extractions[document_id] = {
            "metadata": metadata,
            "data": extraction_model.model_dump(mode="python"),
        }
        evidence_reports[document_id] = evidence_report

    state = create_initial_state(
        candidate_id=candidate_id,
        documents=documents,
    )
    state["extraction"]["document_extractions"] = extractions
    state["extraction"]["evidence_reports"] = evidence_reports
    state["extraction"]["status"] = "completed"
    return state


def _source_summary(source: Any) -> str:
    if source is None:
        return "source unavailable"
    source_file = getattr(source, "source_file", None) or "unknown file"
    page_number = getattr(source, "page_number", None)
    field_path = getattr(source, "field_path", None) or "unknown field"
    page = f", page {page_number}" if page_number is not None else ""
    return f"{source_file}{page} [{field_path}]"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run HireVerify AI Phase 5.5 document verification on saved candidate data."
    )
    parser.add_argument("--candidate-id", required=True)
    args = parser.parse_args()

    state = build_candidate_state(args.candidate_id)
    updates = document_verification_agent(state)

    verification = updates.get("verification", {})
    discrepancies = updates.get("discrepancies", {})
    workflow = updates.get("workflow", {})
    consistency = verification.get("consistency_report")
    discrepancy_result = discrepancies.get("discrepancy_result")
    recommendations = verification.get("review_recommendations")

    print("\n========== PHASE 5.5 DOCUMENT VERIFICATION ==========")
    print(f"Candidate             : {args.candidate_id}")
    print(f"Verification status   : {verification.get('status')}")
    print(f"Discrepancy status    : {discrepancies.get('status')}")
    print(
        "Consistency status   : "
        f"{getattr(getattr(consistency, 'overall_status', None), 'value', None)}"
    )
    loaded_types = sorted(
        document["document_type"]
        for document in state["candidate"].get("documents", [])
    )
    print(f"Documents loaded     : {', '.join(loaded_types)}")

    if consistency is not None:
        print("\nCONSISTENCY FINDINGS")
        for field_name, result in consistency.field_results.items():
            status = getattr(result.status, "value", result.status)
            print(f"- {field_name}: {status}")
            for compared in result.compared_values:
                print(
                    f"    {compared.document_type}: {compared.value} | "
                    f"{_source_summary(compared.source)}"
                )

    if discrepancy_result is not None:
        print("\nDISCREPANCIES")
        print(f"Total: {discrepancy_result.total_discrepancies}")
        for item in discrepancy_result.discrepancies:
            category = getattr(item.category, "value", item.category)
            print(f"- {category}: {item.explanation}")
            for source in item.source_references:
                print(f"    Source: {_source_summary(source)}")

    if recommendations is not None:
        print("\nREVIEW RECOMMENDATIONS")
        print(f"Total: {recommendations.total_recommendations}")
        for item in recommendations.recommendations:
            print(f"- [{item.priority}] {item.title}: {item.action}")

    print("\nWORKFLOW STATE")
    print(f"Current node          : {workflow.get('current_node')}")
    print(f"Human review required : {workflow.get('human_review_required')}")
    print(f"Human review status   : {workflow.get('human_review_status')}")

    warnings = verification.get("warnings") or []
    if warnings:
        print("\nWARNINGS")
        for warning in warnings:
            print(f"- {warning}")

    errors = updates.get("errors") or []
    if errors:
        print("\nERRORS")
        for error in errors:
            print(f"- {error.get('error_type')}: {error.get('message')}")

    if verification.get("status") != "completed" or discrepancy_result is None:
        print("\nPHASE 5.5 RESULT: FAILED")
        return 1

    print("\nPHASE 5.5 RESULT: EXECUTION COMPLETED")
    if workflow.get("human_review_required"):
        print("Human review is pending; this is an expected verification outcome, not a system failure.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
