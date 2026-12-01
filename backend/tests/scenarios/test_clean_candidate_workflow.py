
"""Phase 5.12.1: Clean candidate end-to-end workflow scenario.

Exercises the compiled HireVerify graph using deterministic agent outputs.
The graph routing, review decisions, finalization, and checkpoint state
are exercised without external LLM or document-processing calls.
"""

from uuid import uuid4

import pytest

from backend.app.agents.workflow_graph import build_hireverify_graph
from backend.app.agents.workflow_persistence import get_checkpointer
from backend.app.agents.state import HireVerifyState


@pytest.fixture
def clean_candidate_report():
    # Reuse the project's established valid report schema fixture.
    from backend.tests.test_final_report_schemas import build_report

    return build_report()


def test_5_12_1_clean_candidate_workflow(
    monkeypatch,
    clean_candidate_report,
):
    """A clean candidate completes without human review."""

    import backend.app.agents.workflow_graph as workflow_graph

    # ---------------------------------------------------------
    # Controlled, successful agent outputs
    # ---------------------------------------------------------

    def successful_extraction(state):
        return {
            "extraction": {
                "status": "completed",
                "document_extractions": {},
                "evidence_reports": {},
                "failed_document_ids": [],
                "skipped_document_ids": [],
                "warnings": [],
            }
        }

    def successful_qualification(state):
        report = clean_candidate_report

        return {
            "qualification": {
                "status": "completed",
                "candidate_profile": report.candidate_profile,
                "job_requirement_analysis": (
                    report.job_requirement_analysis
                ),
                "matching_results": report.matching_results,
                "gap_analysis": report.gap_analysis,
                "warnings": [],
            }
        }

    def successful_verification(state):
        return {
            "verification": {
                "status": "completed",
                "consistency_report": (
                    clean_candidate_report.consistency_report
                ),
                "review_recommendations": (
                    clean_candidate_report.review_recommendations
                ),
                "warnings": [],
            },
            "discrepancies": {
                "status": "completed",
                "discrepancy_result": (
                    clean_candidate_report.discrepancy_result
                ),
                "warnings": [],
            },
        }

    def successful_report(state):
        return {
            "report": {
                "status": "completed",
                "final_report": clean_candidate_report,
                "validation_errors": [],
                "evaluation": {
                    "is_correct": True,
                },
                "saved_path": None,
            }
        }

    # Replace external processing agents with deterministic outputs.
    # The compiled graph itself and its routing are retained.
    monkeypatch.setattr(
        workflow_graph,
        "document_extraction_agent",
        successful_extraction,
    )

    monkeypatch.setattr(
        workflow_graph,
        "qualification_analysis_agent",
        successful_qualification,
    )

    monkeypatch.setattr(
        workflow_graph,
        "document_verification_agent",
        successful_verification,
    )

    monkeypatch.setattr(
        workflow_graph,
        "report_generation_agent",
        successful_report,
    )

    # ---------------------------------------------------------
    # Build a graph with the existing checkpoint infrastructure
    # ---------------------------------------------------------

    graph = build_hireverify_graph()

    run_id = f"HV-5121-{uuid4().hex[:12]}"

    config = {
        "configurable": {
            "thread_id": f"phase-5-12-1-{uuid4().hex}",
        }
    }

    initial_state: HireVerifyState = {
        "candidate": {
            "candidate_id": "CAND5121",
            "job_id": "JOB5121",
            "documents": [
                {
                    "document_id": "DOC5121-RESUME",
                    "candidate_id": "CAND5121",
                    "document_type": "resume",
                    "file_name": "CAND5121_resume.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC5121-TRANSCRIPT",
                    "candidate_id": "CAND5121",
                    "document_type": "transcript",
                    "file_name": "CAND5121_transcript.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC5121-CERTIFICATE",
                    "candidate_id": "CAND5121",
                    "document_type": "certificate",
                    "file_name": "CAND5121_certificate.pdf",
                    "status": "ingested",
                },
            ],
            "job_description": {
                "job_id": "JOB5121",
                "job_title": "AI Engineer",
            },
        },
        "workflow": {
            "run_id": run_id,
            "status": "pending",
            "human_review_required": False,
            "human_review_status": "not_required",
            "retry_count": 0,
        },
        "human_review": {
            "review_required": False,
            "review_status": "not_required",
            "decisions": [],
            "comments": [],
            "requested_documents": [],
            "reviewed_findings": [],
        },
        "rag": {
            "queries": [],
            "warnings": [],
        },
        "events": [],
        "errors": [],
    }

    # ---------------------------------------------------------
    # Execute
    # ---------------------------------------------------------

    result = graph.invoke(
        initial_state,
        config=config,
    )

    # Retrieve persisted checkpoint.
    snapshot = graph.get_state(config)

    assert snapshot is not None
    assert snapshot.values is not None

    final_state = snapshot.values

    # ---------------------------------------------------------
    # Scenario assertions
    # ---------------------------------------------------------

    assert final_state["extraction"]["status"] == "completed"

    assert (
        final_state["qualification"]["status"]
        == "completed"
    )

    assert (
        final_state["verification"]["status"]
        == "completed"
    )

    assert (
        final_state["discrepancies"]["discrepancy_result"]
        .total_discrepancies
        == 0
    )

    assert (
        final_state["verification"]["review_recommendations"]
        .review_required
        is False
    )

    assert (
        final_state["workflow"]["human_review_required"]
        is False
    )

    assert (
        final_state["workflow"]["human_review_status"]
        == "not_required"
    )

    assert final_state["report"]["status"] == "completed"

    assert (
        final_state["report"]["final_report"].candidate_profile
        .candidate_id
        == clean_candidate_report.candidate_profile.candidate_id
    )

    assert (
        final_state["workflow"]["status"]
        == "completed"
    )

    assert final_state["workflow"]["completed_at"] is not None

    assert snapshot.next == ()

    # Human-review node must not have been executed.
    assert not any(
        event.get("node") == "human_review"
        for event in final_state.get("events", [])
    )

    # Verify that a persisted checkpoint exists.
    assert final_state["workflow"]["run_id"] == run_id

    assert final_state["report"]["validation_errors"] == []
