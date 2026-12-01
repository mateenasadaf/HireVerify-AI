"""End-to-end scenario: incomplete extraction triggers human review."""

from uuid import uuid4

import backend.app.agents.workflow_graph as workflow_graph


def test_incomplete_extraction_triggers_human_review(monkeypatch):
    """Incomplete extracted data should be routed for human review."""

    candidate_id = "CAND0004"
    job_id = "JOB001"

    run_id = f"HV-INCOMPLETE-{uuid4().hex[:12]}"

    config = {
        "configurable": {
            "thread_id": f"incomplete-extraction-{uuid4().hex}",
        }
    }

    # Simulate an extraction agent that successfully processes the
    # submitted documents but cannot extract all required information.
    def mock_document_extraction_agent(state):
        return {
            "extraction": {
                "status": "partial",
                "document_extractions": {
                    "DOC-INCOMPLETE-RESUME": {
                        "name": "Test Candidate",
                        "email": "candidate@example.com",
                        "projects": [],
                    },
                    "DOC-INCOMPLETE-TRANSCRIPT": {
                        "degree": "B.E.",
                        "institution": "ABC University",
                        "graduation_year": None,
                        "cgpa": None,
                    },
                },
                "evidence_reports": {},
                "failed_document_ids": [],
                "skipped_document_ids": [],
                "warnings": [
                    "Graduation year could not be extracted.",
                    "CGPA could not be extracted.",
                    "Resume project details are incomplete.",
                ],
            },
            "workflow": {
                "human_review_required": True,
                "human_review_status": "pending",
                "status": "awaiting_human_review",
            },
            "human_review": {
                "review_required": True,
                "review_status": "pending",
                "pending_review_payload": {
                    "reason": (
                        "Extraction returned incomplete candidate information."
                    ),
                },
                "decisions": [],
                "comments": [],
                "requested_documents": [],
                "reviewed_findings": [],
            },
            "events": [
                {
                    "timestamp": "2026-01-01T00:00:00+00:00",
                    "node": "document_extraction_agent",
                    "event_type": "incomplete_extraction",
                    "message": (
                        "Extraction completed with missing candidate fields."
                    ),
                    "details": {
                        "missing_fields": [
                            "graduation_year",
                            "cgpa",
                            "projects",
                        ],
                    },
                },
            ],
        }

    monkeypatch.setattr(
        workflow_graph,
        "document_extraction_agent",
        mock_document_extraction_agent,
    )

    graph = workflow_graph.build_hireverify_graph()

    initial_state = {
        "candidate": {
            "candidate_id": candidate_id,
            "job_id": job_id,
            "documents": [
                {
                    "document_id": "DOC-INCOMPLETE-RESUME",
                    "candidate_id": candidate_id,
                    "document_type": "resume",
                    "file_name": "CAND0004_resume.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC-INCOMPLETE-TRANSCRIPT",
                    "candidate_id": candidate_id,
                    "document_type": "transcript",
                    "file_name": "CAND0004_transcript.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC-INCOMPLETE-CERTIFICATE",
                    "candidate_id": candidate_id,
                    "document_type": "certificate",
                    "file_name": "CAND0004_certificate.pdf",
                    "status": "ingested",
                },
            ],
            "job_description": {
                "job_id": job_id,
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

    graph.invoke(
        initial_state,
        config=config,
    )

    snapshot = graph.get_state(config)

    assert snapshot is not None
    assert snapshot.values is not None

    final_state = snapshot.values

    # ---------------------------------------------------------
    # EXTRACTION STATUS
    # ---------------------------------------------------------

    extraction = final_state["extraction"]

    assert extraction["status"] == "partial"

    assert extraction["failed_document_ids"] == []

    assert extraction["skipped_document_ids"] == []

    assert len(extraction["warnings"]) == 3

    # ---------------------------------------------------------
    # INCOMPLETE DATA
    # ---------------------------------------------------------

    extracted_documents = extraction["document_extractions"]

    transcript = extracted_documents[
        "DOC-INCOMPLETE-TRANSCRIPT"
    ]

    assert transcript["graduation_year"] is None

    assert transcript["cgpa"] is None

    resume = extracted_documents[
        "DOC-INCOMPLETE-RESUME"
    ]

    assert resume["projects"] == []

    # ---------------------------------------------------------
    # HUMAN REVIEW ROUTING
    # ---------------------------------------------------------

    assert (
        final_state["workflow"]["human_review_required"]
        is True
    )

    assert (
        final_state["workflow"]["human_review_status"]
        == "pending"
    )

    assert (
        final_state["workflow"]["status"]
        == "awaiting_human_review"
    )

    assert (
        final_state["human_review"]["review_required"]
        is True
    )

    assert (
        final_state["human_review"]["review_status"]
        == "pending"
    )

    # ---------------------------------------------------------
    # WORKFLOW INTERRUPTION
    # ---------------------------------------------------------

    assert snapshot.next

    assert any(
        node.lower() == "human_review"
        for node in snapshot.next
    )

    # ---------------------------------------------------------
    # EVENT VALIDATION
    # ---------------------------------------------------------

    events = final_state.get("events") or []

    assert any(
        event.get("event_type") == "incomplete_extraction"
        for event in events
    )

    assert any(
        event.get("node") == "document_extraction"
        and event.get("event_type") == "node_completed"
        for event in events
    )

    # ---------------------------------------------------------
    # RUN ID VALIDATION
    # ---------------------------------------------------------

    assert final_state["workflow"]["run_id"] == run_id

    # No reviewer decisions should exist before review.
    assert final_state["human_review"]["decisions"] == []