"""End-to-end scenario: missing required document triggers review."""

from uuid import uuid4

from backend.app.agents.workflow_graph import build_hireverify_graph
from backend.app.agents.state import HireVerifyState


def test_missing_document_triggers_human_review():
    """Missing required documents should interrupt for human review."""

    candidate_id = "CAND0002"
    job_id = "JOB001"

    # ---------------------------------------------------------
    # Graph initialization
    # ---------------------------------------------------------

    graph = build_hireverify_graph()

    run_id = f"HV-MISSING-{uuid4().hex[:12]}"

    config = {
        "configurable": {
            "thread_id": f"missing-document-{uuid4().hex}",
        }
    }

    # ---------------------------------------------------------
    # Initial candidate state
    # ---------------------------------------------------------

    initial_state: HireVerifyState = {
        "candidate": {
            "candidate_id": candidate_id,
            "job_id": job_id,
            "documents": [
                {
                    "document_id": "DOC-MISSING-RESUME",
                    "candidate_id": candidate_id,
                    "document_type": "resume",
                    "file_name": "CAND0002_resume.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC-MISSING-TRANSCRIPT",
                    "candidate_id": candidate_id,
                    "document_type": "transcript",
                    "file_name": "CAND0002_transcript.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC-MISSING-CERTIFICATE",
                    "candidate_id": candidate_id,
                    "document_type": "certificate",
                    "file_name": None,
                    "status": "missing",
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

    # ---------------------------------------------------------
    # Execute workflow
    # ---------------------------------------------------------

    graph.invoke(
        initial_state,
        config=config,
    )

    snapshot = graph.get_state(config)

    assert snapshot is not None
    assert snapshot.values is not None

    final_state = snapshot.values

    # ---------------------------------------------------------
    # Missing document validation
    # ---------------------------------------------------------

    documents = final_state["candidate"]["documents"]

    missing_documents = [
        document
        for document in documents
        if document.get("status") == "missing"
    ]

    assert len(missing_documents) == 1

    assert (
        missing_documents[0]["document_type"]
        == "certificate"
    )

    # ---------------------------------------------------------
    # Human review requirement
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

    # ---------------------------------------------------------
    # Human review interruption
    # ---------------------------------------------------------

    assert snapshot.next

    assert any(
        "review" in node.lower()
        for node in snapshot.next
    )

    # ---------------------------------------------------------
    # Extraction must not have proceeded
    # ---------------------------------------------------------

    extraction = final_state.get("extraction") or {}

    assert (
        extraction.get("status", "pending")
        == "pending"
    )

    # ---------------------------------------------------------
    # Review state
    # ---------------------------------------------------------

    review = final_state.get("human_review") or {}

    assert review["review_status"] == "not_required"

    assert review["decisions"] == []

    # ---------------------------------------------------------
    # Run identity
    # ---------------------------------------------------------

    assert final_state["workflow"]["run_id"] == run_id