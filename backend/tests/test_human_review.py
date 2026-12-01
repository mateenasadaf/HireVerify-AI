from unittest.mock import patch

from backend.app.agents.human_review import (
    human_review_required,
    human_review_node,
    build_review_payload,
)


def test_review_required_from_workflow_flag():
    state = {
        "workflow": {
            "human_review_required": True,
        }
    }

    assert human_review_required(state)


def test_review_required_from_extraction_failure():
    state = {
        "extraction": {
            "failed_document_ids": ["DOC1"],
        }
    }

    assert human_review_required(state)


def test_review_not_required_for_clean_state():
    state = {
        "workflow": {
            "human_review_required": False,
        },
        "extraction": {
            "failed_document_ids": [],
            "warnings": [],
        },
        "verification": {},
        "discrepancies": {},
    }

    assert not human_review_required(state)


def test_review_payload_contains_candidate():
    state = {
        "candidate": {
            "candidate_id": "CAND001",
            "job_id": "JOB001",
            "documents": [],
        }
    }

    payload = build_review_payload(state)

    assert payload["candidate_id"] == "CAND001"
    assert payload["job_id"] == "JOB001"


@patch(
    "backend.app.agents.human_review.interrupt",
    return_value={
        "decision": "approve",
        "reviewer_id": "reviewer_001",
        "comments": "Reviewed.",
    },
)
def test_approve_review(mock_interrupt):
    state = {
        "workflow": {},
        "human_review": {
            "decisions": [],
            "comments": [],
            "requested_documents": [],
            "reviewed_findings": [],
        },
    }

    result = human_review_node(state)

    assert result["human_review"]["review_status"] == "approved"
    assert (
        result["human_review"]["decisions"][0]["decision"]
        == "approve"
    )


@patch(
    "backend.app.agents.human_review.interrupt",
    return_value={
        "decision": "reject_finding",
        "reviewer_id": "reviewer_001",
        "finding_id": "FINDING_001",
        "comments": "Not supported by evidence.",
    },
)
def test_reject_finding(mock_interrupt):
    state = {
        "workflow": {},
        "human_review": {
            "decisions": [],
            "comments": [],
            "requested_documents": [],
            "reviewed_findings": [],
        },
    }

    result = human_review_node(state)

    assert (
        result["human_review"]["review_status"]
        == "finding_rejected"
    )

    assert (
        result["human_review"]["reviewed_findings"][0]["finding_id"]
        == "FINDING_001"
    )


@patch(
    "backend.app.agents.human_review.interrupt",
    return_value={
        "decision": "request_documents",
        "reviewer_id": "reviewer_001",
        "requested_documents": ["updated_transcript"],
        "comments": "Transcript required.",
    },
)
def test_request_documents(mock_interrupt):
    state = {
        "workflow": {},
        "human_review": {
            "decisions": [],
            "comments": [],
            "requested_documents": [],
            "reviewed_findings": [],
        },
    }

    result = human_review_node(state)

    assert (
        result["human_review"]["review_status"]
        == "documents_requested"
    )

    assert (
        "updated_transcript"
        in result["human_review"]["requested_documents"]
    )