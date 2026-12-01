
"""Initialization and safe update helpers for HireVerify graph state."""

from datetime import datetime, timezone
from typing import Any, Literal, Sequence
from uuid import uuid4

from backend.app.agents.state import (
    CandidateDocument,
    HireVerifyState,
    WorkflowError,
    WorkflowEvent,
)

StateSection = Literal[
    "candidate",
    "extraction",
    "qualification",
    "verification",
    "rag",
    "discrepancies",
    "report",
    "workflow",
]


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_initial_state(
    *,
    candidate_id: str | None = None,
    job_id: str | None = None,
    documents: Sequence[CandidateDocument] | None = None,
    idempotency_key: str | None = None,
    job_description: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> HireVerifyState:
    """Create a complete, fresh state object for one candidate/job run."""

    return HireVerifyState(
        candidate={
            "candidate_id": candidate_id,
            "job_id": job_id,
            "documents": [dict(document) for document in (documents or [])],
            "job_description": dict(job_description or {}),
            "input_metadata": {},
        },
        extraction={
            "document_extractions": {},
            "evidence_reports": {},
            "status": "pending",
            "failed_document_ids": [],
            "skipped_document_ids": [],
            "warnings": [],
        },
        qualification={
            "status": "pending",
            "warnings": [],
        },
        verification={
            "status": "pending",
            "warnings": [],
        },
        rag={
            "queries": [],
            "retrieval_results": [],
            "source_references": [],
            "status": "pending",
            "warnings": [],
        },
        discrepancies={
            "status": "pending",
            "warnings": [],
        },
        report={
            "status": "pending",
            "validation_errors": [],
        },
        workflow={
            "run_id": run_id or f"HV-{uuid4().hex[:12].upper()}",
            "idempotency_key": idempotency_key,
            "retry_count": 0,
            "status": "pending",
            "current_node": "START",
            "started_at": None,
            "completed_at": None,
            "human_review_required": False,
            "human_review_status": "not_required",
        },
        events=[],
        errors=[],
    )


def merge_state_section(
    state: HireVerifyState,
    section: StateSection,
    updates: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return one LangGraph update that merges, rather than replaces, a section.

    LangGraph merges state at the top level. This helper preserves existing
    fields inside a nested section when a node updates only selected fields.
    It does not mutate the supplied state.
    """

    current = state.get(section) or {}
    return {section: {**current, **updates}}


def make_workflow_event(
    *,
    node: str,
    event_type: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, list[WorkflowEvent]]:
    """Return an append-only event update for the LangGraph reducer."""

    event: WorkflowEvent = {
        "timestamp": _timestamp(),
        "node": node,
        "event_type": event_type,
        "message": message,
        "details": details or {},
    }
    return {"events": [event]}


def make_workflow_error(
    *,
    node: str,
    error: Exception | str,
    recoverable: bool = False,
) -> dict[str, list[WorkflowError]]:
    """Return an append-only error update; failures remain explicit."""

    error_type = (
        type(error).__name__
        if isinstance(error, Exception)
        else "WorkflowError"
    )

    message = str(error)

    record: WorkflowError = {
        "timestamp": _timestamp(),
        "node": node,
        "error_type": error_type,
        "message": message,
        "recoverable": recoverable,
    }

    return {"errors": [record]}


def update_workflow_metadata(
    state: HireVerifyState,
    **updates: Any,
) -> dict[str, dict[str, Any]]:
    """Return a safe partial update for workflow metadata."""

    return merge_state_section(state, "workflow", updates)


def require_human_review(
    state: HireVerifyState,
    *,
    reason: str,
) -> dict[str, Any]:
    """Flag the case for human review without making a hiring decision."""

    return {
        **merge_state_section(
            state,
            "workflow",
            {
                "status": "awaiting_human_review",
                "human_review_required": True,
                "human_review_status": "pending",
            },
        ),
        **make_workflow_event(
            node=state.get("workflow", {}).get("current_node", "workflow"),
            event_type="human_review_required",
            message=reason,
        ),
    }
