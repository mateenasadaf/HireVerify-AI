
"""LangGraph orchestration for the HireVerify AI workflow."""

from __future__ import annotations

import os
import time

from datetime import datetime, timezone
from typing import Any

from langgraph.graph import END, START, StateGraph

from backend.app.agents.workflow_persistence import (
    get_checkpointer,
)

from backend.app.agents.state import HireVerifyState
from backend.app.agents.state_updates import (
    make_workflow_event,
    make_workflow_error,
    require_human_review,
    update_workflow_metadata,
)
from backend.app.agents.document_extraction_agent import (
    document_extraction_agent,
)
from backend.app.agents.qualification_analysis_agent import (
    qualification_analysis_agent,
)
from backend.app.agents.document_verification_agent import (
    document_verification_agent,
)
from backend.app.agents.policy_research_agent import (
    policy_research_agent,
)
from backend.app.agents.report_generation_agent import (
    report_generation_agent,
)
from backend.app.agents.human_review import (
    human_review_node,
    human_review_required,
)


ENTRY_NODE = "workflow_entry"
EXTRACTION_NODE = "document_extraction"
QUALIFICATION_NODE = "qualification_analysis"
VERIFICATION_NODE = "document_verification"
POLICY_NODE = "policy_research"
REPORT_NODE = "report_generation"
REVIEW_NODE = "human_review"
FINALIZER_NODE = "workflow_finalizer"


# ---------------------------------------------------------
# Retry configuration
# ---------------------------------------------------------

MAX_AGENT_ATTEMPTS = int(
    os.getenv("HIREVERIFY_AGENT_MAX_ATTEMPTS", "3")
)

RETRY_DELAY_SECONDS = float(
    os.getenv("HIREVERIFY_RETRY_DELAY_SECONDS", "1")
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------
# Workflow entry
# ---------------------------------------------------------

def workflow_entry(state: HireVerifyState) -> dict[str, Any]:
    """Initialize workflow metadata and detect incomplete submissions."""

    candidate = state.get("candidate") or {}
    documents = candidate.get("documents") or []

    updates: dict[str, Any] = {
        **update_workflow_metadata(
            state,
            status="running",
            current_node=ENTRY_NODE,
            started_at=(
                state.get("workflow", {}).get("started_at")
                or _timestamp()
            ),
        ),
        **make_workflow_event(
            node=ENTRY_NODE,
            event_type="workflow_started",
            message="HireVerify workflow started.",
            details={
                "candidate_id": candidate.get("candidate_id"),
                "document_count": len(documents),
            },
        ),
    }

    if not documents:
        updates.update(
            require_human_review(
                state,
                reason="No candidate documents were supplied.",
            )
        )
        updates.update(
            make_workflow_event(
                node=ENTRY_NODE,
                event_type="incomplete_submission",
                message="No candidate documents were supplied.",
            )
        )

    missing_documents = [
        document
        for document in documents
        if isinstance(document, dict)
        and document.get("status") == "missing"
    ]

    if missing_documents:
        updates.update(
            require_human_review(
                state,
                reason="One or more required documents are missing.",
            )
        )
        updates.update(
            make_workflow_event(
                node=ENTRY_NODE,
                event_type="incomplete_submission",
                message="Missing documents detected.",
                details={
                    "missing_document_count": len(missing_documents),
                    "missing_document_types": [
                        document.get("document_type")
                        for document in missing_documents
                    ],
                },
            )
        )

    return updates


# ---------------------------------------------------------
# Agent wrappers — bounded retries
# ---------------------------------------------------------

def _failure_section(node_name: str) -> str | None:
    """Return the state section associated with an agent node."""

    mapping = {
        EXTRACTION_NODE: "extraction",
        QUALIFICATION_NODE: "qualification",
        VERIFICATION_NODE: "verification",
        POLICY_NODE: "rag",
        REPORT_NODE: "report",
    }

    return mapping.get(node_name)



def _run_agent(
    state: HireVerifyState,
    agent,
    node_name: str,
) -> dict[str, Any]:
    """Run an agent with bounded retries and structured failure handling."""

    workflow = state.get("workflow") or {}
    starting_retry_count = workflow.get("retry_count", 0)

    retry_events = []
    last_exception: Exception | None = None

    for attempt in range(1, MAX_AGENT_ATTEMPTS + 1):
        try:
            updates = agent(state)

            metadata_updates = update_workflow_metadata(
                state,
                current_node=node_name,
                retry_count=starting_retry_count + attempt - 1,
            )

            return {
                **updates,
                **metadata_updates,
                "workflow": {
                    **(state.get("workflow") or {}),
                    **(metadata_updates.get("workflow") or {}),
                    **(updates.get("workflow") or {}),
                },
                "events": (
                    retry_events
                    + [
                        {
                            "timestamp": _timestamp(),
                            "node": node_name,
                            "event_type": "node_completed",
                            "message": f"{node_name} completed execution.",
                            "details": {
                                "attempt": attempt,
                                "attempt_limit": MAX_AGENT_ATTEMPTS,
                            },
                        }
                    ]
                    + list(updates.get("events") or [])
                ),
            }

        except Exception as exc:
            last_exception = exc

            if attempt < MAX_AGENT_ATTEMPTS:
                retry_events.append(
                    {
                        "timestamp": _timestamp(),
                        "node": node_name,
                        "event_type": "node_retry",
                        "message": (
                            f"{node_name} failed on attempt "
                            f"{attempt}; retrying."
                        ),
                        "details": {
                            "attempt": attempt,
                            "next_attempt": attempt + 1,
                            "attempt_limit": MAX_AGENT_ATTEMPTS,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    }
                )

                time.sleep(RETRY_DELAY_SECONDS)

    assert last_exception is not None

    section = _failure_section(node_name)

    failure_details = {
        "attempts": MAX_AGENT_ATTEMPTS,
        "attempt_limit": MAX_AGENT_ATTEMPTS,
        "state_section": section,
        "error": str(last_exception),
    }

    updates: dict[str, Any] = {
        **make_workflow_error(
            node=node_name,
            error=last_exception,
            recoverable=False,
        ),
        **update_workflow_metadata(
            state,
            current_node=node_name,
            status="failed",
            retry_count=starting_retry_count + MAX_AGENT_ATTEMPTS - 1,
        ),
        "events": (
            retry_events
            + [
                {
                    "timestamp": _timestamp(),
                    "node": node_name,
                    "event_type": "node_failed",
                    "message": (
                        f"{node_name} failed after "
                        f"{MAX_AGENT_ATTEMPTS} attempts."
                    ),
                    "details": {
                        "attempt_limit": MAX_AGENT_ATTEMPTS,
                        "error_type": type(last_exception).__name__,
                        "error": str(last_exception),
                    },
                }
            ]
        ),
    }

    if section:
        updates[section] = {
            "status": "failed",
            "warnings": [
                f"{node_name} failed after "
                f"{MAX_AGENT_ATTEMPTS} attempts: {last_exception}"
            ],
        }

    return updates



def extraction_node(state: HireVerifyState) -> dict[str, Any]:
    return _run_agent(
        state,
        document_extraction_agent,
        EXTRACTION_NODE,
    )


def qualification_node(state: HireVerifyState) -> dict[str, Any]:
    return _run_agent(
        state,
        qualification_analysis_agent,
        QUALIFICATION_NODE,
    )


def verification_node(state: HireVerifyState) -> dict[str, Any]:
    return _run_agent(
        state,
        document_verification_agent,
        VERIFICATION_NODE,
    )


def policy_node(state: HireVerifyState) -> dict[str, Any]:
    return _run_agent(
        state,
        policy_research_agent,
        POLICY_NODE,
    )


def report_node(state: HireVerifyState) -> dict[str, Any]:
    return _run_agent(
        state,
        report_generation_agent,
        REPORT_NODE,
    )


# ---------------------------------------------------------
# Routing
# ---------------------------------------------------------

def route_after_entry(state: HireVerifyState) -> str:
    if human_review_required(state):
        return "review"

    return "extraction"


def route_after_extraction(state: HireVerifyState) -> str:
    """
    Route failed or review-required extraction cases
    to the human-review node before continuing.
    """

    if human_review_required(state):
        return "review"

    extraction = state.get("extraction") or {}

    if extraction.get("status") == "failed":
        return "report"

    return "qualification"

def route_after_qualification(state: HireVerifyState) -> str:
    qualification = state.get("qualification") or {}

    if qualification.get("status") == "failed":
        return "report"

    if human_review_required(state):
        return "review"

    return "verification"


def route_after_verification(state: HireVerifyState) -> str:
    if human_review_required(state):
        return "review"

    rag = state.get("rag") or {}

    if rag.get("queries") or rag.get("query"):
        return "policy"

    return "report"


def route_after_human_review(state: HireVerifyState) -> str:
    """Resume the workflow after a reviewer decision at the appropriate stage."""
    review = state.get("human_review") or {}
    review_status = review.get("review_status")

    if review_status in {"approved", "finding_rejected"}:
        workflow = state.get("workflow") or {}
        origin_node = workflow.get("current_node")

        # Resume downstream processing based on the node that triggered review.
        # Do not skip qualification or verification when review was requested
        # during an earlier stage of the workflow.
        if origin_node == EXTRACTION_NODE:
            return "qualification"

        if origin_node == QUALIFICATION_NODE:
            return "verification"

        if origin_node == VERIFICATION_NODE:
            rag = state.get("rag") or {}
            if rag.get("queries") or rag.get("query"):
                return "policy"
            return "report"

        # Entry-stage reviews (e.g. incomplete submissions) and unexpected
        # origins cannot safely resume the full pipeline.
        rag = state.get("rag") or {}
        if rag.get("queries") or rag.get("query"):
            return "policy"
        return "report"

    if review_status == "documents_requested":
        return "awaiting_documents"

    return "report"


def route_after_policy(state: HireVerifyState) -> str:
    return "report"


def route_after_report(state: HireVerifyState) -> str:
    return "end"


# ---------------------------------------------------------
# Finalization
# ---------------------------------------------------------

def workflow_finalizer(state: HireVerifyState) -> dict[str, Any]:
    """Set final status without overriding pending review/document states."""

    workflow = state.get("workflow") or {}
    review = state.get("human_review") or {}
    report = state.get("report") or {}

    report_status = report.get("status")
    workflow_status = workflow.get("status")
    review_status = review.get("review_status")

    if review_status == "documents_requested":
        final_status = "awaiting_documents"

    elif workflow_status == "awaiting_human_review":
        final_status = "awaiting_human_review"

    elif report_status == "failed" or workflow_status == "failed":
        final_status = "failed"

    else:
        final_status = "completed"

    return {
        **update_workflow_metadata(
            state,
            status=final_status,
            current_node="END",
            completed_at=(
                None
                if final_status in {
                    "awaiting_documents",
                    "awaiting_human_review",
                }
                else _timestamp()
            ),
        ),
        **make_workflow_event(
            node=FINALIZER_NODE,
            event_type="workflow_terminated",
            message="HireVerify workflow reached its termination point.",
            details={
                "workflow_status": final_status,
                "report_status": report_status,
                "review_status": review_status,
                "human_review_required": workflow.get(
                    "human_review_required",
                    False,
                ),
            },
        ),
    }


# ---------------------------------------------------------
# Graph construction
# ---------------------------------------------------------

def build_hireverify_graph():
    """Build and compile the HireVerify AI workflow."""

    builder = StateGraph(HireVerifyState)

    builder.add_node(ENTRY_NODE, workflow_entry)
    builder.add_node(EXTRACTION_NODE, extraction_node)
    builder.add_node(QUALIFICATION_NODE, qualification_node)
    builder.add_node(VERIFICATION_NODE, verification_node)
    builder.add_node(POLICY_NODE, policy_node)
    builder.add_node(REPORT_NODE, report_node)
    builder.add_node(FINALIZER_NODE, workflow_finalizer)
    builder.add_node(REVIEW_NODE, human_review_node)

    # Entry
    builder.add_edge(START, ENTRY_NODE)

    builder.add_conditional_edges(
        ENTRY_NODE,
        route_after_entry,
        {
            "review": REVIEW_NODE,
            "extraction": EXTRACTION_NODE,
        },
    )

    # Extraction
    builder.add_conditional_edges(
        EXTRACTION_NODE,
        route_after_extraction,
        {
            "review": REVIEW_NODE,
            "qualification": QUALIFICATION_NODE,
            "report": REPORT_NODE,
        },
    )

    # Qualification
    builder.add_conditional_edges(
        QUALIFICATION_NODE,
        route_after_qualification,
        {
            "review": REVIEW_NODE,
            "verification": VERIFICATION_NODE,
            "report": REPORT_NODE,
        },
    )

    # Verification
    builder.add_conditional_edges(
        VERIFICATION_NODE,
        route_after_verification,
        {
            "review": REVIEW_NODE,
            "policy": POLICY_NODE,
            "report": REPORT_NODE,
        },
    )

    # Human review
    builder.add_conditional_edges(
        REVIEW_NODE,
        route_after_human_review,
        {
            "qualification": QUALIFICATION_NODE,
            "verification": VERIFICATION_NODE,
            "policy": POLICY_NODE,
            "awaiting_documents": FINALIZER_NODE,
            "report": REPORT_NODE,
        },
    )

    # Policy and reporting
    builder.add_edge(POLICY_NODE, REPORT_NODE)
    builder.add_edge(REPORT_NODE, FINALIZER_NODE)
    builder.add_edge(FINALIZER_NODE, END)

    # Persistent checkpointing
    checkpointer = get_checkpointer()

    return builder.compile(checkpointer=checkpointer)


# Compiled graph instance
hireverify_graph = build_hireverify_graph()
