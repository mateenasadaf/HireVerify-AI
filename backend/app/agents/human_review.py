"""Human-in-the-loop review utilities for HireVerify AI."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langgraph.types import interrupt


VALID_DECISIONS = {
    "approve",
    "reject_finding",
    "request_documents",
}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def human_review_required(state: dict[str, Any]) -> bool:
    """Determine whether the workflow requires human review."""

    workflow = state.get("workflow") or {}
    extraction = state.get("extraction") or {}
    verification = state.get("verification") or {}
    discrepancies = state.get("discrepancies") or {}

    recommendations = verification.get("review_recommendations")

    recommendation_review_required = False

    if recommendations is not None:
        if hasattr(recommendations, "review_required"):
            recommendation_review_required = (
                recommendations.review_required
            )
        elif isinstance(recommendations, dict):
            recommendation_review_required = bool(
                recommendations.get("review_required")
            )

    discrepancy_result = discrepancies.get(
        "discrepancy_result"
    )

    discrepancy_count = 0

    if discrepancy_result is not None:
        if hasattr(discrepancy_result, "total_discrepancies"):
            discrepancy_count = (
                discrepancy_result.total_discrepancies
            )
        elif isinstance(discrepancy_result, dict):
            discrepancy_count = discrepancy_result.get(
                "total_discrepancies", 0
            )

    extraction_review = bool(
        extraction.get("failed_document_ids")
        or extraction.get("warnings")
    )

    return bool(
        workflow.get("human_review_required")
        or recommendation_review_required
        or discrepancy_count
        or extraction_review
    )


def build_review_payload(state: dict[str, Any]) -> dict[str, Any]:
    """Build a structured payload for the reviewer."""

    candidate = state.get("candidate") or {}
    verification = state.get("verification") or {}
    discrepancies = state.get("discrepancies") or {}
    extraction = state.get("extraction") or {}

    recommendations = verification.get(
        "review_recommendations"
    )

    if hasattr(recommendations, "model_dump"):
        recommendations = recommendations.model_dump()

    discrepancy_result = discrepancies.get(
        "discrepancy_result"
    )

    if hasattr(discrepancy_result, "model_dump"):
        discrepancy_result = discrepancy_result.model_dump()

    failed_document_ids = (
        extraction.get("failed_document_ids") or []
    )

    return {
        "candidate_id": candidate.get("candidate_id"),
        "job_id": candidate.get("job_id"),
        "review_reasons": (
            state.get("workflow", {}).get("review_reasons")
            or []
        ),
        "recommendations": recommendations,
        "discrepancies": discrepancy_result,
        "failed_document_ids": failed_document_ids,
        "documents": candidate.get("documents") or [],
        "instructions": (
            "Review verification findings and supporting evidence. "
            "This is not a final candidate rejection decision."
        ),
    }


def human_review_node(state: dict[str, Any]) -> dict[str, Any]:
    """Interrupt execution and await an explicit reviewer response."""

    payload = build_review_payload(state)

    response = interrupt(payload)

    if not isinstance(response, dict):
        raise ValueError(
            "Human review response must be a dictionary."
        )

    decision = response.get("decision")

    if decision not in VALID_DECISIONS:
        raise ValueError(
            f"Invalid human review decision: {decision}"
        )

    reviewer_id = response.get("reviewer_id")

    if not reviewer_id:
        raise ValueError(
            "reviewer_id is required for a review decision."
        )

    comments = response.get("comments", "")
    finding_id = response.get("finding_id")
    requested_documents = response.get(
        "requested_documents", []
    )

    if decision == "reject_finding" and not finding_id:
        raise ValueError(
            "finding_id is required when rejecting a finding."
        )

    if decision == "request_documents" and not requested_documents:
        raise ValueError(
            "At least one document must be specified "
            "when requesting additional documents."
        )

    record = {
        "decision_id": f"HR-{uuid4().hex[:12].upper()}",
        "decision": decision,
        "reviewer_id": reviewer_id,
        "comments": comments,
        "timestamp": _timestamp(),
        "finding_id": finding_id,
        "requested_documents": requested_documents,
    }

    human_review = state.get("human_review") or {}

    existing_decisions = list(
        human_review.get("decisions") or []
    )

    existing_comments = list(
        human_review.get("comments") or []
    )

    existing_requested = list(
        human_review.get("requested_documents") or []
    )

    existing_findings = list(
        human_review.get("reviewed_findings") or []
    )

    if comments:
        existing_comments.append(comments)

    if requested_documents:
        existing_requested.extend(requested_documents)

    if decision == "reject_finding":
        existing_findings.append(
            {
                "finding_id": finding_id,
                "reviewer_id": reviewer_id,
                "decision": "rejected",
                "comments": comments,
                "timestamp": record["timestamp"],
            }
        )

    if decision == "approve":
        review_status = "approved"

    elif decision == "reject_finding":
        review_status = "finding_rejected"

    else:
        review_status = "documents_requested"

    return {
        "human_review": {
            **human_review,
            "review_required": True,
            "review_status": review_status,
            "decisions": existing_decisions + [record],
            "comments": existing_comments,
            "requested_documents": existing_requested,
            "reviewed_findings": existing_findings,
        },
        "workflow": {
            **(state.get("workflow") or {}),
            "human_review_required": (
                decision == "request_documents"
            ),
            "human_review_status": "completed",
            "status": "running",
        },
        "events": [
            {
                "timestamp": record["timestamp"],
                "node": "human_review",
                "event_type": "review_decision",
                "message": (
                    f"Reviewer submitted decision: {decision}"
                ),
                "details": record,
            }
        ],
    }

    response = interrupt(payload)

    if not isinstance(response, dict):
        raise ValueError(
            "Human review response must be a dictionary."
        )

    decision = response.get("decision")

    if decision not in VALID_DECISIONS:
        raise ValueError(
            f"Invalid human review decision: {decision}"
        )

    reviewer_id = response.get("reviewer_id")

    if not reviewer_id:
        raise ValueError(
            "reviewer_id is required for a review decision."
        )

    comments = response.get("comments", "")
    finding_id = response.get("finding_id")
    requested_documents = response.get(
        "requested_documents", []
    )

    if decision == "reject_finding" and not finding_id:
        raise ValueError(
            "finding_id is required when rejecting a finding."
        )

    if decision == "request_documents" and not requested_documents:
        raise ValueError(
            "At least one document must be specified "
            "when requesting additional documents."
        )

    record = {
        "decision_id": f"HR-{uuid4().hex[:12].upper()}",
        "decision": decision,
        "reviewer_id": reviewer_id,
        "comments": comments,
        "timestamp": _timestamp(),
        "finding_id": finding_id,
        "requested_documents": requested_documents,
    }

    human_review = state.get("human_review") or {}

    existing_decisions = list(
        human_review.get("decisions") or []
    )

    existing_comments = list(
        human_review.get("comments") or []
    )

    existing_requested = list(
        human_review.get("requested_documents") or []
    )

    existing_findings = list(
        human_review.get("reviewed_findings") or []
    )

    if comments:
        existing_comments.append(comments)

    if requested_documents:
        existing_requested.extend(requested_documents)

    if decision == "reject_finding":
        existing_findings.append(
            {
                "finding_id": finding_id,
                "reviewer_id": reviewer_id,
                "decision": "rejected",
                "comments": comments,
                "timestamp": record["timestamp"],
            }
        )

    if decision == "approve":
        review_status = "approved"

    elif decision == "reject_finding":
        review_status = "finding_rejected"

    else:
        review_status = "documents_requested"

    return {
        "human_review": {
            **human_review,
            "review_required": True,
            "review_status": review_status,
            "decisions": existing_decisions + [record],
            "comments": existing_comments,
            "requested_documents": existing_requested,
            "reviewed_findings": existing_findings,
        },
        "workflow": {
            **(state.get("workflow") or {}),
            "human_review_required": (
                decision == "request_documents"
            ),
            "human_review_status": "completed",
            "status": "running",
        },
        "events": [
            {
                "timestamp": record["timestamp"],
                "node": "human_review",
                "event_type": "review_decision",
                "message": (
                    f"Reviewer submitted decision: {decision}"
                ),
                "details": record,
            }
        ],
    }