"""Structured execution reporting for the HireVerify agent workflow."""

from __future__ import annotations

from datetime import datetime
from typing import Any


AGENT_SECTIONS = {
    "extraction": "Document Extraction",
    "qualification": "Qualification Analysis",
    "verification": "Document Verification",
    "discrepancies": "Discrepancy Detection",
    "rag": "Policy Research",
    "report": "Report Generation",
}


def _safe_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None


def _duration_seconds(
    started_at: Any,
    completed_at: Any,
) -> float | None:
    start = _parse_timestamp(started_at)
    end = _parse_timestamp(completed_at)

    if start is None or end is None:
        return None

    try:
        return round((end - start).total_seconds(), 3)
    except TypeError:
        return None


def _section_warnings(state: dict[str, Any]) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []

    for section_key, section_name in AGENT_SECTIONS.items():
        section = _safe_dict(state.get(section_key))

        raw_warnings = section.get("warnings", [])

        if not isinstance(raw_warnings, list):
            warnings.append(
                {
                    "agent": section_key,
                    "message": (
                        "Warnings field was not a list "
                        "and could not be fully processed."
                    ),
                }
            )
            continue

        for warning in raw_warnings:
            warnings.append(
                {
                    "agent": section_key,
                    "agent_name": section_name,
                    "message": str(warning),
                }
            )

        validation_errors = section.get("validation_errors")

        if isinstance(validation_errors, list):
            for error in validation_errors:
                warnings.append(
                    {
                        "agent": section_key,
                        "agent_name": section_name,
                        "message": str(error),
                        "type": "validation_error",
                    }
                )

    return warnings


def _agent_statuses(state: dict[str, Any]) -> dict[str, Any]:
    statuses: dict[str, Any] = {}

    for section_key, section_name in AGENT_SECTIONS.items():
        section = _safe_dict(state.get(section_key))

        statuses[section_key] = {
            "name": section_name,
            "status": section.get("status", "not_started"),
            "warnings_count": (
                len(section.get("warnings", []))
                if isinstance(section.get("warnings"), list)
                else None
            ),
        }

    return statuses


def _summarize_events(state: dict[str, Any]) -> list[dict[str, Any]]:
    events = _safe_list(state.get("events"))

    normalized: list[dict[str, Any]] = []

    for event in events:
        if not isinstance(event, dict):
            continue

        normalized.append(
            {
                "timestamp": event.get("timestamp"),
                "node": event.get("node"),
                "event_type": event.get("event_type"),
                "message": event.get("message"),
                "details": event.get("details", {}),
            }
        )

    return normalized


def _summarize_errors(state: dict[str, Any]) -> list[dict[str, Any]]:
    errors = _safe_list(state.get("errors"))

    normalized: list[dict[str, Any]] = []

    for error in errors:
        if not isinstance(error, dict):
            continue

        normalized.append(
            {
                "timestamp": error.get("timestamp"),
                "node": error.get("node"),
                "error_type": error.get("error_type"),
                "message": error.get("message"),
                "recoverable": error.get("recoverable"),
            }
        )

    return normalized


def _human_review_summary(state: dict[str, Any]) -> dict[str, Any]:
    review = _safe_dict(state.get("human_review"))
    workflow = _safe_dict(state.get("workflow"))

    return {
        "required": bool(
            review.get("review_required")
            or workflow.get("human_review_required")
        ),
        "review_status": review.get("review_status"),
        "decisions_count": len(_safe_list(review.get("decisions"))),
        "requested_documents": _safe_list(
            review.get("requested_documents")
        ),
        "comments_count": len(_safe_list(review.get("comments"))),
    }


def _candidate_summary(state: dict[str, Any]) -> dict[str, Any]:
    candidate = _safe_dict(state.get("candidate"))

    documents = _safe_list(candidate.get("documents"))

    return {
        "candidate_id": candidate.get("candidate_id"),
        "document_count": len(documents),
    }


def _evaluation_summary(
    evaluation: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(evaluation, dict):
        return None

    return {
        "total_checks": evaluation.get("total_checks"),
        "passed_checks": evaluation.get("passed_checks"),
        "failed_checks": evaluation.get("failed_checks"),
        "pass_rate": evaluation.get("pass_rate"),
        "overall_passed": evaluation.get("overall_passed"),
        "by_agent": evaluation.get("by_agent"),
    }


def build_agent_execution_report(
    state: dict[str, Any],
    evaluation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a structured report from the workflow state."""

    if not isinstance(state, dict):
        raise TypeError("state must be a dictionary.")

    workflow = _safe_dict(state.get("workflow"))

    started_at = workflow.get("started_at")
    completed_at = workflow.get("completed_at")

    duration = _duration_seconds(
        started_at,
        completed_at,
    )

    statuses = _agent_statuses(state)
    warnings = _section_warnings(state)
    events = _summarize_events(state)
    errors = _summarize_errors(state)
    review = _human_review_summary(state)

    workflow_status = workflow.get("status", "unknown")

    report = {
        "report_type": "hireverify_agent_execution_report",
        "report_version": "1.0",
        "generated_at": datetime.now().astimezone().isoformat(),
        "workflow": {
            "run_id": workflow.get("run_id"),
            "status": workflow_status,
            "current_node": workflow.get("current_node"),
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_seconds": duration,
            "retry_count": workflow.get("retry_count", 0),
            "human_review_required": review["required"],
        },
        "candidate": _candidate_summary(state),
        "agents": statuses,
        "execution": {
            "events_count": len(events),
            "events": events,
            "errors_count": len(errors),
            "errors": errors,
            "warnings_count": len(warnings),
            "warnings": warnings,
        },
        "human_review": review,
        "evaluation": _evaluation_summary(evaluation),
        "summary": {
            "workflow_status": workflow_status,
            "agent_count": len(statuses),
            "failed_agents": [
                key
                for key, value in statuses.items()
                if value["status"] == "failed"
            ],
            "completed_agents": [
                key
                for key, value in statuses.items()
                if value["status"] == "completed"
            ],
            "overall_execution_success": (
                workflow_status == "completed"
                and not errors
                and not any(
                    value["status"] == "failed"
                    for value in statuses.values()
                )
            ),
        },
    }

    return report


def render_agent_execution_report_markdown(
    report: dict[str, Any],
) -> str:
    """Render the structured execution report as Markdown."""

    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary.")

    workflow = _safe_dict(report.get("workflow"))
    candidate = _safe_dict(report.get("candidate"))
    agents = _safe_dict(report.get("agents"))
    execution = _safe_dict(report.get("execution"))
    summary = _safe_dict(report.get("summary"))
    review = _safe_dict(report.get("human_review"))
    evaluation = _safe_dict(report.get("evaluation"))

    lines = [
        "# HireVerify Agent Execution Report",
        "",
        "## Workflow Summary",
        "",
        f"- **Run ID:** {workflow.get('run_id') or 'N/A'}",
        f"- **Status:** {workflow.get('status') or 'unknown'}",
        f"- **Current Node:** {workflow.get('current_node') or 'N/A'}",
        f"- **Started At:** {workflow.get('started_at') or 'N/A'}",
        f"- **Completed At:** {workflow.get('completed_at') or 'N/A'}",
        f"- **Duration:** {workflow.get('duration_seconds') if workflow.get('duration_seconds') is not None else 'N/A'} seconds",
        f"- **Retry Count:** {workflow.get('retry_count', 0)}",
        "",
        "## Candidate Context",
        "",
        f"- **Candidate ID:** {candidate.get('candidate_id') or 'N/A'}",
        f"- **Documents Submitted:** {candidate.get('document_count', 0)}",
        "",
        "## Agent Execution Status",
        "",
        "| Agent | Status | Warnings |",
        "|---|---|---:|",
    ]

    for key, value in agents.items():
        if not isinstance(value, dict):
            continue

        lines.append(
            "| "
            + str(value.get("name", key))
            + " | "
            + str(value.get("status", "unknown"))
            + " | "
            + str(value.get("warnings_count", "N/A"))
            + " |"
        )

    lines.extend(
        [
            "",
            "## Execution Metrics",
            "",
            f"- **Events:** {execution.get('events_count', 0)}",
            f"- **Errors:** {execution.get('errors_count', 0)}",
            f"- **Warnings:** {execution.get('warnings_count', 0)}",
            f"- **Overall Execution Success:** {summary.get('overall_execution_success', False)}",
            "",
            "## Human Review",
            "",
            f"- **Required:** {review.get('required', False)}",
            f"- **Review Status:** {review.get('review_status') or 'N/A'}",
            f"- **Decisions Recorded:** {review.get('decisions_count', 0)}",
            f"- **Documents Requested:** {len(_safe_list(review.get('requested_documents')))}",
            "",
        ]
    )

    if evaluation:
        lines.extend(
            [
                "## Agent Output Evaluation",
                "",
                f"- **Checks:** {evaluation.get('total_checks', 'N/A')}",
                f"- **Passed:** {evaluation.get('passed_checks', 'N/A')}",
                f"- **Failed:** {evaluation.get('failed_checks', 'N/A')}",
                f"- **Pass Rate:** {evaluation.get('pass_rate', 'N/A')}",
                f"- **Overall Passed:** {evaluation.get('overall_passed', 'N/A')}",
                "",
            ]
        )

    lines.extend(
        [
            "## Errors",
            "",
        ]
    )

    errors = _safe_list(execution.get("errors"))

    if not errors:
        lines.append("No workflow errors recorded.")
    else:
        for error in errors:
            if isinstance(error, dict):
                lines.append(
                    "- "
                    + str(error.get("node") or "Unknown node")
                    + ": "
                    + str(error.get("message") or "Unknown error")
                )

    lines.extend(
        [
            "",
            "## Warnings",
            "",
        ]
    )

    warnings = _safe_list(execution.get("warnings"))

    if not warnings:
        lines.append("No warnings recorded.")
    else:
        for warning in warnings:
            if isinstance(warning, dict):
                lines.append(
                    "- **"
                    + str(warning.get("agent_name") or warning.get("agent"))
                    + ":** "
                    + str(warning.get("message"))
                )

    lines.extend(
        [
            "",
            "## Execution Events",
            "",
        ]
    )

    events = _safe_list(execution.get("events"))

    if not events:
        lines.append("No execution events recorded.")
    else:
        for event in events:
            if isinstance(event, dict):
                lines.append(
                    "- "
                    + str(event.get("timestamp") or "N/A")
                    + " | "
                    + str(event.get("node") or "N/A")
                    + " | "
                    + str(event.get("event_type") or "N/A")
                    + " | "
                    + str(event.get("message") or "")
                )

    lines.extend(
        [
            "",
            "## Final Summary",
            "",
            f"- **Workflow Status:** {summary.get('workflow_status') or 'unknown'}",
            f"- **Completed Agents:** {len(_safe_list(summary.get('completed_agents')))}",
            f"- **Failed Agents:** {len(_safe_list(summary.get('failed_agents')))}",
            "",
            "---",
            "",
            "This report summarizes workflow execution and agent output integrity. "
            "It is not a hiring decision.",
            "",
        ]
    )

    return "\n".join(lines)