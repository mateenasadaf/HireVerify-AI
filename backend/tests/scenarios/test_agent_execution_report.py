"""Tests for HireVerify Agent Execution Reports."""

from datetime import datetime, timezone

import pytest

from backend.app.evaluation.agent_execution_report import (
    build_agent_execution_report,
    render_agent_execution_report_markdown,
)


def sample_state():
    return {
        "candidate": {
            "candidate_id": "CAND-001",
            "documents": [
                {"document_type": "resume"},
                {"document_type": "transcript"},
                {"document_type": "certificate"},
            ],
        },
        "extraction": {
            "status": "completed",
            "warnings": [],
        },
        "qualification": {
            "status": "completed",
            "warnings": [],
        },
        "verification": {
            "status": "completed",
            "warnings": [],
        },
        "discrepancies": {
            "status": "completed",
            "warnings": [],
        },
        "rag": {
            "status": "completed",
            "warnings": [],
        },
        "report": {
            "status": "completed",
            "warnings": [],
            "validation_errors": [],
        },
        "human_review": {
            "review_required": False,
            "review_status": "not_required",
            "decisions": [],
            "comments": [],
            "requested_documents": [],
        },
        "workflow": {
            "run_id": "RUN-001",
            "status": "completed",
            "current_node": "END",
            "started_at": "2026-01-01T10:00:00+00:00",
            "completed_at": "2026-01-01T10:00:10+00:00",
            "retry_count": 0,
            "human_review_required": False,
        },
        "events": [
            {
                "timestamp": "2026-01-01T10:00:00+00:00",
                "node": "workflow_entry",
                "event_type": "workflow_started",
                "message": "Workflow started.",
                "details": {},
            },
            {
                "timestamp": "2026-01-01T10:00:10+00:00",
                "node": "workflow_finalizer",
                "event_type": "workflow_terminated",
                "message": "Workflow terminated.",
                "details": {},
            },
        ],
        "errors": [],
    }


def test_report_type_and_version():
    report = build_agent_execution_report(sample_state())

    assert report["report_type"] == (
        "hireverify_agent_execution_report"
    )
    assert report["report_version"] == "1.0"


def test_workflow_metadata_is_preserved():
    report = build_agent_execution_report(sample_state())

    workflow = report["workflow"]

    assert workflow["run_id"] == "RUN-001"
    assert workflow["status"] == "completed"
    assert workflow["current_node"] == "END"
    assert workflow["retry_count"] == 0


def test_duration_is_calculated():
    report = build_agent_execution_report(sample_state())

    assert report["workflow"]["duration_seconds"] == 10.0


def test_duration_missing_timestamps_returns_none():
    state = sample_state()
    state["workflow"]["started_at"] = None
    state["workflow"]["completed_at"] = None

    report = build_agent_execution_report(state)

    assert report["workflow"]["duration_seconds"] is None


def test_candidate_summary():
    report = build_agent_execution_report(sample_state())

    assert report["candidate"]["candidate_id"] == "CAND-001"
    assert report["candidate"]["document_count"] == 3


def test_agent_statuses_are_present():
    report = build_agent_execution_report(sample_state())

    assert len(report["agents"]) == 6

    assert report["agents"]["extraction"]["status"] == "completed"
    assert report["agents"]["qualification"]["status"] == "completed"
    assert report["agents"]["verification"]["status"] == "completed"
    assert report["agents"]["discrepancies"]["status"] == "completed"
    assert report["agents"]["rag"]["status"] == "completed"
    assert report["agents"]["report"]["status"] == "completed"


def test_completed_agents_are_summarized():
    report = build_agent_execution_report(sample_state())

    assert len(report["summary"]["completed_agents"]) == 6
    assert report["summary"]["failed_agents"] == []


def test_successful_workflow_has_overall_success():
    report = build_agent_execution_report(sample_state())

    assert report["summary"]["overall_execution_success"] is True


def test_failed_workflow_has_overall_failure():
    state = sample_state()
    state["workflow"]["status"] = "failed"

    report = build_agent_execution_report(state)

    assert report["summary"]["overall_execution_success"] is False


def test_failed_agent_is_identified():
    state = sample_state()
    state["verification"]["status"] = "failed"

    report = build_agent_execution_report(state)

    assert "verification" in report["summary"]["failed_agents"]
    assert report["summary"]["overall_execution_success"] is False


def test_errors_are_summarized():
    state = sample_state()
    state["errors"] = [
        {
            "timestamp": "2026-01-01T10:00:05+00:00",
            "node": "verification",
            "error_type": "ValueError",
            "message": "Verification failed.",
            "recoverable": False,
        }
    ]

    report = build_agent_execution_report(state)

    assert report["execution"]["errors_count"] == 1
    assert report["execution"]["errors"][0]["node"] == "verification"
    assert report["execution"]["errors"][0]["error_type"] == "ValueError"


def test_events_are_summarized():
    report = build_agent_execution_report(sample_state())

    assert report["execution"]["events_count"] == 2
    assert report["execution"]["events"][0]["node"] == "workflow_entry"


def test_warning_aggregation():
    state = sample_state()
    state["extraction"]["warnings"] = ["Extraction warning"]
    state["rag"]["warnings"] = ["Retrieval warning"]

    report = build_agent_execution_report(state)

    assert report["execution"]["warnings_count"] == 2


def test_validation_errors_are_included_as_warnings():
    state = sample_state()
    state["report"]["validation_errors"] = [
        "Report validation failed."
    ]

    report = build_agent_execution_report(state)

    assert report["execution"]["warnings_count"] == 1
    assert report["execution"]["warnings"][0]["type"] == (
        "validation_error"
    )


def test_invalid_warning_type_is_handled():
    state = sample_state()
    state["verification"]["warnings"] = "not-a-list"

    report = build_agent_execution_report(state)

    assert report["execution"]["warnings_count"] == 1


def test_human_review_required_is_detected():
    state = sample_state()
    state["human_review"]["review_required"] = True
    state["workflow"]["human_review_required"] = True

    report = build_agent_execution_report(state)

    assert report["human_review"]["required"] is True


def test_human_review_summary():
    state = sample_state()
    state["human_review"] = {
        "review_required": True,
        "review_status": "documents_requested",
        "decisions": [{"decision": "request_documents"}],
        "comments": ["Please provide transcript."],
        "requested_documents": ["transcript"],
    }

    report = build_agent_execution_report(state)

    assert report["human_review"]["review_status"] == (
        "documents_requested"
    )
    assert report["human_review"]["decisions_count"] == 1
    assert report["human_review"]["comments_count"] == 1
    assert report["human_review"]["requested_documents"] == [
        "transcript"
    ]


def test_evaluation_summary_is_attached():
    evaluation = {
        "total_checks": 21,
        "passed_checks": 20,
        "failed_checks": 1,
        "pass_rate": 95.24,
        "overall_passed": False,
        "by_agent": {
            "extraction": {
                "passed": 5,
                "failed": 0,
            }
        },
        "checks": [],
    }

    report = build_agent_execution_report(
        sample_state(),
        evaluation=evaluation,
    )

    assert report["evaluation"]["total_checks"] == 21
    assert report["evaluation"]["failed_checks"] == 1
    assert report["evaluation"]["overall_passed"] is False


def test_evaluation_can_be_omitted():
    report = build_agent_execution_report(sample_state())

    assert report["evaluation"] is None


def test_empty_state_is_supported():
    report = build_agent_execution_report({})

    assert report["candidate"]["document_count"] == 0
    assert report["execution"]["events_count"] == 0
    assert report["execution"]["errors_count"] == 0
    assert report["summary"]["overall_execution_success"] is False


def test_non_dictionary_state_raises():
    with pytest.raises(TypeError):
        build_agent_execution_report(None)


def test_markdown_report_contains_sections():
    report = build_agent_execution_report(sample_state())

    markdown = render_agent_execution_report_markdown(report)

    assert "# HireVerify Agent Execution Report" in markdown
    assert "## Workflow Summary" in markdown
    assert "## Candidate Context" in markdown
    assert "## Agent Execution Status" in markdown
    assert "## Human Review" in markdown
    assert "## Final Summary" in markdown


def test_markdown_includes_agent_names():
    report = build_agent_execution_report(sample_state())

    markdown = render_agent_execution_report_markdown(report)

    assert "Document Extraction" in markdown
    assert "Qualification Analysis" in markdown
    assert "Document Verification" in markdown
    assert "Policy Research" in markdown


def test_markdown_includes_evaluation_when_present():
    report = build_agent_execution_report(
        sample_state(),
        evaluation={
            "total_checks": 10,
            "passed_checks": 10,
            "failed_checks": 0,
            "pass_rate": 100,
            "overall_passed": True,
        },
    )

    markdown = render_agent_execution_report_markdown(report)

    assert "## Agent Output Evaluation" in markdown
    assert "**Checks:** 10" in markdown


def test_markdown_handles_missing_errors_and_warnings():
    report = build_agent_execution_report({})

    markdown = render_agent_execution_report_markdown(report)

    assert "No workflow errors recorded." in markdown
    assert "No warnings recorded." in markdown


def test_markdown_includes_event_information():
    report = build_agent_execution_report(sample_state())

    markdown = render_agent_execution_report_markdown(report)

    assert "workflow_started" in markdown
    assert "workflow_terminated" in markdown


def test_markdown_includes_final_status():
    report = build_agent_execution_report(sample_state())

    markdown = render_agent_execution_report_markdown(report)

    assert "Workflow Status" in markdown
    assert "completed" in markdown


def test_report_is_json_serializable():
    import json

    report = build_agent_execution_report(sample_state())

    serialized = json.dumps(report)

    assert isinstance(serialized, str)