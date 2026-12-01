
"""Tests for bounded agent retry behavior."""

import pytest

from backend.app.agents.workflow_graph import (
    _run_agent,
)


def test_agent_retries_and_records_retry_events(monkeypatch):
    monkeypatch.setattr(
        "backend.app.agents.workflow_graph.RETRY_DELAY_SECONDS",
        0,
    )

    monkeypatch.setattr(
        "backend.app.agents.workflow_graph.MAX_AGENT_ATTEMPTS",
        3,
    )

    calls = {"count": 0}

    def fake_agent(state):
        calls["count"] += 1

        if calls["count"] < 3:
            raise RuntimeError("Temporary failure")

        return {
            "extraction": {
                "status": "completed",
            }
        }

    result = _run_agent(
        state={
            "workflow": {
                "retry_count": 0,
            }
        },
        agent=fake_agent,
        node_name="extraction",
    )

    assert calls["count"] == 3

    assert result["extraction"]["status"] == "completed"

    assert result["workflow"]["retry_count"] >= 2

    events = result.get("events", [])

    assert any(
        event.get("event_type") == "node_retry"
        for event in events
    )


def test_agent_failure_after_max_retries(monkeypatch):
    monkeypatch.setattr(
        "backend.app.agents.workflow_graph.RETRY_DELAY_SECONDS",
        0,
    )

    monkeypatch.setattr(
        "backend.app.agents.workflow_graph.MAX_AGENT_ATTEMPTS",
        2,
    )

    calls = {"count": 0}

    def failing_agent(state):
        calls["count"] += 1
        raise RuntimeError("Permanent failure")

    result = _run_agent(
        state={
            "workflow": {
                "retry_count": 0,
            }
        },
        agent=failing_agent,
        node_name="extraction",
    )

    assert calls["count"] == 2

    events = result.get("events", [])

    assert any(
        event.get("event_type") == "node_failed"
        for event in events
    )


def test_agent_succeeds_without_retry(monkeypatch):
    monkeypatch.setattr(
        "backend.app.agents.workflow_graph.RETRY_DELAY_SECONDS",
        0,
    )

    monkeypatch.setattr(
        "backend.app.agents.workflow_graph.MAX_AGENT_ATTEMPTS",
        3,
    )

    calls = {"count": 0}

    def successful_agent(state):
        calls["count"] += 1

        return {
            "extraction": {
                "status": "completed",
            }
        }

    result = _run_agent(
        state={
            "workflow": {
                "retry_count": 0,
            }
        },
        agent=successful_agent,
        node_name="extraction",
    )

    assert calls["count"] == 1
    assert result["extraction"]["status"] == "completed"

    assert not any(
        event.get("event_type") == "node_retry"
        for event in result.get("events", [])
    )
