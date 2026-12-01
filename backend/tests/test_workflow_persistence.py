
"""Tests for workflow persistence helpers."""

import pytest

from backend.app.agents.workflow_persistence import (
    make_graph_config,
    resolve_thread_id,
)


def test_thread_id_is_stable():
    run_id = "HV-TEST123"

    assert resolve_thread_id(run_id) == (
        "hireverify:HV-TEST123"
    )


def test_thread_id_rejects_empty_run_id():
    with pytest.raises(ValueError):
        resolve_thread_id("")


def test_thread_id_rejects_whitespace_run_id():
    with pytest.raises(ValueError):
        resolve_thread_id("   ")


def test_graph_config_contains_thread_id():
    config = make_graph_config("HV-TEST123")

    assert config["configurable"]["thread_id"] == (
        "hireverify:HV-TEST123"
    )


def test_graph_config_is_consistent():
    run_id = "HV-CONSISTENCY123"

    assert make_graph_config(run_id) == {
        "configurable": {
            "thread_id": resolve_thread_id(run_id)
        }
    }
