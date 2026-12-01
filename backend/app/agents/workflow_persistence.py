
"""Persistent checkpoint infrastructure for HireVerify workflows."""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


_DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "hireverify_workflows.sqlite"
)

DB_PATH = Path(
    os.getenv(
        "HIREVERIFY_WORKFLOW_DB",
        str(_DEFAULT_DB_PATH),
    )
).expanduser().resolve()

DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_connection_lock = threading.RLock()

_connection = sqlite3.connect(
    str(DB_PATH),
    check_same_thread=False,
    timeout=30,
)

_connection.execute("PRAGMA journal_mode=WAL")
_connection.execute("PRAGMA synchronous=FULL")
_connection.execute("PRAGMA busy_timeout=30000")

checkpointer = SqliteSaver(_connection)

# Creates/updates LangGraph checkpoint tables.
checkpointer.setup()


def get_checkpointer():
    """Return the shared persistent checkpointer."""

    return checkpointer


def get_connection():
    """Return the shared database connection.

    Callers must use connection_lock when executing
    concurrent write operations on this connection.
    """

    return _connection


def connection_lock():
    """Return the connection lock."""

    return _connection_lock


def resolve_thread_id(run_id: str) -> str:
    """Convert a HireVerify run ID to a LangGraph thread ID."""

    if not run_id or not run_id.strip():
        raise ValueError("run_id must be provided.")

    return f"hireverify:{run_id.strip()}"


def make_graph_config(run_id: str) -> dict:
    """Create LangGraph configuration for a workflow run."""

    return {
        "configurable": {
            "thread_id": resolve_thread_id(run_id),
        }
    }


def get_checkpoint_state(graph, run_id: str):
    """Retrieve the latest checkpoint for a run."""

    config = make_graph_config(run_id)

    with connection_lock():
        return graph.get_state(config)


def close_checkpoint_connection():
    """Close the shared connection.

    Intended for controlled shutdown and tests.
    """

    with connection_lock():
        _connection.close()
