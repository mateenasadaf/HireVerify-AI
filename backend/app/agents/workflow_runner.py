
"""Workflow execution, idempotency, recovery and resume."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Any

from langgraph.types import Command

from backend.app.agents.workflow_graph import hireverify_graph
from backend.app.agents.workflow_persistence import (
    connection_lock,
    get_connection,
    make_graph_config,
    resolve_thread_id,
)


@dataclass
class WorkflowRunResult:
    run_id: str
    thread_id: str
    state: dict[str, Any] | None
    duplicate: bool = False
    interrupted: bool = False


_REGISTRY_INITIALIZED = False


def _setup_registry() -> None:
    """Create the idempotency registry if it does not exist."""
    global _REGISTRY_INITIALIZED

    if _REGISTRY_INITIALIZED:
        return

    connection = get_connection()

    with connection_lock():
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS workflow_registry (
                idempotency_key TEXT PRIMARY KEY,
                run_id TEXT NOT NULL UNIQUE,
                candidate_id TEXT,
                job_id TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.commit()

    _REGISTRY_INITIALIZED = True


def register_workflow(
    *,
    run_id: str,
    idempotency_key: str,
    candidate_id: str | None,
    job_id: str | None,
) -> tuple[str, bool]:
    """
    Register a workflow submission.

    Returns:
        (registered_run_id, duplicate)

    Raises:
        ValueError: if the idempotency key is reused for another
                    candidate/job combination.
    """
    if not idempotency_key or not idempotency_key.strip():
        raise ValueError("idempotency_key is required")

    if not run_id or not run_id.strip():
        raise ValueError("run_id is required")

    _setup_registry()

    connection = get_connection()

    with connection_lock():
        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT run_id, candidate_id, job_id
            FROM workflow_registry
            WHERE idempotency_key = ?
            """,
            (idempotency_key,),
        )

        existing = cursor.fetchone()

        if existing:
            existing_run_id, existing_candidate, existing_job = existing

            if (
                existing_candidate != candidate_id
                or existing_job != job_id
            ):
                raise ValueError(
                    "Idempotency key already exists for a "
                    "different candidate/job combination."
                )

            return existing_run_id, True

        cursor.execute(
            """
            INSERT INTO workflow_registry (
                idempotency_key,
                run_id,
                candidate_id,
                job_id
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                idempotency_key,
                run_id,
                candidate_id,
                job_id,
            ),
        )

        connection.commit()

        return run_id, False


def _get_registry_entry(
    run_id: str,
) -> tuple[str, str | None, str | None] | None:
    _setup_registry()

    connection = get_connection()

    with connection_lock():
        cursor = connection.execute(
            """
            SELECT idempotency_key, candidate_id, job_id
            FROM workflow_registry
            WHERE run_id = ?
            """,
            (run_id,),
        )

        return cursor.fetchone()


def _get_state_snapshot(
    run_id: str,
) -> dict[str, Any] | None:
    """Retrieve the latest checkpoint state for a run."""
    config = make_graph_config(run_id)

    snapshot = hireverify_graph.get_state(config)

    if snapshot is None:
        return None

    return snapshot.values or None


def _is_interrupted(run_id: str) -> bool:
    """Check whether a graph currently has pending interruptions."""
    config = make_graph_config(run_id)

    snapshot = hireverify_graph.get_state(config)

    if snapshot is None:
        return False

    return bool(snapshot.next)


def start_workflow(
    state: dict[str, Any],
    *,
    idempotency_key: str,
) -> WorkflowRunResult:
    """Start a workflow with persistent checkpointing and idempotency."""
    workflow = state.get("workflow") or {}

    run_id = workflow.get("run_id")

    if not run_id:
        raise ValueError(
            "Workflow state must contain workflow.run_id"
        )

    candidate_state = state.get("candidate") or {}

    candidate_id = (
        state.get("candidate_id")
        or candidate_state.get("candidate_id")
    )

    job_id = (
        state.get("job_id")
        or candidate_state.get("job_id")
    )

    registered_run_id, duplicate = register_workflow(
        run_id=run_id,
        idempotency_key=idempotency_key,
        candidate_id=candidate_id,
        job_id=job_id,
    )

    thread_id = resolve_thread_id(registered_run_id)

    config = make_graph_config(registered_run_id)

    if duplicate:
        saved_state = _get_state_snapshot(registered_run_id)

        return WorkflowRunResult(
            run_id=registered_run_id,
            thread_id=thread_id,
            state=saved_state,
            duplicate=True,
            interrupted=_is_interrupted(registered_run_id),
        )

    state["workflow"]["run_id"] = registered_run_id
    state["workflow"]["idempotency_key"] = idempotency_key

    result = hireverify_graph.invoke(
        state,
        config=config,
    )

    saved_state = _get_state_snapshot(registered_run_id)

    return WorkflowRunResult(
        run_id=registered_run_id,
        thread_id=thread_id,
        state=saved_state or result,
        duplicate=False,
        interrupted=_is_interrupted(registered_run_id),
    )


def recover_workflow(
    *,
    run_id: str,
) -> WorkflowRunResult:
    """Retrieve an existing persisted workflow."""
    registry_entry = _get_registry_entry(run_id)

    if registry_entry is None:
        raise ValueError(
            f"Workflow run {run_id} was not found."
        )

    config = make_graph_config(run_id)

    saved_state = _get_state_snapshot(run_id)

    return WorkflowRunResult(
        run_id=run_id,
        thread_id=resolve_thread_id(run_id),
        state=saved_state,
        duplicate=False,
        interrupted=_is_interrupted(run_id),
    )


def resume_workflow(
    *,
    run_id: str,
    resume_value: Any,
) -> WorkflowRunResult:
    """Resume an interrupted workflow using a LangGraph Command."""
    registry_entry = _get_registry_entry(run_id)

    if registry_entry is None:
        raise ValueError(
            f"Workflow run {run_id} was not found."
        )

    config = make_graph_config(run_id)

    if not _is_interrupted(run_id):
        raise ValueError(
            f"Workflow {run_id} is not currently interrupted."
        )

    result = hireverify_graph.invoke(
        Command(resume=resume_value),
        config=config,
    )

    saved_state = _get_state_snapshot(run_id)

    return WorkflowRunResult(
        run_id=run_id,
        thread_id=resolve_thread_id(run_id),
        state=saved_state or result,
        duplicate=False,
        interrupted=_is_interrupted(run_id),
    )


def get_workflow_status(
    *,
    run_id: str,
) -> dict[str, Any]:
    """Return workflow state and execution status."""
    registry_entry = _get_registry_entry(run_id)

    if registry_entry is None:
        raise ValueError(
            f"Workflow run {run_id} was not found."
        )

    config = make_graph_config(run_id)

    snapshot = hireverify_graph.get_state(config)

    if snapshot is None:
        return {
            "run_id": run_id,
            "thread_id": resolve_thread_id(run_id),
            "status": "not_started",
            "state": None,
            "interrupted": False,
        }

    values = snapshot.values or {}
    workflow = values.get("workflow") or {}

    if snapshot.next:
        status = "interrupted"
    else:
        status = workflow.get("status", "unknown")

    return {
        "run_id": run_id,
        "thread_id": resolve_thread_id(run_id),
        "status": status,
        "state": values,
        "interrupted": bool(snapshot.next),
        "next": snapshot.next,
    }
