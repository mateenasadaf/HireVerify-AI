
"""Tests for workflow checkpoint recovery."""

from uuid import uuid4

import pytest

from backend.app.agents.state_updates import (
    create_initial_state,
)
from backend.app.agents.workflow_runner import (
    start_workflow,
    recover_workflow,
    get_workflow_status,
)


def test_real_workflow_checkpoint_recovery():
    run_id = f"HV-{uuid4().hex[:12]}"
    key = f"recovery-{uuid4().hex}"

    state = create_initial_state(
        candidate_id="CAND001",
        job_id="JOB001",
        documents=[],
        run_id=run_id,
        idempotency_key=key,
    )

    result = start_workflow(
        state,
        idempotency_key=key,
    )

    assert result.run_id == run_id
    assert result.thread_id == f"hireverify:{run_id}"
    assert result.state is not None

    recovered = recover_workflow(
        run_id=run_id,
    )

    assert recovered.run_id == run_id
    assert recovered.thread_id == result.thread_id
    assert recovered.state is not None

    status = get_workflow_status(
        run_id=run_id,
    )

    assert status["run_id"] == run_id
    assert status["state"] is not None


def test_recovery_of_unknown_run_rejected():
    unknown_run_id = f"HV-UNKNOWN-{uuid4().hex}"

    with pytest.raises(ValueError):
        recover_workflow(
            run_id=unknown_run_id,
        )


def test_status_of_unknown_run_rejected():
    unknown_run_id = f"HV-UNKNOWN-{uuid4().hex}"

    with pytest.raises(ValueError):
        get_workflow_status(
            run_id=unknown_run_id,
        )
