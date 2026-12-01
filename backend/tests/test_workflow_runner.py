
"""Tests for workflow runner idempotency."""

from uuid import uuid4

import pytest

from backend.app.agents.workflow_runner import (
    register_workflow,
)


def test_idempotency_registration_and_duplicate():
    key = f"test-idempotency-{uuid4().hex}"
    run_id = f"HV-{uuid4().hex[:12]}"

    first_run_id, first_duplicate = register_workflow(
        run_id=run_id,
        idempotency_key=key,
        candidate_id="CAND001",
        job_id="JOB001",
    )

    second_run_id, second_duplicate = register_workflow(
        run_id=f"HV-{uuid4().hex[:12]}",
        idempotency_key=key,
        candidate_id="CAND001",
        job_id="JOB001",
    )

    assert first_run_id == run_id
    assert first_duplicate is False

    assert second_run_id == run_id
    assert second_duplicate is True


def test_idempotency_key_rejects_different_candidate():
    key = f"test-idempotency-{uuid4().hex}"

    register_workflow(
        run_id=f"HV-{uuid4().hex[:12]}",
        idempotency_key=key,
        candidate_id="CAND001",
        job_id="JOB001",
    )

    with pytest.raises(ValueError):
        register_workflow(
            run_id=f"HV-{uuid4().hex[:12]}",
            idempotency_key=key,
            candidate_id="CAND002",
            job_id="JOB001",
        )


def test_idempotency_key_rejects_different_job():
    key = f"test-idempotency-{uuid4().hex}"

    register_workflow(
        run_id=f"HV-{uuid4().hex[:12]}",
        idempotency_key=key,
        candidate_id="CAND001",
        job_id="JOB001",
    )

    with pytest.raises(ValueError):
        register_workflow(
            run_id=f"HV-{uuid4().hex[:12]}",
            idempotency_key=key,
            candidate_id="CAND001",
            job_id="JOB002",
        )


def test_empty_idempotency_key_rejected():
    with pytest.raises(ValueError):
        register_workflow(
            run_id=f"HV-{uuid4().hex[:12]}",
            idempotency_key="",
            candidate_id="CAND001",
            job_id="JOB001",
        )


def test_empty_run_id_rejected():
    with pytest.raises(ValueError):
        register_workflow(
            run_id="",
            idempotency_key=f"test-{uuid4().hex}",
            candidate_id="CAND001",
            job_id="JOB001",
        )
