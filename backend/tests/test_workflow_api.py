"""Tests for Phase 6.5 workflow APIs."""

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api import workflow_routes


client = TestClient(app, raise_server_exceptions=False)


class FakeDatabase:

    def get_candidate(self, candidate_id):
        if candidate_id == "cand_test":
            return {
                "candidate_id": "cand_test",
                "full_name": "Test Candidate",
            }
        return None

    def get_job(self, job_id):
        if job_id == "job_test":
            return {
                "job_id": "job_test",
                "title": "AI Engineer",
                "company": "Test Company",
                "description_text": "Python and ML",
                "requirements_json": '{"skills":["Python"]}',
            }
        return None

    def list_documents(self, *, candidate_id=None, job_id=None,
                       document_type=None):
        if candidate_id == "cand_test":
            return [
                {
                    "document_id": "doc_test",
                    "candidate_id": "cand_test",
                    "job_id": None,
                    "document_type": "resume",
                    "file_name": "resume.pdf",
                    "file_path": "resume.pdf",
                    "ingestion_status": "completed",
                    "page_count": 1,
                    "metadata_json": "{}",
                }
            ]
        return []


def fake_result(
    run_id="HV-TEST123",
    state=None,
    duplicate=False,
    interrupted=False,
):
    from backend.app.agents.workflow_runner import WorkflowRunResult

    return WorkflowRunResult(
        run_id=run_id,
        thread_id=f"thread-{run_id}",
        state=state or {
            "workflow": {
                "run_id": run_id,
                "status": "completed",
            },
            "events": [],
            "errors": [],
        },
        duplicate=duplicate,
        interrupted=interrupted,
    )


def setup_mocks(monkeypatch):

    monkeypatch.setattr(
        workflow_routes,
        "get_default_database",
        lambda: FakeDatabase(),
    )


def test_start_workflow_success(monkeypatch):

    setup_mocks(monkeypatch)

    monkeypatch.setattr(
        workflow_routes,
        "start_workflow",
        lambda state, idempotency_key: fake_result(),
    )

    response = client.post(
        "/api/v1/workflows/start",
        headers={"Idempotency-Key": "test-key-1"},
        json={
            "candidate_id": "cand_test",
            "job_id": "job_test",
        },
    )

    assert response.status_code == 202

    data = response.json()["data"]

    assert data["run_id"] == "HV-TEST123"
    assert data["duplicate"] is False


def test_start_workflow_missing_candidate(monkeypatch):

    setup_mocks(monkeypatch)

    response = client.post(
        "/api/v1/workflows/start",
        headers={"Idempotency-Key": "test-key-2"},
        json={
            "candidate_id": "missing",
            "job_id": "job_test",
        },
    )

    assert response.status_code == 404


def test_start_workflow_missing_job(monkeypatch):

    setup_mocks(monkeypatch)

    response = client.post(
        "/api/v1/workflows/start",
        headers={"Idempotency-Key": "test-key-3"},
        json={
            "candidate_id": "cand_test",
            "job_id": "missing",
        },
    )

    assert response.status_code == 404


def test_start_workflow_no_documents(monkeypatch):

    setup_mocks(monkeypatch)

    class EmptyDocumentDB(FakeDatabase):

        def list_documents(self, **kwargs):
            return []

    monkeypatch.setattr(
        workflow_routes,
        "get_default_database",
        lambda: EmptyDocumentDB(),
    )

    response = client.post(
        "/api/v1/workflows/start",
        headers={"Idempotency-Key": "test-key-4"},
        json={
            "candidate_id": "cand_test",
            "job_id": "job_test",
        },
    )

    assert response.status_code == 400


def test_start_workflow_requires_idempotency_key(monkeypatch):

    setup_mocks(monkeypatch)

    response = client.post(
        "/api/v1/workflows/start",
        json={
            "candidate_id": "cand_test",
            "job_id": "job_test",
        },
    )

    assert response.status_code == 422


def test_start_workflow_duplicate(monkeypatch):

    setup_mocks(monkeypatch)

    monkeypatch.setattr(
        workflow_routes,
        "start_workflow",
        lambda state, idempotency_key: fake_result(
            duplicate=True,
        ),
    )

    response = client.post(
        "/api/v1/workflows/start",
        headers={"Idempotency-Key": "test-key-5"},
        json={
            "candidate_id": "cand_test",
            "job_id": "job_test",
        },
    )

    assert response.status_code == 202
    assert response.json()["data"]["duplicate"] is True


def test_get_workflow_status(monkeypatch):

    monkeypatch.setattr(
        workflow_routes,
        "get_workflow_status",
        lambda run_id: {
            "run_id": run_id,
            "thread_id": "thread-test",
            "status": "completed",
            "interrupted": False,
            "next": [],
            "state": {},
        },
    )

    response = client.get(
        "/api/v1/workflows/HV-TEST123"
    )

    assert response.status_code == 200
    assert response.json()["data"]["status"] == "completed"


def test_get_workflow_not_found(monkeypatch):

    def raise_missing(run_id):
        raise ValueError("Workflow run not found.")

    monkeypatch.setattr(
        workflow_routes,
        "get_workflow_status",
        raise_missing,
    )

    response = client.get(
        "/api/v1/workflows/missing-run"
    )

    assert response.status_code == 404


def test_get_workflow_events(monkeypatch):

    monkeypatch.setattr(
        workflow_routes,
        "get_workflow_status",
        lambda run_id: {
            "run_id": run_id,
            "thread_id": "thread-test",
            "status": "completed",
            "interrupted": False,
            "next": [],
            "state": {
                "events": [
                    {
                        "node": "extraction",
                        "event_type": "completed",
                        "message": "Extraction completed",
                    }
                ],
                "errors": [],
            },
        },
    )

    response = client.get(
        "/api/v1/workflows/HV-TEST123/events"
    )

    assert response.status_code == 200
    assert len(response.json()["data"]["events"]) == 1


def test_resume_workflow_success(monkeypatch):

    monkeypatch.setattr(
        workflow_routes,
        "resume_workflow",
        lambda run_id, resume_value: fake_result(
            run_id=run_id,
        ),
    )

    response = client.post(
        "/api/v1/workflows/HV-TEST123/resume",
        json={"resume_value": "approved"},
    )

    assert response.status_code == 200
    assert response.json()["data"]["run_id"] == "HV-TEST123"


def test_resume_workflow_not_interrupted(monkeypatch):

    def raise_not_interrupted(run_id, resume_value):
        raise ValueError("Workflow is not currently interrupted.")

    monkeypatch.setattr(
        workflow_routes,
        "resume_workflow",
        raise_not_interrupted,
    )

    response = client.post(
        "/api/v1/workflows/HV-TEST123/resume",
        json={"resume_value": "approved"},
    )

    assert response.status_code == 409