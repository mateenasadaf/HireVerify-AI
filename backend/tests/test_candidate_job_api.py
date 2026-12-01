"""Tests for Phase 6.3 Candidate and Job APIs."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.api import candidate_job_routes
import json

client = TestClient(
    app,
    raise_server_exceptions=False,
)


# ============================================================
# TEST DATABASE
# ============================================================

class FakeDatabase:

    def __init__(self):
        self.candidates = {}
        self.jobs = {}

    # Candidates

    def create_candidate(self, **kwargs):
        candidate_id = "cand_test_001"

        candidate = {
            "candidate_id": candidate_id,
            "full_name": kwargs["full_name"],
            "email": kwargs.get("email"),
            "phone": kwargs.get("phone"),
            "location": kwargs.get("location"),
            "status": kwargs.get("status", "registered"),
            "notes": kwargs.get("notes"),
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
        }

        self.candidates[candidate_id] = candidate

        return candidate

    def get_candidate(self, candidate_id):
        return self.candidates.get(candidate_id)

    def list_candidates(self, status=None):
        candidates = list(self.candidates.values())

        if status:
            candidates = [
                c for c in candidates
                if c["status"] == status
            ]

        return candidates

    def update_candidate(self, candidate_id, **fields):
        candidate = self.candidates.get(candidate_id)

        if candidate is None:
            return None

        candidate.update(fields)
        candidate["updated_at"] = "2026-01-02T00:00:00"

        return candidate

    def delete_candidate(self, candidate_id):
        return self.candidates.pop(candidate_id, None) is not None

    # Jobs

    def create_job(self, **kwargs):
        job_id = "job_test_001"

        job = {
            "job_id": job_id,
            "title": kwargs["title"],
            "company": kwargs.get("company"),
            "description_text": kwargs.get("description_text"),
            "file_path": kwargs.get("file_path"),
            "requirements_json": (
                json.dumps(kwargs["requirements"])
                if kwargs.get("requirements") is not None
                else None
            ),
            "status": kwargs.get("status", "active"),
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
        }

        self.jobs[job_id] = job

        return job

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def list_jobs(self, status=None):
        jobs = list(self.jobs.values())

        if status:
            jobs = [
                j for j in jobs
                if j["status"] == status
            ]

        return jobs

    def update_job(self, job_id, **fields):
        job = self.jobs.get(job_id)

        if job is None:
            return None

        if "requirements" in fields:
            fields["requirements_json"] = (
                '{"skills":["Updated"]}'
            )
            fields.pop("requirements")

        job.update(fields)
        job["updated_at"] = "2026-01-02T00:00:00"

        return job

    def delete_job(self, job_id):
        return self.jobs.pop(job_id, None) is not None


@pytest.fixture
def fake_db(monkeypatch):

    database = FakeDatabase()

    monkeypatch.setattr(
        candidate_job_routes,
        "get_database",
        lambda: database,
    )

    return database


# ============================================================
# CANDIDATE TESTS
# ============================================================

def test_create_candidate(fake_db):

    response = client.post(
        "/api/v1/candidates",
        json={
            "full_name": "Test Candidate",
            "email": "test@example.com",
            "phone": "1234567890",
            "location": "Bangalore",
        },
    )

    assert response.status_code == 201

    data = response.json()["data"]

    assert data["full_name"] == "Test Candidate"
    assert data["email"] == "test@example.com"
    assert data["candidate_id"]


def test_create_candidate_blank_name():

    response = client.post(
        "/api/v1/candidates",
        json={
            "full_name": "   ",
        },
    )

    assert response.status_code == 422


def test_create_candidate_invalid_email():

    response = client.post(
        "/api/v1/candidates",
        json={
            "full_name": "Test Candidate",
            "email": "invalid-email",
        },
    )

    assert response.status_code == 422


def test_get_candidate(fake_db):

    fake_db.create_candidate(
        full_name="Test Candidate",
    )

    response = client.get(
        "/api/v1/candidates/cand_test_001",
    )

    assert response.status_code == 200

    assert (
        response.json()["data"]["full_name"]
        == "Test Candidate"
    )


def test_get_nonexistent_candidate():

    response = client.get(
        "/api/v1/candidates/unknown",
    )

    assert response.status_code == 404


def test_update_candidate(fake_db):

    fake_db.create_candidate(
        full_name="Original Name",
    )

    response = client.put(
        "/api/v1/candidates/cand_test_001",
        json={
            "full_name": "Updated Name",
            "location": "Bangalore",
        },
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["full_name"] == "Updated Name"
    assert data["location"] == "Bangalore"


def test_list_candidates(fake_db):

    fake_db.create_candidate(
        full_name="Candidate One",
    )

    response = client.get(
        "/api/v1/candidates",
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert len(data["items"]) == 1
    assert data["pagination"]["total_items"] == 1


def test_candidate_search(fake_db):

    fake_db.create_candidate(
        full_name="Alice Smith",
    )

    response = client.get(
        "/api/v1/candidates?search=alice",
    )

    assert response.status_code == 200

    items = response.json()["data"]["items"]

    assert len(items) == 1
    assert items[0]["full_name"] == "Alice Smith"


def test_candidate_pagination(fake_db):

    fake_db.create_candidate(
        full_name="Candidate One",
    )

    response = client.get(
        "/api/v1/candidates?page=1&page_size=1",
    )

    assert response.status_code == 200

    pagination = response.json()["data"]["pagination"]

    assert pagination["page"] == 1
    assert pagination["page_size"] == 1


def test_delete_candidate(fake_db):

    fake_db.create_candidate(
        full_name="Delete Candidate",
    )

    response = client.delete(
        "/api/v1/candidates/cand_test_001",
    )

    assert response.status_code == 200

    assert (
        fake_db.get_candidate("cand_test_001")
        is None
    )


# ============================================================
# JOB TESTS
# ============================================================

def test_create_job(fake_db):

    response = client.post(
        "/api/v1/jobs",
        json={
            "title": "AI Engineer",
            "company": "Example Company",
            "description_text": "AI engineering role",
            "requirements": {
                "skills": ["Python", "Machine Learning"]
            },
        },
    )

    assert response.status_code == 201

    data = response.json()["data"]

    assert data["title"] == "AI Engineer"
    assert data["job_id"]
    assert data["requirements"] == {
        "skills": ["Python", "Machine Learning"]
    }


def test_create_job_blank_title():

    response = client.post(
        "/api/v1/jobs",
        json={
            "title": "   ",
        },
    )

    assert response.status_code == 422


def test_get_job(fake_db):

    fake_db.create_job(
        title="AI Engineer",
    )

    response = client.get(
        "/api/v1/jobs/job_test_001",
    )

    assert response.status_code == 200

    assert (
        response.json()["data"]["title"]
        == "AI Engineer"
    )


def test_get_nonexistent_job():

    response = client.get(
        "/api/v1/jobs/unknown",
    )

    assert response.status_code == 404


def test_update_job(fake_db):

    fake_db.create_job(
        title="Original Job",
    )

    response = client.put(
        "/api/v1/jobs/job_test_001",
        json={
            "title": "Updated Job",
            "company": "Updated Company",
        },
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert data["title"] == "Updated Job"
    assert data["company"] == "Updated Company"


def test_list_jobs(fake_db):

    fake_db.create_job(
        title="AI Engineer",
    )

    response = client.get(
        "/api/v1/jobs",
    )

    assert response.status_code == 200

    data = response.json()["data"]

    assert len(data["items"]) == 1
    assert data["pagination"]["total_items"] == 1


def test_job_search(fake_db):

    fake_db.create_job(
        title="Data Scientist",
    )

    response = client.get(
        "/api/v1/jobs?search=data",
    )

    assert response.status_code == 200

    items = response.json()["data"]["items"]

    assert len(items) == 1
    assert items[0]["title"] == "Data Scientist"


def test_job_pagination(fake_db):

    fake_db.create_job(
        title="AI Engineer",
    )

    response = client.get(
        "/api/v1/jobs?page=1&page_size=1",
    )

    assert response.status_code == 200

    pagination = response.json()["data"]["pagination"]

    assert pagination["page"] == 1
    assert pagination["page_size"] == 1


def test_delete_job(fake_db):

    fake_db.create_job(
        title="Delete Job",
    )

    response = client.delete(
        "/api/v1/jobs/job_test_001",
    )

    assert response.status_code == 200

    assert (
        fake_db.get_job("job_test_001")
        is None
    )


def test_job_status_filter(fake_db):

    fake_db.create_job(
        title="Active Job",
        status="active",
    )

    response = client.get(
        "/api/v1/jobs?status=active",
    )

    assert response.status_code == 200

    items = response.json()["data"]["items"]

    assert len(items) == 1