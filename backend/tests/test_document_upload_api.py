"""Tests for HireVerify document upload and management APIs."""

import io

import fitz
import pytest

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.database.database import HireVerifyDatabase
from backend.app.api import document_routes


@pytest.fixture
def test_db(tmp_path):
    db = HireVerifyDatabase(
        tmp_path / "test_application.sqlite"
    )

    candidate = db.create_candidate(
        full_name="Test Candidate",
        email="test@example.com",
    )

    job = db.create_job(
        title="AI Engineer",
        company="Test Company",
    )

    return db, candidate, job


@pytest.fixture
def client(test_db, tmp_path, monkeypatch):
    db, candidate, job = test_db

    monkeypatch.setattr(
        document_routes,
        "get_database",
        lambda: db,
    )

    monkeypatch.setattr(
        document_routes,
        "UPLOAD_DIR",
        tmp_path / "uploads",
    )

    return TestClient(
        app,
        raise_server_exceptions=False,
    ), candidate, job, db


def make_pdf():
    """Generate a small valid PDF for API testing."""
    pdf = fitz.open()

    page = pdf.new_page()

    page.insert_text(
        (72, 72),
        "Resume. Python developer. Bachelor's degree.",
    )

    output = io.BytesIO()

    pdf.save(output)

    pdf.close()

    return output.getvalue()


def upload_pdf(
    client,
    candidate_id,
    job_id=None,
    document_type=None,
    filename="resume.pdf",
):
    data = {}

    if job_id:
        data["job_id"] = job_id

    if document_type:
        data["document_type"] = document_type

    return client.post(
        f"/api/v1/candidates/{candidate_id}/documents",
        files={
            "file": (
                filename,
                make_pdf(),
                "application/pdf",
            )
        },
        data=data,
    )


# ============================================================
# Upload tests
# ============================================================

def test_upload_document_success(client):
    api, candidate, job, db = client

    response = upload_pdf(
        api,
        candidate["candidate_id"],
        job["job_id"],
    )

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True

    document = body["data"]["document"]

    assert document["candidate_id"] == candidate["candidate_id"]
    assert document["job_id"] == job["job_id"]
    assert document["file_name"] == "resume.pdf"
    assert document["file_size"] > 0
    assert document["checksum"]
    assert document["document_id"]

    assert db.get_document(document["document_id"])


def test_upload_document_with_manual_type(client):
    api, candidate, job, db = client

    response = upload_pdf(
        api,
        candidate["candidate_id"],
        document_type="transcript",
    )

    assert response.status_code == 200

    assert (
        response.json()["data"]["document"]["document_type"]
        == "transcript"
    )


def test_upload_invalid_extension(client):
    api, candidate, job, db = client

    response = api.post(
        f"/api/v1/candidates/{candidate['candidate_id']}/documents",
        files={
            "file": (
                "document.txt",
                b"some text",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400


def test_upload_invalid_pdf_signature(client):
    api, candidate, job, db = client

    response = api.post(
        f"/api/v1/candidates/{candidate['candidate_id']}/documents",
        files={
            "file": (
                "fake.pdf",
                b"This is not a PDF.",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400


def test_upload_empty_file(client):
    api, candidate, job, db = client

    response = api.post(
        f"/api/v1/candidates/{candidate['candidate_id']}/documents",
        files={
            "file": (
                "empty.pdf",
                b"",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400


def test_upload_unknown_candidate(client):
    api, candidate, job, db = client

    response = upload_pdf(
        api,
        "cand_does_not_exist",
    )

    assert response.status_code == 404


def test_upload_unknown_job(client):
    api, candidate, job, db = client

    response = upload_pdf(
        api,
        candidate["candidate_id"],
        "job_does_not_exist",
    )

    assert response.status_code == 404


def test_upload_invalid_document_type(client):
    api, candidate, job, db = client

    response = upload_pdf(
        api,
        candidate["candidate_id"],
        document_type="invalid_type",
    )

    assert response.status_code == 422


# ============================================================
# Retrieval tests
# ============================================================

def test_list_candidate_documents(client):
    api, candidate, job, db = client

    upload_pdf(
        api,
        candidate["candidate_id"],
    )

    response = api.get(
        f"/api/v1/candidates/{candidate['candidate_id']}/documents"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["data"]["total"] == 1
    assert len(body["data"]["documents"]) == 1


def test_get_document(client):
    api, candidate, job, db = client

    upload_response = upload_pdf(
        api,
        candidate["candidate_id"],
    )

    document_id = (
        upload_response.json()["data"]["document"]["document_id"]
    )

    response = api.get(
        f"/api/v1/documents/{document_id}"
    )

    assert response.status_code == 200

    assert (
        response.json()["data"]["document_id"]
        == document_id
    )


def test_get_missing_document(client):
    api, candidate, job, db = client

    response = api.get(
        "/api/v1/documents/doc_missing"
    )

    assert response.status_code == 404


# ============================================================
# Download tests
# ============================================================

def test_download_document(client):
    api, candidate, job, db = client

    upload_response = upload_pdf(
        api,
        candidate["candidate_id"],
    )

    document_id = (
        upload_response.json()["data"]["document"]["document_id"]
    )

    response = api.get(
        f"/api/v1/documents/{document_id}/download"
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF-")


def test_download_missing_document(client):
    api, candidate, job, db = client

    response = api.get(
        "/api/v1/documents/doc_missing/download"
    )

    assert response.status_code == 404


# ============================================================
# Delete tests
# ============================================================

def test_delete_document(client):
    api, candidate, job, db = client

    upload_response = upload_pdf(
        api,
        candidate["candidate_id"],
    )

    document = (
        upload_response.json()["data"]["document"]
    )

    document_id = document["document_id"]

    stored_path = document["file_path"]

    response = api.delete(
        f"/api/v1/documents/{document_id}"
    )

    assert response.status_code == 200

    assert db.get_document(document_id) is None

    from pathlib import Path

    assert not Path(stored_path).exists()


def test_delete_missing_document(client):
    api, candidate, job, db = client

    response = api.delete(
        "/api/v1/documents/doc_missing"
    )

    assert response.status_code == 404