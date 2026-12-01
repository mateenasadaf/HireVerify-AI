"""Phase 6.1 CRUD, relationship and integrity tests."""

import json
import sqlite3

import pytest

from backend.app.database.database import HireVerifyDatabase


@pytest.fixture
def db(tmp_path):
    return HireVerifyDatabase(tmp_path / "hireverify_test.sqlite")


def test_initializes_seven_tables(db):
    with db.connect() as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }

    expected = {
        "candidates",
        "job_descriptions",
        "documents",
        "extraction_results",
        "verification_results",
        "discrepancies",
        "reviews",
    }

    assert expected <= tables


def test_candidate_crud(db):
    candidate = db.create_candidate(
        full_name="  Test Candidate ",
        email="test@example.com"
    )

    assert candidate["full_name"] == "Test Candidate"

    assert (
        db.get_candidate(candidate["candidate_id"])["email"]
        == "test@example.com"
    )

    assert (
        db.list_candidates()[0]["candidate_id"]
        == candidate["candidate_id"]
    )

    updated = db.update_candidate(
        candidate["candidate_id"],
        notes="Reviewed"
    )

    assert updated["notes"] == "Reviewed"

    assert db.delete_candidate(candidate["candidate_id"])

    assert db.get_candidate(candidate["candidate_id"]) is None


def test_candidate_name_validation(db):
    with pytest.raises(ValueError):
        db.create_candidate(full_name="  ")


def test_job_crud_and_json(db):
    job = db.create_job(
        title="ML Engineer",
        requirements={"skills": ["Python", "ML"]}
    )

    assert (
        json.loads(job["requirements_json"])["skills"]
        == ["Python", "ML"]
    )

    assert db.get_job(job["job_id"])

    assert (
        db.update_job(job["job_id"], status="archived")["status"]
        == "archived"
    )

    assert db.list_jobs(status="archived")

    assert db.delete_job(job["job_id"])


def test_document_extraction_verification_discrepancy_review_relationships(db):
    candidate = db.create_candidate(full_name="Candidate One")

    job = db.create_job(title="Data Scientist")

    document = db.create_document(
        candidate_id=candidate["candidate_id"],
        job_id=job["job_id"],
        document_type="resume",
        file_name="resume.pdf",
        file_path="docs/resume.pdf",
        metadata={"source": "upload"}
    )

    assert (
        json.loads(
            db.get_document(document["document_id"])["metadata_json"]
        )["source"]
        == "upload"
    )

    extraction = db.create_extraction(
        document_id=document["document_id"],
        candidate_id=candidate["candidate_id"],
        extraction_type="resume",
        extracted_data={"name": "Candidate One"},
        evidence=[{"page": 1}]
    )

    assert (
        json.loads(
            db.get_extraction(
                extraction["extraction_id"]
            )["extracted_data_json"]
        )["name"]
        == "Candidate One"
    )

    verification = db.create_verification(
        candidate_id=candidate["candidate_id"],
        job_id=job["job_id"],
        result={"overall": "review"}
    )

    discrepancy = db.create_discrepancy(
        verification_id=verification["verification_id"],
        candidate_id=candidate["candidate_id"],
        category="degree_mismatch",
        description="Degree values differ",
        source_references=["resume", "transcript"]
    )

    assert (
        db.list_discrepancies(
            candidate_id=candidate["candidate_id"]
        )[0]["discrepancy_id"]
        == discrepancy["discrepancy_id"]
    )

    db.update_discrepancy(
        discrepancy["discrepancy_id"],
        status="resolved",
        finding={"reviewed": True}
    )

    assert (
        db.get_discrepancy(
            discrepancy["discrepancy_id"]
        )["status"]
        == "resolved"
    )

    review = db.create_review(
        candidate_id=candidate["candidate_id"],
        verification_id=verification["verification_id"],
        discrepancy_id=discrepancy["discrepancy_id"],
        decision="confirm_finding",
        reviewer_id="reviewer-1",
        comments="Evidence checked"
    )

    assert (
        db.get_review(review["review_id"])["decision"]
        == "confirm_finding"
    )

    assert db.list_reviews(candidate_id=candidate["candidate_id"])


def test_filtering_and_update_validation(db):
    candidate_one = db.create_candidate(
        full_name="One",
        status="registered"
    )

    candidate_two = db.create_candidate(
        full_name="Two",
        status="review"
    )

    assert len(db.list_candidates(status="review")) == 1

    with pytest.raises(ValueError):
        db.update_candidate(
            candidate_one["candidate_id"],
            unknown_field="x"
        )

    assert (
        db.update_candidate("missing", notes="x")
        is None
    )


def test_foreign_key_rejects_orphan_document(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.create_document(
            candidate_id="missing",
            document_type="resume",
            file_name="a.pdf",
            file_path="a.pdf"
        )


def test_cascade_candidate_deletion(db):
    candidate = db.create_candidate(full_name="Cascade")

    document = db.create_document(
        candidate_id=candidate["candidate_id"],
        document_type="resume",
        file_name="a.pdf",
        file_path="a.pdf"
    )

    db.create_extraction(
        document_id=document["document_id"],
        candidate_id=candidate["candidate_id"],
        extraction_type="resume",
        extracted_data={}
    )

    assert db.delete_candidate(candidate["candidate_id"])

    assert db.get_document(document["document_id"]) is None


def test_database_connection_enforces_foreign_keys(db):
    with db.connect() as conn:
        assert conn.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1


def test_update_and_delete_all_record_types(db):
    candidate = db.create_candidate(full_name="CRUD")

    job = db.create_job(title="Job")

    document = db.create_document(
        candidate_id=candidate["candidate_id"],
        document_type="resume",
        file_name="r.pdf",
        file_path="r.pdf"
    )

    extraction = db.create_extraction(
        document_id=document["document_id"],
        candidate_id=candidate["candidate_id"],
        extraction_type="resume",
        extracted_data={"a": 1}
    )

    assert db.update_extraction(
        extraction["extraction_id"],
        extracted_data={"a": 2}
    )

    assert (
        json.loads(
            db.get_extraction(
                extraction["extraction_id"]
            )["extracted_data_json"]
        )["a"]
        == 2
    )

    verification = db.create_verification(
        candidate_id=candidate["candidate_id"],
        result={"status": "initial"}
    )

    assert db.update_verification(
        verification["verification_id"],
        result={"status": "updated"}
    )

    assert (
        json.loads(
            db.get_verification(
                verification["verification_id"]
            )["result_json"]
        )["status"]
        == "updated"
    )

    discrepancy = db.create_discrepancy(
        verification_id=verification["verification_id"],
        candidate_id=candidate["candidate_id"],
        category="test",
        description="finding"
    )

    review = db.create_review(
        candidate_id=candidate["candidate_id"],
        decision="pending"
    )

    assert db.update_review(
        review["review_id"],
        comments="updated comment",
        requested_documents=["transcript"]
    )

    assert (
        db.get_review(review["review_id"])["comments"]
        == "updated comment"
    )

    assert db.delete_review(review["review_id"])

    assert db.delete_discrepancy(
        discrepancy["discrepancy_id"]
    )

    assert db.delete_verification(
        verification["verification_id"]
    )

    assert db.delete_extraction(
        extraction["extraction_id"]
    )

    assert db.delete_document(
        document["document_id"]
    )

    assert db.delete_job(
        job["job_id"]
    )