"""SQLite persistence layer for the HireVerify application data.

This database is deliberately separate from LangGraph's checkpoint database.
It stores recruiter-facing application records and structured workflow outputs.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT,
    phone TEXT,
    location TEXT,
    status TEXT NOT NULL DEFAULT 'registered',
    notes TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_candidates_email ON candidates(email);
CREATE INDEX IF NOT EXISTS idx_candidates_status ON candidates(status);

CREATE TABLE IF NOT EXISTS job_descriptions (
    job_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    company TEXT,
    description_text TEXT,
    file_path TEXT,
    requirements_json TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON job_descriptions(status);

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    job_id TEXT,
    document_type TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    mime_type TEXT,
    file_size INTEGER,
    checksum TEXT,
    page_count INTEGER,
    ingestion_status TEXT NOT NULL DEFAULT 'pending',
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    FOREIGN KEY(job_id) REFERENCES job_descriptions(job_id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_documents_candidate ON documents(candidate_id);
CREATE INDEX IF NOT EXISTS idx_documents_job ON documents(job_id);
CREATE INDEX IF NOT EXISTS idx_documents_type ON documents(document_type);
CREATE INDEX IF NOT EXISTS idx_documents_checksum ON documents(checksum);

CREATE TABLE IF NOT EXISTS extraction_results (
    extraction_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    extraction_type TEXT NOT NULL,
    extracted_data_json TEXT NOT NULL,
    evidence_json TEXT,
    model_name TEXT,
    status TEXT NOT NULL DEFAULT 'completed',
    errors_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(document_id) REFERENCES documents(document_id) ON DELETE CASCADE,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_extractions_document ON extraction_results(document_id);
CREATE INDEX IF NOT EXISTS idx_extractions_candidate ON extraction_results(candidate_id);

CREATE TABLE IF NOT EXISTS verification_results (
    verification_id TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    job_id TEXT,
    workflow_run_id TEXT,
    result_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    summary TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    FOREIGN KEY(job_id) REFERENCES job_descriptions(job_id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_verifications_candidate ON verification_results(candidate_id);
CREATE INDEX IF NOT EXISTS idx_verifications_job ON verification_results(job_id);
CREATE INDEX IF NOT EXISTS idx_verifications_run ON verification_results(workflow_run_id);

CREATE TABLE IF NOT EXISTS discrepancies (
    discrepancy_id TEXT PRIMARY KEY,
    verification_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'medium',
    status TEXT NOT NULL DEFAULT 'open',
    description TEXT NOT NULL,
    source_references_json TEXT,
    finding_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(verification_id) REFERENCES verification_results(verification_id) ON DELETE CASCADE,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_discrepancies_verification ON discrepancies(verification_id);
CREATE INDEX IF NOT EXISTS idx_discrepancies_candidate ON discrepancies(candidate_id);
CREATE INDEX IF NOT EXISTS idx_discrepancies_status ON discrepancies(status);

CREATE TABLE IF NOT EXISTS reviews (
    review_id TEXT PRIMARY KEY,
    candidate_id TEXT NOT NULL,
    verification_id TEXT,
    discrepancy_id TEXT,
    reviewer_id TEXT,
    decision TEXT NOT NULL,
    comments TEXT,
    requested_documents_json TEXT,
    review_status TEXT NOT NULL DEFAULT 'completed',
    created_at TEXT NOT NULL,
    FOREIGN KEY(candidate_id) REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    FOREIGN KEY(verification_id) REFERENCES verification_results(verification_id) ON DELETE SET NULL,
    FOREIGN KEY(discrepancy_id) REFERENCES discrepancies(discrepancy_id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_reviews_candidate ON reviews(candidate_id);
CREATE INDEX IF NOT EXISTS idx_reviews_verification ON reviews(verification_id);
CREATE INDEX IF NOT EXISTS idx_reviews_discrepancy ON reviews(discrepancy_id);
"""


class HireVerifyDatabase:
    """Small SQLite repository supporting CRUD for Phase 6.1 entities."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser().resolve()
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(_SCHEMA)

    @staticmethod
    def _id(prefix: str) -> str:
        return f"{prefix}_{uuid.uuid4().hex}"

    def _insert(self, table: str, values: dict[str, Any]) -> dict[str, Any]:
        cols = list(values)
        placeholders = ",".join("?" for _ in cols)
        sql = f"INSERT INTO {table} ({','.join(cols)}) VALUES ({placeholders})"
        with self.connect() as conn:
            conn.execute(sql, [values[c] for c in cols])
            row = conn.execute(
                f"SELECT * FROM {table} WHERE {cols[0]} = ?",
                (values[cols[0]],)
            ).fetchone()
            return dict(row)

    def _get(
        self,
        table: str,
        id_col: str,
        record_id: str
    ) -> dict[str, Any] | None:
        with self.connect() as conn:
            return _decode(
                conn.execute(
                    f"SELECT * FROM {table} WHERE {id_col}=?",
                    (record_id,)
                ).fetchone()
            )

    def _list(
        self,
        table: str,
        order: str,
        where: str = "",
        params: tuple[Any, ...] = ()
    ) -> list[dict[str, Any]]:
        sql = (
            f"SELECT * FROM {table}"
            + (f" WHERE {where}" if where else "")
            + f" ORDER BY {order}"
        )
        with self.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(sql, params).fetchall()
            ]

    def _update(
        self,
        table: str,
        id_col: str,
        record_id: str,
        values: dict[str, Any]
    ) -> dict[str, Any] | None:
        if not values:
            return self._get(table, id_col, record_id)

        values = dict(values)

        if "updated_at" in self._columns(table):
            values["updated_at"] = utc_now()

        cols = list(values)

        sql = (
            f"UPDATE {table} SET "
            + ",".join(f"{c}=?" for c in cols)
            + f" WHERE {id_col}=?"
        )

        with self.connect() as conn:
            conn.execute(
                sql,
                [values[c] for c in cols] + [record_id]
            )

        return self._get(table, id_col, record_id)

    def _columns(self, table: str) -> set[str]:
        with self.connect() as conn:
            return {
                r[1]
                for r in conn.execute(f"PRAGMA table_info({table})")
            }

    def _delete(
        self,
        table: str,
        id_col: str,
        record_id: str
    ) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                f"DELETE FROM {table} WHERE {id_col}=?",
                (record_id,)
            )
            return cur.rowcount > 0

    # Candidates
    def create_candidate(
        self,
        *,
        full_name: str,
        email: str | None = None,
        phone: str | None = None,
        location: str | None = None,
        status: str = "registered",
        notes: str | None = None,
        candidate_id: str | None = None
    ) -> dict[str, Any]:
        if not full_name or not full_name.strip():
            raise ValueError("full_name is required")

        now = utc_now()
        cid = candidate_id or self._id("cand")

        return self._insert(
            "candidates",
            dict(
                candidate_id=cid,
                full_name=full_name.strip(),
                email=email,
                phone=phone,
                location=location,
                status=status,
                notes=notes,
                created_at=now,
                updated_at=now
            )
        )

    def get_candidate(self, candidate_id):
        return self._get("candidates", "candidate_id", candidate_id)

    def list_candidates(self, *, status: str | None = None):
        return self._list(
            "candidates",
            "created_at DESC",
            "status=?" if status else "",
            (status,) if status else ()
        )

    def update_candidate(self, candidate_id, **fields):
        allowed = {
            "full_name", "email", "phone",
            "location", "status", "notes"
        }

        if set(fields) - allowed:
            raise ValueError(
                f"Unsupported candidate fields: {sorted(set(fields)-allowed)}"
            )

        if "full_name" in fields and not fields["full_name"].strip():
            raise ValueError("full_name cannot be empty")

        return self._update(
            "candidates",
            "candidate_id",
            candidate_id,
            fields
        )

    def delete_candidate(self, candidate_id):
        return self._delete("candidates", "candidate_id", candidate_id)

    # Jobs
    def create_job(
        self,
        *,
        title: str,
        company: str | None = None,
        description_text: str | None = None,
        file_path: str | None = None,
        requirements: Any = None,
        status: str = "active",
        job_id: str | None = None
    ):
        if not title or not title.strip():
            raise ValueError("title is required")

        now = utc_now()
        jid = job_id or self._id("job")

        return self._insert(
            "job_descriptions",
            dict(
                job_id=jid,
                title=title.strip(),
                company=company,
                description_text=description_text,
                file_path=file_path,
                requirements_json=(
                    _json(requirements)
                    if requirements is not None else None
                ),
                status=status,
                created_at=now,
                updated_at=now
            )
        )

    def get_job(self, job_id):
        return self._get("job_descriptions", "job_id", job_id)

    def list_jobs(self, *, status: str | None = None):
        return self._list(
            "job_descriptions",
            "created_at DESC",
            "status=?" if status else "",
            (status,) if status else ()
        )

    def update_job(self, job_id, **fields):
        allowed = {
            "title", "company", "description_text",
            "file_path", "requirements_json",
            "requirements", "status"
        }

        if set(fields) - allowed:
            raise ValueError(
                f"Unsupported job fields: {sorted(set(fields)-allowed)}"
            )

        if "requirements" in fields:
            fields["requirements_json"] = _json(fields.pop("requirements"))

        return self._update(
            "job_descriptions",
            "job_id",
            job_id,
            fields
        )

    def delete_job(self, job_id):
        return self._delete("job_descriptions", "job_id", job_id)

    # Documents
    def create_document(
        self,
        *,
        candidate_id: str,
        document_type: str,
        file_name: str,
        file_path: str,
        job_id: str | None = None,
        mime_type: str | None = None,
        file_size: int | None = None,
        checksum: str | None = None,
        page_count: int | None = None,
        ingestion_status: str = "pending",
        metadata: Any = None,
        document_id: str | None = None
    ):
        if not all(
            (candidate_id, document_type, file_name, file_path)
        ):
            raise ValueError(
                "candidate_id, document_type, file_name and file_path are required"
            )

        now = utc_now()
        did = document_id or self._id("doc")

        return self._insert(
            "documents",
            dict(
                document_id=did,
                candidate_id=candidate_id,
                job_id=job_id,
                document_type=document_type,
                file_name=file_name,
                file_path=file_path,
                mime_type=mime_type,
                file_size=file_size,
                checksum=checksum,
                page_count=page_count,
                ingestion_status=ingestion_status,
                metadata_json=(
                    _json(metadata)
                    if metadata is not None else None
                ),
                created_at=now,
                updated_at=now
            )
        )

    def get_document(self, document_id):
        return self._get("documents", "document_id", document_id)

    def list_documents(
        self,
        *,
        candidate_id=None,
        job_id=None,
        document_type=None
    ):
        clauses = []
        params = []

        for key, val in (
            ("candidate_id", candidate_id),
            ("job_id", job_id),
            ("document_type", document_type)
        ):
            if val is not None:
                clauses.append(f"{key}=?")
                params.append(val)

        return self._list(
            "documents",
            "created_at DESC",
            " AND ".join(clauses),
            tuple(params)
        )

    def update_document(self, document_id, **fields):
        allowed = {
            "job_id", "document_type", "file_name",
            "file_path", "mime_type", "file_size",
            "checksum", "page_count", "ingestion_status",
            "metadata_json", "metadata"
        }

        if set(fields) - allowed:
            raise ValueError(
                f"Unsupported document fields: {sorted(set(fields)-allowed)}"
            )

        if "metadata" in fields:
            fields["metadata_json"] = _json(fields.pop("metadata"))

        return self._update(
            "documents",
            "document_id",
            document_id,
            fields
        )

    def delete_document(self, document_id):
        return self._delete("documents", "document_id", document_id)

    # Extraction results
    def create_extraction(
        self,
        *,
        document_id: str,
        candidate_id: str,
        extraction_type: str,
        extracted_data: Any,
        evidence: Any = None,
        model_name: str | None = None,
        status: str = "completed",
        errors: Any = None,
        extraction_id: str | None = None
    ):
        now = utc_now()
        eid = extraction_id or self._id("ext")

        return self._insert(
            "extraction_results",
            dict(
                extraction_id=eid,
                document_id=document_id,
                candidate_id=candidate_id,
                extraction_type=extraction_type,
                extracted_data_json=_json(extracted_data),
                evidence_json=(
                    _json(evidence)
                    if evidence is not None else None
                ),
                model_name=model_name,
                status=status,
                errors_json=(
                    _json(errors)
                    if errors is not None else None
                ),
                created_at=now
            )
        )

    def get_extraction(self, extraction_id):
        return self._get("extraction_results", "extraction_id", extraction_id)

    def list_extractions(self, *, candidate_id=None, document_id=None):
        clauses = []
        params = []

        for key, val in (
            ("candidate_id", candidate_id),
            ("document_id", document_id)
        ):
            if val is not None:
                clauses.append(f"{key}=?")
                params.append(val)

        return self._list(
            "extraction_results",
            "created_at DESC",
            " AND ".join(clauses),
            tuple(params)
        )

    def update_extraction(self, extraction_id, **fields):
        allowed = {
            "extraction_type", "extracted_data_json",
            "extracted_data", "evidence_json", "evidence",
            "model_name", "status", "errors_json", "errors"
        }

        if set(fields) - allowed:
            raise ValueError(
                f"Unsupported extraction fields: {sorted(set(fields)-allowed)}"
            )

        if "extracted_data" in fields:
            fields["extracted_data_json"] = _json(fields.pop("extracted_data"))

        if "evidence" in fields:
            fields["evidence_json"] = _json(fields.pop("evidence"))

        if "errors" in fields:
            fields["errors_json"] = _json(fields.pop("errors"))

        return self._update(
            "extraction_results",
            "extraction_id",
            extraction_id,
            fields
        )

    def delete_extraction(self, extraction_id):
        return self._delete("extraction_results", "extraction_id", extraction_id)

    # Verification results
    def create_verification(
        self,
        *,
        candidate_id: str,
        result: Any,
        job_id: str | None = None,
        workflow_run_id: str | None = None,
        status: str = "completed",
        summary: str | None = None,
        verification_id: str | None = None
    ):
        vid = verification_id or self._id("ver")
        now = utc_now()

        return self._insert(
            "verification_results",
            dict(
                verification_id=vid,
                candidate_id=candidate_id,
                job_id=job_id,
                workflow_run_id=workflow_run_id,
                result_json=_json(result),
                status=status,
                summary=summary,
                created_at=now
            )
        )

    def get_verification(self, verification_id):
        return self._get("verification_results", "verification_id", verification_id)

    def list_verifications(self, *, candidate_id=None, job_id=None):
        clauses = []
        params = []

        for key, val in (
            ("candidate_id", candidate_id),
            ("job_id", job_id)
        ):
            if val is not None:
                clauses.append(f"{key}=?")
                params.append(val)

        return self._list(
            "verification_results",
            "created_at DESC",
            " AND ".join(clauses),
            tuple(params)
        )

    def update_verification(self, verification_id, **fields):
        allowed = {
            "job_id", "workflow_run_id",
            "result_json", "result", "status", "summary"
        }

        if set(fields) - allowed:
            raise ValueError(
                f"Unsupported verification fields: {sorted(set(fields)-allowed)}"
            )

        if "result" in fields:
            fields["result_json"] = _json(fields.pop("result"))

        return self._update(
            "verification_results",
            "verification_id",
            verification_id,
            fields
        )

    def delete_verification(self, verification_id):
        return self._delete(
            "verification_results",
            "verification_id",
            verification_id
        )

    # Discrepancies
    def create_discrepancy(
        self,
        *,
        verification_id: str,
        candidate_id: str,
        category: str,
        description: str,
        severity: str = "medium",
        status: str = "open",
        source_references: Any = None,
        finding: Any = None,
        discrepancy_id: str | None = None
    ):
        did = discrepancy_id or self._id("disc")
        now = utc_now()

        return self._insert(
            "discrepancies",
            dict(
                discrepancy_id=did,
                verification_id=verification_id,
                candidate_id=candidate_id,
                category=category,
                severity=severity,
                status=status,
                description=description,
                source_references_json=(
                    _json(source_references)
                    if source_references is not None else None
                ),
                finding_json=(
                    _json(finding)
                    if finding is not None else None
                ),
                created_at=now,
                updated_at=now
            )
        )

    def get_discrepancy(self, discrepancy_id):
        return self._get("discrepancies", "discrepancy_id", discrepancy_id)

    def list_discrepancies(
        self,
        *,
        candidate_id=None,
        verification_id=None,
        status=None
    ):
        clauses = []
        params = []

        for key, val in (
            ("candidate_id", candidate_id),
            ("verification_id", verification_id),
            ("status", status)
        ):
            if val is not None:
                clauses.append(f"{key}=?")
                params.append(val)

        return self._list(
            "discrepancies",
            "created_at DESC",
            " AND ".join(clauses),
            tuple(params)
        )

    def update_discrepancy(self, discrepancy_id, **fields):
        allowed = {
            "category", "severity", "status", "description",
            "source_references_json", "source_references",
            "finding_json", "finding"
        }

        if set(fields) - allowed:
            raise ValueError(
                f"Unsupported discrepancy fields: {sorted(set(fields)-allowed)}"
            )

        if "source_references" in fields:
            fields["source_references_json"] = _json(fields.pop("source_references"))

        if "finding" in fields:
            fields["finding_json"] = _json(fields.pop("finding"))

        return self._update(
            "discrepancies",
            "discrepancy_id",
            discrepancy_id,
            fields
        )

    def delete_discrepancy(self, discrepancy_id):
        return self._delete(
            "discrepancies",
            "discrepancy_id",
            discrepancy_id
        )

    # Human reviews
    def create_review(
        self,
        *,
        candidate_id: str,
        decision: str,
        verification_id: str | None = None,
        discrepancy_id: str | None = None,
        reviewer_id: str | None = None,
        comments: str | None = None,
        requested_documents: Any = None,
        review_status: str = "completed",
        review_id: str | None = None
    ):
        rid = review_id or self._id("rev")
        now = utc_now()

        return self._insert(
            "reviews",
            dict(
                review_id=rid,
                candidate_id=candidate_id,
                verification_id=verification_id,
                discrepancy_id=discrepancy_id,
                reviewer_id=reviewer_id,
                decision=decision,
                comments=comments,
                requested_documents_json=(
                    _json(requested_documents)
                    if requested_documents is not None else None
                ),
                review_status=review_status,
                created_at=now
            )
        )

    def get_review(self, review_id):
        return self._get("reviews", "review_id", review_id)

    def list_reviews(
        self,
        *,
        candidate_id=None,
        verification_id=None,
        discrepancy_id=None
    ):
        clauses = []
        params = []

        for key, val in (
            ("candidate_id", candidate_id),
            ("verification_id", verification_id),
            ("discrepancy_id", discrepancy_id)
        ):
            if val is not None:
                clauses.append(f"{key}=?")
                params.append(val)

        return self._list(
            "reviews",
            "created_at DESC",
            " AND ".join(clauses),
            tuple(params)
        )

    def update_review(self, review_id, **fields):
        allowed = {
            "reviewer_id", "decision", "comments",
            "requested_documents_json",
            "requested_documents", "review_status"
        }

        if set(fields) - allowed:
            raise ValueError(
                f"Unsupported review fields: {sorted(set(fields)-allowed)}"
            )

        if "requested_documents" in fields:
            fields["requested_documents_json"] = _json(
                fields.pop("requested_documents")
            )

        return self._update(
            "reviews",
            "review_id",
            review_id,
            fields
        )

    def delete_review(self, review_id):
        return self._delete("reviews", "review_id", review_id)


def get_default_database() -> HireVerifyDatabase:
    """Build the application database using HIREVERIFY_APP_DB or project default."""

    configured = os.getenv("HIREVERIFY_APP_DB")

    default = (
        Path(__file__).resolve().parents[3]
        / "data"
        / "hireverify_app.sqlite"
    )

    return HireVerifyDatabase(configured or default)