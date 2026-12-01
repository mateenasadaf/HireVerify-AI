"""Schemas for HireVerify document APIs."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel


class DocumentResponse(BaseModel):
    document_id: str
    candidate_id: str
    job_id: str | None = None
    document_type: str
    file_name: str
    mime_type: str | None = None
    file_size: int | None = None
    checksum: str | None = None
    page_count: int | None = None
    ingestion_status: str
    metadata: Any = None
    created_at: datetime | str
    updated_at: datetime | str


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int


class DocumentUploadResponse(BaseModel):
    document: DocumentResponse
    classification: Any = None
    ingestion: Any = None