"""Document upload and management API routes for HireVerify AI."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
import mimetypes
import uuid
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    UploadFile,
)
from fastapi.responses import FileResponse

from backend.app.api.schemas import APIResponse
from backend.app.database.database import get_default_database
from backend.app.ingestion.pdf_loader import PDFLoader
from backend.app.ingestion.document_classifier import DocumentClassifier


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["Documents"],
)


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

INGESTION_DIR = (
    PROJECT_ROOT / "data" / "processed" / "ingestion"
)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {".pdf"}

ALLOWED_DOCUMENT_TYPES = {
    "resume",
    "transcript",
    "certificate",
    "unknown",
}

PDF_MAGIC = b"%PDF-"


# ---------------------------------------------------------
# DATABASE
# ---------------------------------------------------------

def get_database():
    """Return application database."""
    return get_default_database()


# ---------------------------------------------------------
# METADATA HELPERS
# ---------------------------------------------------------

def _metadata(record: dict) -> dict:
    """Decode metadata JSON without modifying the database record."""

    result = dict(record)

    raw = result.pop("metadata_json", None)

    if raw:
        try:
            result["metadata"] = json.loads(raw)

        except (ValueError, TypeError):
            result["metadata"] = raw

    else:
        result["metadata"] = None

    return result


def _get_document_or_404(
    document_id: str,
) -> dict:

    db = get_database()

    document = db.get_document(document_id)

    if not document:
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    return document


def _safe_file_path(
    file_path: str,
) -> Path:
    """Ensure file paths resolve inside the upload directory."""

    root = UPLOAD_DIR.resolve()

    target = Path(file_path).resolve()

    try:
        target.relative_to(root)

    except ValueError:
        raise HTTPException(
            status_code=500,
            detail="Stored document path is invalid.",
        )

    return target


# ---------------------------------------------------------
# JOB VALIDATION
# ---------------------------------------------------------

def _validate_job(
    candidate_id: str,
    job_id: str | None,
):
    """Validate optional job association."""

    if not job_id:
        return

    db = get_database()

    job = db.get_job(job_id)

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Job not found.",
        )


# ---------------------------------------------------------
# DOCUMENT CLASSIFICATION
# ---------------------------------------------------------

def _classify_document(
    text: str,
) -> dict:
    """Run existing document classifier."""

    try:

        classifier = DocumentClassifier()

        result = classifier.classify(text)

        if hasattr(result, "__dict__"):
            result = result.__dict__

        if not isinstance(result, dict):

            return {
                "predicted_type": "unknown",
                "classification_status": "completed",
                "confidence": None,
                "reason": (
                    "Classifier returned an unexpected format."
                ),
            }

        return result

    except Exception as exc:

        logger.exception(
            "Document classification failed."
        )

        return {
            "predicted_type": "unknown",
            "classification_status": "failed",
            "confidence": None,
            "reason": str(exc),
        }


def _normalize_document_type(
    classification: dict,
    requested_type: str | None,
) -> str:
    """Resolve manually supplied type or classifier result."""

    if requested_type:

        requested_type = (
            requested_type.strip().lower()
        )

        if requested_type not in ALLOWED_DOCUMENT_TYPES:

            raise HTTPException(
                status_code=422,
                detail=(
                    "document_type must be resume, transcript, "
                    "certificate or unknown."
                ),
            )

        return requested_type

    predicted = classification.get(
        "predicted_type",
        "unknown",
    )

    if isinstance(predicted, str):

        predicted = predicted.strip().lower()

    if predicted not in ALLOWED_DOCUMENT_TYPES:

        predicted = "unknown"

    return predicted


# ---------------------------------------------------------
# PDF TEXT EXTRACTION HELPERS
# ---------------------------------------------------------

def _extract_text(
    pdf_result: Any,
) -> str:
    """Extract full text from PDFLoader result."""

    pages = getattr(
        pdf_result,
        "pages",
        [],
    )

    extracted_text = []

    for page in pages:

        text = getattr(
            page,
            "text",
            "",
        )

        if text:
            extracted_text.append(text)

    return "\n".join(extracted_text)


def _pdf_result_metadata(
    pdf_result: Any,
) -> dict:
    """Build compact metadata from ingestion result."""

    return {
        "loader_status": getattr(
            pdf_result,
            "status",
            None,
        ),

        "page_count": getattr(
            pdf_result,
            "page_count",
            None,
        ),

        "total_characters": getattr(
            pdf_result,
            "total_characters",
            None,
        ),

        "is_probably_scanned": getattr(
            pdf_result,
            "is_probably_scanned",
            False,
        ),

        "loader_metadata": getattr(
            pdf_result,
            "metadata",
            None,
        ),

        "loader_error": getattr(
            pdf_result,
            "error",
            None,
        ),
    }


def _ingestion_status(
    pdf_result: Any,
) -> str:
    """Convert loader status to a database ingestion status."""

    status = getattr(
        pdf_result,
        "status",
        None,
    )

    if status is None:
        return "failed"

    status = str(status).upper()

    if status == "SUCCESS":
        return "completed"

    if status == "NO_TEXT":
        return "no_text"

    return "failed"


# ---------------------------------------------------------
# PERSIST INGESTION JSON
# ---------------------------------------------------------

def _persist_ingestion_json(
    pdf_result,
    candidate_id: str,
    document_type: str,
) -> Path | None:
    """Persist page-level PDF extraction in the canonical format."""

    if document_type not in {
        "resume",
        "transcript",
        "certificate",
    }:

        return None

    output_dir = INGESTION_DIR / document_type

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"{candidate_id}_{document_type}.json"
    )

    output = pdf_result.to_dict()

    output["candidate_id"] = candidate_id

    output["document_type"] = document_type

    output["ingested_at"] = datetime.now(
        timezone.utc
    ).isoformat()

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info(
        "Ingestion JSON persisted: %s",
        output_path,
    )

    return output_path


# ============================================================
# UPLOAD DOCUMENT
# ============================================================

@router.post(
    "/candidates/{candidate_id}/documents",
    response_model=APIResponse,
    summary="Upload Document",
)
async def upload_document(
    candidate_id: str,
    file: UploadFile = File(...),
    job_id: str | None = Form(default=None),
    document_type: str | None = Form(default=None),
):

    db = get_database()

    candidate = db.get_candidate(candidate_id)

    if not candidate:

        raise HTTPException(
            status_code=404,
            detail="Candidate not found.",
        )

    _validate_job(
        candidate_id,
        job_id,
    )

    original_name = (
        file.filename
        or "document.pdf"
    )

    extension = Path(
        original_name
    ).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:

        raise HTTPException(
            status_code=400,
            detail="Only PDF documents are supported.",
        )

    # -----------------------------------------------------
    # READ FILE IN BOUNDED CHUNKS
    # -----------------------------------------------------

    chunks = []

    total_size = 0

    while True:

        chunk = await file.read(
            1024 * 1024
        )

        if not chunk:
            break

        total_size += len(chunk)

        if total_size > MAX_FILE_SIZE:

            raise HTTPException(
                status_code=413,
                detail="File exceeds the 10 MB upload limit.",
            )

        chunks.append(chunk)

    file_bytes = b"".join(chunks)

    if not file_bytes:

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    # -----------------------------------------------------
    # VALIDATE PDF CONTENT
    # -----------------------------------------------------

    if not file_bytes.startswith(PDF_MAGIC):

        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid PDF.",
        )

    checksum = hashlib.sha256(
        file_bytes
    ).hexdigest()

    document_id = (
        f"doc_{uuid.uuid4().hex}"
    )

    # -----------------------------------------------------
    # CREATE CANDIDATE UPLOAD DIRECTORY
    # -----------------------------------------------------

    candidate_directory = (
        UPLOAD_DIR / candidate_id
    )

    candidate_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    stored_name = (
        f"{document_id}.pdf"
    )

    stored_path = (
        candidate_directory / stored_name
    )

    # Write the file before validating with PDFLoader.
    stored_path.write_bytes(
        file_bytes
    )

    pdf_result = None

    try:

        # -------------------------------------------------
        # PDF INGESTION
        # -------------------------------------------------

        pdf_result = PDFLoader().load(
            str(stored_path)
        )

        loader_status = getattr(
            pdf_result,
            "status",
            None,
        )

        if str(loader_status).upper() not in {
            "SUCCESS",
            "NO_TEXT",
        }:

            raise HTTPException(
                status_code=400,
                detail="PDF validation or ingestion failed.",
            )

        # -------------------------------------------------
        # EXTRACT TEXT
        # -------------------------------------------------

        text = _extract_text(
            pdf_result
        )

        # -------------------------------------------------
        # CLASSIFY DOCUMENT
        # -------------------------------------------------

        classification = _classify_document(
            text
        )

        resolved_type = _normalize_document_type(
            classification,
            document_type,
        )

        status = _ingestion_status(
            pdf_result
        )

        # -------------------------------------------------
        # PERSIST PAGE-LEVEL INGESTION JSON
        # -------------------------------------------------

        ingestion_json_path = (
            _persist_ingestion_json(
                pdf_result=pdf_result,
                candidate_id=candidate_id,
                document_type=resolved_type,
            )
        )

        # -------------------------------------------------
        # DOCUMENT METADATA
        # -------------------------------------------------

        metadata = {
            "original_filename": original_name,

            "classification": classification,

            "pdf_ingestion": (
                _pdf_result_metadata(
                    pdf_result
                )
            ),

            "ingestion_json_path": (
                str(
                    ingestion_json_path.resolve()
                )
                if ingestion_json_path
                else None
            ),
        }

        # -------------------------------------------------
        # MIME TYPE
        # -------------------------------------------------

        mime_type = (
            file.content_type
            or mimetypes.guess_type(
                original_name
            )[0]
            or "application/pdf"
        )

        # -------------------------------------------------
        # CREATE DOCUMENT DATABASE RECORD
        # -------------------------------------------------

        document_record = db.create_document(
            candidate_id=candidate_id,
            job_id=job_id,
            document_type=resolved_type,
            file_name=original_name,
            file_path=str(
                stored_path.resolve()
            ),
            mime_type=mime_type,
            file_size=total_size,
            checksum=checksum,
            page_count=getattr(
                pdf_result,
                "page_count",
                None,
            ),
            ingestion_status=status,
            metadata=metadata,
            document_id=document_id,
        )

        document_record = _metadata(
            document_record
        )

        # -------------------------------------------------
        # RESPONSE
        # -------------------------------------------------

        return APIResponse(
            success=True,
            message="Document uploaded successfully.",
            data={
                "document": document_record,
                "classification": classification,
                "ingestion": (
                    _pdf_result_metadata(
                        pdf_result
                    )
                ),
            },
        )

    # -----------------------------------------------------
    # HTTP EXCEPTION HANDLING
    # -----------------------------------------------------

    except HTTPException:

        if stored_path.exists():

            stored_path.unlink(
                missing_ok=True
            )

        raise

    # -----------------------------------------------------
    # GENERAL EXCEPTION HANDLING
    # -----------------------------------------------------

    except Exception as exc:

        logger.exception(
            "Document upload failed."
        )

        if stored_path.exists():

            stored_path.unlink(
                missing_ok=True
            )

        raise HTTPException(
            status_code=500,
            detail="Document upload failed.",
        ) from exc

    # -----------------------------------------------------
    # CLEANUP
    # -----------------------------------------------------

    finally:

        await file.close()


# ============================================================
# LIST CANDIDATE DOCUMENTS
# ============================================================

@router.get(
    "/candidates/{candidate_id}/documents",
    response_model=APIResponse,
)
def list_candidate_documents(
    candidate_id: str,
):

    db = get_database()

    candidate = db.get_candidate(
        candidate_id
    )

    if not candidate:

        raise HTTPException(
            status_code=404,
            detail="Candidate not found.",
        )

    records = db.list_documents(
        candidate_id=candidate_id,
    )

    records = [
        _metadata(record)
        for record in records
    ]

    return APIResponse(
        success=True,
        message="Documents retrieved successfully.",
        data={
            "documents": records,
            "total": len(records),
        },
    )


# ============================================================
# GET DOCUMENT DETAILS
# ============================================================

@router.get(
    "/documents/{document_id}",
    response_model=APIResponse,
)
def get_document(
    document_id: str,
):

    document = _get_document_or_404(
        document_id
    )

    return APIResponse(
        success=True,
        message="Document retrieved successfully.",
        data=_metadata(document),
    )


# ============================================================
# DOWNLOAD DOCUMENT
# ============================================================

@router.get(
    "/documents/{document_id}/download",
)
def download_document(
    document_id: str,
):

    document = _get_document_or_404(
        document_id
    )

    file_path = _safe_file_path(
        document["file_path"]
    )

    if (
        not file_path.exists()
        or not file_path.is_file()
    ):

        raise HTTPException(
            status_code=404,
            detail="Stored document not found.",
        )

    return FileResponse(
        path=str(file_path),
        filename=document["file_name"],
        media_type=(
            document.get("mime_type")
            or "application/pdf"
        ),
    )


# ============================================================
# DELETE DOCUMENT
# ============================================================

@router.delete(
    "/documents/{document_id}",
    response_model=APIResponse,
)
def delete_document(
    document_id: str,
):

    db = get_database()

    document = db.get_document(
        document_id
    )

    if not document:

        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    file_path = _safe_file_path(
        document["file_path"]
    )

    # Delete the database record first.
    deleted = db.delete_document(
        document_id
    )

    if not deleted:

        raise HTTPException(
            status_code=500,
            detail="Unable to delete document record.",
        )

    # Then remove the physical file.
    if (
        file_path.exists()
        and file_path.is_file()
    ):

        file_path.unlink()

    return APIResponse(
        success=True,
        message="Document deleted successfully.",
        data={
            "document_id": document_id,
        },
    )