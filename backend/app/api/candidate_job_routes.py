"""Candidate and job description API routes."""

import json
import logging
import math

from fastapi import APIRouter, HTTPException, Query

from backend.app.api.schemas import APIResponse
from backend.app.api.candidate_job_schemas import (
    CandidateCreate,
    CandidateUpdate,
    JobCreate,
    JobUpdate,
)
from backend.app.database import get_default_database


logger = logging.getLogger("hireverify.api.candidates_jobs")

router = APIRouter(
    prefix="/api/v1",
    tags=["Candidates and Jobs"],
)


# ============================================================
# HELPERS
# ============================================================

def get_database():
    return get_default_database()


def decode_job_requirements(job: dict) -> dict:
    """Convert requirements JSON into a Python value when possible."""

    if job.get("requirements_json"):
        try:
            job["requirements"] = json.loads(
                job["requirements_json"]
            )
        except (json.JSONDecodeError, TypeError):
            job["requirements"] = job["requirements_json"]
    else:
        job["requirements"] = None

    return job


def paginate(items, page: int, page_size: int):
    """Paginate an in-memory list."""

    total_items = len(items)
    total_pages = math.ceil(total_items / page_size)

    start = (page - 1) * page_size
    end = start + page_size

    return {
        "items": items[start:end],
        "pagination": {
            "page": page,
            "page_size": page_size,
            "total_items": total_items,
            "total_pages": total_pages,
        },
    }


def search_text(record: dict, fields: list[str], query: str) -> bool:
    """Case-insensitive search across selected fields."""

    query = query.casefold()

    for field in fields:
        value = record.get(field)

        if value is not None and query in str(value).casefold():
            return True

    return False


# ============================================================
# CANDIDATES
# ============================================================

@router.post("/candidates", status_code=201)
def create_candidate(payload: CandidateCreate):

    db = get_database()

    try:
        candidate = db.create_candidate(
            full_name=payload.full_name,
            email=payload.email,
            phone=payload.phone,
            location=payload.location,
            status=payload.status,
            notes=payload.notes,
        )

        return APIResponse(
            message="Candidate created successfully.",
            data=candidate,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        logger.exception("Candidate creation failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to create candidate.",
        )


@router.get("/candidates")
def list_candidates(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
):

    db = get_database()

    try:
        candidates = db.list_candidates(status=status)

        if search:
            candidates = [
                candidate
                for candidate in candidates
                if search_text(
                    candidate,
                    ["full_name", "email", "phone", "location"],
                    search,
                )
            ]

        result = paginate(candidates, page, page_size)

        return APIResponse(
            message="Candidates retrieved successfully.",
            data=result,
        )

    except Exception:
        logger.exception("Candidate listing failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve candidates.",
        )


@router.get("/candidates/{candidate_id}")
def get_candidate(candidate_id: str):

    db = get_database()

    candidate = db.get_candidate(candidate_id)

    if candidate is None:
        raise HTTPException(
            status_code=404,
            detail="Candidate not found.",
        )

    return APIResponse(
        message="Candidate retrieved successfully.",
        data=candidate,
    )


@router.put("/candidates/{candidate_id}")
def update_candidate(
    candidate_id: str,
    payload: CandidateUpdate,
):

    db = get_database()

    existing = db.get_candidate(candidate_id)

    if existing is None:
        raise HTTPException(
            status_code=404,
            detail="Candidate not found.",
        )

    fields = payload.model_dump(exclude_unset=True)

    try:
        updated = db.update_candidate(
            candidate_id,
            **fields,
        )

        return APIResponse(
            message="Candidate updated successfully.",
            data=updated,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        logger.exception("Candidate update failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to update candidate.",
        )


@router.delete("/candidates/{candidate_id}")
def delete_candidate(candidate_id: str):

    db = get_database()

    existing = db.get_candidate(candidate_id)

    if existing is None:
        raise HTTPException(
            status_code=404,
            detail="Candidate not found.",
        )

    try:
        deleted = db.delete_candidate(candidate_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Candidate not found.",
            )

        return APIResponse(
            message="Candidate deleted successfully.",
            data={
                "candidate_id": candidate_id,
            },
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Candidate deletion failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to delete candidate.",
        )


# ============================================================
# JOB DESCRIPTIONS
# ============================================================

@router.post("/jobs", status_code=201)
def create_job(payload: JobCreate):

    db = get_database()

    try:
        job = db.create_job(
            title=payload.title,
            company=payload.company,
            description_text=payload.description_text,
            file_path=payload.file_path,
            requirements=payload.requirements,
            status=payload.status,
        )

        decode_job_requirements(job)

        return APIResponse(
            message="Job description created successfully.",
            data=job,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        logger.exception("Job creation failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to create job description.",
        )


@router.get("/jobs")
def list_jobs(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
):

    db = get_database()

    try:
        jobs = db.list_jobs(status=status)

        for job in jobs:
            decode_job_requirements(job)

        if search:
            jobs = [
                job
                for job in jobs
                if search_text(
                    job,
                    ["title", "company", "description_text"],
                    search,
                )
            ]

        result = paginate(jobs, page, page_size)

        return APIResponse(
            message="Job descriptions retrieved successfully.",
            data=result,
        )

    except Exception:
        logger.exception("Job listing failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve job descriptions.",
        )


@router.get("/jobs/{job_id}")
def get_job(job_id: str):

    db = get_database()

    job = db.get_job(job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Job description not found.",
        )

    decode_job_requirements(job)

    return APIResponse(
        message="Job description retrieved successfully.",
        data=job,
    )


@router.put("/jobs/{job_id}")
def update_job(
    job_id: str,
    payload: JobUpdate,
):

    db = get_database()

    existing = db.get_job(job_id)

    if existing is None:
        raise HTTPException(
            status_code=404,
            detail="Job description not found.",
        )

    fields = payload.model_dump(exclude_unset=True)

    try:
        updated = db.update_job(
            job_id,
            **fields,
        )

        if updated is not None:
            decode_job_requirements(updated)

        return APIResponse(
            message="Job description updated successfully.",
            data=updated,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except Exception:
        logger.exception("Job update failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to update job description.",
        )


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str):

    db = get_database()

    existing = db.get_job(job_id)

    if existing is None:
        raise HTTPException(
            status_code=404,
            detail="Job description not found.",
        )

    try:
        deleted = db.delete_job(job_id)

        if not deleted:
            raise HTTPException(
                status_code=404,
                detail="Job description not found.",
            )

        return APIResponse(
            message="Job description deleted successfully.",
            data={
                "job_id": job_id,
            },
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Job deletion failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to delete job description.",
        )