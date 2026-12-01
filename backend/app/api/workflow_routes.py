"""REST API for starting, tracking and resuming HireVerify workflows."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Header, HTTPException, status

from backend.app.api.schemas import APIResponse
from backend.app.api.workflow_schemas import (
    WorkflowResumeRequest,
    WorkflowStartRequest,
)
from backend.app.database.database import get_default_database
from backend.app.agents.state_updates import create_initial_state
from backend.app.agents.workflow_runner import (
    start_workflow,
    get_workflow_status,
    resume_workflow,
)


router = APIRouter(
    prefix="/api/v1/workflows",
    tags=["Workflows"],
)


def _json_value(value: Any) -> Any:
    """Convert nested state values into JSON-compatible values."""

    if value is None:
        return None

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if hasattr(value, "dict"):
        return value.dict()

    if isinstance(value, dict):
        return {
            str(k): _json_value(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def _decode_json(value: Any) -> Any:
    if not value:
        return None

    if isinstance(value, (dict, list)):
        return value

    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _document_to_state(document: dict[str, Any]) -> dict[str, Any]:
    """Convert application DB document record to graph input."""

    metadata = _decode_json(
        document.get("metadata_json")
        or document.get("metadata")
    )

    return {
        "document_id": document["document_id"],
        "candidate_id": document["candidate_id"],
        "file_name": document["file_name"],
        "file_path": document["file_path"],
        "document_type": document["document_type"],
        "status": (
            "ingested"
            if document.get("ingestion_status") == "completed"
            else document.get("ingestion_status", "pending")
        ),
        "page_count": document.get("page_count"),
        "metadata": metadata or {},
    }


@router.post(
    "/start",
    response_model=APIResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_analysis(
    request: WorkflowStartRequest,
    idempotency_key: str = Header(
        ...,
        alias="Idempotency-Key",
        min_length=1,
    ),
):
    """Start candidate qualification and verification."""

    db = get_default_database()

    candidate = db.get_candidate(request.candidate_id)

    if not candidate:
        raise HTTPException(
            status_code=404,
            detail="Candidate not found.",
        )

    job = db.get_job(request.job_id)

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Job not found.",
        )

    documents = db.list_documents(
        candidate_id=request.candidate_id
    )

    if request.document_ids is not None:
        requested_ids = set(request.document_ids)

        documents = [
            document
            for document in documents
            if document["document_id"] in requested_ids
        ]

        missing_ids = requested_ids - {
            document["document_id"]
            for document in documents
        }

        if missing_ids:
            raise HTTPException(
                status_code=404,
                detail=(
                    "One or more requested documents were not found "
                    "for this candidate."
                ),
            )

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="Candidate has no documents available for analysis.",
        )

    state_documents = [
        _document_to_state(document)
        for document in documents
    ]

    job_description = {
        "job_id": job["job_id"],
        "title": job.get("title"),
        "company": job.get("company"),
        "description_text": job.get("description_text"),
        "requirements": _decode_json(
            job.get("requirements_json")
        ),
    }

    state = create_initial_state(
        candidate_id=request.candidate_id,
        job_id=request.job_id,
        documents=state_documents,
        job_description=job_description,
    )

    try:
        result = start_workflow(
            state,
            idempotency_key=idempotency_key,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Workflow execution failed.",
        ) from exc

    workflow = (
        (result.state or {}).get("workflow", {})
        if result.state
        else {}
    )

    result_status = (
        "interrupted"
        if result.interrupted
        else workflow.get("status", "unknown")
    )

    return APIResponse(
        success=True,
        message=(
            "Workflow already exists."
            if result.duplicate
            else "Workflow execution submitted."
        ),
        data={
            "run_id": result.run_id,
            "thread_id": result.thread_id,
            "status": result_status,
            "duplicate": result.duplicate,
            "interrupted": result.interrupted,
        },
    )


@router.get(
    "/{run_id}",
    response_model=APIResponse,
)
def retrieve_workflow(run_id: str):
    """Retrieve workflow state and status."""

    try:
        result = get_workflow_status(run_id=run_id)

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        )

    return APIResponse(
        success=True,
        message="Workflow status retrieved successfully.",
        data=_json_value(result),
    )


@router.get(
    "/{run_id}/events",
    response_model=APIResponse,
)
def retrieve_workflow_events(run_id: str):
    """Retrieve events and errors recorded in workflow state."""

    try:
        result = get_workflow_status(run_id=run_id)

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        )

    state = result.get("state") or {}

    return APIResponse(
        success=True,
        message="Workflow events retrieved successfully.",
        data={
            "run_id": run_id,
            "events": _json_value(state.get("events", [])),
            "errors": _json_value(state.get("errors", [])),
        },
    )


@router.post(
    "/{run_id}/resume",
    response_model=APIResponse,
)
def resume_analysis(
    run_id: str,
    request: WorkflowResumeRequest,
):
    """Resume a workflow waiting for an interruption."""

    try:
        result = resume_workflow(
            run_id=run_id,
            resume_value=request.resume_value,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Workflow resumption failed.",
        ) from exc

    workflow = (
        (result.state or {}).get("workflow", {})
        if result.state
        else {}
    )

    return APIResponse(
        success=True,
        message="Workflow resumed successfully.",
        data={
            "run_id": result.run_id,
            "thread_id": result.thread_id,
            "status": (
                "interrupted"
                if result.interrupted
                else workflow.get("status", "unknown")
            ),
            "interrupted": result.interrupted,
        },
    )