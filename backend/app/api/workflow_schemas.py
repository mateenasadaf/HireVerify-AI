"""Request and response schemas for workflow APIs."""

from typing import Any
from pydantic import BaseModel, Field


class WorkflowStartRequest(BaseModel):
    candidate_id: str
    job_id: str
    document_ids: list[str] | None = None


class WorkflowResumeRequest(BaseModel):
    resume_value: Any = None


class WorkflowStartData(BaseModel):
    run_id: str
    thread_id: str
    status: str
    duplicate: bool = False
    interrupted: bool = False


class WorkflowStatusData(BaseModel):
    run_id: str
    thread_id: str
    status: str
    interrupted: bool = False
    next: Any = None
    state: Any = None


class WorkflowEventsData(BaseModel):
    run_id: str
    events: list[Any] = Field(default_factory=list)
    errors: list[Any] = Field(default_factory=list)