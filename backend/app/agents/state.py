
"""Shared LangGraph state definitions for HireVerify AI.

This module defines the data contract shared by the workflow nodes.
Business validation remains in the existing Pydantic schemas; this module
only describes where each module's validated outputs are stored.
"""

from operator import add

from typing import Annotated, Any, Literal, TypedDict

from backend.app.extraction.schemas import (
    CertificateExtraction,
    ResumeExtraction,
    TranscriptExtraction,
)
from backend.app.extraction.evidence_schemas import DocumentEvidenceReport
from backend.app.qualification.qualification_schemas import (
    CandidateQualificationProfile,
)
from backend.app.qualification.matching.matching_schemas import (
    CandidateJobMatchingResult,
)
from backend.app.qualification.matching.gap_analysis_schemas import (
    QualificationGapAnalysis,
)
from backend.app.qualification.consistency.consistency_schemas import (
    CandidateConsistencyReport,
)
from backend.app.qualification.consistency.discrepancy_schemas import (
    DiscrepancyDetectionResult,
)
from backend.app.qualification.reports.final_report_schemas import (
    FinalVerificationReport,
    JobRequirementAnalysis,
)
from backend.app.qualification.verification.review_recommender import (
    ReviewRecommendationResult,
)

DocumentType = Literal[
    "resume",
    "transcript",
    "certificate",
    "job_description",
    "other",
]

DocumentStatus = Literal[
    "pending",
    "ingested",
    "extracted",
    "failed",
    "missing",
]

ExtractionStatus = Literal[
    "pending",
    "running",
    "completed",
    "partial",
    "failed",
]

AnalysisStatus = Literal[
    "pending",
    "running",
    "completed",
    "partial",
    "skipped",
    "failed",
]

WorkflowStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
    "awaiting_human_review",
    "awaiting_documents",
]

HumanReviewStatus = Literal[
    "not_required",
    "pending",
    "completed",
]

DocumentExtraction = (
    ResumeExtraction | TranscriptExtraction | CertificateExtraction
)


class CandidateDocument(TypedDict, total=False):
    """One candidate document supplied to the workflow."""

    document_id: str
    candidate_id: str
    file_name: str
    file_path: str
    document_type: DocumentType
    status: DocumentStatus
    page_count: int
    metadata: dict[str, Any]


class CandidateDocumentState(TypedDict, total=False):
    """Candidate and job inputs used by downstream agents."""

    candidate_id: str
    job_id: str
    documents: list[CandidateDocument]
    job_description: dict[str, Any]
    input_metadata: dict[str, Any]


class ExtractionResultState(TypedDict, total=False):
    """Validated outputs from document extraction and evidence generation."""

    document_extractions: dict[str, DocumentExtraction]
    evidence_reports: dict[str, DocumentEvidenceReport]
    status: ExtractionStatus
    failed_document_ids: list[str]
    skipped_document_ids: list[str]
    warnings: list[str]


class QualificationAnalysisState(TypedDict, total=False):
    """Outputs from candidate-profile construction and job matching."""

    candidate_profile: CandidateQualificationProfile
    job_requirement_analysis: JobRequirementAnalysis
    matching_results: CandidateJobMatchingResult
    gap_analysis: QualificationGapAnalysis
    status: AnalysisStatus
    warnings: list[str]


class VerificationResultState(TypedDict, total=False):
    """Cross-document consistency and review recommendation outputs."""

    consistency_report: CandidateConsistencyReport
    review_recommendations: ReviewRecommendationResult
    status: AnalysisStatus
    warnings: list[str]


class RAGRetrievalState(TypedDict, total=False):
    """Policy retrieval queries, retrieved chunks, and source references."""

    query: str
    queries: list[str]
    retrieval_results: list[dict[str, Any]]
    source_references: list[dict[str, Any]]
    answers: list[dict[str, Any]]
    answer: str | None
    citations: list[dict[str, Any]]
    last_query: str | None
    last_error: str | None
    status: AnalysisStatus
    warnings: list[str]


class DiscrepancyState(TypedDict, total=False):
    """Structured discrepancy findings from deterministic verification."""

    discrepancy_result: DiscrepancyDetectionResult
    status: AnalysisStatus
    warnings: list[str]


class FinalReportState(TypedDict, total=False):
    """Final recruiter-facing report and its generation status."""

    final_report: FinalVerificationReport
    status: AnalysisStatus
    validation_errors: list[str]


class WorkflowMetadataState(TypedDict, total=False):
    """Execution metadata; this is not a hiring decision."""

    run_id: str
    status: WorkflowStatus
    current_node: str
    started_at: str | None
    completed_at: str | None
    human_review_required: bool
    
    human_review_status: HumanReviewStatus
    idempotency_key: str | None
    retry_count: int


class WorkflowEvent(TypedDict, total=False):
    timestamp: str
    node: str
    event_type: str
    message: str
    details: dict[str, Any]


class WorkflowError(TypedDict, total=False):
    timestamp: str
    node: str
    error_type: str
    message: str
    recoverable: bool


class HumanReviewDecision(TypedDict, total=False):
    """A reviewer's decision recorded during human-in-the-loop review."""

    decision_id: str
    decision: str
    reviewer_id: str
    comments: str
    timestamp: str
    finding_id: str
    requested_documents: list[str]


class HumanReviewState(TypedDict, total=False):
    """State dedicated to human review and reviewer activity."""

    review_required: bool
    review_status: str
    pending_review_payload: dict[str, Any]
    decisions: list[HumanReviewDecision]
    comments: list[str]
    requested_documents: list[str]
    reviewed_findings: list[dict[str, Any]]


class HireVerifyState(TypedDict, total=False):
    """Top-level LangGraph state shared by all HireVerify workflow nodes.

    Each agent writes to its own section. The event and error lists use
    append reducers so parallel nodes can add entries without replacing
    entries written by another node.
    """

    candidate: CandidateDocumentState
    extraction: ExtractionResultState
    qualification: QualificationAnalysisState
    verification: VerificationResultState
    rag: RAGRetrievalState
    discrepancies: DiscrepancyState
    report: FinalReportState
    human_review: HumanReviewState
    workflow: WorkflowMetadataState
    events: Annotated[list[WorkflowEvent], add]
    errors: Annotated[list[WorkflowError], add]
