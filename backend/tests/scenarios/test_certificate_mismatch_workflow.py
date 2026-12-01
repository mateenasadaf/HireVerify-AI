"""End-to-end scenario: certificate/document mismatch triggers review."""

from uuid import uuid4

import pytest

from backend.app.agents.workflow_graph import build_hireverify_graph
from backend.app.agents.state import HireVerifyState
from backend.app.extraction.schemas import (
    CertificateExtraction,
    ResumeExtraction,
    TranscriptExtraction,
)


@pytest.fixture
def clean_report():
    from backend.tests.test_final_report_schemas import build_report

    return build_report()


def test_certificate_mismatch_triggers_human_review(
    monkeypatch,
    clean_report,
):
    """A cross-document mismatch must be detected and routed to review."""

    import backend.app.agents.workflow_graph as workflow_graph

    candidate_id = "CAND0001"
    job_id = "JOB001"

    # ---------------------------------------------------------
    # Controlled extraction outputs
    # ---------------------------------------------------------

    def successful_extraction(state):
        return {
            "extraction": {
                "status": "completed",
                "document_extractions": {
                    "DOC-MISMATCH-RESUME": ResumeExtraction(
                        candidate_name="Rohan Sharma",
                        education=[
                            {
                                "degree": "B.E. Computer Science",
                                "institution": "ABC University",
                                "graduation_year": 2025,
                                "cgpa": 8.7,
                            }
                        ],
                    ),
                    "DOC-MISMATCH-TRANSCRIPT": TranscriptExtraction(
                        candidate_name="Rohan Sharma",
                        institution="ABC University",
                        degree="Bachelor of Engineering in Computer Science",
                        graduation_year=2025,
                        cgpa=8.7,
                    ),
                    "DOC-MISMATCH-CERTIFICATE": CertificateExtraction(
                        candidate_name="Rohan Sharma",
                        institution="XYZ University",
                        degree="B.E. Computer Science",
                        graduation_year=2025,
                    ),
                },
                "evidence_reports": {},
                "failed_document_ids": [],
                "skipped_document_ids": [],
                "warnings": [],
            }
        }

    # ---------------------------------------------------------
    # Controlled qualification output
    # ---------------------------------------------------------

    def successful_qualification(state):
        return {
            "qualification": {
                "status": "completed",
                "candidate_profile": clean_report.candidate_profile,
                "job_requirement_analysis": (
                    clean_report.job_requirement_analysis
                ),
                "matching_results": clean_report.matching_results,
                "gap_analysis": clean_report.gap_analysis,
                "warnings": [],
            }
        }

    # ---------------------------------------------------------
    # Agent mocking
    # ---------------------------------------------------------

    # Extraction and qualification are controlled.
    # The REAL document verification agent remains active.

    monkeypatch.setattr(
        workflow_graph,
        "document_extraction_agent",
        successful_extraction,
    )

    monkeypatch.setattr(
        workflow_graph,
        "qualification_analysis_agent",
        successful_qualification,
    )

    # ---------------------------------------------------------
    # Graph initialization
    # ---------------------------------------------------------

    graph = build_hireverify_graph()

    run_id = f"HV-MISMATCH-{uuid4().hex[:12]}"

    config = {
        "configurable": {
            "thread_id": f"certificate-mismatch-{uuid4().hex}",
        }
    }

    initial_state: HireVerifyState = {
        "candidate": {
            "candidate_id": candidate_id,
            "job_id": job_id,
            "documents": [
                {
                    "document_id": "DOC-MISMATCH-RESUME",
                    "candidate_id": candidate_id,
                    "document_type": "resume",
                    "file_name": "CAND0001_resume.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC-MISMATCH-TRANSCRIPT",
                    "candidate_id": candidate_id,
                    "document_type": "transcript",
                    "file_name": "CAND0001_transcript.pdf",
                    "status": "ingested",
                },
                {
                    "document_id": "DOC-MISMATCH-CERTIFICATE",
                    "candidate_id": candidate_id,
                    "document_type": "certificate",
                    "file_name": "CAND0001_certificate.pdf",
                    "status": "ingested",
                },
            ],
            "job_description": {
                "job_id": job_id,
                "job_title": "AI Engineer",
            },
        },
        "workflow": {
            "run_id": run_id,
            "status": "pending",
            "human_review_required": False,
            "human_review_status": "not_required",
            "retry_count": 0,
        },
        "human_review": {
            "review_required": False,
            "review_status": "not_required",
            "decisions": [],
            "comments": [],
            "requested_documents": [],
            "reviewed_findings": [],
        },
        "rag": {
            "queries": [],
            "warnings": [],
        },
        "events": [],
        "errors": [],
    }

    # ---------------------------------------------------------
    # Execute workflow
    # ---------------------------------------------------------

    graph.invoke(
        initial_state,
        config=config,
    )

    snapshot = graph.get_state(config)

    assert snapshot is not None
    assert snapshot.values is not None

    final_state = snapshot.values

    # ---------------------------------------------------------
    # Extraction and qualification
    # ---------------------------------------------------------

    assert final_state["extraction"]["status"] == "completed"

    assert final_state["qualification"]["status"] == "completed"

    # ---------------------------------------------------------
    # Verification
    # ---------------------------------------------------------

    assert final_state["verification"]["status"] == "completed"

    consistency_report = (
        final_state["verification"]["consistency_report"]
    )

    assert consistency_report.overall_status.value == "inconsistent"

    institution_result = (
        consistency_report.field_results["institution"]
    )

    assert institution_result.status.value == "inconsistent"

    compared_institutions = {
        item.value
        for item in institution_result.compared_values
    }

    assert "ABC University" in compared_institutions

    assert "XYZ University" in compared_institutions

    # ---------------------------------------------------------
    # Discrepancy classification
    # ---------------------------------------------------------

    discrepancy_result = (
        final_state["discrepancies"]["discrepancy_result"]
    )

    assert discrepancy_result.total_discrepancies >= 1

    institution_discrepancies = [
        item
        for item in discrepancy_result.discrepancies
        if item.category == "institution_mismatch"
    ]

    assert institution_discrepancies

    institution_discrepancy = (
        institution_discrepancies[0]
    )

    assert institution_discrepancy.severity == "high"

    assert institution_discrepancy.review_priority == "high"

    # ---------------------------------------------------------
    # Review recommendation
    # ---------------------------------------------------------

    recommendations = (
        final_state["verification"]["review_recommendations"]
    )

    assert recommendations.total_recommendations >= 1

    institution_recommendations = [
        item
        for item in recommendations.recommendations
        if item.related_category == "institution_mismatch"
    ]

    assert institution_recommendations

    # ---------------------------------------------------------
    # Human review routing
    # ---------------------------------------------------------

    assert (
        final_state["workflow"]["human_review_required"]
        is True
    )

    assert (
        final_state["workflow"]["human_review_status"]
        == "pending"
    )

    # ---------------------------------------------------------
    # Workflow interruption / review state
    # ---------------------------------------------------------

    assert snapshot.next

    assert any(
        "review" in node.lower()
        for node in snapshot.next
    )

    assert (
        final_state["workflow"]["status"]
        == "awaiting_human_review"
    )

    # ---------------------------------------------------------
    # Run identity
    # ---------------------------------------------------------

    assert final_state["workflow"]["run_id"] == run_id