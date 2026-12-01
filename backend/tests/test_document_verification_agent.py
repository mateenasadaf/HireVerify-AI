from backend.app.agents.document_verification_agent import document_verification_agent
from backend.app.agents.state_updates import create_initial_state
from backend.app.extraction.schemas import (
    CertificateExtraction,
    ResumeExtraction,
    TranscriptExtraction,
)


def _base_state():
    state = create_initial_state(
        candidate_id="CAND-TEST",
        job_id="JOB-TEST",
        documents=[
            {"document_id": "resume-1", "file_name": "resume.pdf", "document_type": "resume"},
            {"document_id": "transcript-1", "file_name": "transcript.pdf", "document_type": "transcript"},
            {"document_id": "certificate-1", "file_name": "certificate.pdf", "document_type": "certificate"},
        ],
    )
    return state


def _matching_extractions():
    return {
        "resume-1": ResumeExtraction(
            candidate_name="Asha Rao",
            education=[{
                "degree": "B.E. Computer Science",
                "institution": "ABC University",
                "graduation_year": 2025,
                "cgpa": 8.7,
            }],
        ),
        "transcript-1": TranscriptExtraction(
            candidate_name="Asha Rao",
            institution="ABC University",
            degree="Bachelor of Engineering in Computer Science",
            graduation_year=2025,
            cgpa=8.7,
        ),
        "certificate-1": CertificateExtraction(
            candidate_name="Asha Rao",
            institution="ABC University",
            degree="B.E. Computer Science",
            graduation_year=2025,
        ),
    }


def test_matching_documents_complete_without_review():
    state = _base_state()
    state["extraction"]["document_extractions"] = _matching_extractions()

    updates = document_verification_agent(state)

    assert updates["verification"]["status"] == "completed"
    assert updates["discrepancies"]["status"] == "completed"
    assert updates["verification"]["consistency_report"].overall_status.value == "consistent"
    assert updates["discrepancies"]["discrepancy_result"].total_discrepancies == 0
    assert updates["verification"]["review_recommendations"].total_recommendations == 0
    assert updates["workflow"]["human_review_required"] is False
    assert updates["workflow"]["current_node"] == "document_verification_agent"


def test_mismatched_documents_create_findings_and_require_review():
    state = _base_state()
    extractions = _matching_extractions()
    extractions["transcript-1"] = TranscriptExtraction(
        candidate_name="Asha Rao",
        institution="XYZ University",
        degree="Bachelor of Engineering in Computer Science",
        graduation_year=2025,
        cgpa=8.1,
    )
    state["extraction"]["document_extractions"] = extractions

    updates = document_verification_agent(state)

    discrepancy_result = updates["discrepancies"]["discrepancy_result"]
    categories = {item.category for item in discrepancy_result.discrepancies}
    assert discrepancy_result.total_discrepancies == 2
    assert "institution_mismatch" in categories
    assert "cgpa_mismatch" in categories
    recommendations = updates["verification"]["review_recommendations"]
    assert recommendations.total_recommendations >= 2
    assert {item.rule_id for item in recommendations.recommendations} >= {
        "VD003", "VD005"
    }
    assert updates["workflow"]["human_review_required"] is True
    assert updates["workflow"]["human_review_status"] == "pending"
    assert updates["workflow"]["current_node"] == "document_verification_agent"


def test_absent_required_documents_are_reported():
    state = create_initial_state(
        candidate_id="CAND-EMPTY",
        job_id="JOB-TEST",
        documents=[],
    )

    updates = document_verification_agent(state)

    discrepancy_result = updates["discrepancies"]["discrepancy_result"]
    missing_types = {
        item.document_type
        for item in discrepancy_result.discrepancies
        if item.category == "missing_document"
    }
    assert missing_types == {"resume", "transcript", "certificate"}
    assert discrepancy_result.insufficient_evidence_count == 5
    rule_ids = {
        item.rule_id
        for item in updates["verification"]["review_recommendations"].recommendations
    }
    assert "VM001" in rule_ids
    assert "VE001" in rule_ids
    assert updates["workflow"]["human_review_required"] is True
    assert updates["verification"]["status"] == "completed"


def test_declared_but_unextracted_document_is_not_called_unsubmitted():
    state = _base_state()
    state["extraction"]["document_extractions"] = {
        "resume-1": _matching_extractions()["resume-1"],
        "certificate-1": _matching_extractions()["certificate-1"],
    }

    updates = document_verification_agent(state)
    discrepancy_result = updates["discrepancies"]["discrepancy_result"]

    missing_transcript = [
        item for item in discrepancy_result.discrepancies
        if item.category == "missing_document" and item.document_type == "transcript"
    ]
    insufficient_evidence = [
        item for item in discrepancy_result.discrepancies
        if item.category == "insufficient_evidence"
    ]
    assert missing_transcript == []
    assert insufficient_evidence
    assert updates["workflow"]["human_review_required"] is True


def test_missing_candidate_id_fails_safely_and_routes_to_review():
    state = _base_state()
    state["candidate"].pop("candidate_id")

    updates = document_verification_agent(state)

    assert updates["verification"]["status"] == "failed"
    assert updates["discrepancies"]["status"] == "failed"
    assert updates["workflow"]["human_review_required"] is True
    assert updates["workflow"]["current_node"] == "document_verification_agent"
    assert updates["errors"][-1]["node"] == "document_verification_agent"


def _evidence_report(candidate_id, document_type, source_file, field_name, value, page_number=1):
    from backend.app.extraction.evidence_schemas import (
        DocumentEvidenceReport,
        EvidenceReference,
        EvidenceStatus,
        EvidenceReason,
        EvidenceSummary,
        FieldEvidence,
    )

    record = FieldEvidence(
        field_name=field_name,
        value=value,
        status=EvidenceStatus.FOUND,
        reason=EvidenceReason.VALUE_VERIFIED,
        evidence=[
            EvidenceReference(
                source_file=source_file,
                document_type=document_type,
                page_number=page_number,
                source_text=f"{field_name}: {value}",
            )
        ],
    )
    return DocumentEvidenceReport(
        candidate_id=candidate_id,
        document_type=document_type,
        source_file=source_file,
        page_count=page_number,
        records=[record],
        summary=EvidenceSummary(
            total_fields=1,
            found=1,
            not_found=0,
            ambiguous=0,
            partial=0,
        ),
    )


def test_page_level_evidence_sources_flow_into_discrepancies_and_review():
    state = _base_state()
    extractions = _matching_extractions()
    extractions["transcript-1"] = TranscriptExtraction(
        candidate_name="Asha Rao",
        institution="XYZ University",
        degree="Bachelor of Engineering in Computer Science",
        graduation_year=2025,
        cgpa=8.1,
    )
    state["extraction"]["document_extractions"] = extractions
    state["extraction"]["evidence_reports"] = {
        "resume-1": _evidence_report(
            "CAND-TEST", "resume", "asha_resume.pdf",
            "education[0].institution", "ABC University", 1,
        ),
        "transcript-1": _evidence_report(
            "CAND-TEST", "transcript", "asha_transcript.pdf",
            "institution", "XYZ University", 2,
        ),
        "certificate-1": _evidence_report(
            "CAND-TEST", "certificate", "asha_degree.pdf",
            "institution", "ABC University", 1,
        ),
    }

    updates = document_verification_agent(state)

    consistency = updates["verification"]["consistency_report"]
    compared = consistency.field_results["institution"].compared_values
    transcript_value = next(
        item for item in compared if item.document_type == "transcript"
    )
    assert transcript_value.source.source_file == "asha_transcript.pdf"
    assert transcript_value.source.page_number == 2
    assert transcript_value.source.source_text == "institution: XYZ University"

    discrepancy = next(
        item for item in updates["discrepancies"]["discrepancy_result"].discrepancies
        if item.category == "institution_mismatch"
    )
    assert any(
        source.source_file == "asha_transcript.pdf" and source.page_number == 2
        for source in discrepancy.source_references
    )

    recommendation = next(
        item for item in updates["verification"]["review_recommendations"].recommendations
        if item.related_category == "institution_mismatch"
    )
    assert any(
        source.source_file == "asha_transcript.pdf" and source.page_number == 2
        for source in recommendation.source_references
    )


def test_missing_page_evidence_report_is_reported_as_warning():
    state = _base_state()
    state["extraction"]["document_extractions"] = _matching_extractions()
    state["extraction"]["evidence_reports"] = {}

    updates = document_verification_agent(state)

    warnings = updates["verification"]["warnings"]
    assert any("No page-level evidence report" in warning for warning in warnings)
    assert updates["verification"]["status"] == "completed"
