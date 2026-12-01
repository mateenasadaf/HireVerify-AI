import json
from pathlib import Path

from backend.app.agents.document_verification_agent import document_verification_agent
from backend.app.extraction.evidence_schemas import (
    DocumentEvidenceReport,
    EvidenceReference,
    EvidenceReason,
    EvidenceStatus,
    EvidenceSummary,
    FieldEvidence,
)
from backend.app.extraction.schemas import (
    CertificateExtraction,
    ResumeExtraction,
    TranscriptExtraction,
)
from backend.scripts import run_document_verification as runner


def _make_evidence(candidate_id, document_type, source_file, field_name, value, page):
    record = FieldEvidence(
        field_name=field_name,
        value=value,
        status=EvidenceStatus.FOUND,
        reason=EvidenceReason.VALUE_VERIFIED,
        evidence=[EvidenceReference(
            source_file=source_file,
            document_type=document_type,
            page_number=page,
            source_text=f"{field_name}: {value}",
        )],
    )
    return DocumentEvidenceReport(
        candidate_id=candidate_id,
        document_type=document_type,
        source_file=source_file,
        page_count=page,
        records=[record],
        summary=EvidenceSummary(
            total_fields=1, found=1, not_found=0, ambiguous=0, partial=0
        ),
    )


def _write_candidate(tmp_path: Path, candidate_id="CAND0001"):
    data_by_type = {
        "resume": ResumeExtraction(
            candidate_name="Asha Rao",
            education=[{
                "degree": "B.E. Computer Science",
                "institution": "ABC University",
                "graduation_year": 2025,
                "cgpa": 8.7,
            }],
        ),
        "transcript": TranscriptExtraction(
            candidate_name="Asha Rao",
            institution="XYZ University",
            degree="Bachelor of Engineering in Computer Science",
            graduation_year=2025,
            cgpa=8.1,
        ),
        "certificate": CertificateExtraction(
            candidate_name="Asha Rao",
            institution="ABC University",
            degree="B.E. Computer Science",
            graduation_year=2025,
        ),
    }
    evidence_by_type = {
        "resume": _make_evidence(
            candidate_id, "resume", f"{candidate_id}_resume.pdf",
            "education[0].institution", "ABC University", 1,
        ),
        "transcript": _make_evidence(
            candidate_id, "transcript", f"{candidate_id}_transcript.pdf",
            "institution", "XYZ University", 2,
        ),
        "certificate": _make_evidence(
            candidate_id, "certificate", f"{candidate_id}_certificate.pdf",
            "institution", "ABC University", 1,
        ),
    }

    for document_type, model in data_by_type.items():
        extraction_dir = (
            tmp_path / "data" / "processed" / "extraction" / document_type
        )
        evidence_dir = (
            tmp_path / "data" / "processed" / "evidence" / document_type
        )
        extraction_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir.mkdir(parents=True, exist_ok=True)

        extraction_payload = {
            "metadata": {
                "candidate_id": candidate_id,
                "document_type": document_type,
                "source_file": f"{candidate_id}_{document_type}.pdf",
            },
            "data": model.model_dump(mode="json"),
        }
        (extraction_dir / f"{candidate_id}_{document_type}_structured.json").write_text(
            json.dumps(extraction_payload), encoding="utf-8"
        )
        (evidence_dir / f"{candidate_id}_{document_type}_evidence.json").write_text(
            evidence_by_type[document_type].model_dump_json(), encoding="utf-8"
        )


def test_real_artifact_loader_builds_state_and_verification(monkeypatch, tmp_path):
    _write_candidate(tmp_path)
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)

    state = runner.build_candidate_state("CAND0001")
    updates = document_verification_agent(state)

    assert len(state["candidate"]["documents"]) == 3
    assert len(state["extraction"]["document_extractions"]) == 3
    assert len(state["extraction"]["evidence_reports"]) == 3
    assert updates["verification"]["status"] == "completed"
    assert updates["discrepancies"]["status"] == "completed"

    discrepancy = next(
        item for item in updates["discrepancies"]["discrepancy_result"].discrepancies
        if item.category == "institution_mismatch"
    )
    assert any(
        source.source_file == "CAND0001_transcript.pdf" and source.page_number == 2
        for source in discrepancy.source_references
    )
    assert updates["workflow"]["human_review_required"] is True


def test_artifact_loader_rejects_wrong_candidate_metadata(monkeypatch, tmp_path):
    _write_candidate(tmp_path)
    extraction_path = (
        tmp_path / "data" / "processed" / "extraction" / "resume"
        / "CAND0001_resume_structured.json"
    )
    payload = json.loads(extraction_path.read_text(encoding="utf-8"))
    payload["metadata"]["candidate_id"] = "CAND9999"
    extraction_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)

    try:
        runner.build_candidate_state("CAND0001")
    except ValueError as error:
        assert "Candidate ID mismatch" in str(error)
    else:
        raise AssertionError("Candidate ID mismatch should be rejected.")
