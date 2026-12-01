
from backend.app.qualification.consistency.discrepancy_detector import (
    detect_candidate_discrepancies,
)
from backend.app.qualification.consistency.consistency_schemas import (
    ConsistencyStatus,
)
from backend.app.qualification.consistency.discrepancy_schemas import (
    DiscrepancyCategory,
)
from backend.app.qualification.qualification_schemas import SourceOrigin


def make_source(
    source_file,
    page_number,
    source_text,
    field_path,
    document_type,
):
    return SourceOrigin(
        document_type=document_type,
        source_file=source_file,
        page_number=page_number,
        source_text=source_text,
        field_path=field_path,
    )


def make_report(field_name, status, compared_values):
    return {
        "candidate_id": "CAND0001",
        "candidate_name": "Rohan Sharma",
        "field_results": [
            {
                "field_name": field_name,
                "status": status,
                "compared_values": compared_values,
                "explanation": "Test discrepancy.",
                "warnings": [],
            }
        ],
        "warnings": [],
    }


def test_mismatch_preserves_source_references():
    resume_source = make_source(
        "CAND0001_resume.json",
        1,
        "B.E. Computer Science",
        "education[0].degree",
        "resume",
    )
    certificate_source = make_source(
        "CAND0001_certificate.json",
        2,
        "B.Tech Information Technology",
        "education[0].degree",
        "certificate",
    )

    report = make_report(
        "degree",
        ConsistencyStatus.INCONSISTENT,
        [
            {
                "document_type": "resume",
                "value": "B.E. Computer Science",
                "source": resume_source,
            },
            {
                "document_type": "certificate",
                "value": "B.Tech Information Technology",
                "source": certificate_source,
            },
        ],
    )

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    discrepancy = result.discrepancies[0]

    assert discrepancy.category == DiscrepancyCategory.DEGREE_MISMATCH
    assert len(discrepancy.source_references) == 2

    assert discrepancy.source_references[0].source_file == (
        "CAND0001_resume.json"
    )
    assert discrepancy.source_references[0].document_type == "resume"
    assert discrepancy.source_references[0].page_number == 1
    assert discrepancy.source_references[0].source_text == (
        "B.E. Computer Science"
    )
    assert discrepancy.source_references[0].field_path == (
        "education[0].degree"
    )

    assert discrepancy.source_references[1].source_file == (
        "CAND0001_certificate.json"
    )
    assert discrepancy.source_references[1].document_type == "certificate"
    assert discrepancy.source_references[1].page_number == 2


def test_insufficient_evidence_preserves_available_sources():
    transcript_source = make_source(
        "CAND0001_transcript.json",
        3,
        "CGPA: 8.5",
        "academic_records.cgpa",
        "transcript",
    )

    report = make_report(
        "cgpa",
        ConsistencyStatus.NOT_ASSESSED,
        [
            {
                "document_type": "transcript",
                "value": "8.5",
                "source": transcript_source,
            }
        ],
    )

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    discrepancy = result.discrepancies[0]

    assert (
        discrepancy.category
        == DiscrepancyCategory.INSUFFICIENT_EVIDENCE
    )
    assert len(discrepancy.source_references) == 1
    assert discrepancy.source_references[0].source_file == (
        "CAND0001_transcript.json"
    )
    assert discrepancy.source_references[0].document_type == "transcript"
    assert discrepancy.source_references[0].field_path == (
        "academic_records.cgpa"
    )


def test_missing_document_has_no_fabricated_source_reference():
    report = {
        "candidate_id": "CAND0001",
        "candidate_name": "Rohan Sharma",
        "field_results": [],
        "warnings": [],
    }

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript"],
    )

    missing_discrepancy = next(
        item
        for item in result.discrepancies
        if item.category == DiscrepancyCategory.MISSING_DOCUMENT
    )

    assert missing_discrepancy.document_type == "certificate"
    assert missing_discrepancy.source_references == []


def test_missing_source_metadata_is_not_invented():
    report = make_report(
        "degree",
        ConsistencyStatus.INCONSISTENT,
        [
            {
                "document_type": "resume",
                "value": "B.E.",
                "source": None,
            },
            {
                "document_type": "certificate",
                "value": "B.Tech",
                "source": None,
            },
        ],
    )

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    discrepancy = result.discrepancies[0]

    assert discrepancy.category == DiscrepancyCategory.DEGREE_MISMATCH
    assert discrepancy.source_references == []
    assert len(discrepancy.compared_values) == 2


def test_source_reference_accepts_dictionary_source():
    report = make_report(
        "candidate_name",
        ConsistencyStatus.INCONSISTENT,
        [
            {
                "document_type": "resume",
                "value": "Rohan Sharma",
                "source": {
                    "document_type": "resume",
                    "source_file": "CAND0001_resume.json",
                    "page_number": 1,
                    "source_text": "Name: Rohan Sharma",
                    "field_path": "personal_details.name",
                },
            }
        ],
    )

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    discrepancy = result.discrepancies[0]

    assert len(discrepancy.source_references) == 1
    assert isinstance(discrepancy.source_references[0], SourceOrigin)
    assert discrepancy.source_references[0].source_file == (
        "CAND0001_resume.json"
    )
    assert discrepancy.source_references[0].document_type == "resume"
