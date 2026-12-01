import pytest
from pydantic import ValidationError

from backend.app.qualification.consistency.consistency_schemas import (
    CandidateConsistencyReport,
    ConsistencyReportSummary,
    ConsistencyStatus,
)

from backend.app.qualification.consistency.consistency_report_builder import (
    generate_consistency_report,
)


def make_document(document_type, data, candidate_id="CAND0001"):
    return {
        "metadata": {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "source_file": f"{candidate_id}_{document_type}.json",
        },
        "data": data,
    }


@pytest.fixture
def matching_documents():
    resume = make_document(
        "resume",
        {
            "candidate_name": "Rohan Sharma",
            "education": [
                {
                    "degree": "B.E.",
                    "institution": "ABC University",
                    "graduation_year": 2025,
                    "cgpa": 8.5,
                }
            ],
        },
    )

    transcript = make_document(
        "transcript",
        {
            "candidate_name": "Rohan Sharma",
            "degree": "B.E.",
            "institution": "ABC University",
            "graduation_year": 2025,
            "cgpa": 8.5,
            "cgpa_scale": 10,
        },
    )

    return resume, transcript


def test_generates_complete_consistency_report(matching_documents):
    resume, transcript = matching_documents

    report = generate_consistency_report(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert isinstance(report, CandidateConsistencyReport)
    assert report.candidate_id == "CAND0001"
    assert report.candidate_name == "Rohan Sharma"

    assert set(report.field_results) == {
        "candidate_name",
        "degree",
        "institution",
        "graduation_year",
        "cgpa",
    }


def test_all_matching_fields_produce_consistent_report(matching_documents):
    resume, transcript = matching_documents

    report = generate_consistency_report(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert report.overall_status == ConsistencyStatus.CONSISTENT
    assert report.summary.total_fields == 5
    assert report.summary.consistent_count == 5
    assert report.summary.inconsistent_count == 0
    assert report.summary.not_assessed_count == 0
    assert report.summary.needs_review_count == 0


def test_inconsistent_field_changes_overall_status(matching_documents):
    resume, transcript = matching_documents

    transcript["data"]["candidate_name"] = "Different Name"

    report = generate_consistency_report(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert (
        report.field_results["candidate_name"].status
        == ConsistencyStatus.INCONSISTENT
    )
    assert report.overall_status == ConsistencyStatus.INCONSISTENT
    assert report.summary.inconsistent_count == 1


def test_missing_documents_are_reported_as_not_assessed():
    resume = make_document(
        "resume",
        {
            "candidate_name": "Rohan Sharma",
            "education": [],
        },
    )

    report = generate_consistency_report(
        resume_document=resume,
    )

    assert report.overall_status == ConsistencyStatus.NOT_ASSESSED
    assert report.summary.total_fields == 5
    assert report.summary.not_assessed_count == 5


def test_report_preserves_source_references(matching_documents):
    resume, transcript = matching_documents

    report = generate_consistency_report(
        resume_document=resume,
        transcript_document=transcript,
    )

    degree_result = report.field_results["degree"]

    resume_value = next(
        item
        for item in degree_result.compared_values
        if item.document_type == "resume"
    )

    transcript_value = next(
        item
        for item in degree_result.compared_values
        if item.document_type == "transcript"
    )

    assert resume_value.source is not None
    assert transcript_value.source is not None

    assert (
        resume_value.source.field_path
        == "data.education[0].degree"
    )
    assert transcript_value.source.field_path == "data.degree"


def test_candidate_id_mismatch_generates_warning(matching_documents):
    resume, transcript = matching_documents

    transcript["metadata"]["candidate_id"] = "CAND9999"

    report = generate_consistency_report(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert report.candidate_id is None
    assert any(
        "different candidate IDs" in warning
        for warning in report.warnings
    )


def test_report_summary_counts_match_field_results(matching_documents):
    resume, transcript = matching_documents

    transcript["data"]["candidate_name"] = "Different Name"
    transcript["data"]["institution"] = "XYZ University"

    report = generate_consistency_report(
        resume_document=resume,
        transcript_document=transcript,
    )

    assert report.summary.inconsistent_count == sum(
        result.status == ConsistencyStatus.INCONSISTENT
        for result in report.field_results.values()
    )

    assert report.summary.consistent_count == sum(
        result.status == ConsistencyStatus.CONSISTENT
        for result in report.field_results.values()
    )


def test_summary_rejects_incorrect_total():
    with pytest.raises(ValidationError):
        ConsistencyReportSummary(
            total_fields=5,
            consistent_count=3,
            inconsistent_count=0,
            not_assessed_count=0,
            needs_review_count=0,
        )


def test_report_rejects_incorrect_overall_status(matching_documents):
    resume, transcript = matching_documents

    report = generate_consistency_report(
        resume_document=resume,
        transcript_document=transcript,
    )

    report_data = report.model_dump()
    report_data["overall_status"] = ConsistencyStatus.INCONSISTENT

    with pytest.raises(ValidationError):
        CandidateConsistencyReport.model_validate(report_data)