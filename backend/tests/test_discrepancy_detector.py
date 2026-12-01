
import pytest

from backend.app.qualification.consistency.discrepancy_detector import (
    detect_candidate_discrepancies,
)
from backend.app.qualification.consistency.discrepancy_schemas import (
    DiscrepancyCategory,
)
from backend.app.qualification.consistency.consistency_schemas import (
    ConsistencyStatus,
)


def make_field_result(
    field_name,
    status,
    values=None,
    explanation="Test explanation.",
    warnings=None,
):
    return {
        "field_name": field_name,
        "status": status,
        "compared_values": values or [],
        "explanation": explanation,
        "warnings": warnings or [],
    }


def make_report(field_results=None):
    return {
        "candidate_id": "CAND0001",
        "candidate_name": "Rohan Sharma",
        "field_results": field_results or [],
        "warnings": [],
    }


def test_detects_name_mismatch():
    report = make_report([
        make_field_result(
            "candidate_name",
            ConsistencyStatus.INCONSISTENT,
            [
                {"document_type": "resume", "value": "Rohan Sharma"},
                {"document_type": "certificate", "value": "Rahul Sharma"},
            ],
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.mismatch_count == 1
    assert result.discrepancies[0].category == (
        DiscrepancyCategory.NAME_MISMATCH
    )


def test_detects_degree_mismatch():
    report = make_report([
        make_field_result(
            "degree",
            ConsistencyStatus.INCONSISTENT,
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.discrepancies[0].category == (
        DiscrepancyCategory.DEGREE_MISMATCH
    )


def test_detects_institution_mismatch():
    report = make_report([
        make_field_result(
            "institution",
            ConsistencyStatus.INCONSISTENT,
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.discrepancies[0].category == (
        DiscrepancyCategory.INSTITUTION_MISMATCH
    )


def test_detects_graduation_year_mismatch():
    report = make_report([
        make_field_result(
            "graduation_year",
            ConsistencyStatus.INCONSISTENT,
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.discrepancies[0].category == (
        DiscrepancyCategory.GRADUATION_YEAR_MISMATCH
    )


def test_detects_cgpa_mismatch():
    report = make_report([
        make_field_result(
            "cgpa",
            ConsistencyStatus.INCONSISTENT,
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.discrepancies[0].category == (
        DiscrepancyCategory.CGPA_MISMATCH
    )


def test_consistent_fields_do_not_create_discrepancies():
    report = make_report([
        make_field_result(
            "candidate_name",
            ConsistencyStatus.CONSISTENT,
        ),
        make_field_result(
            "degree",
            ConsistencyStatus.CONSISTENT,
        ),
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.total_discrepancies == 0


def test_not_assessed_field_creates_insufficient_evidence():
    report = make_report([
        make_field_result(
            "cgpa",
            ConsistencyStatus.NOT_ASSESSED,
            explanation="Only one document contains CGPA.",
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.insufficient_evidence_count == 1
    assert result.discrepancies[0].category == (
        DiscrepancyCategory.INSUFFICIENT_EVIDENCE
    )


def test_needs_review_field_creates_insufficient_evidence():
    report = make_report([
        make_field_result(
            "degree",
            ConsistencyStatus.NEEDS_REVIEW,
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.insufficient_evidence_count == 1
    assert result.discrepancies[0].category == (
        DiscrepancyCategory.INSUFFICIENT_EVIDENCE
    )


def test_detects_missing_transcript():
    report = make_report()

    result = detect_candidate_discrepancies(
        report,
        ["resume", "certificate"],
    )

    assert result.missing_document_count == 1
    assert result.discrepancies[0].category == (
        DiscrepancyCategory.MISSING_DOCUMENT
    )
    assert result.discrepancies[0].document_type == "transcript"


def test_detects_multiple_missing_documents():
    report = make_report()

    result = detect_candidate_discrepancies(
        report,
        ["resume"],
    )

    assert result.missing_document_count == 2

    missing_types = {
        item.document_type
        for item in result.discrepancies
    }

    assert missing_types == {"transcript", "certificate"}


def test_no_missing_documents_when_all_are_submitted():
    report = make_report()

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.missing_document_count == 0


def test_custom_required_document_types():
    report = make_report()

    result = detect_candidate_discrepancies(
        report,
        ["resume"],
        required_document_types=("resume", "transcript"),
    )

    assert result.missing_document_count == 1
    assert result.discrepancies[0].document_type == "transcript"


def test_document_type_comparison_ignores_case_and_whitespace():
    report = make_report()

    result = detect_candidate_discrepancies(
        report,
        [" Resume ", "TRANSCRIPT", "Certificate"],
    )

    assert result.missing_document_count == 0

def test_detects_multiple_discrepancy_categories():
    report = make_report([
        make_field_result(
            "candidate_name",
            ConsistencyStatus.INCONSISTENT,
        ),
        make_field_result(
            "degree",
            ConsistencyStatus.INCONSISTENT,
        ),
        make_field_result(
            "cgpa",
            ConsistencyStatus.NOT_ASSESSED,
        ),
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript"],
    )

    assert result.total_discrepancies == 4
    assert result.mismatch_count == 2
    assert result.insufficient_evidence_count == 1
    assert result.missing_document_count == 1

def test_preserves_compared_values():
    report = make_report([
        make_field_result(
            "candidate_name",
            ConsistencyStatus.INCONSISTENT,
            [
                {"document_type": "resume", "value": "Rohan Sharma"},
                {"document_type": "certificate", "value": "Rahul Sharma"},
            ],
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    discrepancy = result.discrepancies[0]

    assert [
        item.value
        for item in discrepancy.compared_values
    ] == ["Rohan Sharma", "Rahul Sharma"]


def test_preserves_candidate_information():
    report = make_report([
        make_field_result(
            "candidate_name",
            ConsistencyStatus.INCONSISTENT,
        )
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.candidate_id == "CAND0001"
    assert result.candidate_name == "Rohan Sharma"


def test_preserves_consistency_warnings():
    report = {
        **make_report(),
        "warnings": ["Candidate metadata requires review."],
    }

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.warnings == [
        "Candidate metadata requires review."
    ]


def test_rejects_none_consistency_report():
    with pytest.raises(ValueError):
        detect_candidate_discrepancies(
            None,
            ["resume"],
        )


def test_rejects_invalid_submitted_document_types():
    with pytest.raises(TypeError):
        detect_candidate_discrepancies(
            make_report(),
            "resume",
        )


def test_rejects_empty_required_document_types():
    with pytest.raises(ValueError):
        detect_candidate_discrepancies(
            make_report(),
            ["resume"],
            required_document_types=(),
        )


def test_summary_counts_match_detected_discrepancies():
    report = make_report([
        make_field_result(
            "candidate_name",
            ConsistencyStatus.INCONSISTENT,
        ),
        make_field_result(
            "degree",
            ConsistencyStatus.NOT_ASSESSED,
        ),
    ])

    result = detect_candidate_discrepancies(
        report,
        ["resume"],
    )

    assert result.total_discrepancies == 4
    assert result.mismatch_count == 1
    assert result.insufficient_evidence_count == 1
    assert result.missing_document_count == 2
