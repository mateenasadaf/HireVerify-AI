import pytest

from backend.app.qualification.consistency.discrepancy_detector import (
    detect_candidate_discrepancies,
)
from backend.app.qualification.consistency.consistency_schemas import (
    ConsistencyStatus,
)
from backend.app.qualification.consistency.discrepancy_schemas import (
    DiscrepancyCategory,
    DiscrepancySeverity,
    ReviewPriority,
)


def make_report(field_name, status):
    return {
        "candidate_id": "CAND0001",
        "candidate_name": "Rohan Sharma",
        "field_results": [
            {
                "field_name": field_name,
                "status": status,
                "compared_values": [],
                "explanation": "Test discrepancy.",
                "warnings": [],
            }
        ],
        "warnings": [],
    }


@pytest.mark.parametrize(
    "field_name, expected_category, expected_severity, expected_priority",
    [
        (
            "candidate_name",
            DiscrepancyCategory.NAME_MISMATCH,
            DiscrepancySeverity.HIGH,
            ReviewPriority.HIGH,
        ),
        (
            "degree",
            DiscrepancyCategory.DEGREE_MISMATCH,
            DiscrepancySeverity.HIGH,
            ReviewPriority.HIGH,
        ),
        (
            "institution",
            DiscrepancyCategory.INSTITUTION_MISMATCH,
            DiscrepancySeverity.HIGH,
            ReviewPriority.HIGH,
        ),
        (
            "graduation_year",
            DiscrepancyCategory.GRADUATION_YEAR_MISMATCH,
            DiscrepancySeverity.MEDIUM,
            ReviewPriority.MEDIUM,
        ),
        (
            "cgpa",
            DiscrepancyCategory.CGPA_MISMATCH,
            DiscrepancySeverity.MEDIUM,
            ReviewPriority.MEDIUM,
        ),
    ],
)
def test_mismatch_classification(
    field_name,
    expected_category,
    expected_severity,
    expected_priority,
):
    report = make_report(
        field_name,
        ConsistencyStatus.INCONSISTENT,
    )

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    assert result.total_discrepancies == 1

    discrepancy = result.discrepancies[0]

    assert discrepancy.category == expected_category
    assert discrepancy.severity == expected_severity
    assert discrepancy.review_priority == expected_priority


def test_missing_document_classification():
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

    discrepancy = result.discrepancies[0]

    assert discrepancy.category == DiscrepancyCategory.MISSING_DOCUMENT
    assert discrepancy.severity == DiscrepancySeverity.MEDIUM
    assert discrepancy.review_priority == ReviewPriority.HIGH


def test_insufficient_evidence_classification():
    report = make_report(
        "cgpa",
        ConsistencyStatus.NOT_ASSESSED,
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
    assert discrepancy.severity == DiscrepancySeverity.LOW
    assert discrepancy.review_priority == ReviewPriority.MEDIUM


def test_severity_and_priority_are_independent():
    report = {
        "candidate_id": "CAND0001",
        "candidate_name": "Rohan Sharma",
        "field_results": [
            {
                "field_name": "candidate_name",
                "status": ConsistencyStatus.INCONSISTENT,
                "compared_values": [],
                "explanation": "Candidate name mismatch.",
                "warnings": [],
            }
        ],
        "warnings": [],
    }

    result = detect_candidate_discrepancies(
        report,
        ["resume", "transcript", "certificate"],
    )

    discrepancy = result.discrepancies[0]

    # A high-severity discrepancy also receives high review priority.
    assert discrepancy.severity == DiscrepancySeverity.HIGH
    assert discrepancy.review_priority == ReviewPriority.HIGH


def test_all_discrepancies_have_classification():
    report = {
        "candidate_id": "CAND0001",
        "candidate_name": "Rohan Sharma",
        "field_results": [
            {
                "field_name": "candidate_name",
                "status": ConsistencyStatus.INCONSISTENT,
                "compared_values": [],
                "explanation": "Name mismatch.",
                "warnings": [],
            },
            {
                "field_name": "cgpa",
                "status": ConsistencyStatus.NOT_ASSESSED,
                "compared_values": [],
                "explanation": "CGPA cannot be verified.",
                "warnings": [],
            },
        ],
        "warnings": [],
    }

    result = detect_candidate_discrepancies(
        report,
        ["resume"],
    )

    assert result.total_discrepancies == 4

    for discrepancy in result.discrepancies:
        assert discrepancy.severity is not None
        assert discrepancy.review_priority is not None