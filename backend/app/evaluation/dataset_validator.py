
"""
HireVerify AI - Dataset Quality Validator

Validates:
1. Ground-truth JSON structure
2. Expected PDF existence and readability
3. PDF text against document_truth
4. Cross-document inconsistencies
5. Injected discrepancy metadata
6. Expected candidate review status

This validates synthetic dataset integrity. It does not verify
the authenticity of real-world academic documents.
"""

import csv
import json
import re
from pathlib import Path
from typing import Any

import pymupdf


# ---------------------------------------------------------
# PATH CONFIGURATION
# ---------------------------------------------------------

# Project root: HireVerify-AI/
PROJECT_ROOT = Path(__file__).resolve().parents[3]

GROUND_TRUTH_PATH = (
    PROJECT_ROOT / "data" / "ground_truth" / "candidate_ground_truth.json"
)

REPORT_DIR = PROJECT_ROOT / "reports"

DOCUMENT_TYPES = ["resume", "transcript", "certificate"]

# Fields expected to be consistent across documents.
CROSS_DOCUMENT_FIELDS = {
    "name": ["resume", "transcript", "certificate"],
    "degree": ["resume", "transcript", "certificate"],
    "institution": ["resume", "transcript", "certificate"],
    "graduation_year": ["resume", "transcript", "certificate"],
    "cgpa": ["resume", "transcript"],
}

ISSUE_TYPE_TO_DOCUMENT = {
    "certificate_name_mismatch": "certificate",
    "certificate_year_mismatch": "certificate",
    "certificate_degree_mismatch": "certificate",
    "transcript_cgpa_mismatch": "transcript",
}


# ---------------------------------------------------------
# TEXT NORMALIZATION
# ---------------------------------------------------------

def normalize_text(value: Any) -> str:
    """
    Normalize text for robust comparison.

    Ignores capitalization, whitespace and punctuation.
    Does not ignore word order.
    """
    if value is None:
        return ""

    text = str(value).lower()
    return re.sub(r"[^a-z0-9]", "", text)


def value_exists_in_text(value: Any, text: str) -> bool:
    """Check whether an expected value occurs in extracted PDF text."""

    expected = normalize_text(value)
    actual = normalize_text(text)

    if not expected:
        return True

    return expected in actual


# ---------------------------------------------------------
# GROUND-TRUTH LOADING
# ---------------------------------------------------------

def load_ground_truth() -> list[dict]:
    if not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {GROUND_TRUTH_PATH}"
        )

    with open(GROUND_TRUTH_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "Expected candidate_ground_truth.json to contain a JSON list."
        )

    return data


# ---------------------------------------------------------
# PDF EXTRACTION
# ---------------------------------------------------------

def extract_pdf_text(pdf_path: Path) -> tuple[str, str | None]:
    """
    Extract text from a PDF using PyMuPDF.

    Returns:
        extracted_text, error_message
    """

    if not pdf_path.exists():
        return "", "File does not exist"

    try:
        with pymupdf.open(pdf_path) as document:
            if len(document) == 0:
                return "", "PDF contains no pages"

            pages = [
                page.get_text("text")
                for page in document
            ]

            text = "\n".join(pages).strip()

            if not text:
                return "", "No extractable text found"

            return text, None

    except Exception as error:
        return "", f"PDF read error: {error}"


# ---------------------------------------------------------
# DOCUMENT VALIDATION
# ---------------------------------------------------------

def validate_document(
    candidate: dict,
    document_type: str,
) -> dict:

    candidate_id = candidate.get("candidate_id", "UNKNOWN")

    relative_path = candidate.get(
        "document_paths", {}
    ).get(document_type)

    result = {
        "document_type": document_type,
        "path": relative_path,
        "exists": False,
        "readable": False,
        "text_length": 0,
        "field_checks": [],
        "errors": [],
    }

    if not relative_path:
        result["errors"].append("Document path missing from ground truth")
        return result

    pdf_path = PROJECT_ROOT / relative_path

    if not pdf_path.exists():
        result["errors"].append("PDF file not found")
        return result

    result["exists"] = True

    extracted_text, error = extract_pdf_text(pdf_path)

    if error:
        result["errors"].append(error)
        return result

    result["readable"] = True
    result["text_length"] = len(extracted_text)

    # Candidate ID should occur in each generated document.
    candidate_id_found = value_exists_in_text(
        candidate_id,
        extracted_text,
    )

    result["field_checks"].append({
        "field": "candidate_id",
        "expected": candidate_id,
        "found": candidate_id_found,
    })

    if not candidate_id_found:
        result["errors"].append(
            "Candidate ID not found in document text"
        )

    document_truth = candidate.get(
        "document_truth", {}
    ).get(document_type, {})

    for field, expected_value in document_truth.items():

        # Skills and projects are lists.
        if isinstance(expected_value, list):
            for item in expected_value:
                found = value_exists_in_text(item, extracted_text)

                result["field_checks"].append({
                    "field": field,
                    "expected": item,
                    "found": found,
                })

                if not found:
                    result["errors"].append(
                        f"{field} value not found: {item}"
                    )

        else:
            found = value_exists_in_text(
                expected_value,
                extracted_text,
            )

            result["field_checks"].append({
                "field": field,
                "expected": expected_value,
                "found": found,
            })

            if not found:
                result["errors"].append(
                    f"{field} value not found: {expected_value}"
                )

    result["field_checks_passed"] = sum(
        check["found"] for check in result["field_checks"]
    )

    result["field_checks_total"] = len(result["field_checks"])

    result["field_match_rate"] = round(
        result["field_checks_passed"]
        / result["field_checks_total"],
        4,
    ) if result["field_checks_total"] else 0.0

    return result


# ---------------------------------------------------------
# CROSS-DOCUMENT VALIDATION
# ---------------------------------------------------------

def validate_cross_document_consistency(candidate: dict) -> list[dict]:
    """
    Compare document_truth values across resume, transcript
    and certificate.

    The comparison uses known synthetic ground truth, not
    an AI-generated extraction.
    """

    document_truth = candidate.get("document_truth", {})
    discrepancies = []

    for field, document_types in CROSS_DOCUMENT_FIELDS.items():

        observed_values = {}

        for document_type in document_types:
            value = document_truth.get(
                document_type, {}
            ).get(field)

            if value is not None:
                observed_values[document_type] = value

        if len(observed_values) < 2:
            continue

        normalized_values = {
            normalize_text(value)
            for value in observed_values.values()
        }

        if len(normalized_values) > 1:
            discrepancies.append({
                "field": field,
                "document_values": observed_values,
                "type": "cross_document_mismatch",
            })

    return discrepancies


# ---------------------------------------------------------
# INJECTED ISSUE VALIDATION
# ---------------------------------------------------------

def validate_injected_issues(candidate: dict) -> dict:

    injected_issues = candidate.get("injected_issues", [])
    document_truth = candidate.get("document_truth", {})

    checks = []

    for issue in injected_issues:

        issue_type = issue.get("type")
        field = issue.get("field")
        expected = issue.get("expected")
        observed = issue.get("observed")

        document_type = ISSUE_TYPE_TO_DOCUMENT.get(issue_type)

        actual_document_value = (
            document_truth.get(document_type, {}).get(field)
            if document_type
            else None
        )

        metadata_consistent = (
            normalize_text(actual_document_value)
            == normalize_text(observed)
            and normalize_text(expected)
            != normalize_text(observed)
        )

        checks.append({
            "issue_type": issue_type,
            "field": field,
            "document": document_type,
            "expected": expected,
            "observed": observed,
            "actual_document_truth": actual_document_value,
            "metadata_consistent": metadata_consistent,
        })

    return {
        "injected_issue_count": len(injected_issues),
        "validated_issue_count": sum(
            check["metadata_consistent"] for check in checks
        ),
        "checks": checks,
    }


# ---------------------------------------------------------
# CANDIDATE-LEVEL VALIDATION
# ---------------------------------------------------------

def validate_candidate(candidate: dict) -> dict:

    candidate_id = candidate.get("candidate_id", "UNKNOWN")

    document_results = {}

    for document_type in DOCUMENT_TYPES:
        document_results[document_type] = validate_document(
            candidate,
            document_type,
        )

    cross_document_issues = validate_cross_document_consistency(
        candidate
    )

    injected_issue_results = validate_injected_issues(candidate)

    expected_status = candidate.get("expected_status")

    detected_issue_count = len(cross_document_issues)

    # A discrepancy should be present if the synthetic dataset
    # intentionally injected one.
    expected_has_issue = len(
        candidate.get("injected_issues", [])
    ) > 0

    detected_has_issue = detected_issue_count > 0

    status_consistent = (
        expected_has_issue == detected_has_issue
    )

    all_documents_present = all(
        result["exists"]
        for result in document_results.values()
    )

    all_documents_readable = all(
        result["readable"]
        for result in document_results.values()
    )

    all_document_fields_match = all(
        result.get("field_match_rate", 0) == 1.0
        for result in document_results.values()
        if result["readable"]
    ) and all_documents_readable

    all_issue_metadata_valid = (
        injected_issue_results["validated_issue_count"]
        == injected_issue_results["injected_issue_count"]
    )

    candidate_passed = all([
        all_documents_present,
        all_documents_readable,
        all_document_fields_match,
        all_issue_metadata_valid,
        status_consistent,
    ])

    return {
        "candidate_id": candidate_id,
        "expected_status": expected_status,
        "all_documents_present": all_documents_present,
        "all_documents_readable": all_documents_readable,
        "all_document_fields_match": all_document_fields_match,
        "cross_document_issues": cross_document_issues,
        "injected_issue_validation": injected_issue_results,
        "detected_issue_count": detected_issue_count,
        "status_consistent": status_consistent,
        "documents": document_results,
        "passed": candidate_passed,
    }


# ---------------------------------------------------------
# DATASET-LEVEL VALIDATION
# ---------------------------------------------------------

def run_dataset_validation() -> dict:

    candidates = load_ground_truth()

    candidate_results = [
        validate_candidate(candidate)
        for candidate in candidates
    ]

    total_candidates = len(candidate_results)

    passed_candidates = sum(
        result["passed"] for result in candidate_results
    )

    failed_candidates = total_candidates - passed_candidates

    total_documents = total_candidates * len(DOCUMENT_TYPES)

    present_documents = sum(
        result["exists"]
        for candidate in candidate_results
        for result in candidate["documents"].values()
    )

    readable_documents = sum(
        result["readable"]
        for candidate in candidate_results
        for result in candidate["documents"].values()
    )

    injected_issues = sum(
        result["injected_issue_validation"]["injected_issue_count"]
        for result in candidate_results
    )

    validated_injected_issues = sum(
        result["injected_issue_validation"]["validated_issue_count"]
        for result in candidate_results
    )

    report = {
        "project": "HireVerify AI",
        "validation_type": "Synthetic Dataset Quality Validation",
        "total_candidates": total_candidates,
        "passed_candidates": passed_candidates,
        "failed_candidates": failed_candidates,
        "total_expected_documents": total_documents,
        "present_documents": present_documents,
        "readable_documents": readable_documents,
        "missing_documents": total_documents - present_documents,
        "unreadable_documents": present_documents - readable_documents,
        "total_injected_issues": injected_issues,
        "validated_injected_issues": validated_injected_issues,
        "candidate_pass_rate": round(
            passed_candidates / total_candidates, 4
        ) if total_candidates else 0.0,
        "document_readability_rate": round(
            readable_documents / total_documents, 4
        ) if total_documents else 0.0,
        "candidate_results": candidate_results,
    }

    return report


# ---------------------------------------------------------
# REPORT EXPORT
# ---------------------------------------------------------

def save_reports(report: dict) -> None:

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = REPORT_DIR / "dataset_quality_report.json"
    csv_path = REPORT_DIR / "dataset_quality_report.csv"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "candidate_id",
            "expected_status",
            "documents_present",
            "documents_readable",
            "document_fields_match",
            "detected_issue_count",
            "status_consistent",
            "passed",
        ])

        for candidate in report["candidate_results"]:

            writer.writerow([
                candidate["candidate_id"],
                candidate["expected_status"],
                candidate["all_documents_present"],
                candidate["all_documents_readable"],
                candidate["all_document_fields_match"],
                candidate["detected_issue_count"],
                candidate["status_consistent"],
                candidate["passed"],
            ])

    print("\nReports saved:")
    print(f"JSON: {json_path}")
    print(f"CSV : {csv_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("HIREVERIFY AI - DATASET QUALITY VALIDATOR")
    print("=" * 60)

    report = run_dataset_validation()

    print("\nDATASET SUMMARY")
    print("-" * 40)

    print(f"Total candidates       : {report['total_candidates']}")
    print(f"Passed candidates      : {report['passed_candidates']}")
    print(f"Failed candidates      : {report['failed_candidates']}")

    print(
        f"Documents present     : "
        f"{report['present_documents']}/"
        f"{report['total_expected_documents']}"
    )

    print(
        f"Documents readable    : "
        f"{report['readable_documents']}/"
        f"{report['total_expected_documents']}"
    )

    print(f"Missing documents      : {report['missing_documents']}")
    print(f"Unreadable documents   : {report['unreadable_documents']}")

    print(
        f"Injected issues       : "
        f"{report['total_injected_issues']}"
    )

    print(
        f"Validated issue metadata: "
        f"{report['validated_injected_issues']}"
    )

    print(
        f"Candidate pass rate   : "
        f"{report['candidate_pass_rate'] * 100:.2f}%"
    )

    print(
        f"Document readability  : "
        f"{report['document_readability_rate'] * 100:.2f}%"
    )

    print("\nFAILED CANDIDATES")
    print("-" * 40)

    failed = [
        candidate
        for candidate in report["candidate_results"]
        if not candidate["passed"]
    ]

    if not failed:
        print("No failed candidates.")
    else:
        for candidate in failed:
            print(
                f"\n{candidate['candidate_id']} "
                f"| Expected: {candidate['expected_status']}"
            )

            for document_type, document in candidate["documents"].items():
                if document["errors"]:
                    print(f"  {document_type}: {document['errors']}")

            if candidate["cross_document_issues"]:
                print(
                    "  Cross-document issues:",
                    candidate["cross_document_issues"],
                )

            if not candidate["status_consistent"]:
                print("  Expected and detected issue status do not match.")

    save_reports(report)

    print("\nValidation completed.")
