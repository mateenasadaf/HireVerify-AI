
import argparse
import csv
import json
import re

from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from backend.app.extraction import evidence_generator as generator_module
from backend.app.extraction.evidence_schemas import (
    DocumentEvidenceReport,
)


PROJECT_ROOT = generator_module.PROJECT_ROOT

GROUND_TRUTH_PATH = (
    PROJECT_ROOT
    / "data"
    / "ground_truth"
    / "candidate_ground_truth.json"
)

EVIDENCE_DIR = generator_module.EVIDENCE_DIR

REPORT_DIR = PROJECT_ROOT / "reports"

DOCUMENT_TYPES = ("resume", "transcript", "certificate")


class EvidenceQualityEvaluator:
    """
    Evaluates evidence reports against document-level ground truth.

    Important:
    Uses document_truth, not canonical_profile, because some
    documents intentionally contain injected discrepancies.

    Only fields explicitly represented in document_truth are
    included in accuracy calculations.
    """

    def __init__(
        self,
        ground_truth_path=None,
        evidence_dir=None,
        report_dir=None,
    ):

        self.ground_truth_path = (
            Path(ground_truth_path)
            if ground_truth_path
            else GROUND_TRUTH_PATH
        )

        self.evidence_dir = (
            Path(evidence_dir)
            if evidence_dir
            else EVIDENCE_DIR
        )

        self.report_dir = (
            Path(report_dir)
            if report_dir
            else REPORT_DIR
        )

    # ---------------------------------------------------------
    # 1. LOAD GROUND TRUTH
    # ---------------------------------------------------------

    def load_ground_truth(self):

        if not self.ground_truth_path.exists():
            raise FileNotFoundError(
                f"Ground truth file not found: "
                f"{self.ground_truth_path}"
            )

        data = json.loads(
            self.ground_truth_path.read_text(
                encoding="utf-8"
            )
        )

        if not isinstance(data, list):
            raise ValueError(
                "Ground truth must contain a list of candidates."
            )

        candidates = {}

        for candidate in data:

            candidate_id = candidate.get("candidate_id")

            if not candidate_id:
                raise ValueError(
                    "Ground truth record has no candidate_id."
                )

            if candidate_id in candidates:
                raise ValueError(
                    f"Duplicate candidate ID: {candidate_id}"
                )

            candidates[candidate_id] = candidate

        return candidates

    # ---------------------------------------------------------
    # 2. MAP GROUND TRUTH TO EXTRACTED FIELD PATHS
    # ---------------------------------------------------------

    @staticmethod
    def build_expected_fields(
        document_type,
        document_truth,
    ):
        """
        Map document_truth values to the field paths used
        by the evidence generator.

        Resume:
            candidate_name
            email
            education[0].degree
            education[0].institution
            education[0].graduation_year
            education[0].cgpa
            skills[i]
            projects[i].title

        Transcript:
            candidate_name
            degree
            institution
            graduation_year
            cgpa

        Certificate:
            candidate_name
            degree
            institution
            graduation_year
        """

        expected = {}

        if "name" in document_truth:
            expected["candidate_name"] = (
                document_truth["name"]
            )

        if "email" in document_truth:
            expected["email"] = document_truth["email"]

        core_fields = (
            "degree",
            "institution",
            "graduation_year",
            "cgpa",
        )

        for field in core_fields:

            if field not in document_truth:
                continue

            if document_type == "resume":
                field_path = f"education[0].{field}"
            else:
                field_path = field

            expected[field_path] = document_truth[field]

        if document_type == "resume":

            for index, skill in enumerate(
                document_truth.get("skills", [])
            ):

                expected[f"skills[{index}]"] = skill

            for index, project in enumerate(
                document_truth.get("projects", [])
            ):

                expected[f"projects[{index}].title"] = project

        return expected

    # ---------------------------------------------------------
    # 3. NORMALIZATION AND VALUE COMPARISON
    # ---------------------------------------------------------

    @staticmethod
    def normalize_text(value):

        return " ".join(
            str(value).strip().casefold().split()
        )

    @staticmethod
    def to_decimal(value):

        try:
            return Decimal(str(value).strip())
        except (InvalidOperation, ValueError, TypeError):
            return None

    @classmethod
    def values_equal(
        cls,
        actual,
        expected,
        field_name,
    ):

        if actual is None or expected is None:
            return actual is expected

        field_key = field_name.rsplit(".", 1)[-1]

        if field_key in {"cgpa", "graduation_year"}:

            actual_number = cls.to_decimal(actual)
            expected_number = cls.to_decimal(expected)

            if (
                actual_number is not None
                and expected_number is not None
            ):
                return actual_number == expected_number

        return (
            cls.normalize_text(actual)
            == cls.normalize_text(expected)
        )

    # ---------------------------------------------------------
    # 4. CHECK WHETHER SOURCE TEXT SUPPORTS A VALUE
    # ---------------------------------------------------------

    @classmethod
    def reference_supports_value(
        cls,
        source_text,
        expected_value,
        field_name,
    ):
        """
        Check whether the cited source line contains the
        expected ground-truth value.

        Numeric values are compared as complete numeric tokens.
        Text values use case-insensitive, word-boundary matching.
        """

        if source_text is None or expected_value is None:
            return False

        field_key = field_name.rsplit(".", 1)[-1]

        if field_key in {"cgpa", "graduation_year"}:

            expected_number = cls.to_decimal(expected_value)

            if expected_number is None:
                return False

            numeric_tokens = re.findall(
                r"(?<![\d.])-?\d+(?:\.\d+)?(?![\d.])",
                str(source_text),
            )

            for token in numeric_tokens:

                token_number = cls.to_decimal(token)

                if token_number == expected_number:
                    return True

            return False

        normalized_source = cls.normalize_text(source_text)
        normalized_expected = cls.normalize_text(
            expected_value
        )

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(normalized_expected)
            + r"(?![a-z0-9])"
        )

        return re.search(
            pattern,
            normalized_source,
        ) is not None

    # ---------------------------------------------------------
    # 5. DETERMINE EXPECTED STATUS AND REASON
    # ---------------------------------------------------------

    @staticmethod
    def expected_status_and_reason(
        extracted_value,
        value_correct,
    ):

        if extracted_value is None or extracted_value == []:

            return (
                "NOT_FOUND",
                "VALUE_NOT_PROVIDED",
            )

        if value_correct:

            return (
                "FOUND",
                "VALUE_VERIFIED",
            )

        return (
            "NOT_FOUND",
            "SOURCE_EVIDENCE_NOT_FOUND",
        )

    # ---------------------------------------------------------
    # 6. EVALUATE ONE FIELD
    # ---------------------------------------------------------

    def evaluate_field(
        self,
        candidate_id,
        document_type,
        field_name,
        expected_value,
        record,
    ):

        if record is None:

            return {
                "candidate_id": candidate_id,
                "document_type": document_type,
                "field_name": field_name,
                "expected_value": expected_value,
                "extracted_value": None,
                "value_correct": False,
                "expected_status": "FOUND",
                "actual_status": "MISSING_RECORD",
                "status_correct": False,
                "expected_reason": "VALUE_VERIFIED",
                "actual_reason": None,
                "reason_correct": False,
                "reference_count": 0,
                "supporting_reference_count": 0,
                "reference_support": False,
                "true_positive_found": False,
                "issues": "Evidence record missing",
            }

        extracted_value = record.value

        value_correct = self.values_equal(
            extracted_value,
            expected_value,
            field_name,
        )

        expected_status, expected_reason = (
            self.expected_status_and_reason(
                extracted_value,
                value_correct,
            )
        )

        actual_status = record.status.value
        actual_reason = (
            record.reason.value
            if record.reason is not None
            else None
        )

        references = record.evidence

        supporting_references = [
            reference
            for reference in references
            if self.reference_supports_value(
                reference.source_text,
                expected_value,
                field_name,
            )
        ]

        reference_support = bool(supporting_references)

        status_correct = (
            actual_status == expected_status
        )

        reason_correct = (
            actual_reason == expected_reason
        )

        true_positive_found = (
            actual_status == "FOUND"
            and value_correct
            and reference_support
        )

        issues = []

        if not value_correct:
            issues.append("Extracted value differs from ground truth")

        if not status_correct:
            issues.append("Evidence status is incorrect")

        if not reason_correct:
            issues.append("Evidence reason is incorrect")

        if actual_status == "FOUND" and not reference_support:
            issues.append("FOUND evidence does not support ground truth")

        return {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "field_name": field_name,
            "expected_value": expected_value,
            "extracted_value": extracted_value,
            "value_correct": value_correct,
            "expected_status": expected_status,
            "actual_status": actual_status,
            "status_correct": status_correct,
            "expected_reason": expected_reason,
            "actual_reason": actual_reason,
            "reason_correct": reason_correct,
            "reference_count": len(references),
            "supporting_reference_count": len(
                supporting_references
            ),
            "reference_support": reference_support,
            "true_positive_found": true_positive_found,
            "issues": " | ".join(issues),
        }

    # ---------------------------------------------------------
    # 7. EVALUATE ONE DOCUMENT
    # ---------------------------------------------------------

    def evaluate_document(
        self,
        candidate_id,
        document_type,
        candidate_ground_truth,
    ):

        document_truth = candidate_ground_truth[
            "document_truth"
        ][document_type]

        expected_fields = self.build_expected_fields(
            document_type,
            document_truth,
        )

        evidence_path = (
            self.evidence_dir
            / document_type
            / f"{candidate_id}_{document_type}_evidence.json"
        )

        document_result = {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "evaluation_status": "EVALUATED",
            "ground_truth_fields": len(expected_fields),
            "evaluated_fields": 0,
            "value_correct": 0,
            "status_correct": 0,
            "reason_correct": 0,
            "found": 0,
            "not_found": 0,
            "ambiguous": 0,
            "partial": 0,
            "evidence_references": 0,
            "supporting_references": 0,
            "out_of_scope_records": 0,
            "error": None,
        }

        field_results = []

        try:

            if not evidence_path.exists():
                raise FileNotFoundError(
                    f"Evidence report missing: {evidence_path}"
                )

            report = DocumentEvidenceReport.model_validate_json(
                evidence_path.read_text(encoding="utf-8")
            )

            if report.candidate_id != candidate_id:
                raise ValueError(
                    "Candidate ID does not match evidence report."
                )

            if report.document_type != document_type:
                raise ValueError(
                    "Document type does not match evidence report."
                )

            record_map = {}

            for record in report.records:

                record_map.setdefault(
                    record.field_name,
                    [],
                ).append(record)

            document_result["out_of_scope_records"] = sum(
                field_name not in expected_fields
                for field_name in record_map
            )

            for field_name, expected_value in expected_fields.items():

                matching_records = record_map.get(
                    field_name,
                    [],
                )

                if not matching_records:

                    field_result = self.evaluate_field(
                        candidate_id,
                        document_type,
                        field_name,
                        expected_value,
                        None,
                    )

                else:

                    record = matching_records[0]

                    field_result = self.evaluate_field(
                        candidate_id,
                        document_type,
                        field_name,
                        expected_value,
                        record,
                    )

                    if len(matching_records) > 1:
                        field_result["issues"] += (
                            " | Duplicate evidence records"
                        )

                field_results.append(field_result)

            document_result["evaluated_fields"] = len(
                field_results
            )

            document_result["value_correct"] = sum(
                item["value_correct"]
                for item in field_results
            )

            document_result["status_correct"] = sum(
                item["status_correct"]
                for item in field_results
            )

            document_result["reason_correct"] = sum(
                item["reason_correct"]
                for item in field_results
            )

            for item in field_results:

                status = item["actual_status"].lower()

                if status in {
                    "found",
                    "not_found",
                    "ambiguous",
                    "partial",
                }:
                    document_result[status] += 1

                document_result["evidence_references"] += (
                    item["reference_count"]
                )

                document_result["supporting_references"] += (
                    item["supporting_reference_count"]
                )

        except Exception as exc:

            document_result["evaluation_status"] = "ERROR"

            document_result["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

            # Preserve the expected field count in the evaluation.
            # Every expected field is treated as missing when the
            # evidence report cannot be evaluated.
            if not field_results:

                for field_name, expected_value in expected_fields.items():

                    field_results.append(
                        self.evaluate_field(
                            candidate_id,
                            document_type,
                            field_name,
                            expected_value,
                            None,
                        )
                    )

                document_result["evaluated_fields"] = len(
                    field_results
                )

        return document_result, field_results

    # ---------------------------------------------------------
    # 8. AGGREGATE METRICS
    # ---------------------------------------------------------

    @staticmethod
    def percentage(numerator, denominator):

        if denominator == 0:
            return None

        return round(
            numerator / denominator * 100,
            2,
        )

    @classmethod
    def calculate_metrics(
        cls,
        documents,
        fields,
    ):

        total_fields = len(fields)

        found_fields = [
            item
            for item in fields
            if item["actual_status"] == "FOUND"
        ]

        true_positive_fields = [
            item
            for item in fields
            if item["true_positive_found"]
        ]

        total_references = sum(
            item["reference_count"]
            for item in fields
        )

        supporting_references = sum(
            item["supporting_reference_count"]
            for item in fields
        )

        reason_evaluated = sum(
            item["actual_reason"] is not None
            for item in fields
        )

        missing_value_fields = [
            item
            for item in fields
            if item["extracted_value"] is None
            or item["extracted_value"] == []
        ]

        missing_reason_correct = sum(
            item["actual_reason"] == "VALUE_NOT_PROVIDED"
            for item in missing_value_fields
            if item["actual_reason"] is not None
        )

        status_confusion = Counter(
            (
                item["expected_status"],
                item["actual_status"],
            )
            for item in fields
        )

        return {
            "documents_total": len(documents),
            "documents_evaluated": sum(
                item["evaluation_status"] == "EVALUATED"
                for item in documents
            ),
            "documents_with_errors": sum(
                item["evaluation_status"] == "ERROR"
                for item in documents
            ),
            "ground_truth_fields": total_fields,
            "value_correct": sum(
                item["value_correct"]
                for item in fields
            ),
            "value_accuracy_percent": cls.percentage(
                sum(item["value_correct"] for item in fields),
                total_fields,
            ),
            "status_correct": sum(
                item["status_correct"]
                for item in fields
            ),
            "status_accuracy_percent": cls.percentage(
                sum(item["status_correct"] for item in fields),
                total_fields,
            ),
            "reason_correct": sum(
                item["reason_correct"]
                for item in fields
            ),
            "reason_evaluated": reason_evaluated,
            "reason_accuracy_percent": cls.percentage(
                sum(item["reason_correct"] for item in fields),
                reason_evaluated,
            ),
            "found_fields": len(found_fields),
            "true_positive_found": len(true_positive_fields),
            "evidence_precision_percent": cls.percentage(
                len(true_positive_fields),
                len(found_fields),
            ),
            "evidence_coverage_percent": cls.percentage(
                len(true_positive_fields),
                total_fields,
            ),
            "total_evidence_references": total_references,
            "supporting_evidence_references": supporting_references,
            "reference_precision_percent": cls.percentage(
                supporting_references,
                total_references,
            ),
            "missing_value_fields": len(missing_value_fields),
            "missing_value_reason_correct": missing_reason_correct,
            "missing_value_reason_accuracy_percent": cls.percentage(
                missing_reason_correct,
                len([
                    item
                    for item in missing_value_fields
                    if item["actual_reason"] is not None
                ]),
            ),
            "ambiguous_fields": sum(
                item["actual_status"] == "AMBIGUOUS"
                for item in fields
            ),
            "partial_fields": sum(
                item["actual_status"] == "PARTIAL"
                for item in fields
            ),
            "status_confusion": {
                f"{expected}->{actual}": count
                for (expected, actual), count
                in status_confusion.items()
            },
        }

    # ---------------------------------------------------------
    # 9. SAVE EVALUATION REPORTS
    # ---------------------------------------------------------

    def save_reports(
        self,
        summary,
        document_results,
        field_results,
    ):

        self.report_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_path = (
            self.report_dir
            / "evidence_quality_report.json"
        )

        document_csv_path = (
            self.report_dir
            / "evidence_quality_document_report.csv"
        )

        field_csv_path = (
            self.report_dir
            / "evidence_quality_field_report.csv"
        )

        report = {
            "summary": summary,
            "document_results": document_results,
            "field_results": field_results,
        }

        json_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        self.write_csv(
            document_csv_path,
            document_results,
        )

        self.write_csv(
            field_csv_path,
            field_results,
        )

        return json_path, document_csv_path, field_csv_path

    @staticmethod
    def write_csv(path, rows):

        if not rows:
            return

        fieldnames = list(rows[0].keys())

        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()

            for row in rows:

                clean_row = {}

                for key, value in row.items():

                    if isinstance(value, (dict, list)):
                        clean_row[key] = json.dumps(value)
                    else:
                        clean_row[key] = value

                writer.writerow(clean_row)

    # ---------------------------------------------------------
    # 10. RUN FULL EVALUATION
    # ---------------------------------------------------------

    def run(
        self,
        candidate_ids=None,
        document_types=None,
    ):

        candidates = self.load_ground_truth()

        selected_ids = (
            sorted(set(candidate_ids))
            if candidate_ids
            else sorted(candidates)
        )

        document_types = (
            document_types
            if document_types
            else list(DOCUMENT_TYPES)
        )

        invalid_types = (
            set(document_types) - set(DOCUMENT_TYPES)
        )

        if invalid_types:
            raise ValueError(
                f"Unsupported document types: {invalid_types}"
            )

        documents = []
        all_fields = []

        total_tasks = (
            len(selected_ids) * len(document_types)
        )

        print("\nStarting evidence quality evaluation...")
        print(f"Candidates: {len(selected_ids)}")
        print(f"Document types: {', '.join(document_types)}")
        print(f"Documents expected: {total_tasks}")
        print("-" * 60)

        for index, candidate_id in enumerate(
            selected_ids,
            start=1,
        ):

            if candidate_id not in candidates:
                print(
                    f"[{index}] {candidate_id} | "
                    "GROUND TRUTH NOT FOUND"
                )
                continue

            for document_type in document_types:

                document_result, field_results = (
                    self.evaluate_document(
                        candidate_id,
                        document_type,
                        candidates[candidate_id],
                    )
                )

                documents.append(document_result)
                all_fields.extend(field_results)

                print(
                    f"[{len(documents)}/{total_tasks}] "
                    f"{candidate_id} | {document_type} | "
                    f"{document_result['evaluation_status']} | "
                    f"Fields: {document_result['value_correct']}/"
                    f"{document_result['ground_truth_fields']}"
                )

                if document_result["error"]:
                    print(
                        f"    ERROR: {document_result['error']}"
                    )

        summary = self.calculate_metrics(
            documents,
            all_fields,
        )

        json_path, document_csv, field_csv = (
            self.save_reports(
                summary,
                documents,
                all_fields,
            )
        )

        print("\n" + "=" * 60)
        print("EVIDENCE QUALITY EVALUATION SUMMARY")
        print("=" * 60)

        print(
            f"Documents evaluated : "
            f"{summary['documents_evaluated']}"
        )

        print(
            f"Documents with errors: "
            f"{summary['documents_with_errors']}"
        )

        print(
            f"Ground-truth fields : "
            f"{summary['ground_truth_fields']}"
        )

        print(
            f"Value accuracy      : "
            f"{summary['value_accuracy_percent']}%"
        )

        print(
            f"Status accuracy     : "
            f"{summary['status_accuracy_percent']}%"
        )

        print(
            f"Reason accuracy     : "
            f"{summary['reason_accuracy_percent']}%"
        )

        print(
            f"Evidence precision  : "
            f"{summary['evidence_precision_percent']}%"
        )

        print(
            f"Evidence coverage   : "
            f"{summary['evidence_coverage_percent']}%"
        )

        print(
            f"Reference precision : "
            f"{summary['reference_precision_percent']}%"
        )

        print(
            f"Ambiguous fields    : "
            f"{summary['ambiguous_fields']}"
        )

        print(
            f"Partial fields      : "
            f"{summary['partial_fields']}"
        )

        print("\nReports saved:")
        print(json_path)
        print(document_csv)
        print(field_csv)

        return {
            "summary": summary,
            "documents": documents,
            "fields": all_fields,
            "json_path": str(json_path),
            "document_csv_path": str(document_csv),
            "field_csv_path": str(field_csv),
        }


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate evidence quality against ground truth."
    )

    parser.add_argument(
        "--candidate-ids",
        nargs="+",
        help="Evaluate specific candidate IDs.",
    )

    parser.add_argument(
        "--document-types",
        nargs="+",
        choices=list(DOCUMENT_TYPES),
        help="Evaluate selected document types.",
    )

    args = parser.parse_args()

    evaluator = EvidenceQualityEvaluator()

    evaluator.run(
        candidate_ids=args.candidate_ids,
        document_types=args.document_types,
    )


if __name__ == "__main__":
    main()
