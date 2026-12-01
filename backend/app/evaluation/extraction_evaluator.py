
import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]

GROUND_TRUTH_PATH = (
    PROJECT_ROOT
    / "data"
    / "ground_truth"
    / "candidate_ground_truth.json"
)

EXTRACTION_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "extraction"
)

REPORT_DIR = PROJECT_ROOT / "reports"


# ---------------------------------------------------------
# FIELD MAPPINGS
# ---------------------------------------------------------

FIELD_MAPPINGS = {
    "resume": {
        "name": ("candidate_name",),
        "email": ("email",),
        "degree": ("education", 0, "degree"),
        "institution": ("education", 0, "institution"),
        "graduation_year": ("education", 0, "graduation_year"),
        "cgpa": ("education", 0, "cgpa"),
        "skills": ("skills",),
        "projects": ("projects", "titles"),
    },

    "transcript": {
        "name": ("candidate_name",),
        "degree": ("degree",),
        "institution": ("institution",),
        "graduation_year": ("graduation_year",),
        "cgpa": ("cgpa",),
    },

    "certificate": {
        "name": ("candidate_name",),
        "degree": ("degree",),
        "institution": ("institution",),
        "graduation_year": ("graduation_year",),
    },
}


# ---------------------------------------------------------
# EVALUATOR
# ---------------------------------------------------------

class ExtractionEvaluator:
    """Compare extracted document fields with ground truth."""

    def __init__(self):
        self.results = []

    @staticmethod
    def normalize_string(value):
        """Normalize strings for case-insensitive comparison."""

        if value is None:
            return None

        return re.sub(
            r"\s+",
            " ",
            str(value).strip().casefold(),
        )

    @staticmethod
    def get_nested_value(data, path):
        """Retrieve a nested value using a field path."""

        current = data

        for key in path:
            if isinstance(current, list):
                if not isinstance(key, int) or key >= len(current):
                    return None
                current = current[key]

            elif isinstance(current, dict):
                current = current.get(key)

            else:
                return None

            if current is None:
                return None

        return current

    def get_extracted_value(self, data, path):
        """Handle ordinary fields and nested list fields."""

        if path == ("projects", "titles"):
            projects = data.get("projects")

            if not isinstance(projects, list):
                return None

            return [
                project.get("title")
                for project in projects
                if isinstance(project, dict)
                and project.get("title")
            ]

        return self.get_nested_value(data, path)

    def values_match(self, expected, actual):
        """Compare extracted values with expected values."""

        if expected is None:
            return actual is None

        if isinstance(expected, list):
            if not isinstance(actual, list):
                return False

            expected_values = {
                self.normalize_string(value)
                for value in expected
                if value is not None
            }

            actual_values = {
                self.normalize_string(value)
                for value in actual
                if value is not None
            }

            return expected_values == actual_values

        if isinstance(expected, (int, float)):
            if isinstance(actual, bool) or not isinstance(
                actual, (int, float)
            ):
                return False

            return abs(float(expected) - float(actual)) <= 0.01

        return (
            self.normalize_string(expected)
            == self.normalize_string(actual)
        )

    def evaluate_document(
        self,
        candidate_id,
        document_type,
        document_truth,
    ):
        """Evaluate all configured fields for one document."""

        output_path = (
            EXTRACTION_DIR
            / document_type
            / f"{candidate_id}_{document_type}_structured.json"
        )

        extracted_data = {}

        file_exists = output_path.exists()

        if file_exists:
            try:
                with open(
                    output_path,
                    "r",
                    encoding="utf-8",
                ) as file:
                    output = json.load(file)

                extracted_data = output.get("data", {})

            except (OSError, json.JSONDecodeError):
                file_exists = False

        for field, path in FIELD_MAPPINGS[document_type].items():

            expected = document_truth.get(field)

            actual = (
                self.get_extracted_value(extracted_data, path)
                if file_exists
                else None
            )

            if not file_exists:
                status = "MISSING_FILE"

            elif actual is None:
                status = "MISSING_FIELD"

            elif self.values_match(expected, actual):
                status = "CORRECT"

            else:
                status = "INCORRECT"

            self.results.append({
                "candidate_id": candidate_id,
                "document_type": document_type,
                "field": field,
                "expected": json.dumps(
                    expected,
                    ensure_ascii=False,
                ),
                "actual": json.dumps(
                    actual,
                    ensure_ascii=False,
                ),
                "status": status,
            })

    def run(self):
        """Evaluate all candidate documents."""

        with open(
            GROUND_TRUTH_PATH,
            "r",
            encoding="utf-8",
        ) as file:
            candidates = json.load(file)

        print("=" * 65)
        print("HIREVERIFY AI - EXTRACTION ACCURACY EVALUATION")
        print("=" * 65)

        print("Candidates:", len(candidates))

        for candidate in candidates:
            candidate_id = candidate["candidate_id"]
            document_truth = candidate["document_truth"]

            for document_type in FIELD_MAPPINGS:

                self.evaluate_document(
                    candidate_id=candidate_id,
                    document_type=document_type,
                    document_truth=document_truth.get(
                        document_type, {}
                    ),
                )

        self.save_reports(candidates)

    def save_reports(self, candidates):
        """Generate evaluation metrics and reports."""

        total = len(self.results)

        correct = sum(
            result["status"] == "CORRECT"
            for result in self.results
        )

        incorrect = sum(
            result["status"] == "INCORRECT"
            for result in self.results
        )

        missing = sum(
            result["status"] in (
                "MISSING_FILE",
                "MISSING_FIELD",
            )
            for result in self.results
        )

        accuracy = (
            correct / total * 100
            if total
            else 0
        )

        type_metrics = {}

        for document_type in FIELD_MAPPINGS:

            records = [
                result
                for result in self.results
                if result["document_type"] == document_type
            ]

            type_correct = sum(
                result["status"] == "CORRECT"
                for result in records
            )

            type_metrics[document_type] = {
                "total_fields": len(records),
                "correct": type_correct,
                "incorrect": sum(
                    result["status"] == "INCORRECT"
                    for result in records
                ),
                "missing": sum(
                    result["status"] in (
                        "MISSING_FILE",
                        "MISSING_FIELD",
                    )
                    for result in records
                ),
                "accuracy": round(
                    type_correct / max(len(records), 1) * 100,
                    2,
                ),
            }

        field_metrics = {}

        for field in sorted({
            result["field"]
            for result in self.results
        }):

            records = [
                result
                for result in self.results
                if result["field"] == field
            ]

            field_correct = sum(
                result["status"] == "CORRECT"
                for result in records
            )

            field_metrics[field] = {
                "total": len(records),
                "correct": field_correct,
                "incorrect": sum(
                    result["status"] == "INCORRECT"
                    for result in records
                ),
                "missing": sum(
                    result["status"] in (
                        "MISSING_FILE",
                        "MISSING_FIELD",
                    )
                    for result in records
                ),
                "accuracy": round(
                    field_correct / max(len(records), 1) * 100,
                    2,
                ),
            }

        summary = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "candidates_evaluated": len(candidates),
            "documents_expected": len(candidates) * 3,
            "total_fields_evaluated": total,
            "correct_fields": correct,
            "incorrect_fields": incorrect,
            "missing_fields": missing,
            "overall_field_accuracy": round(accuracy, 2),
            "document_type_metrics": type_metrics,
            "field_metrics": field_metrics,
            "results": self.results,
        }

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_path = (
            REPORT_DIR / "extraction_accuracy_report.json"
        )

        csv_path = (
            REPORT_DIR / "extraction_accuracy_report.csv"
        )

        with open(
            json_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False,
            )

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "candidate_id",
                    "document_type",
                    "field",
                    "expected",
                    "actual",
                    "status",
                ],
            )

            writer.writeheader()
            writer.writerows(self.results)

        # -------------------------------------------------
        # PRINT SUMMARY
        # -------------------------------------------------

        print("\nOVERALL RESULTS")
        print("-" * 50)

        print("Fields evaluated :", total)
        print("Correct fields   :", correct)
        print("Incorrect fields :", incorrect)
        print("Missing fields   :", missing)
        print("Field accuracy   :", f"{accuracy:.2f}%")

        print("\nDOCUMENT TYPE METRICS")
        print("-" * 50)

        for document_type, metrics in type_metrics.items():

            print(
                f"{document_type.upper():12} | "
                f"Accuracy: {metrics['accuracy']:.2f}% | "
                f"Correct: {metrics['correct']} | "
                f"Incorrect: {metrics['incorrect']} | "
                f"Missing: {metrics['missing']}"
            )

        print("\nFIELD METRICS")
        print("-" * 50)

        for field, metrics in field_metrics.items():

            print(
                f"{field:18} | "
                f"Accuracy: {metrics['accuracy']:.2f}%"
            )

        print("\nREPORTS")
        print("-" * 50)
        print("JSON:", json_path)
        print("CSV :", csv_path)

        print("\nEvaluation completed.")


if __name__ == "__main__":
    evaluator = ExtractionEvaluator()
    evaluator.run()
