
import csv
import json

from pathlib import Path
from datetime import datetime, timezone

from backend.app.extraction import evidence_generator as generator_module
from backend.app.extraction.evidence_generator import EvidenceGenerator
from backend.app.extraction.evidence_schemas import DocumentEvidenceReport
from backend.app.validation.source_tracker import SourceTracker


DOCUMENT_TYPES = ("resume", "transcript", "certificate")

PROJECT_ROOT = generator_module.PROJECT_ROOT

EXTRACTION_DIR = generator_module.EXTRACTION_DIR
INGESTION_DIR = generator_module.INGESTION_DIR
EVIDENCE_DIR = generator_module.EVIDENCE_DIR

REPORT_DIR = PROJECT_ROOT / "reports"


class EvidenceReportValidator:

    def __init__(self):
        self.source_tracker = SourceTracker()

    def validate_document(self, candidate_id, document_type):

        result = {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "status": "VALID",
            "total_fields": 0,
            "evidence_references": 0,
            "issues": [],
        }

        extraction_path = (
            EXTRACTION_DIR
            / document_type
            / f"{candidate_id}_{document_type}_structured.json"
        )

        ingestion_path = (
            INGESTION_DIR
            / document_type
            / f"{candidate_id}_{document_type}.json"
        )

        evidence_path = (
            EVIDENCE_DIR
            / document_type
            / f"{candidate_id}_{document_type}_evidence.json"
        )

        try:
            for path in (
                extraction_path,
                ingestion_path,
                evidence_path,
            ):
                if not path.exists():
                    raise FileNotFoundError(
                        f"Required file missing: {path}"
                    )

            extraction_data = json.loads(
                extraction_path.read_text(encoding="utf-8")
            )

            extracted_fields = extraction_data.get("data")

            if not isinstance(extracted_fields, dict):
                raise ValueError(
                    "Extraction data must be a dictionary."
                )

            expected_fields = len(
                EvidenceGenerator.flatten_fields(extracted_fields)
            )

            source = self.source_tracker.load_source(
                ingestion_path
            )

            report = DocumentEvidenceReport.model_validate_json(
                evidence_path.read_text(encoding="utf-8")
            )

            if report.candidate_id != candidate_id:
                result["issues"].append(
                    "Candidate ID mismatch."
                )

            if report.document_type != document_type:
                result["issues"].append(
                    "Document type mismatch."
                )

            if report.source_file != source.file_name:
                result["issues"].append(
                    "Source filename mismatch."
                )

            if report.page_count != source.page_count:
                result["issues"].append(
                    "Page count mismatch."
                )

            if report.summary.total_fields != expected_fields:
                result["issues"].append(
                    f"Field count mismatch: expected {expected_fields}, "
                    f"got {report.summary.total_fields}."
                )

            if len(report.records) != expected_fields:
                result["issues"].append(
                    "Evidence record count does not match extraction."
                )

            pages = {
                page.page_number: page.text
                for page in source.pages
            }

            reference_count = 0

            for record in report.records:

                for reference in record.evidence:

                    reference_count += 1

                    if reference.source_file != source.file_name:
                        result["issues"].append(
                            f"{record.field_name}: incorrect source filename."
                        )

                    if reference.document_type != document_type:
                        result["issues"].append(
                            f"{record.field_name}: incorrect reference document type."
                        )

                    page_text = pages.get(reference.page_number)

                    if page_text is None:
                        result["issues"].append(
                            f"{record.field_name}: invalid page "
                            f"{reference.page_number}."
                        )
                        continue

                    if reference.start_char is not None:

                        actual_text = page_text[
                            reference.start_char:reference.end_char
                        ]

                        if actual_text != reference.source_text:
                            result["issues"].append(
                                f"{record.field_name}: source text and "
                                "character offsets do not match."
                            )

            result["total_fields"] = report.summary.total_fields
            result["evidence_references"] = reference_count

            if result["issues"]:
                result["status"] = "INVALID"

        except Exception as exc:

            result["status"] = "INVALID"

            result["issues"].append(
                f"{type(exc).__name__}: {exc}"
            )

        return result

    def discover_documents(self):

        tasks = []

        for document_type in DOCUMENT_TYPES:

            folder = EXTRACTION_DIR / document_type

            if not folder.exists():
                continue

            suffix = f"_{document_type}_structured.json"

            for path in sorted(folder.glob(f"*{suffix}")):

                candidate_id = path.name[:-len(suffix)]

                if candidate_id:
                    tasks.append((candidate_id, document_type))

        return tasks

    @staticmethod
    def build_summary(results):

        summary = {
            "total_documents": len(results),
            "valid": 0,
            "invalid": 0,
            "total_fields": 0,
            "evidence_references": 0,
            "by_document_type": {},
        }

        for document_type in DOCUMENT_TYPES:

            matching = [
                item for item in results
                if item["document_type"] == document_type
            ]

            summary["by_document_type"][document_type] = {
                "total": len(matching),
                "valid": sum(
                    item["status"] == "VALID"
                    for item in matching
                ),
                "invalid": sum(
                    item["status"] == "INVALID"
                    for item in matching
                ),
            }

        for item in results:

            summary[
                "valid" if item["status"] == "VALID" else "invalid"
            ] += 1

            summary["total_fields"] += item["total_fields"]
            summary["evidence_references"] += (
                item["evidence_references"]
            )

        return summary

    def run(self):

        started_at = datetime.now(
            timezone.utc
        ).isoformat()

        tasks = self.discover_documents()

        print("\nStarting evidence report validation...")
        print(f"Documents discovered: {len(tasks)}")
        print("-" * 60)

        results = []

        for index, (candidate_id, document_type) in enumerate(
            tasks,
            start=1,
        ):

            result = self.validate_document(
                candidate_id,
                document_type,
            )

            results.append(result)

            print(
                f"[{index}/{len(tasks)}] "
                f"{candidate_id} | {document_type} | "
                f"{result['status']}"
            )

            for issue in result["issues"]:
                print(f"    ISSUE: {issue}")

        finished_at = datetime.now(
            timezone.utc
        ).isoformat()

        summary = self.build_summary(results)

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_path = (
            REPORT_DIR / "evidence_report_validation.json"
        )

        csv_path = (
            REPORT_DIR / "evidence_report_validation.csv"
        )

        report = {
            "started_at": started_at,
            "finished_at": finished_at,
            "summary": summary,
            "results": results,
        }

        json_path.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "candidate_id",
                    "document_type",
                    "status",
                    "total_fields",
                    "evidence_references",
                    "issues",
                ],
            )

            writer.writeheader()

            for item in results:

                row = item.copy()
                row["issues"] = " | ".join(item["issues"])

                writer.writerow(row)

        print("\n" + "=" * 60)
        print("EVIDENCE REPORT VALIDATION SUMMARY")
        print("=" * 60)

        print(f"Total documents : {summary['total_documents']}")
        print(f"Valid           : {summary['valid']}")
        print(f"Invalid         : {summary['invalid']}")
        print(f"Total fields    : {summary['total_fields']}")
        print(f"Evidence refs   : {summary['evidence_references']}")

        print("\nReports saved:")
        print(json_path)
        print(csv_path)

        return report


def main():
    validator = EvidenceReportValidator()
    validator.run()


if __name__ == "__main__":
    main()
