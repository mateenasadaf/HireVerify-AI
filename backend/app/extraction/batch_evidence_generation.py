
import argparse
import csv
import json

from datetime import datetime, timezone
from pathlib import Path

from backend.app.extraction import evidence_generator as generator_module
from backend.app.extraction.evidence_generator import EvidenceGenerator


DOCUMENT_TYPES = ("resume", "transcript", "certificate")

REPORT_DIR = generator_module.PROJECT_ROOT / "reports"


class BatchEvidenceGenerator:
    """
    Generates evidence reports for multiple candidates and
    document types using the existing EvidenceGenerator.

    Features:
    - Discovers structured extraction files.
    - Supports candidate and document-type filtering.
    - Skips existing reports unless overwrite is enabled.
    - Continues processing after individual failures.
    - Generates JSON and CSV batch reports.
    """

    def __init__(
        self,
        generator=None,
        extraction_dir=None,
        evidence_dir=None,
        report_dir=None,
    ):
        self.generator = generator or EvidenceGenerator()

        self.extraction_dir = (
            Path(extraction_dir)
            if extraction_dir is not None
            else generator_module.EXTRACTION_DIR
        )

        self.evidence_dir = (
            Path(evidence_dir)
            if evidence_dir is not None
            else generator_module.EVIDENCE_DIR
        )

        self.report_dir = (
            Path(report_dir)
            if report_dir is not None
            else REPORT_DIR
        )

    @staticmethod
    def get_output_path(
        evidence_dir: Path,
        candidate_id: str,
        document_type: str,
    ) -> Path:

        return (
            evidence_dir
            / document_type
            / f"{candidate_id}_{document_type}_evidence.json"
        )

    def discover_tasks(
        self,
        document_types=None,
        candidate_ids=None,
    ):
        """
        Discover documents from structured extraction files.

        If candidate_ids are supplied, create a task for every
        requested candidate/document-type combination. Missing
        inputs will then be recorded as failures.
        """

        document_types = document_types or list(DOCUMENT_TYPES)

        if candidate_ids:
            return [
                (candidate_id, document_type)
                for candidate_id in sorted(set(candidate_ids))
                for document_type in document_types
            ]

        tasks = []

        for document_type in document_types:

            extraction_folder = (
                self.extraction_dir / document_type
            )

            if not extraction_folder.exists():
                continue

            suffix = f"_{document_type}_structured.json"

            for file_path in sorted(
                extraction_folder.glob(f"*{suffix}")
            ):

                candidate_id = file_path.name[:-len(suffix)]

                if candidate_id:
                    tasks.append(
                        (candidate_id, document_type)
                    )

        return tasks

    def process_document(
        self,
        candidate_id: str,
        document_type: str,
        overwrite: bool = False,
    ):
        """
        Process one candidate document and return its result.
        """

        output_path = self.get_output_path(
            self.evidence_dir,
            candidate_id,
            document_type,
        )

        result = {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "status": None,
            "total_fields": 0,
            "found": 0,
            "not_found": 0,
            "ambiguous": 0,
            "partial": 0,
            "output_path": str(output_path),
            "error": None,
        }

        # Preserve existing evidence by default.
        if output_path.exists() and not overwrite:

            result["status"] = "SKIPPED"

            return result

        try:

            report = self.generator.generate(
                candidate_id=candidate_id,
                document_type=document_type,
                overwrite=overwrite,
            )

            result.update({
                "status": "GENERATED",
                "total_fields": report.summary.total_fields,
                "found": report.summary.found,
                "not_found": report.summary.not_found,
                "ambiguous": report.summary.ambiguous,
                "partial": report.summary.partial,
            })

        except Exception as exc:

            result["status"] = "FAILED"

            result["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        return result

    @staticmethod
    def build_summary(results):
        """
        Aggregate batch results and evidence statistics.
        """

        summary = {
            "total_documents": len(results),
            "generated": 0,
            "skipped": 0,
            "failed": 0,
            "total_fields": 0,
            "found": 0,
            "not_found": 0,
            "ambiguous": 0,
            "partial": 0,
            "by_document_type": {},
        }

        for document_type in DOCUMENT_TYPES:

            type_results = [
                result
                for result in results
                if result["document_type"] == document_type
            ]

            summary["by_document_type"][document_type] = {
                "total": len(type_results),
                "generated": sum(
                    r["status"] == "GENERATED"
                    for r in type_results
                ),
                "skipped": sum(
                    r["status"] == "SKIPPED"
                    for r in type_results
                ),
                "failed": sum(
                    r["status"] == "FAILED"
                    for r in type_results
                ),
            }

        for result in results:

            status = result["status"].lower()

            summary[status] += 1

            if status == "generated":

                for field in (
                    "total_fields",
                    "found",
                    "not_found",
                    "ambiguous",
                    "partial",
                ):
                    summary[field] += result[field]

        return summary

    def save_reports(
        self,
        results,
        summary,
        started_at,
        finished_at,
    ):
        """
        Save batch results in JSON and CSV formats.
        """

        self.report_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_path = (
            self.report_dir
            / "batch_evidence_generation_report.json"
        )

        csv_path = (
            self.report_dir
            / "batch_evidence_generation_report.csv"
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

        fieldnames = [
            "candidate_id",
            "document_type",
            "status",
            "total_fields",
            "found",
            "not_found",
            "ambiguous",
            "partial",
            "output_path",
            "error",
        ]

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(results)

        return json_path, csv_path

    def run(
        self,
        document_types=None,
        candidate_ids=None,
        limit=None,
        overwrite=False,
    ):
        """
        Execute the complete batch workflow.
        """

        document_types = document_types or list(DOCUMENT_TYPES)

        invalid_types = (
            set(document_types) - set(DOCUMENT_TYPES)
        )

        if invalid_types:
            raise ValueError(
                f"Unsupported document types: {invalid_types}"
            )

        if limit is not None and limit < 1:
            raise ValueError("Limit must be greater than zero.")

        started_at = datetime.now(
            timezone.utc
        ).isoformat()

        tasks = self.discover_tasks(
            document_types=document_types,
            candidate_ids=candidate_ids,
        )

        if limit is not None:
            tasks = tasks[:limit]

        print("\nStarting batch evidence generation...")
        print(f"Documents discovered: {len(tasks)}")
        print(f"Overwrite enabled: {overwrite}")
        print("-" * 60)

        results = []

        for index, (candidate_id, document_type) in enumerate(
            tasks,
            start=1,
        ):

            result = self.process_document(
                candidate_id=candidate_id,
                document_type=document_type,
                overwrite=overwrite,
            )

            results.append(result)

            print(
                f"[{index}/{len(tasks)}] "
                f"{candidate_id} | {document_type} | "
                f"{result['status']}"
            )

            if result["status"] == "FAILED":
                print(f"    Error: {result['error']}")

        finished_at = datetime.now(
            timezone.utc
        ).isoformat()

        summary = self.build_summary(results)

        json_path, csv_path = self.save_reports(
            results=results,
            summary=summary,
            started_at=started_at,
            finished_at=finished_at,
        )

        print("\n" + "=" * 60)
        print("BATCH EVIDENCE GENERATION SUMMARY")
        print("=" * 60)

        print(f"Total documents : {summary['total_documents']}")
        print(f"Generated       : {summary['generated']}")
        print(f"Skipped         : {summary['skipped']}")
        print(f"Failed          : {summary['failed']}")

        print("\nEvidence field statistics:")
        print(f"Total fields    : {summary['total_fields']}")
        print(f"Found           : {summary['found']}")
        print(f"Not found       : {summary['not_found']}")
        print(f"Ambiguous       : {summary['ambiguous']}")
        print(f"Partial         : {summary['partial']}")

        print("\nReports saved:")
        print(json_path)
        print(csv_path)

        return report_result(
            summary=summary,
            results=results,
            json_path=json_path,
            csv_path=csv_path,
        )


def report_result(
    summary,
    results,
    json_path,
    csv_path,
):
    return {
        "summary": summary,
        "results": results,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
    }


def main():

    parser = argparse.ArgumentParser(
        description="Batch evidence generation for HireVerify AI."
    )

    parser.add_argument(
        "--document-types",
        nargs="+",
        choices=list(DOCUMENT_TYPES),
        default=list(DOCUMENT_TYPES),
        help="Document types to process.",
    )

    parser.add_argument(
        "--candidate-ids",
        nargs="+",
        help="Specific candidate IDs to process.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of documents to process.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate existing evidence reports.",
    )

    args = parser.parse_args()

    batch_generator = BatchEvidenceGenerator()

    batch_generator.run(
        document_types=args.document_types,
        candidate_ids=args.candidate_ids,
        limit=args.limit,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
