
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from backend.app.extraction.structured_extractor import (
    StructuredDocumentExtractor,
    INGESTION_DIR,
    OUTPUT_DIR,
    DOCUMENT_TYPES,
    PROJECT_ROOT,
)


REPORT_DIR = PROJECT_ROOT / "reports"


class BatchStructuredExtractor:
    """Process structured extraction for multiple candidates."""

    def __init__(self):
        self.extractor = StructuredDocumentExtractor()
        self.results = []

    def discover_candidates(self):
        """Discover candidate IDs from ingestion files."""

        candidate_ids = set()

        for document_type in DOCUMENT_TYPES:
            folder = INGESTION_DIR / document_type

            if not folder.exists():
                continue

            for file_path in folder.glob("*.json"):
                candidate_id = file_path.stem.split("_")[0]
                candidate_ids.add(candidate_id)

        return sorted(candidate_ids)

    def get_output_path(self, candidate_id, document_type):
        return (
            OUTPUT_DIR
            / document_type
            / f"{candidate_id}_{document_type}_structured.json"
        )

    def process_one(
        self,
        candidate_id,
        document_type,
        overwrite=False,
    ):
        """Process one document with error handling."""

        output_path = self.get_output_path(
            candidate_id,
            document_type,
        )

        if output_path.exists() and not overwrite:
            return {
                "candidate_id": candidate_id,
                "document_type": document_type,
                "status": "SKIPPED",
                "output_file": str(output_path),
                "error": None,
            }

        try:
            result = self.extractor.process_document(
                candidate_id=candidate_id,
                document_type=document_type,
            )

            return {
                "candidate_id": candidate_id,
                "document_type": document_type,
                "status": "SUCCESS",
                "output_file": result["output_file"],
                "error": None,
            }

        except Exception as error:
            return {
                "candidate_id": candidate_id,
                "document_type": document_type,
                "status": "FAILED",
                "output_file": None,
                "error": str(error),
            }

    def save_reports(self):
        """Save batch extraction results in JSON and CSV."""

        REPORT_DIR.mkdir(parents=True, exist_ok=True)

        successful = sum(
            r["status"] == "SUCCESS" for r in self.results
        )

        skipped = sum(
            r["status"] == "SKIPPED" for r in self.results
        )

        failed = sum(
            r["status"] == "FAILED" for r in self.results
        )

        summary = {
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "total_documents": len(self.results),
            "successful": successful,
            "skipped": skipped,
            "failed": failed,
            "success_rate": round(
                successful / max(len(self.results) - skipped, 1) * 100,
                2,
            ),
            "results": self.results,
        }

        json_path = REPORT_DIR / "batch_extraction_report.json"
        csv_path = REPORT_DIR / "batch_extraction_report.csv"

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=4, ensure_ascii=False)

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
                    "status",
                    "output_file",
                    "error",
                ],
            )

            writer.writeheader()
            writer.writerows(self.results)

        return summary, json_path, csv_path

    def run(
        self,
        candidate_ids=None,
        limit=None,
        overwrite=False,
    ):
        """Run extraction for selected candidates."""

        discovered = self.discover_candidates()

        if candidate_ids:
            selected = [
                candidate_id
                for candidate_id in candidate_ids
                if candidate_id in discovered
            ]

            missing = sorted(set(candidate_ids) - set(discovered))

            if missing:
                print("Unknown candidate IDs:", missing)

        else:
            selected = discovered

        if limit is not None:
            selected = selected[:limit]

        print("=" * 65)
        print("HIREVERIFY AI - BATCH STRUCTURED EXTRACTION")
        print("=" * 65)

        print("Discovered candidates :", len(discovered))
        print("Selected candidates   :", len(selected))
        print("Documents per candidate:", len(DOCUMENT_TYPES))
        print("Total documents       :", len(selected) * len(DOCUMENT_TYPES))
        print("Overwrite existing    :", overwrite)

        total = len(selected) * len(DOCUMENT_TYPES)
        current = 0

        for candidate_id in selected:
            print(f"\nCandidate: {candidate_id}")

            for document_type in DOCUMENT_TYPES:
                current += 1

                result = self.process_one(
                    candidate_id=candidate_id,
                    document_type=document_type,
                    overwrite=overwrite,
                )

                self.results.append(result)

                print(
                    f"[{current}/{total}] "
                    f"{document_type.upper():12} "
                    f"-> {result['status']}"
                )

                if result["error"]:
                    print("Error:", result["error"])

        summary, json_path, csv_path = self.save_reports()

        print("\n" + "=" * 65)
        print("BATCH EXTRACTION SUMMARY")
        print("=" * 65)

        print("Total documents :", summary["total_documents"])
        print("Successful      :", summary["successful"])
        print("Skipped         :", summary["skipped"])
        print("Failed          :", summary["failed"])
        print("Success rate    :", f"{summary['success_rate']}%")

        print("\nREPORTS")
        print("JSON:", json_path)
        print("CSV :", csv_path)

        print("\nBatch extraction completed.")

        return summary


def main():
    parser = argparse.ArgumentParser(
        description="HireVerify AI batch structured extraction"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of candidates to process",
    )

    parser.add_argument(
        "--candidate-ids",
        type=str,
        default=None,
        help="Comma-separated candidate IDs",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess documents even if output already exists",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    candidate_ids = None

    if args.candidate_ids:
        candidate_ids = [
            item.strip()
            for item in args.candidate_ids.split(",")
            if item.strip()
        ]

    batch = BatchStructuredExtractor()

    summary = batch.run(
        candidate_ids=candidate_ids,
        limit=args.limit,
        overwrite=args.overwrite,
    )

    if summary["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
