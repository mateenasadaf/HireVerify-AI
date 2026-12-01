
"""
HireVerify AI - Batch Document Ingestion

Processes all candidate PDFs:
- Resumes
- Academic transcripts
- Degree certificates

Uses the existing PDFLoader.
Saves individual JSON extraction results and batch reports.
"""

import csv
import json
import re
from pathlib import Path
from datetime import datetime, timezone

try:
    from .pdf_loader import PDFLoader
except ImportError:
    from pdf_loader import PDFLoader


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

DOCUMENT_FOLDERS = {
    "resume": DATA_DIR / "raw" / "resumes",
    "transcript": DATA_DIR / "raw" / "transcripts",
    "certificate": DATA_DIR / "raw" / "certificates",
}

OUTPUT_DIR = PROCESSED_DIR / "ingestion"
REPORT_DIR = PROJECT_ROOT / "reports"

CANDIDATE_ID_PATTERN = re.compile(r"(CAND\d{4})", re.IGNORECASE)


# ---------------------------------------------------------
# BATCH INGESTION CLASS
# ---------------------------------------------------------

class BatchIngestion:

    def __init__(self):

        self.loader = PDFLoader()

        self.results = []

    # -----------------------------------------------------
    # EXTRACT CANDIDATE ID
    # -----------------------------------------------------

    @staticmethod
    def extract_candidate_id(filename: str) -> str | None:

        match = CANDIDATE_ID_PATTERN.search(filename)

        if match:
            return match.group(1).upper()

        return None

    # -----------------------------------------------------
    # DISCOVER DOCUMENTS
    # -----------------------------------------------------

    def discover_documents(self) -> list[dict]:

        documents = []

        for document_type, folder in DOCUMENT_FOLDERS.items():

            if not folder.exists():
                print(f"WARNING: Folder not found: {folder}")
                continue

            pdf_files = sorted(folder.glob("*.pdf"))

            for pdf_path in pdf_files:

                candidate_id = self.extract_candidate_id(
                    pdf_path.name
                )

                documents.append({
                    "candidate_id": candidate_id,
                    "document_type": document_type,
                    "file_path": pdf_path,
                    "file_name": pdf_path.name,
                })

        return documents

    # -----------------------------------------------------
    # PROCESS ONE DOCUMENT
    # -----------------------------------------------------

    def process_document(self, document: dict) -> dict:

        candidate_id = document["candidate_id"]
        document_type = document["document_type"]
        pdf_path = document["file_path"]

        result = self.loader.load(pdf_path)

        # Add ingestion context to the PDF loader output.
        output = result.to_dict()

        output["candidate_id"] = candidate_id
        output["document_type"] = document_type
        output["ingested_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        # Save JSON by document type.
        type_output_dir = OUTPUT_DIR / document_type

        type_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_path = type_output_dir / f"{pdf_path.stem}.json"

        with open(json_path, "w", encoding="utf-8") as file:

            json.dump(
                output,
                file,
                indent=4,
                ensure_ascii=False,
            )

        return {
            "candidate_id": candidate_id,
            "document_type": document_type,
            "file_name": pdf_path.name,
            "status": result.status,
            "page_count": result.page_count,
            "total_characters": result.total_characters,
            "is_probably_scanned": result.is_probably_scanned,
            "json_output": str(json_path.relative_to(PROJECT_ROOT)),
            "error": result.error,
        }

    # -----------------------------------------------------
    # PROCESS ALL DOCUMENTS
    # -----------------------------------------------------

    def run(self) -> dict:

        documents = self.discover_documents()

        print("\nDISCOVERED DOCUMENTS")
        print("-" * 50)

        for document_type in DOCUMENT_FOLDERS:

            count = sum(
                document["document_type"] == document_type
                for document in documents
            )

            print(f"{document_type.capitalize():15}: {count}")

        print(f"\nTotal PDFs found: {len(documents)}")

        print("\nSTARTING BATCH INGESTION")
        print("-" * 50)

        self.results = []

        for index, document in enumerate(documents, start=1):

            try:

                result = self.process_document(document)

            except Exception as error:

                result = {
                    "candidate_id": document["candidate_id"],
                    "document_type": document["document_type"],
                    "file_name": document["file_name"],
                    "status": "ERROR",
                    "page_count": 0,
                    "total_characters": 0,
                    "is_probably_scanned": False,
                    "json_output": None,
                    "error": str(error),
                }

            self.results.append(result)

            print(
                f"[{index}/{len(documents)}] "
                f"{result['file_name']} -> {result['status']}"
            )

        return self.generate_summary()

    # -----------------------------------------------------
    # GENERATE SUMMARY
    # -----------------------------------------------------

    def generate_summary(self) -> dict:

        total = len(self.results)

        successful = sum(
            result["status"] == "SUCCESS"
            for result in self.results
        )

        no_text = sum(
            result["status"] == "NO_TEXT"
            for result in self.results
        )

        failed = sum(
            result["status"] == "ERROR"
            for result in self.results
        )

        scanned = sum(
            result["is_probably_scanned"]
            for result in self.results
        )

        summary_by_type = {}

        for document_type in DOCUMENT_FOLDERS:

            type_results = [
                result
                for result in self.results
                if result["document_type"] == document_type
            ]

            summary_by_type[document_type] = {
                "total": len(type_results),
                "successful": sum(
                    item["status"] == "SUCCESS"
                    for item in type_results
                ),
                "no_text": sum(
                    item["status"] == "NO_TEXT"
                    for item in type_results
                ),
                "failed": sum(
                    item["status"] == "ERROR"
                    for item in type_results
                ),
            }

        summary = {
            "project": "HireVerify AI",
            "task": "Phase 2.2 - Batch Document Ingestion",
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "total_documents": total,
            "successful_documents": successful,
            "documents_without_extractable_text": no_text,
            "failed_documents": failed,
            "probably_scanned_documents": scanned,
            "success_rate": round(
                successful / total, 4
            ) if total else 0.0,
            "summary_by_type": summary_by_type,
            "documents": self.results,
        }

        self.save_reports(summary)

        return summary

    # -----------------------------------------------------
    # SAVE REPORTS
    # -----------------------------------------------------

    def save_reports(self, summary: dict) -> None:

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        json_path = (
            REPORT_DIR / "batch_ingestion_report.json"
        )

        csv_path = (
            REPORT_DIR / "batch_ingestion_report.csv"
        )

        # Save detailed JSON report.
        with open(json_path, "w", encoding="utf-8") as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False,
            )

        # Save CSV report.
        with open(csv_path, "w", newline="", encoding="utf-8") as file:

            fieldnames = [
                "candidate_id",
                "document_type",
                "file_name",
                "status",
                "page_count",
                "total_characters",
                "is_probably_scanned",
                "json_output",
                "error",
            ]

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()
            writer.writerows(summary["documents"])

        print("\nREPORTS SAVED")
        print("-" * 50)
        print(f"JSON: {json_path}")
        print(f"CSV : {csv_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("HIREVERIFY AI - BATCH DOCUMENT INGESTION")
    print("=" * 60)

    batch = BatchIngestion()

    summary = batch.run()

    print("\nFINAL BATCH SUMMARY")
    print("=" * 60)

    print(f"Total documents       : {summary['total_documents']}")
    print(f"Successful            : {summary['successful_documents']}")
    print(
        f"No extractable text   : "
        f"{summary['documents_without_extractable_text']}"
    )
    print(f"Failed                : {summary['failed_documents']}")
    print(
        f"Probably scanned      : "
        f"{summary['probably_scanned_documents']}"
    )

    print(
        f"Success rate          : "
        f"{summary['success_rate'] * 100:.2f}%"
    )

    print("\nDOCUMENT TYPE BREAKDOWN")

    for document_type, values in summary["summary_by_type"].items():

        print(
            f"{document_type.capitalize():15} "
            f"| Total: {values['total']:3} "
            f"| Success: {values['successful']:3} "
            f"| No text: {values['no_text']:3} "
            f"| Failed: {values['failed']:3}"
        )

    print("\nBatch ingestion completed.")
