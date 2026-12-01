
"""
HireVerify AI - Job Description Ingestion Module

Phase 3.1:
- Discover job description PDFs.
- Validate input files.
- Load PDFs using the existing PDFLoader.
- Preserve page-level text and PDF metadata.
- Associate structured job metadata.
- Save processed JSON files.
- Generate JSON and CSV ingestion reports.
"""

import csv
import json
import re

from datetime import datetime, timezone
from pathlib import Path

try:
    from .pdf_loader import PDFLoader
except ImportError:
    from pdf_loader import PDFLoader


# ---------------------------------------------------------
# PROJECT CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw" / "job_descriptions"

METADATA_FILE = RAW_DIR / "job_descriptions.json"

OUTPUT_DIR = (
    DATA_DIR
    / "processed"
    / "ingestion"
    / "job_descriptions"
)

REPORT_DIR = PROJECT_ROOT / "reports"

JOB_ID_PATTERN = re.compile(
    r"^(JOB\d{3})$",
    re.IGNORECASE
)


# ---------------------------------------------------------
# INGESTION CLASS
# ---------------------------------------------------------

class JobDescriptionIngestion:

    def __init__(self):

        self.loader = PDFLoader()

        self.results = []

        self.metadata = {}

        self.metadata_warnings = []

    # -----------------------------------------------------
    # LOAD STRUCTURED JOB METADATA
    # -----------------------------------------------------

    def load_job_metadata(self) -> dict:

        self.metadata = {}
        self.metadata_warnings = []

        if not METADATA_FILE.exists():

            self.metadata_warnings.append(
                "Job metadata JSON file was not found."
            )

            return self.metadata

        try:

            with open(
                METADATA_FILE,
                "r",
                encoding="utf-8"
            ) as file:

                records = json.load(file)

        except (json.JSONDecodeError, OSError) as error:

            self.metadata_warnings.append(
                f"Unable to load job metadata: {error}"
            )

            return self.metadata

        if not isinstance(records, list):

            self.metadata_warnings.append(
                "Job metadata must contain a JSON list."
            )

            return self.metadata

        for index, record in enumerate(records):

            if not isinstance(record, dict):

                self.metadata_warnings.append(
                    f"Metadata record {index} is not an object."
                )

                continue

            job_id = record.get("job_id")

            if not isinstance(job_id, str) or not job_id.strip():

                self.metadata_warnings.append(
                    f"Metadata record {index} has no valid job_id."
                )

                continue

            job_id = job_id.strip().upper()

            if job_id in self.metadata:

                self.metadata_warnings.append(
                    f"Duplicate metadata found for {job_id}."
                )

                continue

            self.metadata[job_id] = record

            if not record.get("title"):

                self.metadata_warnings.append(
                    f"{job_id} has no job title."
                )

        return self.metadata

    # -----------------------------------------------------
    # EXTRACT JOB ID
    # -----------------------------------------------------

    @staticmethod
    def extract_job_id(filename: str) -> str | None:

        stem = Path(filename).stem.upper()

        match = JOB_ID_PATTERN.fullmatch(stem)

        if match:

            return match.group(1)

        return None

    # -----------------------------------------------------
    # VALIDATE INPUT FILE
    # -----------------------------------------------------

    @staticmethod
    def validate_file(file_path: Path) -> tuple[bool, str | None]:

        if not file_path.exists():

            return False, "File does not exist."

        if not file_path.is_file():

            return False, "Path is not a file."

        if file_path.suffix.lower() != ".pdf":

            return False, "Unsupported file type. Expected PDF."

        if file_path.stat().st_size == 0:

            return False, "PDF file is empty."

        return True, None

    # -----------------------------------------------------
    # DISCOVER JOB DESCRIPTION DOCUMENTS
    # -----------------------------------------------------

    def discover_documents(self) -> list[dict]:

        documents = []

        if not RAW_DIR.exists():

            print(f"WARNING: Folder not found: {RAW_DIR}")

            return documents

        pdf_files = sorted(
            path
            for path in RAW_DIR.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".pdf"
        )

        for pdf_path in pdf_files:

            job_id = self.extract_job_id(pdf_path.name)

            documents.append({

                "job_id": job_id,

                "file_name": pdf_path.name,

                "file_path": pdf_path

            })

        return documents

    # -----------------------------------------------------
    # PROCESS ONE JOB DESCRIPTION
    # -----------------------------------------------------

    def process_document(self, document: dict) -> dict:

        pdf_path = document["file_path"]

        job_id = document["job_id"]

        valid, validation_error = self.validate_file(pdf_path)

        if not valid:

            return {

                "job_id": job_id,

                "file_name": pdf_path.name,

                "status": "ERROR",

                "page_count": 0,

                "total_characters": 0,

                "json_output": None,

                "metadata_match_status": "NOT_CHECKED",

                "error": validation_error

            }

        if not job_id:

            return {

                "job_id": None,

                "file_name": pdf_path.name,

                "status": "ERROR",

                "page_count": 0,

                "total_characters": 0,

                "json_output": None,

                "metadata_match_status": "NOT_CHECKED",

                "error": "Invalid job ID in filename."

            }

        # Load PDF using the existing PDFLoader.

        pdf_result = self.loader.load(pdf_path)

        # Convert PDF result to JSON-compatible dictionary.

        output = pdf_result.to_dict()

        # Associate structured metadata.

        job_metadata = self.metadata.get(job_id)

        output["job_id"] = job_id

        output["document_type"] = "job_description"

        output["job_metadata"] = job_metadata

        output["metadata_match_status"] = (
            "MATCHED"
            if job_metadata is not None
            else "MISSING"
        )

        output["ingested_at"] = datetime.now(
            timezone.utc
        ).isoformat()

        # Save individual processed JSON.

        OUTPUT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        json_path = OUTPUT_DIR / f"{job_id}.json"

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                output,
                file,
                indent=4,
                ensure_ascii=False
            )

        return {

            "job_id": job_id,

            "file_name": pdf_path.name,

            "status": pdf_result.status,

            "page_count": pdf_result.page_count,

            "total_characters": pdf_result.total_characters,

            "is_probably_scanned": pdf_result.is_probably_scanned,

            "metadata_match_status": output["metadata_match_status"],

            "json_output": str(json_path),

            "error": pdf_result.error

        }

    # -----------------------------------------------------
    # PROCESS ALL JOB DESCRIPTIONS
    # -----------------------------------------------------

    def run(self) -> dict:

        self.load_job_metadata()

        documents = self.discover_documents()

        print("\nDISCOVERED JOB DESCRIPTIONS")
        print("-" * 55)

        print(f"PDF files found: {len(documents)}")

        print(
            f"Metadata records loaded: {len(self.metadata)}"
        )

        print("\nSTARTING JOB DESCRIPTION INGESTION")
        print("-" * 55)

        self.results = []

        for index, document in enumerate(documents, start=1):

            try:

                result = self.process_document(document)

            except Exception as error:

                result = {

                    "job_id": document["job_id"],

                    "file_name": document["file_name"],

                    "status": "ERROR",

                    "page_count": 0,

                    "total_characters": 0,

                    "is_probably_scanned": False,

                    "metadata_match_status": "NOT_CHECKED",

                    "json_output": None,

                    "error": str(error)

                }

            self.results.append(result)

            print(
                f"[{index}/{len(documents)}] "
                f"{result['file_name']} -> "
                f"{result['status']}"
            )

        return self.generate_summary()

    # -----------------------------------------------------
    # GENERATE SUMMARY
    # -----------------------------------------------------

    def generate_summary(self) -> dict:

        total = len(self.results)

        successful = sum(
            item["status"] == "SUCCESS"
            for item in self.results
        )

        no_text = sum(
            item["status"] == "NO_TEXT"
            for item in self.results
        )

        failed = sum(
            item["status"] == "ERROR"
            for item in self.results
        )

        metadata_matched = sum(
            item["metadata_match_status"] == "MATCHED"
            for item in self.results
        )

        metadata_missing = sum(
            item["metadata_match_status"] == "MISSING"
            for item in self.results
        )

        scanned = sum(
            item.get("is_probably_scanned", False)
            for item in self.results
        )

        summary = {

            "project": "HireVerify AI",

            "task": "Phase 3.1 - Job Description Ingestion",

            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "total_documents": total,

            "successful_documents": successful,

            "documents_without_extractable_text": no_text,

            "failed_documents": failed,

            "probably_scanned_documents": scanned,

            "metadata_matched": metadata_matched,

            "metadata_missing": metadata_missing,

            "success_rate": round(
                successful / total,
                4
            ) if total else 0.0,

            "metadata_warnings": self.metadata_warnings,

            "documents": self.results

        }

        self.save_reports(summary)

        return summary

    # -----------------------------------------------------
    # SAVE JSON AND CSV REPORTS
    # -----------------------------------------------------

    def save_reports(self, summary: dict) -> None:

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        json_path = (
            REPORT_DIR
            / "job_description_ingestion_report.json"
        )

        csv_path = (
            REPORT_DIR
            / "job_description_ingestion_report.csv"
        )

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

        fieldnames = [

            "job_id",

            "file_name",

            "status",

            "page_count",

            "total_characters",

            "is_probably_scanned",

            "metadata_match_status",

            "json_output",

            "error"

        ]

        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            writer.writerows(summary["documents"])

        print("\nREPORTS GENERATED")
        print("-" * 55)

        print(f"JSON: {json_path}")

        print(f"CSV : {csv_path}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)

    print("HIREVERIFY AI - JOB DESCRIPTION INGESTION")

    print("=" * 60)

    ingestion = JobDescriptionIngestion()

    summary = ingestion.run()

    print("\nFINAL INGESTION SUMMARY")
    print("=" * 60)

    print(f"Total documents       : {summary['total_documents']}")

    print(f"Successful            : {summary['successful_documents']}")

    print(
        f"No extractable text   : "
        f"{summary['documents_without_extractable_text']}"
    )

    print(f"Failed                : {summary['failed_documents']}")

    print(f"Metadata matched      : {summary['metadata_matched']}")

    print(f"Metadata missing      : {summary['metadata_missing']}")

    print(
        f"Success rate          : "
        f"{summary['success_rate'] * 100:.2f}%"
    )

    print("\nJob description ingestion completed.")
