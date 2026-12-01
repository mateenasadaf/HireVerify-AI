
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend.app.ingestion.job_description_ingestion as ingestion_module

from backend.app.ingestion.job_description_ingestion import (
    JobDescriptionIngestion,
)


# ---------------------------------------------------------
# TEST HELPERS
# ---------------------------------------------------------

def make_pdf_result(
    status="SUCCESS",
    text="Machine Learning Engineer. Required skills: Python and SQL.",
):
    """
    Create a lightweight mock PDF loading result.
    """

    pages = [
        {
            "page_number": 1,
            "text": text,
            "character_count": len(text),
        }
    ]

    data = {
        "file_name": "JOB001.pdf",
        "file_path": "data/raw/job_descriptions/JOB001.pdf",
        "status": status,
        "page_count": 1 if status != "ERROR" else 0,
        "total_characters": len(text) if status == "SUCCESS" else 0,
        "pages": pages if status == "SUCCESS" else [],
        "metadata": {
            "title": "Machine Learning Engineer",
            "author": "HireVerify AI",
        },
        "is_probably_scanned": status == "NO_TEXT",
        "error": None if status != "ERROR" else "Corrupted PDF.",
    }

    return SimpleNamespace(
        status=data["status"],
        page_count=data["page_count"],
        total_characters=data["total_characters"],
        is_probably_scanned=data["is_probably_scanned"],
        error=data["error"],
        to_dict=lambda: data,
    )


class MockPDFLoader:

    def load(self, file_path):

        return make_pdf_result()


def make_metadata(job_id="JOB001"):

    return {
        "job_id": job_id,
        "title": "Machine Learning Engineer",
        "department": "Artificial Intelligence",
        "required_skills": ["Python", "Machine Learning", "SQL"],
        "preferred_skills": ["Deep Learning", "PyTorch"],
        "eligible_degrees": ["B.E. Computer Science"],
    }


@pytest.fixture
def ingestion(tmp_path, monkeypatch):

    raw_dir = tmp_path / "data" / "raw" / "job_descriptions"

    output_dir = (
        tmp_path
        / "data"
        / "processed"
        / "ingestion"
        / "job_descriptions"
    )

    report_dir = tmp_path / "reports"

    raw_dir.mkdir(parents=True)

    monkeypatch.setattr(
        ingestion_module,
        "RAW_DIR",
        raw_dir,
    )

    monkeypatch.setattr(
        ingestion_module,
        "METADATA_FILE",
        raw_dir / "job_descriptions.json",
    )

    monkeypatch.setattr(
        ingestion_module,
        "OUTPUT_DIR",
        output_dir,
    )

    monkeypatch.setattr(
        ingestion_module,
        "REPORT_DIR",
        report_dir,
    )

    instance = JobDescriptionIngestion()

    instance.loader = MockPDFLoader()

    return instance


def create_pdf(directory, filename="JOB001.pdf"):

    path = directory / filename

    path.write_bytes(b"Mock PDF content")

    return path


def create_metadata_file(directory, records=None):

    if records is None:

        records = [make_metadata()]

    metadata_path = directory / "job_descriptions.json"

    metadata_path.write_text(
        json.dumps(records, indent=4),
        encoding="utf-8",
    )

    return metadata_path


# ---------------------------------------------------------
# 1. JOB ID EXTRACTION
# ---------------------------------------------------------

def test_extract_valid_job_id():

    result = JobDescriptionIngestion.extract_job_id(
        "JOB001.pdf"
    )

    assert result == "JOB001"


def test_extract_job_id_is_case_insensitive():

    result = JobDescriptionIngestion.extract_job_id(
        "job002.pdf"
    )

    assert result == "JOB002"


def test_extract_invalid_job_id():

    result = JobDescriptionIngestion.extract_job_id(
        "INVALID.pdf"
    )

    assert result is None


def test_extract_job_id_rejects_extra_characters():

    result = JobDescriptionIngestion.extract_job_id(
        "JOB001_extra.pdf"
    )

    assert result is None


# ---------------------------------------------------------
# 2. FILE VALIDATION
# ---------------------------------------------------------

def test_validate_existing_pdf(tmp_path):

    pdf_path = tmp_path / "JOB001.pdf"

    pdf_path.write_bytes(b"PDF content")

    valid, error = JobDescriptionIngestion.validate_file(
        pdf_path
    )

    assert valid is True

    assert error is None


def test_validate_missing_file(tmp_path):

    pdf_path = tmp_path / "missing.pdf"

    valid, error = JobDescriptionIngestion.validate_file(
        pdf_path
    )

    assert valid is False

    assert error == "File does not exist."


def test_validate_invalid_extension(tmp_path):

    file_path = tmp_path / "JOB001.txt"

    file_path.write_text(
        "Not a PDF",
        encoding="utf-8",
    )

    valid, error = JobDescriptionIngestion.validate_file(
        file_path
    )

    assert valid is False

    assert error == "Unsupported file type. Expected PDF."


def test_validate_empty_pdf(tmp_path):

    pdf_path = tmp_path / "JOB001.pdf"

    pdf_path.write_bytes(b"")

    valid, error = JobDescriptionIngestion.validate_file(
        pdf_path
    )

    assert valid is False

    assert error == "PDF file is empty."


# ---------------------------------------------------------
# 3. METADATA LOADING
# ---------------------------------------------------------

def test_load_job_metadata_success(ingestion):

    create_metadata_file(
        ingestion_module.RAW_DIR,
        [make_metadata()],
    )

    result = ingestion.load_job_metadata()

    assert "JOB001" in result

    assert result["JOB001"]["title"] == (
        "Machine Learning Engineer"
    )


def test_load_job_metadata_missing_file(ingestion):

    result = ingestion.load_job_metadata()

    assert result == {}

    assert len(ingestion.metadata_warnings) > 0


def test_load_job_metadata_invalid_json(ingestion):

    metadata_path = ingestion_module.METADATA_FILE

    metadata_path.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    result = ingestion.load_job_metadata()

    assert result == {}

    assert len(ingestion.metadata_warnings) > 0


def test_load_job_metadata_duplicate_ids(ingestion):

    records = [
        make_metadata(),
        make_metadata(),
    ]

    create_metadata_file(
        ingestion_module.RAW_DIR,
        records,
    )

    result = ingestion.load_job_metadata()

    assert len(result) == 1

    assert any(
        "Duplicate metadata" in warning
        for warning in ingestion.metadata_warnings
    )


# ---------------------------------------------------------
# 4. DOCUMENT DISCOVERY
# ---------------------------------------------------------

def test_discover_multiple_job_descriptions(ingestion):

    create_pdf(ingestion_module.RAW_DIR, "JOB001.pdf")

    create_pdf(ingestion_module.RAW_DIR, "JOB002.pdf")

    create_pdf(ingestion_module.RAW_DIR, "JOB003.pdf")

    documents = ingestion.discover_documents()

    assert len(documents) == 3

    job_ids = [
        document["job_id"]
        for document in documents
    ]

    assert job_ids == [
        "JOB001",
        "JOB002",
        "JOB003",
    ]


def test_discover_ignores_non_pdf_files(ingestion):

    create_pdf(ingestion_module.RAW_DIR, "JOB001.pdf")

    text_file = ingestion_module.RAW_DIR / "notes.txt"

    text_file.write_text("Sample", encoding="utf-8")

    documents = ingestion.discover_documents()

    assert len(documents) == 1


# ---------------------------------------------------------
# 5. INDIVIDUAL DOCUMENT PROCESSING
# ---------------------------------------------------------

def test_process_document_success(ingestion):

    create_pdf(ingestion_module.RAW_DIR)

    create_metadata_file(
        ingestion_module.RAW_DIR
    )

    ingestion.load_job_metadata()

    document = {
        "job_id": "JOB001",
        "file_name": "JOB001.pdf",
        "file_path": ingestion_module.RAW_DIR / "JOB001.pdf",
    }

    result = ingestion.process_document(document)

    assert result["status"] == "SUCCESS"

    assert result["job_id"] == "JOB001"

    assert result["metadata_match_status"] == "MATCHED"

    assert result["json_output"] is not None

    output_path = (
        ingestion_module.OUTPUT_DIR / "JOB001.json"
    )

    assert output_path.exists()

    with open(output_path, encoding="utf-8") as file:

        saved_data = json.load(file)

    assert saved_data["job_id"] == "JOB001"

    assert saved_data["document_type"] == "job_description"

    assert saved_data["job_metadata"]["title"] == (
        "Machine Learning Engineer"
    )

    assert saved_data["pages"][0]["page_number"] == 1


def test_process_document_missing_metadata(ingestion):

    create_pdf(ingestion_module.RAW_DIR)

    ingestion.load_job_metadata()

    document = {
        "job_id": "JOB001",
        "file_name": "JOB001.pdf",
        "file_path": ingestion_module.RAW_DIR / "JOB001.pdf",
    }

    result = ingestion.process_document(document)

    assert result["status"] == "SUCCESS"

    assert result["metadata_match_status"] == "MISSING"

    output_path = (
        ingestion_module.OUTPUT_DIR / "JOB001.json"
    )

    with open(output_path, encoding="utf-8") as file:

        saved_data = json.load(file)

    assert saved_data["job_metadata"] is None


def test_process_document_invalid_job_id(ingestion):

    invalid_pdf = create_pdf(
        ingestion_module.RAW_DIR,
        "INVALID.pdf",
    )

    document = {
        "job_id": None,
        "file_name": "INVALID.pdf",
        "file_path": invalid_pdf,
    }

    result = ingestion.process_document(document)

    assert result["status"] == "ERROR"

    assert result["json_output"] is None

    assert result["error"] == "Invalid job ID in filename."


# ---------------------------------------------------------
# 6. BATCH INGESTION
# ---------------------------------------------------------

def test_batch_ingestion_multiple_documents(ingestion):

    for job_id in range(1, 4):

        create_pdf(
            ingestion_module.RAW_DIR,
            f"JOB00{job_id}.pdf",
        )

    records = [
        make_metadata("JOB001"),
        make_metadata("JOB002"),
        make_metadata("JOB003"),
    ]

    create_metadata_file(
        ingestion_module.RAW_DIR,
        records,
    )

    summary = ingestion.run()

    assert summary["total_documents"] == 3

    assert summary["successful_documents"] == 3

    assert summary["failed_documents"] == 0

    assert summary["metadata_matched"] == 3

    assert summary["success_rate"] == 1.0


# ---------------------------------------------------------
# 7. REPORT GENERATION
# ---------------------------------------------------------

def test_json_and_csv_reports_generated(ingestion):

    create_pdf(ingestion_module.RAW_DIR)

    create_metadata_file(
        ingestion_module.RAW_DIR
    )

    summary = ingestion.run()

    json_report = (
        ingestion_module.REPORT_DIR
        / "job_description_ingestion_report.json"
    )

    csv_report = (
        ingestion_module.REPORT_DIR
        / "job_description_ingestion_report.csv"
    )

    assert json_report.exists()

    assert csv_report.exists()

    with open(json_report, encoding="utf-8") as file:

        report = json.load(file)

    assert report["total_documents"] == 1

    assert report["successful_documents"] == 1

    assert len(report["documents"]) == 1

    assert summary["total_documents"] == 1


# ---------------------------------------------------------
# 8. EMPTY BATCH HANDLING
# ---------------------------------------------------------

def test_empty_batch(ingestion):

    summary = ingestion.run()

    assert summary["total_documents"] == 0

    assert summary["successful_documents"] == 0

    assert summary["failed_documents"] == 0

    assert summary["success_rate"] == 0.0

    assert (
        ingestion_module.REPORT_DIR
        / "job_description_ingestion_report.json"
    ).exists()
