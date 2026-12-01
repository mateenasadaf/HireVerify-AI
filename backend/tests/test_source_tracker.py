
import json

import pytest

from backend.app.validation.source_tracker import (
    SourceTracker,
)


def make_ingestion_data(
    pages=None,
    document_type="resume",
    status="SUCCESS",
    page_count=None,
):
    if pages is None:
        pages = [
            {
                "page_number": 1,
                "text": "Name: Ada Lovelace",
            },
            {
                "page_number": 2,
                "text": "Degree: Mathematics",
            },
        ]

    if page_count is None:
        page_count = len(pages)

    return {
        "candidate_id": "CANDTEST001",
        "document_type": document_type,
        "file_name": "CANDTEST001_resume.pdf",
        "file_path": "data/raw/resumes/CANDTEST001_resume.pdf",
        "status": status,
        "page_count": page_count,
        "total_characters": sum(
            len(page.get("text", ""))
            for page in pages
            if isinstance(page.get("text", ""), str)
        ),
        "pages": pages,
        "is_probably_scanned": False,
    }


def write_ingestion_file(tmp_path, data, filename="ingestion.json"):
    path = tmp_path / filename

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    return path


# ---------------------------------------------------------
# Valid source loading
# ---------------------------------------------------------

def test_load_valid_source(tmp_path):
    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(),
    )

    source = SourceTracker.load_source(path)

    assert source.candidate_id == "CANDTEST001"
    assert source.document_type == "resume"
    assert source.page_count == 2
    assert len(source.pages) == 2
    assert source.pages[0].character_count == len(
        "Name: Ada Lovelace"
    )


def test_load_source_sorts_pages(tmp_path):
    pages = [
        {
            "page_number": 2,
            "text": "Second page",
        },
        {
            "page_number": 1,
            "text": "First page",
        },
    ]

    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(pages=pages),
    )

    source = SourceTracker.load_source(path)

    assert source.pages[0].page_number == 1
    assert source.pages[1].page_number == 2


def test_load_source_calculates_total_characters(tmp_path):
    pages = [
        {
            "page_number": 1,
            "text": "ABC",
        },
        {
            "page_number": 2,
            "text": "DEFG",
        },
    ]

    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(pages=pages),
    )

    source = SourceTracker.load_source(path)

    assert source.total_characters == 7


def test_load_source_preserves_scanned_flag(tmp_path):
    data = make_ingestion_data()
    data["is_probably_scanned"] = True

    path = write_ingestion_file(tmp_path, data)

    source = SourceTracker.load_source(path)

    assert source.is_probably_scanned is True


# ---------------------------------------------------------
# Invalid input handling
# ---------------------------------------------------------

def test_missing_ingestion_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        SourceTracker.load_source(
            tmp_path / "missing.json"
        )


def test_non_json_file_is_rejected(tmp_path):
    path = tmp_path / "ingestion.txt"
    path.write_text("invalid", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON"):
        SourceTracker.load_source(path)


def test_unsuccessful_ingestion_is_rejected(tmp_path):
    data = make_ingestion_data(status="ERROR")
    path = write_ingestion_file(tmp_path, data)

    with pytest.raises(ValueError, match="not successful"):
        SourceTracker.load_source(path)


def test_unsupported_document_type_is_rejected(tmp_path):
    data = make_ingestion_data(
        document_type="identity_document"
    )

    path = write_ingestion_file(tmp_path, data)

    with pytest.raises(ValueError, match="Unsupported"):
        SourceTracker.load_source(path)


def test_empty_pages_are_rejected(tmp_path):
    data = make_ingestion_data(pages=[])

    path = write_ingestion_file(tmp_path, data)

    with pytest.raises(ValueError, match="No page-level text"):
        SourceTracker.load_source(path)


def test_invalid_page_number_is_rejected(tmp_path):
    pages = [
        {
            "page_number": 0,
            "text": "Invalid page",
        }
    ]

    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(pages=pages),
    )

    with pytest.raises(ValueError, match="page number"):
        SourceTracker.load_source(path)


def test_non_string_page_text_is_rejected(tmp_path):
    pages = [
        {
            "page_number": 1,
            "text": 12345,
        }
    ]

    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(pages=pages),
    )

    with pytest.raises(ValueError, match="page text"):
        SourceTracker.load_source(path)


def test_duplicate_page_numbers_are_rejected(tmp_path):
    pages = [
        {
            "page_number": 1,
            "text": "First",
        },
        {
            "page_number": 1,
            "text": "Duplicate",
        },
    ]

    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(pages=pages),
    )

    with pytest.raises(ValueError, match="Duplicate"):
        SourceTracker.load_source(path)


def test_page_count_mismatch_is_rejected(tmp_path):
    data = make_ingestion_data(
        page_count=5,
    )

    path = write_ingestion_file(tmp_path, data)

    with pytest.raises(ValueError, match="Page count"):
        SourceTracker.load_source(path)


# ---------------------------------------------------------
# Page retrieval
# ---------------------------------------------------------

def test_get_existing_page(tmp_path):
    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(),
    )

    source = SourceTracker.load_source(path)

    page = SourceTracker.get_page(
        source,
        page_number=2,
    )

    assert page.page_number == 2
    assert page.text == "Degree: Mathematics"


def test_get_missing_page_raises_error(tmp_path):
    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(),
    )

    source = SourceTracker.load_source(path)

    with pytest.raises(ValueError, match="does not exist"):
        SourceTracker.get_page(
            source,
            page_number=3,
        )


# ---------------------------------------------------------
# Full text reconstruction
# ---------------------------------------------------------

def test_get_all_text_preserves_page_boundaries(tmp_path):
    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(),
    )

    source = SourceTracker.load_source(path)

    text = SourceTracker.get_all_text(source)

    assert text == (
        "Name: Ada Lovelace"
        "\n\n"
        "Degree: Mathematics"
    )


def test_get_all_text_for_multiple_pages(tmp_path):
    pages = [
        {
            "page_number": 1,
            "text": "Page one",
        },
        {
            "page_number": 2,
            "text": "Page two",
        },
        {
            "page_number": 3,
            "text": "Page three",
        },
    ]

    path = write_ingestion_file(
        tmp_path,
        make_ingestion_data(pages=pages),
    )

    source = SourceTracker.load_source(path)

    assert SourceTracker.get_all_text(source) == (
        "Page one\n\nPage two\n\nPage three"
    )
