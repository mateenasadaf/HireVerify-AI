
import pytest

from backend.app.qualification.matching.evidence_attachment import (
    build_requirement_source,
)


def test_complete_job_description_evidence():
    requirement = {
        "evidence": {
            "source_type": "job_description_pdf",
            "page_number": 2,
            "source_text": "Bachelor's degree in Computer Science required.",
        }
    }

    sources, warnings = build_requirement_source(
        requirement,
        field_path="requirements[0].evidence",
    )

    assert len(sources) == 1

    source = sources[0]

    assert source.document_type == "job_description_pdf"
    assert source.field_path == "requirements[0].evidence"
    assert source.page_number == 2
    assert source.source_text == (
        "Bachelor's degree in Computer Science required."
    )
    assert source.source_file is None
    assert warnings == []


def test_missing_evidence_returns_warning():
    sources, warnings = build_requirement_source(
        {"original_text": "Python required"},
        field_path="requirements[0].evidence",
    )

    assert sources == []
    assert warnings
    assert "missing or unavailable" in warnings[0].lower()


def test_empty_evidence_returns_warning():
    sources, warnings = build_requirement_source(
        {"evidence": {}},
        field_path="requirements[0].evidence",
    )

    assert sources == []
    assert warnings


@pytest.mark.parametrize("invalid_page", [0, -1, True, "2", None])
def test_invalid_page_number_is_not_preserved(invalid_page):
    requirement = {
        "evidence": {
            "source_type": "job_description_pdf",
            "page_number": invalid_page,
            "source_text": "Python required.",
        }
    }

    sources, warnings = build_requirement_source(
        requirement,
        field_path="requirements[0].evidence",
    )

    assert len(sources) == 1
    assert sources[0].page_number is None
    assert any("page number" in warning.lower() for warning in warnings)


def test_missing_source_text_returns_warning():
    requirement = {
        "evidence": {
            "source_type": "job_description_pdf",
            "page_number": 3,
        }
    }

    sources, warnings = build_requirement_source(
        requirement,
        field_path="requirements[0].evidence",
    )

    assert len(sources) == 1
    assert sources[0].page_number == 3
    assert sources[0].source_text is None
    assert any("source text" in warning.lower() for warning in warnings)


def test_source_file_is_not_fabricated():
    requirement = {
        "evidence": {
            "source_type": "job_description_pdf",
            "page_number": 1,
            "source_text": "Three years of experience required.",
        }
    }

    sources, _ = build_requirement_source(
        requirement,
        field_path="requirements[0].evidence",
    )

    assert sources[0].source_file is None
