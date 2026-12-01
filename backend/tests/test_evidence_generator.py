
import json
from types import SimpleNamespace

import pytest

import backend.app.extraction.evidence_generator as generator_module

from backend.app.extraction.evidence_generator import EvidenceGenerator
from backend.app.extraction.evidence_schemas import (
    EvidenceReason,
    EvidenceStatus,
)
from backend.app.validation.source_tracker import SourcePage, SourceDocument


def make_source(text, document_type="resume"):
    """
    Build a lightweight source document for unit tests.
    """

    page_texts = text if isinstance(text, list) else [text]

    pages = [
        SimpleNamespace(
            page_number=index,
            text=page_text,
        )
        for index, page_text in enumerate(page_texts, start=1)
    ]

    return SimpleNamespace(
        candidate_id="CANDTEST001",
        document_type=document_type,
        file_name=f"CANDTEST001_{document_type}.pdf",
        page_count=len(pages),
        pages=pages,
    )


def make_ingestion_data(text):
    pages = [
        {
            "page_number": 1,
            "text": text,
        }
    ]

    return {
        "candidate_id": "CANDTEST001",
        "document_type": "resume",
        "file_name": "CANDTEST001_resume.pdf",
        "file_path": "data/raw/resumes/CANDTEST001_resume.pdf",
        "status": "SUCCESS",
        "page_count": 1,
        "total_characters": len(text),
        "pages": pages,
        "is_probably_scanned": False,
    }


def make_extraction_data(data):
    return {
        "metadata": {
            "candidate_id": "CANDTEST001",
            "document_type": "resume",
        },
        "data": data,
    }


@pytest.fixture
def generator():
    return EvidenceGenerator()


# ---------------------------------------------------------
# 1. Nested field flattening
# ---------------------------------------------------------

def test_flatten_simple_dictionary(generator):
    result = generator.flatten_fields(
        {
            "candidate_name": "Ada Lovelace",
            "email": "ada@example.com",
        }
    )

    assert result == [
        ("candidate_name", "Ada Lovelace"),
        ("email", "ada@example.com"),
    ]


def test_flatten_nested_dictionary_and_lists(generator):
    result = generator.flatten_fields(
        {
            "education": [
                {
                    "degree": "B.E.",
                    "graduation_year": 2026,
                }
            ],
            "skills": ["Python", "Java"],
        }
    )

    assert (
        "education[0].degree",
        "B.E.",
    ) in result

    assert (
        "education[0].graduation_year",
        2026,
    ) in result

    assert ("skills[0]", "Python") in result
    assert ("skills[1]", "Java") in result


def test_flatten_preserves_empty_lists(generator):
    result = generator.flatten_fields(
        {
            "skills": [],
        }
    )

    assert result == [("skills", [])]


# ---------------------------------------------------------
# 2. Section-based matching
# ---------------------------------------------------------

def test_skill_is_found_inside_technical_skills_section(generator):
    source = make_source(
        "Technical Skills\n"
        "Python\n"
        "Java\n"
        "Academic Projects\n"
        "Machine Learning Project\n"
    )

    result = generator.create_field_evidence(
        field_name="skills[0]",
        value="Python",
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert len(result.evidence) == 1
    assert result.evidence[0].source_text == "Python"


def test_skill_outside_technical_skills_section_is_not_found(generator):
    source = make_source(
        "Professional Summary\n"
        "Python developer with experience.\n"
        "Technical Skills\n"
        "Java\n"
        "Academic Projects\n"
        "Project One\n"
    )

    result = generator.create_field_evidence(
        field_name="skills[0]",
        value="Python",
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND
    assert result.evidence == []


def test_project_title_is_found_inside_academic_projects(generator):
    source = make_source(
        "Technical Skills\n"
        "Python\n"
        "Academic Projects\n"
        "Geo Insight GPT\n"
        "Bank Fraud Detection\n"
        "Application Details\n"
    )

    result = generator.create_field_evidence(
        field_name="projects[0].title",
        value="Geo Insight GPT",
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert result.evidence[0].source_text == "Geo Insight GPT"


def test_project_title_outside_project_section_is_not_found(generator):
    source = make_source(
        "Professional Summary\n"
        "Worked on Geo Insight GPT.\n"
        "Academic Projects\n"
        "Bank Fraud Detection\n"
        "Application Details\n"
    )

    result = generator.create_field_evidence(
        field_name="projects[0].title",
        value="Geo Insight GPT",
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND


# ---------------------------------------------------------
# 3. Semester matching
# ---------------------------------------------------------

def test_semester_number_matches_exact_label(generator):
    source = make_source(
        "Semester 6: 9.54\n"
        "Semester 7: 9.16\n"
        "Semester 8: 7.06\n"
    )

    result = generator.create_field_evidence(
        field_name="semester_results[0].semester",
        value=6,
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert result.evidence[0].source_text == "Semester 6: 9.54"


def test_semester_number_does_not_match_larger_number(generator):
    source = make_source(
        "Semester 16: 9.54\n"
    )

    result = generator.create_field_evidence(
        field_name="semester_results[0].semester",
        value=6,
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND


def test_semester_number_does_not_match_cgpa(generator):
    source = make_source(
        "Final CGPA: 6.96/10\n"
    )

    result = generator.create_field_evidence(
        field_name="semester_results[0].semester",
        value=6,
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND


# ---------------------------------------------------------
# 4. Labelled-field verification
# ---------------------------------------------------------

def test_labelled_field_matching_finds_candidate_name(generator):
    source = make_source(
        "Name: Ada Lovelace\n"
    )

    result = generator.create_field_evidence(
        field_name="candidate_name",
        value="Ada Lovelace",
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert result.reason == EvidenceReason.VALUE_VERIFIED
    assert len(result.evidence) == 1


def test_identical_labelled_values_are_not_ambiguous(generator):
    source = make_source(
        "Graduation Year: 2023\n"
        "Graduation Year: 2023\n"
    )

    result = generator.create_field_evidence(
        field_name="graduation_year",
        value=2023,
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert result.reason == EvidenceReason.VALUE_VERIFIED
    assert len(result.evidence) == 2


def test_different_labelled_values_are_ambiguous(generator):
    source = make_source(
        "Graduation Year: 2023\n"
        "Graduation Year: 2024\n"
    )

    result = generator.create_field_evidence(
        field_name="graduation_year",
        value=2023,
        source=source,
    )

    assert result.status == EvidenceStatus.AMBIGUOUS
    assert result.reason == EvidenceReason.CONFLICTING_SOURCE_VALUES
    assert len(result.evidence) == 2


def test_conflicting_cgpa_values_are_ambiguous(generator):
    source = make_source(
        "Final CGPA: 6.96/10\n"
        "CGPA: 7.20/10\n"
    )

    result = generator.create_field_evidence(
        field_name="cgpa",
        value=6.96,
        source=source,
    )

    assert result.status == EvidenceStatus.AMBIGUOUS
    assert len(result.evidence) == 2


def test_numeric_formatting_is_normalized(generator):
    source = make_source(
        "Final CGPA: 6.960/10\n"
    )

    result = generator.create_field_evidence(
        field_name="cgpa",
        value=6.96,
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND


def test_labelled_value_mismatch_is_not_found(generator):
    source = make_source(
        "Graduation Year: 2024\n"
    )

    result = generator.create_field_evidence(
        field_name="graduation_year",
        value=2023,
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND
    assert result.reason == EvidenceReason.SOURCE_EVIDENCE_NOT_FOUND


# ---------------------------------------------------------
# 5. Missing and generic field handling
# ---------------------------------------------------------

def test_null_value_gets_value_not_provided_reason(generator):
    source = make_source("Name: Ada Lovelace")

    result = generator.create_field_evidence(
        field_name="phone",
        value=None,
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND
    assert result.reason == EvidenceReason.VALUE_NOT_PROVIDED


def test_empty_list_gets_value_not_provided_reason(generator):
    source = make_source("Skills: Python")

    result = generator.create_field_evidence(
        field_name="skills",
        value=[],
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND
    assert result.reason == EvidenceReason.VALUE_NOT_PROVIDED


def test_generic_matcher_is_used_when_no_label_exists(generator):
    source = make_source(
        "Email: ada@example.com\n"
    )

    result = generator.create_field_evidence(
        field_name="email",
        value="ada@example.com",
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert result.reason == EvidenceReason.VALUE_VERIFIED
    assert len(result.evidence) == 1


# ---------------------------------------------------------
# 6. Complete report generation integration
# ---------------------------------------------------------

def setup_temporary_project(
    tmp_path,
    monkeypatch,
    extraction_data,
    source_text,
):
    extraction_dir = tmp_path / "extraction"
    ingestion_dir = tmp_path / "ingestion"
    evidence_dir = tmp_path / "evidence"

    monkeypatch.setattr(
        generator_module,
        "EXTRACTION_DIR",
        extraction_dir,
    )

    monkeypatch.setattr(
        generator_module,
        "INGESTION_DIR",
        ingestion_dir,
    )

    monkeypatch.setattr(
        generator_module,
        "EVIDENCE_DIR",
        evidence_dir,
    )

    extraction_folder = extraction_dir / "resume"
    ingestion_folder = ingestion_dir / "resume"

    extraction_folder.mkdir(parents=True)
    ingestion_folder.mkdir(parents=True)

    extraction_path = (
        extraction_folder
        / "CANDTEST001_resume_structured.json"
    )

    ingestion_path = (
        ingestion_folder
        / "CANDTEST001_resume.json"
    )

    extraction_path.write_text(
        json.dumps(extraction_data),
        encoding="utf-8",
    )

    ingestion_path.write_text(
        json.dumps(make_ingestion_data(source_text)),
        encoding="utf-8",
    )

    return evidence_dir


def test_generate_complete_evidence_report(
    tmp_path,
    monkeypatch,
):
    extraction_data = make_extraction_data(
        {
            "candidate_name": "Ada Lovelace",
            "email": "ada@example.com",
        }
    )

    source_text = (
        "Name: Ada Lovelace\n"
        "Email: ada@example.com\n"
    )

    evidence_dir = setup_temporary_project(
        tmp_path,
        monkeypatch,
        extraction_data,
        source_text,
    )

    generator = EvidenceGenerator()

    report = generator.generate(
        candidate_id="CANDTEST001",
        document_type="resume",
    )

    assert report.candidate_id == "CANDTEST001"
    assert report.document_type == "resume"
    assert report.summary.total_fields == 2
    assert report.summary.found == 2
    assert report.summary.not_found == 0

    output_path = (
        evidence_dir
        / "resume"
        / "CANDTEST001_resume_evidence.json"
    )

    assert output_path.exists()

    saved_report = json.loads(
        output_path.read_text(encoding="utf-8")
    )

    assert saved_report["candidate_id"] == "CANDTEST001"
    assert len(saved_report["records"]) == 2


def test_generate_report_respects_overwrite_protection(
    tmp_path,
    monkeypatch,
):
    extraction_data = make_extraction_data(
        {
            "candidate_name": "Ada Lovelace",
        }
    )

    evidence_dir = setup_temporary_project(
        tmp_path,
        monkeypatch,
        extraction_data,
        "Name: Ada Lovelace\n",
    )

    generator = EvidenceGenerator()

    generator.generate(
        candidate_id="CANDTEST001",
        document_type="resume",
    )

    with pytest.raises(FileExistsError):
        generator.generate(
            candidate_id="CANDTEST001",
            document_type="resume",
        )

    # Explicit overwrite should succeed.
    report = generator.generate(
        candidate_id="CANDTEST001",
        document_type="resume",
        overwrite=True,
    )

    assert report.summary.found == 1


def test_generate_report_rejects_candidate_metadata_mismatch(
    tmp_path,
    monkeypatch,
):
    extraction_data = {
        "metadata": {
            "candidate_id": "CANDWRONG",
            "document_type": "resume",
        },
        "data": {
            "candidate_name": "Ada Lovelace",
        },
    }

    setup_temporary_project(
        tmp_path,
        monkeypatch,
        extraction_data,
        "Name: Ada Lovelace\n",
    )

    generator = EvidenceGenerator()

    with pytest.raises(ValueError, match="Candidate ID"):
        generator.generate(
            candidate_id="CANDTEST001",
            document_type="resume",
        )


def test_generate_report_rejects_document_type_mismatch(
    tmp_path,
    monkeypatch,
):
    extraction_data = {
        "metadata": {
            "candidate_id": "CANDTEST001",
            "document_type": "transcript",
        },
        "data": {
            "candidate_name": "Ada Lovelace",
        },
    }

    setup_temporary_project(
        tmp_path,
        monkeypatch,
        extraction_data,
        "Name: Ada Lovelace\n",
    )

    generator = EvidenceGenerator()

    with pytest.raises(ValueError, match="Document type"):
        generator.generate(
            candidate_id="CANDTEST001",
            document_type="resume",
        )
