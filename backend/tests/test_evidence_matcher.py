
import pytest

from backend.app.extraction.evidence_schemas import EvidenceStatus
from backend.app.validation.evidence_matcher import EvidenceMatcher
from backend.app.validation.source_tracker import (
    SourceDocument,
    SourcePage,
)


def make_source(page_texts):
    pages = [
        SourcePage(
            page_number=index,
            text=text,
            character_count=len(text),
        )
        for index, text in enumerate(page_texts, start=1)
    ]

    return SourceDocument(
        candidate_id="CANDTEST001",
        document_type="resume",
        file_name="CANDTEST001_resume.pdf",
        status="SUCCESS",
        page_count=len(pages),
        total_characters=sum(
            len(page.text) for page in pages
        ),
        pages=pages,
    )


@pytest.fixture
def matcher():
    return EvidenceMatcher()


# ---------------------------------------------------------
# Text normalization
# ---------------------------------------------------------

def test_normalize_text_lowercases_characters(matcher):
    normalized, offset_map = matcher.normalize_with_offsets(
        "ADA LOVELACE"
    )

    assert normalized == "ada lovelace"
    assert len(normalized) == len(offset_map)


def test_normalize_collapses_whitespace(matcher):
    normalized, offset_map = matcher.normalize_with_offsets(
        "Machine\n   Learning"
    )

    assert normalized == "machine learning"
    assert len(normalized) == len(offset_map)


def test_normalization_preserves_original_offsets(matcher):
    original = "Name:   Ada Lovelace"

    normalized, offset_map = matcher.normalize_with_offsets(
        original
    )

    position = normalized.index("ada")

    assert original[offset_map[position]:].startswith("Ada")


def test_normalization_handles_empty_text(matcher):
    normalized, offset_map = matcher.normalize_with_offsets("")

    assert normalized == ""
    assert offset_map == []


# ---------------------------------------------------------
# Occurrence matching
# ---------------------------------------------------------

def test_find_occurrence_case_insensitively(matcher):
    text = "Candidate Name: ADA LOVELACE"

    occurrences = matcher.find_occurrences(
        text,
        "ada lovelace",
    )

    assert len(occurrences) == 1

    start, end = occurrences[0]

    assert text[start:end] == "ADA LOVELACE"


def test_find_occurrence_with_line_break_normalization(matcher):
    text = "Skills: Machine\n   Learning"

    occurrences = matcher.find_occurrences(
        text,
        "Machine Learning",
    )

    assert len(occurrences) == 1

    start, end = occurrences[0]

    assert text[start:end] == "Machine\n   Learning"


def test_find_all_repeated_occurrences(matcher):
    text = "Python | Python | Python"

    occurrences = matcher.find_occurrences(
        text,
        "Python",
    )

    assert len(occurrences) == 3


def test_find_occurrences_respects_word_boundaries(matcher):
    text = "JavaScript and Java"

    occurrences = matcher.find_occurrences(
        text,
        "Java",
    )

    assert len(occurrences) == 1

    start, end = occurrences[0]

    assert text[start:end] == "Java"
    assert start == text.rfind("Java")


def test_find_occurrences_returns_empty_for_missing_value(matcher):
    occurrences = matcher.find_occurrences(
        "Python and Java",
        "C++",
    )

    assert occurrences == []


def test_find_occurrences_returns_empty_for_blank_value(matcher):
    assert matcher.find_occurrences(
        "Python",
        "",
    ) == []

    assert matcher.find_occurrences(
        "Python",
        "   ",
    ) == []


# ---------------------------------------------------------
# Source reference construction
# ---------------------------------------------------------

def test_build_reference_returns_complete_source_line(matcher):
    source = make_source(
        ["Name: Ada Lovelace\nDegree: Mathematics"]
    )

    reference = matcher.build_reference(
        source=source,
        page_number=1,
        start=6,
        end=18,
    )

    assert reference.source_text == "Name: Ada Lovelace"
    assert reference.page_number == 1
    assert reference.source_file == "CANDTEST001_resume.pdf"
    assert reference.start_char == 0
    assert reference.end_char == len(reference.source_text)


def test_build_reference_rejects_missing_page(matcher):
    source = make_source(["Name: Ada Lovelace"])

    with pytest.raises(ValueError, match="not found"):
        matcher.build_reference(
            source=source,
            page_number=2,
            start=0,
            end=4,
        )


# ---------------------------------------------------------
# Evidence search
# ---------------------------------------------------------

def test_find_evidence_on_single_page(matcher):
    source = make_source(
        ["Name: Ada Lovelace\nEmail: ada@example.com"]
    )

    references = matcher.find_evidence(
        "Ada Lovelace",
        source,
    )

    assert len(references) == 1
    assert references[0].source_text == "Name: Ada Lovelace"


def test_find_evidence_across_multiple_pages(matcher):
    source = make_source(
        [
            "Name: Ada Lovelace",
            "Candidate: Ada Lovelace",
        ]
    )

    references = matcher.find_evidence(
        "Ada Lovelace",
        source,
    )

    assert len(references) == 2
    assert references[0].page_number == 1
    assert references[1].page_number == 2


def test_find_evidence_returns_empty_for_none(matcher):
    source = make_source(["Name: Ada Lovelace"])

    assert matcher.find_evidence(None, source) == []


def test_find_evidence_returns_empty_for_missing_value(matcher):
    source = make_source(["Name: Ada Lovelace"])

    assert matcher.find_evidence(
        "Grace Hopper",
        source,
    ) == []


def test_find_evidence_preserves_source_offsets(matcher):
    text = "Candidate Name: Ada Lovelace"

    source = make_source([text])

    references = matcher.find_evidence(
        "Ada Lovelace",
        source,
    )

    reference = references[0]

    assert text[
        reference.start_char:reference.end_char
    ] == reference.source_text


# ---------------------------------------------------------
# Scalar field matching
# ---------------------------------------------------------

def test_match_scalar_field_found(matcher):
    source = make_source(
        ["Email: ada@example.com"]
    )

    result = matcher.match_field(
        field_name="email",
        value="ada@example.com",
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert len(result.evidence) == 1


def test_match_scalar_field_not_found(matcher):
    source = make_source(
        ["Email: ada@example.com"]
    )

    result = matcher.match_field(
        field_name="phone",
        value="9999999999",
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND
    assert result.evidence == []


# ---------------------------------------------------------
# List field matching
# ---------------------------------------------------------

def test_match_list_all_values_found(matcher):
    source = make_source(
        ["Python Java SQL"]
    )

    result = matcher.match_field(
        field_name="skills",
        value=["Python", "Java", "SQL"],
        source=source,
    )

    assert result.status == EvidenceStatus.FOUND
    assert len(result.evidence) == 3


def test_match_list_partially_supported(matcher):
    source = make_source(
        ["Python Java"]
    )

    result = matcher.match_field(
        field_name="skills",
        value=["Python", "Java", "Kubernetes"],
        source=source,
    )

    assert result.status == EvidenceStatus.PARTIAL
    assert len(result.evidence) == 2


def test_match_list_no_values_found(matcher):
    source = make_source(
        ["Python Java"]
    )

    result = matcher.match_field(
        field_name="skills",
        value=["Kubernetes", "Terraform"],
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND
    assert result.evidence == []


def test_match_empty_list_returns_not_found(matcher):
    source = make_source(
        ["Python Java"]
    )

    result = matcher.match_field(
        field_name="skills",
        value=[],
        source=source,
    )

    assert result.status == EvidenceStatus.NOT_FOUND
    assert result.evidence == []
