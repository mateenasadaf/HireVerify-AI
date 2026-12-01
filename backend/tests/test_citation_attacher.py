
import pytest

from backend.app.rag.citation_attacher import CitationAttacher


@pytest.fixture
def attacher():
    return CitationAttacher()


@pytest.fixture
def sample_sources():
    return [
        {
            "citation_id": "S1",
            "chunk_id": "chunk_001",
            "source_reference": {
                "document_id": "DOC001",
                "source_id": "POLICY001",
                "page_number": 2,
                "chunk_index": 0,
            },
            "similarity_score": 0.91,
        },
        {
            "citation_id": "S2",
            "chunk_id": "chunk_002",
            "source_reference": {
                "document_id": "DOC002",
                "source_id": "POLICY002",
                "page_number": 4,
                "chunk_index": 1,
            },
            "similarity_score": 0.86,
        },
    ]


def test_attaches_single_citation(attacher, sample_sources):
    result = attacher.attach(
        "Candidates must meet the criteria [S1].",
        sample_sources,
    )

    assert result["status"] == "success"
    assert result["citation_count"] == 1
    assert result["citations"][0]["citation_id"] == "S1"


def test_attaches_multiple_citations(attacher, sample_sources):
    result = attacher.attach(
        "First requirement [S1]. Second requirement [S2].",
        sample_sources,
    )

    assert result["citation_count"] == 2
    assert [
        item["citation_id"] for item in result["citations"]
    ] == ["S1", "S2"]


def test_preserves_citation_order(attacher, sample_sources):
    result = attacher.attach(
        "Second source [S2]. First source [S1].",
        sample_sources,
    )

    assert [
        item["citation_id"] for item in result["citations"]
    ] == ["S2", "S1"]


def test_duplicate_markers_create_one_citation_record(
    attacher, sample_sources
):
    result = attacher.attach(
        "Requirement [S1]. More details [S1].",
        sample_sources,
    )

    assert result["citation_count"] == 1


def test_preserves_original_answer(attacher, sample_sources):
    answer = "Candidates must meet the criteria [S1]."

    result = attacher.attach(answer, sample_sources)

    assert result["answer"] == answer


def test_preserves_source_reference(attacher, sample_sources):
    result = attacher.attach("Requirement [S1].", sample_sources)

    citation = result["citations"][0]

    assert citation["source_reference"] == (
        sample_sources[0]["source_reference"]
    )


def test_preserves_chunk_id(attacher, sample_sources):
    result = attacher.attach("Requirement [S1].", sample_sources)

    assert result["citations"][0]["chunk_id"] == "chunk_001"


def test_preserves_similarity_score(attacher, sample_sources):
    result = attacher.attach("Requirement [S1].", sample_sources)

    assert result["citations"][0]["similarity_score"] == 0.91


def test_reports_unknown_citation(attacher, sample_sources):
    result = attacher.attach(
        "Requirement [S3].",
        sample_sources,
    )

    assert result["invalid_citations"] == ["S3"]
    assert result["citation_count"] == 0


def test_reports_mixed_valid_and_invalid_citations(
    attacher, sample_sources
):
    result = attacher.attach(
        "First [S1]. Unknown [S9]. Second [S2].",
        sample_sources,
    )

    assert result["citation_count"] == 2
    assert result["invalid_citations"] == ["S9"]


def test_reports_uncited_sources(attacher, sample_sources):
    result = attacher.attach(
        "Only the first source is cited [S1].",
        sample_sources,
    )

    assert result["uncited_sources"] == ["S2"]


def test_reports_all_sources_uncited(attacher, sample_sources):
    result = attacher.attach(
        "No citations are present.",
        sample_sources,
    )

    assert result["citations"] == []
    assert result["uncited_sources"] == ["S1", "S2"]


def test_handles_empty_source_list(attacher):
    result = attacher.attach(
        "An answer without source references.",
        [],
    )

    assert result["citations"] == []
    assert result["invalid_citations"] == []
    assert result["uncited_sources"] == []


def test_handles_no_citation_markers(attacher, sample_sources):
    result = attacher.attach(
        "This answer contains no citation markers.",
        sample_sources,
    )

    assert result["citation_count"] == 0
    assert result["uncited_sources"] == ["S1", "S2"]


def test_rejects_empty_answer(attacher, sample_sources):
    with pytest.raises(ValueError):
        attacher.attach("", sample_sources)


def test_rejects_non_string_answer(attacher, sample_sources):
    with pytest.raises(TypeError):
        attacher.attach(None, sample_sources)


def test_rejects_non_list_sources(attacher):
    with pytest.raises(TypeError):
        attacher.attach("Answer [S1].", None)


def test_rejects_non_dictionary_source(attacher):
    with pytest.raises(TypeError):
        attacher.attach("Answer [S1].", ["invalid"])


def test_rejects_invalid_citation_id(attacher):
    sources = [
        {
            "citation_id": "SOURCE1",
            "chunk_id": "chunk_001",
        }
    ]

    with pytest.raises(ValueError):
        attacher.attach("Answer.", sources)


def test_rejects_duplicate_source_ids(attacher):
    sources = [
        {"citation_id": "S1"},
        {"citation_id": "S1"},
    ]

    with pytest.raises(ValueError):
        attacher.attach("Answer [S1].", sources)


def test_ignores_malformed_marker(attacher, sample_sources):
    result = attacher.attach(
        "Malformed [S] and [S-1] markers.",
        sample_sources,
    )

    assert result["citation_count"] == 0
    assert result["invalid_citations"] == []
