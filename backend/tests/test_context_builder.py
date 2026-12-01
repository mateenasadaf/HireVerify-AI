
import pytest

from backend.app.rag.context_builder import ContextBuilder


@pytest.fixture
def retrieval_result():
    return {
        "query": "What are the recruitment eligibility requirements?",
        "status": "success",
        "total_results": 2,
        "results": [
            {
                "chunk_id": "chunk-1",
                "text": "Candidates must satisfy the stated eligibility criteria.",
                "metadata": {
                    "document_id": "HV-REC-001",
                    "source_id": "source-001",
                    "page_number": 2,
                    "chunk_index": 0,
                },
                "similarity_score": 0.95,
                "source_reference": {
                    "chunk_id": "chunk-1",
                    "document_id": "HV-REC-001",
                    "source_id": "source-001",
                    "page_number": 2,
                    "chunk_index": 0,
                },
            },
            {
                "chunk_id": "chunk-2",
                "text": "Applicants must provide the required documents.",
                "metadata": {
                    "document_id": "HV-REC-002",
                    "source_id": "source-002",
                    "page_number": 4,
                    "chunk_index": 1,
                },
                "similarity_score": 0.80,
                "source_reference": {
                    "chunk_id": "chunk-2",
                    "document_id": "HV-REC-002",
                    "source_id": "source-002",
                    "page_number": 4,
                    "chunk_index": 1,
                },
            },
        ],
    }


def test_builds_context_from_retrieved_chunks(retrieval_result):
    result = ContextBuilder().build(retrieval_result)

    assert result["status"] == "success"
    assert result["included_chunks"] == 2
    assert "Candidates must satisfy" in result["context"]
    assert "Applicants must provide" in result["context"]


def test_assigns_source_labels(retrieval_result):
    result = ContextBuilder().build(retrieval_result)

    assert "[S1]" in result["context"]
    assert "[S2]" in result["context"]
    assert result["sources"][0]["citation_id"] == "S1"
    assert result["sources"][1]["citation_id"] == "S2"


def test_preserves_source_references(retrieval_result):
    result = ContextBuilder().build(retrieval_result)

    source = result["sources"][0]["source_reference"]

    assert source["chunk_id"] == "chunk-1"
    assert source["document_id"] == "HV-REC-001"
    assert source["source_id"] == "source-001"
    assert source["page_number"] == 2
    assert source["chunk_index"] == 0


def test_preserves_similarity_scores(retrieval_result):
    result = ContextBuilder().build(retrieval_result)

    assert result["sources"][0]["similarity_score"] == 0.95
    assert result["sources"][1]["similarity_score"] == 0.80


def test_returns_empty_context_when_no_results():
    retrieval = {
        "query": "Unknown policy",
        "status": "no_results",
        "results": [],
    }

    result = ContextBuilder().build(retrieval)

    assert result["status"] == "no_results"
    assert result["context"] == ""
    assert result["sources"] == []
    assert result["included_chunks"] == 0


def test_respects_max_chunks(retrieval_result):
    result = ContextBuilder(max_chunks=1).build(retrieval_result)

    assert result["included_chunks"] == 1
    assert result["omitted_chunks"] == 1
    assert "[S1]" in result["context"]
    assert "[S2]" not in result["context"]


def test_respects_max_context_characters(retrieval_result):
    result = ContextBuilder(max_context_chars=20).build(retrieval_result)

    assert result["included_chunks"] == 0
    assert result["status"] == "no_results"
    assert result["context"] == ""


def test_skips_empty_chunk_text(retrieval_result):
    retrieval_result["results"][0]["text"] = "   "

    result = ContextBuilder().build(retrieval_result)

    assert result["included_chunks"] == 1
    assert result["sources"][0]["chunk_id"] == "chunk-2"


def test_rejects_non_dictionary_input():
    with pytest.raises(TypeError):
        ContextBuilder().build("invalid")


def test_rejects_missing_status():
    with pytest.raises(ValueError):
        ContextBuilder().build({"results": []})


def test_rejects_non_list_results():
    with pytest.raises(TypeError):
        ContextBuilder().build({
            "status": "success",
            "results": "invalid",
        })


def test_rejects_non_dictionary_chunk(retrieval_result):
    retrieval_result["results"][0] = "invalid"

    with pytest.raises(TypeError):
        ContextBuilder().build(retrieval_result)


def test_rejects_non_string_chunk_text(retrieval_result):
    retrieval_result["results"][0]["text"] = 123

    with pytest.raises(TypeError):
        ContextBuilder().build(retrieval_result)


def test_validates_max_chunks():
    with pytest.raises(ValueError):
        ContextBuilder(max_chunks=0)


def test_validates_max_context_chars():
    with pytest.raises(ValueError):
        ContextBuilder(max_context_chars=0)


def test_rejects_boolean_configuration():
    with pytest.raises(TypeError):
        ContextBuilder(max_chunks=True)
