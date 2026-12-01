
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.app.rag.grounded_response_generator import (
    GroundedResponseGenerator,
)


@pytest.fixture
def sources():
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


@pytest.fixture
def context_result(sources):
    return {
        "status": "success",
        "query": "What are the eligibility requirements?",
        "context": (
            "[S1] First policy evidence.\n"
            "[S2] Second policy evidence."
        ),
        "sources": sources,
        "total_retrieved": 2,
        "included_chunks": 2,
        "omitted_chunks": 0,
    }


def make_generator(answer):
    llm = MagicMock()
    llm.invoke.return_value = SimpleNamespace(
        content=answer,
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        },
    )

    generator = GroundedResponseGenerator(
        llm=llm,
        model_name="test-model",
    )

    return generator, llm


def test_generator_attaches_single_citation(context_result):
    generator, _ = make_generator(
        "Candidates must meet the requirements [S1]."
    )

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["status"] == "success"
    assert result["citation_count"] == 1
    assert result["citations"][0]["citation_id"] == "S1"


def test_generator_attaches_multiple_citations(context_result):
    generator, _ = make_generator(
        "First requirement [S1]. Second requirement [S2]."
    )

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["citation_count"] == 2
    assert [
        citation["citation_id"]
        for citation in result["citations"]
    ] == ["S1", "S2"]


def test_generator_preserves_citation_source_metadata(context_result):
    generator, _ = make_generator("Policy requirement [S1].")

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    citation = result["citations"][0]

    assert citation["chunk_id"] == "chunk_001"
    assert citation["source_reference"]["document_id"] == "DOC001"
    assert citation["similarity_score"] == 0.91


def test_generator_reports_invalid_citations(context_result):
    generator, _ = make_generator(
        "The policy requires this [S1]. Unknown source [S9]."
    )

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["citation_count"] == 1
    assert result["invalid_citations"] == ["S9"]


def test_generator_reports_uncited_sources(context_result):
    generator, _ = make_generator(
        "The policy requires this [S1]."
    )

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["uncited_sources"] == ["S2"]


def test_generator_preserves_answer(context_result):
    answer = "The eligibility requirement is documented [S1]."
    generator, _ = make_generator(answer)

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["answer"] == answer


def test_generator_preserves_model_and_usage(context_result):
    generator, _ = make_generator("Policy requirement [S1].")

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["model"] == "test-model"
    assert result["usage"]["total_tokens"] == 150


def test_generator_calls_llm_once(context_result):
    generator, llm = make_generator("Policy requirement [S1].")

    generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    llm.invoke.assert_called_once()


def test_no_context_returns_empty_citation_fields():
    generator, llm = make_generator("This should not be returned.")

    result = generator.generate(
        "What are the eligibility requirements?",
        {
            "status": "no_results",
            "context": "",
            "sources": [],
        },
    )

    assert result["status"] == "no_context"
    assert result["citations"] == []
    assert result["citation_count"] == 0
    assert result["invalid_citations"] == []
    assert result["uncited_sources"] == []
    assert result["model"] is None
    llm.invoke.assert_not_called()


def test_empty_context_skips_llm(sources):
    generator, llm = make_generator("Unused answer.")

    result = generator.generate(
        "What are the eligibility requirements?",
        {
            "status": "success",
            "context": "",
            "sources": sources,
        },
    )

    assert result["status"] == "no_context"
    assert result["citations"] == []
    llm.invoke.assert_not_called()


def test_repeated_citation_marker_is_attached_once(context_result):
    generator, _ = make_generator(
        "First statement [S1]. Another statement [S1]."
    )

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["citation_count"] == 1
    assert result["citations"][0]["citation_id"] == "S1"


def test_generator_handles_answer_without_citations(context_result):
    generator, _ = make_generator(
        "The available context discusses eligibility requirements."
    )

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["status"] == "success"
    assert result["citations"] == []
    assert result["citation_count"] == 0
    assert result["uncited_sources"] == ["S1", "S2"]


def test_generator_preserves_source_list(context_result, sources):
    generator, _ = make_generator("Policy requirement [S1].")

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["sources"] == sources

def test_generator_rejects_low_similarity_evidence(context_result):
    generator, llm = make_generator(
        "This should never be generated [S1]."
    )

    context_result["sources"][0]["similarity_score"] = 0.40
    context_result["sources"][1]["similarity_score"] = 0.50

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["status"] == "unsupported"
    assert result["unsupported_reason"] == "insufficient_similarity"
    assert result["citations"] == []
    assert result["model"] is None
    assert result["usage"] == {}

    llm.invoke.assert_not_called()


def test_generator_accepts_threshold_evidence(context_result):
    generator, llm = make_generator(
        "The requirement is documented [S1]."
    )

    context_result["sources"][0]["similarity_score"] = 0.60
    context_result["sources"][1]["similarity_score"] = 0.40

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["status"] == "success"
    assert result["evidence_check"]["is_supported"] is True

    llm.invoke.assert_called_once()


def test_generator_returns_unsupported_reason(context_result):
    generator, llm = make_generator("Unused response.")

    context_result["sources"][0]["similarity_score"] = 0.20
    context_result["sources"][1]["similarity_score"] = 0.30

    result = generator.generate(
        "What are the eligibility requirements?",
        context_result,
    )

    assert result["unsupported_reason"] == "insufficient_similarity"
    assert result["evidence_check"]["best_similarity"] == 0.30
    assert result["answer"] == (
        generator.unsupported_question_handler.UNSUPPORTED_MESSAGE
    )

    llm.invoke.assert_not_called()


def test_generator_rejects_invalid_similarity_before_llm(
    context_result,
):
    generator, llm = make_generator("Unused response.")

    context_result["sources"][0]["similarity_score"] = "invalid"

    with pytest.raises(ValueError):
        generator.generate(
            "What are the eligibility requirements?",
            context_result,
        )

    llm.invoke.assert_not_called()

