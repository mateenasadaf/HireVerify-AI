
import pytest

from backend.app.rag.unsupported_question_handler import (
    UnsupportedQuestionHandler,
)


@pytest.fixture
def handler():
    return UnsupportedQuestionHandler()


@pytest.fixture
def valid_context():
    return {
        "status": "success",
        "context": "Relevant institutional policy evidence.",
        "sources": [
            {
                "citation_id": "S1",
                "similarity_score": 0.85,
            },
            {
                "citation_id": "S2",
                "similarity_score": 0.72,
            },
        ],
    }


def test_accepts_sufficient_evidence(handler, valid_context):
    result = handler.evaluate(valid_context)

    assert result["is_supported"] is True
    assert result["reason"] == "sufficient_retrieval_evidence"
    assert result["best_similarity"] == 0.85


def test_rejects_no_retrieval_results(handler):
    result = handler.evaluate({
        "status": "no_results",
        "context": "",
        "sources": [],
    })

    assert result["is_supported"] is False
    assert result["reason"] == "no_retrieval_results"


def test_rejects_empty_context(handler):
    result = handler.evaluate({
        "status": "success",
        "context": "",
        "sources": [
            {"citation_id": "S1", "similarity_score": 0.9}
        ],
    })

    assert result["reason"] == "empty_context"


def test_rejects_empty_sources(handler):
    result = handler.evaluate({
        "status": "success",
        "context": "Some context.",
        "sources": [],
    })

    assert result["reason"] == "no_sources"


def test_rejects_low_similarity(handler):
    result = handler.evaluate({
        "status": "success",
        "context": "Weakly relevant evidence.",
        "sources": [
            {"citation_id": "S1", "similarity_score": 0.45}
        ],
    })

    assert result["is_supported"] is False
    assert result["reason"] == "insufficient_similarity"


def test_accepts_exact_threshold(valid_context):
    handler = UnsupportedQuestionHandler(min_similarity=0.60)

    valid_context["sources"] = [
        {"citation_id": "S1", "similarity_score": 0.60}
    ]

    result = handler.evaluate(valid_context)

    assert result["is_supported"] is True


def test_rejects_when_all_sources_are_below_threshold(
    handler, valid_context
):
    valid_context["sources"] = [
        {"citation_id": "S1", "similarity_score": 0.59},
        {"citation_id": "S2", "similarity_score": 0.40},
    ]

    result = handler.evaluate(valid_context)

    assert result["is_supported"] is False
    assert result["reason"] == "insufficient_similarity"


def test_uses_best_similarity(valid_context):
    handler = UnsupportedQuestionHandler(min_similarity=0.60)

    valid_context["sources"] = [
        {"citation_id": "S1", "similarity_score": 0.30},
        {"citation_id": "S2", "similarity_score": 0.75},
    ]

    result = handler.evaluate(valid_context)

    assert result["is_supported"] is True
    assert result["best_similarity"] == 0.75


def test_rejects_invalid_similarity_score(handler, valid_context):
    valid_context["sources"][0]["similarity_score"] = "high"

    with pytest.raises(ValueError):
        handler.evaluate(valid_context)


def test_rejects_boolean_similarity_score(handler, valid_context):
    valid_context["sources"][0]["similarity_score"] = True

    with pytest.raises(ValueError):
        handler.evaluate(valid_context)


def test_rejects_out_of_range_similarity(handler, valid_context):
    valid_context["sources"][0]["similarity_score"] = 1.5

    with pytest.raises(ValueError):
        handler.evaluate(valid_context)


def test_rejects_invalid_threshold():
    with pytest.raises(ValueError):
        UnsupportedQuestionHandler(min_similarity=1.5)


def test_rejects_negative_threshold():
    with pytest.raises(ValueError):
        UnsupportedQuestionHandler(min_similarity=-0.1)


def test_rejects_boolean_threshold():
    with pytest.raises(TypeError):
        UnsupportedQuestionHandler(min_similarity=True)


def test_rejects_non_dictionary_input(handler):
    with pytest.raises(TypeError):
        handler.evaluate("invalid")


def test_rejects_missing_required_fields(handler):
    with pytest.raises(ValueError):
        handler.evaluate({"status": "success"})
