
import pytest

from backend.app.evaluation.mrr_evaluator import (
    calculate_reciprocal_rank_at_k,
)


def test_first_relevant_document_at_rank_one():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=["DOC-A", "DOC-B"],
        relevant_document_ids={"DOC-A"},
        k=2,
    )

    assert result["reciprocal_rank"] == 1.0
    assert result["first_relevant_rank"] == 1


def test_first_relevant_document_at_rank_two():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=["DOC-X", "DOC-A"],
        relevant_document_ids={"DOC-A"},
        k=2,
    )

    assert result["reciprocal_rank"] == 0.5
    assert result["first_relevant_rank"] == 2


def test_first_relevant_document_at_rank_three():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=[
            "DOC-X",
            "DOC-Y",
            "DOC-A",
        ],
        relevant_document_ids={"DOC-A"},
        k=3,
    )

    assert result["reciprocal_rank"] == pytest.approx(1 / 3)
    assert result["first_relevant_rank"] == 3


def test_no_relevant_document_in_top_k():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=[
            "DOC-X",
            "DOC-Y",
            "DOC-A",
        ],
        relevant_document_ids={"DOC-A"},
        k=2,
    )

    assert result["reciprocal_rank"] == 0.0
    assert result["first_relevant_rank"] is None
    assert result["relevant_document_found"] is False


def test_first_relevant_document_after_k_is_not_counted():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=[
            "DOC-X",
            "DOC-Y",
            "DOC-A",
        ],
        relevant_document_ids={"DOC-A"},
        k=2,
    )

    assert result["reciprocal_rank"] == 0.0


def test_uses_first_relevant_document_only():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=[
            "DOC-A",
            "DOC-B",
            "DOC-C",
        ],
        relevant_document_ids={
            "DOC-A",
            "DOC-B",
            "DOC-C",
        },
        k=3,
    )

    assert result["reciprocal_rank"] == 1.0
    assert result["first_relevant_rank"] == 1
    assert result["first_relevant_document_id"] == "DOC-A"


def test_k_larger_than_available_documents():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=["DOC-X", "DOC-A"],
        relevant_document_ids={"DOC-A"},
        k=5,
    )

    assert result["reciprocal_rank"] == 0.5
    assert result["ranked_documents_checked"] == 2


def test_empty_ranking_returns_zero():
    result = calculate_reciprocal_rank_at_k(
        ranked_document_ids=[],
        relevant_document_ids={"DOC-A"},
        k=5,
    )

    assert result["reciprocal_rank"] == 0.0
    assert result["first_relevant_rank"] is None


def test_zero_k_is_rejected():
    with pytest.raises(ValueError):
        calculate_reciprocal_rank_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids={"DOC-A"},
            k=0,
        )


def test_negative_k_is_rejected():
    with pytest.raises(ValueError):
        calculate_reciprocal_rank_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids={"DOC-A"},
            k=-1,
        )


def test_empty_relevance_set_is_rejected():
    with pytest.raises(ValueError):
        calculate_reciprocal_rank_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids=set(),
            k=1,
        )
