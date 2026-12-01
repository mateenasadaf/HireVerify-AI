
import pytest

from backend.app.evaluation.precision_evaluator import (
    calculate_precision_at_k,
)


def test_precision_at_k_all_retrieved_documents_relevant():
    result = calculate_precision_at_k(
        ranked_document_ids=["DOC-A", "DOC-B", "DOC-C"],
        relevant_document_ids={"DOC-A", "DOC-B"},
        k=2,
    )

    assert result["precision"] == 1.0
    assert result["relevant_documents_found"] == 2


def test_precision_at_k_half_documents_relevant():
    result = calculate_precision_at_k(
        ranked_document_ids=["DOC-A", "DOC-X", "DOC-Y"],
        relevant_document_ids={"DOC-A", "DOC-B"},
        k=2,
    )

    assert result["precision"] == 0.5
    assert result["relevant_documents_found"] == 1


def test_precision_at_k_no_relevant_documents():
    result = calculate_precision_at_k(
        ranked_document_ids=["DOC-X", "DOC-Y"],
        relevant_document_ids={"DOC-A"},
        k=2,
    )

    assert result["precision"] == 0.0


def test_precision_uses_k_as_fixed_denominator():
    result = calculate_precision_at_k(
        ranked_document_ids=["DOC-A", "DOC-B"],
        relevant_document_ids={"DOC-A", "DOC-B"},
        k=5,
    )

    assert result["precision"] == 0.4
    assert result["precision_denominator"] == 5
    assert result["unique_documents_returned"] == 2
    assert result["fewer_than_k_documents_available"] is True


def test_precision_when_exactly_k_documents_available():
    result = calculate_precision_at_k(
        ranked_document_ids=["DOC-A", "DOC-B", "DOC-X"],
        relevant_document_ids={"DOC-A", "DOC-B"},
        k=3,
    )

    assert result["precision"] == pytest.approx(2 / 3)
    assert result["fewer_than_k_documents_available"] is False


def test_precision_ignores_relevant_documents_outside_top_k():
    result = calculate_precision_at_k(
        ranked_document_ids=[
            "DOC-X",
            "DOC-A",
            "DOC-B",
        ],
        relevant_document_ids={"DOC-A", "DOC-B"},
        k=1,
    )

    assert result["precision"] == 0.0
    assert result["matched_relevant_document_ids"] == []


def test_precision_returns_matched_document_ids():
    result = calculate_precision_at_k(
        ranked_document_ids=["DOC-A", "DOC-B", "DOC-X"],
        relevant_document_ids={"DOC-A", "DOC-B"},
        k=3,
    )

    assert result["matched_relevant_document_ids"] == [
        "DOC-A",
        "DOC-B",
    ]


def test_precision_rejects_zero_k():
    with pytest.raises(ValueError):
        calculate_precision_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids={"DOC-A"},
            k=0,
        )


def test_precision_rejects_negative_k():
    with pytest.raises(ValueError):
        calculate_precision_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids={"DOC-A"},
            k=-1,
        )


def test_precision_rejects_empty_relevance_set():
    with pytest.raises(ValueError):
        calculate_precision_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids=set(),
            k=1,
        )
