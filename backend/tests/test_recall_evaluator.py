
import pytest

from backend.app.evaluation.recall_evaluator import (
    calculate_recall_at_k,
    extract_document_ids,
    rank_unique_documents,
)


def test_recall_at_k_all_relevant_documents_found():
    ranked = ["DOC-A", "DOC-B", "DOC-C"]
    relevant = {"DOC-A", "DOC-C"}

    result = calculate_recall_at_k(
        ranked_document_ids=ranked,
        relevant_document_ids=relevant,
        k=3,
    )

    assert result["recall"] == 1.0
    assert result["relevant_documents_found"] == 2


def test_recall_at_k_one_relevant_document_found():
    ranked = ["DOC-X", "DOC-A", "DOC-Y"]
    relevant = {"DOC-A", "DOC-B"}

    result = calculate_recall_at_k(
        ranked_document_ids=ranked,
        relevant_document_ids=relevant,
        k=2,
    )

    assert result["recall"] == 0.5
    assert result["relevant_documents_found"] == 1


def test_recall_at_k_no_relevant_documents_found():
    ranked = ["DOC-X", "DOC-Y"]
    relevant = {"DOC-A", "DOC-B"}

    result = calculate_recall_at_k(
        ranked_document_ids=ranked,
        relevant_document_ids=relevant,
        k=2,
    )

    assert result["recall"] == 0.0


def test_recall_at_k_does_not_exceed_k():
    ranked = ["DOC-A", "DOC-B", "DOC-C"]
    relevant = {"DOC-A", "DOC-B", "DOC-C"}

    result = calculate_recall_at_k(
        ranked_document_ids=ranked,
        relevant_document_ids=relevant,
        k=2,
    )

    assert result["recall"] == pytest.approx(2 / 3)
    assert result["unique_documents_returned"] == 2


def test_recall_rejects_invalid_k():
    with pytest.raises(ValueError):
        calculate_recall_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids={"DOC-A"},
            k=0,
        )


def test_recall_rejects_empty_relevance_set():
    with pytest.raises(ValueError):
        calculate_recall_at_k(
            ranked_document_ids=["DOC-A"],
            relevant_document_ids=set(),
            k=1,
        )


def test_rank_unique_documents_preserves_first_occurrence():
    results = [
        {"metadata": {"document_id": "DOC-A"}},
        {"metadata": {"document_id": "DOC-A"}},
        {"metadata": {"document_id": "DOC-B"}},
        {"metadata": {"document_id": "DOC-C"}},
        {"metadata": {"document_id": "DOC-B"}},
    ]

    assert rank_unique_documents(results) == [
        "DOC-A",
        "DOC-B",
        "DOC-C",
    ]


def test_rank_unique_documents_ignores_missing_document_ids():
    results = [
        {"metadata": {"document_id": "DOC-A"}},
        {"metadata": {}},
        {"metadata": None},
        {"metadata": {"document_id": "DOC-B"}},
    ]

    assert rank_unique_documents(results) == [
        "DOC-A",
        "DOC-B",
    ]


def test_extract_document_ids_from_list():
    result = extract_document_ids(
        ["DOC-A", "DOC-B"]
    )

    assert result == {"DOC-A", "DOC-B"}


def test_extract_document_ids_from_dictionary():
    result = extract_document_ids({
        "DOC-A": {"rationale": "Direct evidence"},
        "DOC-B": {"rationale": "Supporting evidence"},
    })

    assert result == {"DOC-A", "DOC-B"}


def test_extract_document_ids_from_object_list():
    result = extract_document_ids([
        {"document_id": "DOC-A"},
        {"id": "DOC-B"},
    ])

    assert result == {"DOC-A", "DOC-B"}


def test_extract_document_ids_handles_empty_values():
    assert extract_document_ids(None) == set()
    assert extract_document_ids([]) == set()
    assert extract_document_ids({}) == set()
