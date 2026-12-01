
import numpy as np
import pytest

from backend.app.rag.embedding_config import EmbeddingConfig
from backend.app.rag.semantic_retriever import SemanticRetriever


class FakeEmbeddingGenerator:
    dimension = 384

    def generate(self, texts):
        vectors = np.zeros((len(texts), 384), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors


class FakeCollection:
    def __init__(self, results=None, count=3):
        self.results = results or {
            "ids": [["chunk-1", "chunk-2"]],
            "documents": [
                ["Recruitment policy text", "Eligibility requirements"]
            ],
            "metadatas": [[
                {
                    "document_id": "HV-REC-001",
                    "source_id": "source-001",
                    "page_number": 2,
                    "chunk_index": 0,
                },
                {
                    "document_id": "HV-REC-002",
                    "source_id": "source-002",
                    "page_number": 4,
                    "chunk_index": 1,
                },
            ]],
            "distances": [[0.05, 0.20]],
        }

        self.record_count = count
        self.last_query = None

    def count(self):
        return self.record_count

    def query(self, **kwargs):
        self.last_query = kwargs
        return self.results


class FakeStore:
    def __init__(self, collection):
        self.collection = collection


@pytest.fixture
def retriever():
    config = EmbeddingConfig()

    collection = FakeCollection()
    store = FakeStore(collection)

    engine = SemanticRetriever(
        config=config,
        store=store,
        embedding_generator=FakeEmbeddingGenerator(),
    )

    return engine


# ---------------------------------------------------------
# QUERY VALIDATION
# ---------------------------------------------------------

def test_rejects_empty_query(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


def test_rejects_non_string_query(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve(123)


def test_strips_query_whitespace(retriever):
    result = retriever.retrieve("  recruitment eligibility  ")

    assert result["query"] == "recruitment eligibility"


# ---------------------------------------------------------
# TOP-K VALIDATION
# ---------------------------------------------------------

def test_rejects_zero_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("recruitment", top_k=0)


def test_rejects_negative_top_k(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("recruitment", top_k=-1)


def test_rejects_top_k_above_limit(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("recruitment", top_k=101)


def test_rejects_non_integer_top_k(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve("recruitment", top_k=2.5)


# ---------------------------------------------------------
# METADATA FILTER VALIDATION
# ---------------------------------------------------------

def test_rejects_non_dictionary_filters(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve(
            "recruitment",
            filters="HV-REC-001",
        )


def test_rejects_empty_filter_key(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "recruitment",
            filters={" ": "India"},
        )


def test_rejects_none_filter_value(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "recruitment",
            filters={"jurisdiction": None},
        )


def test_rejects_nested_filter_values(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "recruitment",
            filters={"category": ["HR", "Legal"]},
        )


def test_passes_valid_metadata_filters(retriever):
    filters = {"document_id": "HV-REC-001"}

    retriever.retrieve(
        "recruitment",
        filters=filters,
    )

    assert retriever.store.collection.last_query["where"] == filters


# ---------------------------------------------------------
# EMBEDDING GENERATION
# ---------------------------------------------------------

def test_generates_384_dimension_query_embedding(retriever):
    vector = retriever.generate_query_embedding("recruitment")

    assert vector.shape == (384,)
    assert vector.dtype == np.float32


# ---------------------------------------------------------
# SEMANTIC RETRIEVAL
# ---------------------------------------------------------

def test_retrieves_results(retriever):
    result = retriever.retrieve("recruitment policy")

    assert result["status"] == "success"
    assert result["total_results"] == 2


def test_results_are_ranked_by_chroma_order(retriever):
    result = retriever.retrieve("recruitment policy")

    assert result["results"][0]["chunk_id"] == "chunk-1"
    assert result["results"][1]["chunk_id"] == "chunk-2"


def test_similarity_scores_are_calculated(retriever):
    result = retriever.retrieve("recruitment policy")

    assert result["results"][0]["similarity_score"] == pytest.approx(0.95)
    assert result["results"][1]["similarity_score"] == pytest.approx(0.80)


def test_returns_source_references(retriever):
    result = retriever.retrieve("recruitment policy")

    reference = result["results"][0]["source_reference"]

    assert reference["chunk_id"] == "chunk-1"
    assert reference["document_id"] == "HV-REC-001"
    assert reference["source_id"] == "source-001"
    assert reference["page_number"] == 2
    assert reference["chunk_index"] == 0


def test_applies_top_k(retriever):
    retriever.retrieve("recruitment policy", top_k=2)

    assert retriever.store.collection.last_query["n_results"] == 2


def test_empty_collection_returns_no_results():
    config = EmbeddingConfig()
    collection = FakeCollection(count=0)

    engine = SemanticRetriever(
        config=config,
        store=FakeStore(collection),
        embedding_generator=FakeEmbeddingGenerator(),
    )

    result = engine.retrieve("recruitment policy")

    assert result["status"] == "no_results"
    assert result["total_results"] == 0


# ---------------------------------------------------------
# SIMILARITY THRESHOLD
# ---------------------------------------------------------

def test_filters_results_by_minimum_similarity(retriever):
    result = retriever.retrieve(
        "recruitment policy",
        min_similarity=0.90,
    )

    assert result["total_results"] == 1
    assert result["results"][0]["chunk_id"] == "chunk-1"


def test_rejects_invalid_similarity_threshold(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "recruitment policy",
            min_similarity=1.5,
        )


def test_returns_no_results_when_threshold_excludes_all(retriever):
    result = retriever.retrieve(
        "recruitment policy",
        min_similarity=0.99,
    )

    assert result["status"] == "no_results"
    assert result["total_results"] == 0

def test_similarity_threshold_keeps_exact_boundary_match(retriever):
    result = retriever.retrieve(
        "recruitment policy",
        min_similarity=0.95,
    )

    assert result["total_results"] == 1
    assert result["results"][0]["similarity_score"] == pytest.approx(0.95)


def test_similarity_threshold_rejects_boolean(retriever):
    with pytest.raises(TypeError):
        retriever.retrieve(
            "recruitment policy",
            min_similarity=True,
        )


def test_similarity_threshold_rejects_negative_out_of_range(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve(
            "recruitment policy",
            min_similarity=-1.5,
        )


def test_similarity_threshold_accepts_zero(retriever):
    result = retriever.retrieve(
        "recruitment policy",
        min_similarity=0.0,
    )

    assert result["status"] == "success"
    assert result["total_results"] == 2
