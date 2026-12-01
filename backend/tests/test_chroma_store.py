
import numpy as np
import pytest

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.embedding_config import EmbeddingConfig


@pytest.fixture
def config(tmp_path):
    return EmbeddingConfig(
        knowledge_base_dir=tmp_path / "knowledge_base"
    )


@pytest.fixture
def store(config, tmp_path):
    return ChromaVectorStore(
        config=config,
        persist_directory=tmp_path / "test_chroma_db",
        collection_name="test_hireverify",
    )


def make_record(
    chunk_id="chunk-001",
    document_id="doc-001",
    text_hash="hash-001",
    source_hash="source-hash-001",
):
    return {
        "vector_index": 0,
        "chunk_id": chunk_id,
        "document_id": document_id,
        "source_id": document_id,
        "chunk_index": 0,
        "page_number": 1,
        "text_sha256": text_hash,
        "model_name": (
            "sentence-transformers/"
            "paraphrase-multilingual-MiniLM-L12-v2"
        ),
        "embedding_dimension": 384,
        "normalized": True,
        "metadata": {
            "source_id": document_id,
            "document_id": document_id,
            "title": "Test document",
            "category": "Testing",
            "sha256": source_hash,
            "retrieval_eligible": True,
            "applicability": None,
            "extraction": {
                "loader_status": "SUCCESS",
                "page_count": 1,
            },
        },
    }


def make_chunk(
    chunk_id="chunk-001",
    document_id="doc-001",
    text="This is a test knowledge base chunk.",
):
    return {
        "chunk_id": chunk_id,
        "document_id": document_id,
        "source_id": document_id,
        "chunk_index": 0,
        "text": text,
        "metadata": {
            "document_id": document_id,
        },
    }


def make_vector():
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1.0
    return vector


def test_collection_initialization(store):
    assert store.collection.name == "test_hireverify"
    assert store.collection.count() == 0


def test_metadata_conversion(store):
    record = make_record()

    metadata = store.prepare_metadata(record)

    assert metadata["document_id"] == "doc-001"
    assert metadata["page_number"] == 1
    assert metadata["retrieval_eligible"] is True
    assert "applicability" not in metadata

    assert isinstance(metadata["extraction"], str)


def test_insert_one_chunk(store):
    manifest = [make_record()]
    chunks = [make_chunk()]
    vectors = np.stack([make_vector()])

    written = store.upsert_records(
        manifest,
        chunks,
        vectors,
    )

    assert written == 1
    assert store.collection.count() == 1


def test_upsert_is_idempotent(store):
    manifest = [make_record()]
    chunks = [make_chunk()]
    vectors = np.stack([make_vector()])

    store.upsert_records(manifest, chunks, vectors)
    store.upsert_records(manifest, chunks, vectors)

    assert store.collection.count() == 1


def test_document_lookup(store):
    manifest = [make_record()]
    chunks = [make_chunk()]
    vectors = np.stack([make_vector()])

    store.upsert_records(manifest, chunks, vectors)

    ids = store.get_document_chunk_ids("doc-001")

    assert ids == ["chunk-001"]


def test_replace_document_removes_stale_chunks(store):
    old_manifest = [
        make_record(
            chunk_id="old-001",
            document_id="doc-001",
        ),
        make_record(
            chunk_id="old-002",
            document_id="doc-001",
            text_hash="hash-002",
        ),
    ]

    old_chunks = [
        make_chunk(
            chunk_id="old-001",
            document_id="doc-001",
        ),
        make_chunk(
            chunk_id="old-002",
            document_id="doc-001",
        ),
    ]

    old_vectors = np.stack([
        make_vector(),
        make_vector(),
    ])

    store.upsert_records(
        old_manifest,
        old_chunks,
        old_vectors,
    )

    new_manifest = [
        make_record(
            chunk_id="new-001",
            document_id="doc-001",
            text_hash="hash-new",
        )
    ]

    new_chunks = [
        make_chunk(
            chunk_id="new-001",
            document_id="doc-001",
        )
    ]

    new_vectors = np.stack([make_vector()])

    result = store.replace_document(
        "doc-001",
        new_manifest,
        new_chunks,
        new_vectors,
    )

    assert result["chunks_written"] == 1
    assert result["stale_chunks_deleted"] == 2
    assert result["final_chunk_count"] == 1

    assert store.get_document_chunk_ids("doc-001") == [
        "new-001"
    ]


def test_delete_document(store):
    store.upsert_records(
        [make_record()],
        [make_chunk()],
        np.stack([make_vector()]),
    )

    result = store.delete_document("doc-001")

    assert result["deleted_chunks"] == 1
    assert result["remaining_chunks"] == 0
    assert store.collection.count() == 0


def test_duplicate_document_detection(store):
    records = [
        make_record(
            chunk_id="chunk-001",
            document_id="doc-001",
            source_hash="same-file-hash",
        ),
        make_record(
            chunk_id="chunk-002",
            document_id="doc-002",
            source_hash="same-file-hash",
        ),
    ]

    duplicates = store.find_duplicate_documents(records)

    assert len(duplicates) == 1
    assert duplicates[0]["document_ids"] == [
        "doc-001",
        "doc-002",
    ]


def test_duplicate_chunk_detection(store):
    records = [
        make_record(
            chunk_id="chunk-001",
            document_id="doc-001",
            text_hash="same-text-hash",
        ),
        make_record(
            chunk_id="chunk-002",
            document_id="doc-002",
            text_hash="same-text-hash",
        ),
    ]

    duplicates = store.find_duplicate_chunks(records)

    assert len(duplicates) == 1
    assert len(duplicates[0]["chunks"]) == 2


def test_reject_invalid_vector_dimension(store):
    invalid_vector = np.zeros(100, dtype=np.float32)

    with pytest.raises(ValueError):
        store.upsert_records(
            [make_record()],
            [make_chunk()],
            np.stack([invalid_vector]),
        )


def test_reject_non_finite_vectors(store):
    invalid_vector = make_vector()
    invalid_vector[0] = np.nan

    with pytest.raises(ValueError):
        store.upsert_records(
            [make_record()],
            [make_chunk()],
            np.stack([invalid_vector]),
        )


def test_reject_chunk_id_mismatch(store):
    with pytest.raises(ValueError):
        store.upsert_records(
            [make_record(chunk_id="chunk-001")],
            [make_chunk(chunk_id="different-id")],
            np.stack([make_vector()]),
        )


def test_collection_stats(store):
    stats = store.get_stats()

    assert stats["collection_name"] == "test_hireverify"
    assert stats["distance_metric"] == "cosine"
    assert stats["embedding_dimension"] == 384
    assert stats["total_chunks"] == 0


def test_persistent_storage(config, tmp_path):
    database_path = tmp_path / "persistent_test_db"

    first_store = ChromaVectorStore(
        config=config,
        persist_directory=database_path,
        collection_name="persistent_test",
    )

    first_store.upsert_records(
        [make_record()],
        [make_chunk()],
        np.stack([make_vector()]),
    )

    second_store = ChromaVectorStore(
        config=config,
        persist_directory=database_path,
        collection_name="persistent_test",
    )

    assert second_store.collection.count() == 1
    assert second_store.get_document_chunk_ids("doc-001") == [
        "chunk-001"
    ]

def test_reindex_document(store):
    manifest = [
        make_record(
            chunk_id="chunk-001",
            document_id="doc-001",
        ),
        make_record(
            chunk_id="chunk-002",
            document_id="doc-001",
            text_hash="hash-002",
        ),
        make_record(
            chunk_id="chunk-003",
            document_id="doc-002",
            text_hash="hash-003",
        ),
    ]

    chunks = [
        make_chunk(
            chunk_id="chunk-001",
            document_id="doc-001",
        ),
        make_chunk(
            chunk_id="chunk-002",
            document_id="doc-001",
        ),
        make_chunk(
            chunk_id="chunk-003",
            document_id="doc-002",
        ),
    ]

    vectors = np.stack([
        make_vector(),
        make_vector(),
        make_vector(),
    ])

    store.upsert_records(manifest, chunks, vectors)

    result = store.reindex_document(
        "doc-001",
        manifest,
        chunks,
        vectors,
    )

    assert result["chunks_written"] == 2
    assert result["final_chunk_count"] == 2
    assert store.collection.count() == 3


def test_replace_document_rejects_mixed_document_ids(store):
    manifest = [
        make_record(
            chunk_id="chunk-001",
            document_id="doc-001",
        ),
        make_record(
            chunk_id="chunk-002",
            document_id="doc-002",
            text_hash="hash-002",
        ),
    ]

    chunks = [
        make_chunk(
            chunk_id="chunk-001",
            document_id="doc-001",
        ),
        make_chunk(
            chunk_id="chunk-002",
            document_id="doc-002",
        ),
    ]

    vectors = np.stack([
        make_vector(),
        make_vector(),
    ])

    with pytest.raises(ValueError):
        store.replace_document(
            "doc-001",
            manifest,
            chunks,
            vectors,
        )


def test_replace_document_rejects_empty_records(store):
    with pytest.raises(ValueError):
        store.replace_document(
            "doc-001",
            [],
            [],
            np.empty((0, 384), dtype=np.float32),
        )
