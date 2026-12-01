
import json

import numpy as np
import pytest

from backend.app.rag.embedding_config import (
    EmbeddingConfig
)

from backend.app.rag.embedding_generator import (
    EmbeddingGenerator
)

from backend.app.rag.embedding_pipeline import (
    EmbeddingPipeline
)


class FakeEncoder:
    """
    Deterministic encoder for unit tests.
    """

    dimension = 3

    def encode(self, texts):

        return np.tile(
            np.array(
                [[1.0, 2.0, 2.0]],
                dtype=np.float32
            ),
            (len(texts), 1)
        ) / 3.0


class FailingBatchEncoder:
    """
    Simulates a batch failure while allowing
    individual chunks to succeed.
    """

    dimension = 3

    def encode(self, texts):

        if len(texts) > 1:
            raise RuntimeError(
                "Simulated batch failure"
            )

        return np.array(
            [[1.0, 2.0, 2.0]],
            dtype=np.float32
        ) / 3.0


class FailingChunkEncoder:
    """
    Simulates a chunk that cannot be encoded.
    """

    dimension = 3

    def encode(self, texts):

        if "FAIL" in texts[0]:
            raise RuntimeError(
                "Simulated chunk failure"
            )

        return np.array(
            [[1.0, 2.0, 2.0]],
            dtype=np.float32
        ) / 3.0


def make_record(
    chunk_id,
    text,
    retrieval_eligible=True
):

    return {

        "chunk_id": chunk_id,

        "document_id": "DOC-001",

        "source_id": "DOC-001",

        "chunk_index": 0,

        "text": text,

        "character_count": len(text),

        "page_number": 1,

        "metadata": {

            "source_id": "DOC-001",

            "document_id": "DOC-001",

            "title": "Test Policy",

            "category": "Academic guidelines",

            "source_type": "official",

            "publisher": "Test Publisher",

            "jurisdiction": "India",

            "retrieval_eligible": retrieval_eligible,

            "is_synthetic": False

        }

    }


def write_jsonl(path, records):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:
            file.write(
                json.dumps(record) + "\n"
            )


def make_pipeline(
    tmp_path,
    encoder=None,
    batch_size=2
):

    config = EmbeddingConfig(
        expected_dimension=3,
        batch_size=batch_size,
        knowledge_base_dir=tmp_path
    )

    pipeline = EmbeddingPipeline(
        config=config,
        generator=EmbeddingGenerator(
            config,
            encoder=encoder or FakeEncoder()
        )
    )

    return pipeline


# -------------------------------------------------
# GENERATOR TESTS
# -------------------------------------------------

def test_embedding_generation_shape():

    config = EmbeddingConfig(
        expected_dimension=3
    )

    generator = EmbeddingGenerator(
        config,
        FakeEncoder()
    )

    vectors = generator.generate([
        "First policy chunk",
        "Second policy chunk"
    ])

    assert vectors.shape == (2, 3)

    assert vectors.dtype == np.float32


def test_embedding_generation_normalization():

    config = EmbeddingConfig(
        expected_dimension=3
    )

    generator = EmbeddingGenerator(
        config,
        FakeEncoder()
    )

    vectors = generator.generate([
        "Test policy"
    ])

    norms = np.linalg.norm(
        vectors,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-3
    )


def test_empty_input_returns_empty_matrix():

    config = EmbeddingConfig(
        expected_dimension=3
    )

    generator = EmbeddingGenerator(
        config,
        FakeEncoder()
    )

    vectors = generator.generate([])

    assert vectors.shape == (0, 3)


def test_dimension_mismatch_is_rejected():

    config = EmbeddingConfig(
        expected_dimension=4
    )

    with pytest.raises(ValueError):
        EmbeddingGenerator(
            config,
            FakeEncoder()
        )


def test_non_finite_vectors_are_rejected():

    class InvalidEncoder:
        dimension = 3

        def encode(self, texts):
            return np.array(
                [[float("nan"), 0.5, 0.5]],
                dtype=np.float32
            )

    config = EmbeddingConfig(
        expected_dimension=3
    )

    generator = EmbeddingGenerator(
        config,
        InvalidEncoder()
    )

    with pytest.raises(ValueError):
        generator.generate(["Test"])


def test_zero_vectors_are_rejected():

    class ZeroEncoder:
        dimension = 3

        def encode(self, texts):
            return np.zeros(
                (len(texts), 3),
                dtype=np.float32
            )

    config = EmbeddingConfig(
        expected_dimension=3
    )

    generator = EmbeddingGenerator(
        config,
        ZeroEncoder()
    )

    with pytest.raises(ValueError):
        generator.generate(["Test"])


# -------------------------------------------------
# INPUT LOADING TESTS
# ----
def test_load_chunks(tmp_path):

    pipeline = make_pipeline(tmp_path)

    records = [
        make_record("C1", "First chunk"),
        make_record("C2", "Second chunk")
    ]

    write_jsonl(
        pipeline.config.chunks_path,
        records
    )

    chunks, errors, skipped = (
        pipeline.load_chunks()
    )

    assert len(chunks) == 2
    assert errors == []
    assert skipped == 0



def test_ineligible_chunk_is_skipped(tmp_path):

    pipeline = make_pipeline(tmp_path)

    records = [
        make_record(
            "C1",
            "Eligible chunk",
            True
        ),
        make_record(
            "C2",
            "Ineligible chunk",
            False
        )
    ]

    write_jsonl(
        pipeline.config.chunks_path,
        records
    )

    chunks, errors, skipped = (
        pipeline.load_chunks()
    )

    assert len(chunks) == 1
    assert skipped == 1
    assert errors == []


def test_duplicate_chunk_id_is_recorded(tmp_path):

    pipeline = make_pipeline(tmp_path)

    records = [
        make_record("C1", "First chunk"),
        make_record("C1", "Duplicate chunk")
    ]

    write_jsonl(
        pipeline.config.chunks_path,
        records
    )

    chunks, errors, skipped = (
        pipeline.load_chunks()
    )

    assert len(chunks) == 1

    assert any(
        error["error_type"] == "DUPLICATE_CHUNK_ID"
        for error in errors
    )


def test_invalid_json_is_recorded(tmp_path):

    pipeline = make_pipeline(tmp_path)

    pipeline.config.chunks_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pipeline.config.chunks_path.write_text(
        '{"chunk_id": "C1"}\n'
        '{"invalid json"\n',
        encoding="utf-8"
    )

    chunks, errors, skipped = (
        pipeline.load_chunks()
    )

    assert len(chunks) == 0

    assert any(
        error["error_type"] == "INVALID_JSON"
        for error in errors
    )


# -------------------------------------------------
# PIPELINE TESTS
# -------------------------------------------------

def test_pipeline_saves_embeddings_and_manifest(tmp_path):

    pipeline = make_pipeline(tmp_path)

    records = [
        make_record("C1", "First policy chunk"),
        make_record("C2", "Second policy chunk")
    ]

    write_jsonl(
        pipeline.config.chunks_path,
        records
    )

    summary = pipeline.run()

    vectors = np.load(
        pipeline.config.vectors_path,
        allow_pickle=False
    )

    manifest = [
        json.loads(line)
        for line in pipeline.config.manifest_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert vectors.shape == (2, 3)

    assert len(manifest) == 2

    assert manifest[0]["chunk_id"] == "C1"

    assert manifest[1]["vector_index"] == 1

    assert summary["embedded_chunks"] == 2

    assert summary["failed_chunks"] == 0


def test_batch_failure_falls_back_to_individual_chunks(tmp_path):

    pipeline = make_pipeline(
        tmp_path,
        encoder=FailingBatchEncoder(),
        batch_size=2
    )

    records = [
        make_record("C1", "First chunk"),
        make_record("C2", "Second chunk")
    ]

    write_jsonl(
        pipeline.config.chunks_path,
        records
    )

    summary = pipeline.run()

    assert summary["embedded_chunks"] == 2
    assert summary["failed_chunks"] == 0


def test_failed_chunk_does_not_stop_other_chunks(tmp_path):

    pipeline = make_pipeline(
        tmp_path,
        encoder=FailingChunkEncoder(),
        batch_size=3
    )

    records = [
        make_record("C1", "First chunk"),
        make_record("C2", "FAIL this chunk"),
        make_record("C3", "Third chunk")
    ]

    write_jsonl(
        pipeline.config.chunks_path,
        records
    )

    summary = pipeline.run()

    vectors = np.load(
        pipeline.config.vectors_path,
        allow_pickle=False
    )

    assert summary["embedded_chunks"] == 2

    assert summary["failed_chunks"] == 1

    assert vectors.shape == (2, 3)


def test_missing_chunks_file_raises_error(tmp_path):

    pipeline = make_pipeline(tmp_path)

    with pytest.raises(FileNotFoundError):
        pipeline.load_chunks()
