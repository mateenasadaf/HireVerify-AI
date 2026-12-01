
import hashlib
import json
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.rag.embedding_config import (
    EmbeddingConfig
)

from backend.app.rag.embedding_generator import (
    EmbeddingGenerator
)


def atomic_write_text(
    path: Path,
    content: str
) -> None:
    """
    Write text safely using a temporary file.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            delete=False
        ) as file:

            file.write(content)
            temp_path = file.name

        os.replace(
            temp_path,
            path
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


def atomic_save_numpy(
    path: Path,
    array: np.ndarray
) -> None:
    """
    Save a NumPy array atomically.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".npy",
            dir=path.parent,
            delete=False
        ) as file:

            np.save(
                file,
                array,
                allow_pickle=False
            )

            temp_path = file.name

        os.replace(
            temp_path,
            path
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)


class EmbeddingPipeline:
    """
    Phase 4.5: Generate and persist embeddings for
    eligible knowledge-base chunks.
    """

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        generator: Any | None = None
    ):

        self.config = (
            config
            if config is not None
            else EmbeddingConfig()
        )

        self.config.validate()

        self.generator = (
            generator
            if generator is not None
            else EmbeddingGenerator(self.config)
        )

    # -------------------------------------------------
    # LOAD CHUNKS
    # -------------------------------------------------

    def load_chunks(self) -> tuple[list[dict], list[dict], int]:
        """
        Load JSONL records.

        Returns:
            eligible chunks
            errors
            skipped-not-eligible count
        """

        if not self.config.chunks_path.exists():
            raise FileNotFoundError(
                "Chunks file not found: "
                f"{self.config.chunks_path}"
            )

        chunks = []
        errors = []
        skipped_count = 0
        seen_ids = set()

        with self.config.chunks_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            for line_number, line in enumerate(
                file,
                start=1
            ):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as error:
                    errors.append({
                        "line_number": line_number,
                        "chunk_id": None,
                        "error_type": "INVALID_JSON",
                        "error": str(error)
                    })
                    continue

                chunk_id = record.get("chunk_id")

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    errors.append({
                        "line_number": line_number,
                        "chunk_id": chunk_id,
                        "error_type": "INVALID_CHUNK_ID",
                        "error": "Missing or invalid chunk_id."
                    })
                    continue

                if chunk_id in seen_ids:
                    errors.append({
                        "line_number": line_number,
                        "chunk_id": chunk_id,
                        "error_type": "DUPLICATE_CHUNK_ID",
                        "error": "Duplicate chunk_id encountered."
                    })
                    continue

                seen_ids.add(chunk_id)

                metadata = record.get("metadata")

                if not isinstance(metadata, dict):
                    errors.append({
                        "line_number": line_number,
                        "chunk_id": chunk_id,
                        "error_type": "INVALID_METADATA",
                        "error": "Chunk metadata must be a dictionary."
                    })
                    continue

                if metadata.get("retrieval_eligible") is not True:
                    skipped_count += 1
                    continue

                text = record.get("text")

                if not isinstance(text, str) or not text.strip():
                    errors.append({
                        "line_number": line_number,
                        "chunk_id": chunk_id,
                        "error_type": "EMPTY_TEXT",
                        "error": "Chunk text is empty or invalid."
                    })
                    continue

                chunks.append(record)

        return chunks, errors, skipped_count

    # -------------------------------------------------
    # ENCODE A SINGLE CHUNK
    # -------------------------------------------------

    def encode_single(
        self,
        record: dict
    ) -> np.ndarray:

        return self.generator.generate([
            record["text"]
        ])[0]

    # -------------------------------------------------
    # ENCODE BATCH WITH FALLBACK
    # -------------------------------------------------

    def encode_chunks(
        self,
        chunks: list[dict],
        initial_errors: list[dict]
    ) -> tuple[list[np.ndarray], list[dict], list[dict]]:
        """
        Encode batches.

        If a batch fails, retry each chunk individually.
        This isolates individual failures instead of losing
        an entire batch.
        """

        successful_vectors = []
        successful_records = []
        errors = list(initial_errors)

        batch_size = self.config.batch_size

        for start in range(
            0,
            len(chunks),
            batch_size
        ):

            batch = chunks[
                start:start + batch_size
            ]

            texts = [
                record["text"]
                for record in batch
            ]

            print(
                f"Embedding chunks "
                f"{start + 1}-"
                f"{start + len(batch)} "
                f"of {len(chunks)}"
            )

            try:
                vectors = self.generator.generate(
                    texts
                )

                for record, vector in zip(
                    batch,
                    vectors
                ):

                    successful_records.append(record)
                    successful_vectors.append(vector)

            except Exception as batch_error:

                print(
                    "Batch failed. Retrying individual chunks: "
                    f"{batch_error}"
                )

                for record in batch:

                    try:
                        vector = self.encode_single(
                            record
                        )

                        successful_records.append(record)
                        successful_vectors.append(vector)

                    except Exception as chunk_error:

                        errors.append({
                            "chunk_id": record["chunk_id"],
                            "document_id": record.get("document_id"),
                            "source_id": record.get("source_id"),
                            "page_number": record.get("page_number"),
                            "error_type": "EMBEDDING_FAILED",
                            "error": str(chunk_error),
                            "batch_error": str(batch_error)
                        })

        return (
            successful_vectors,
            successful_records,
            errors
        )

    # -------------------------------------------------
    # BUILD MANIFEST
    # -------------------------------------------------

    def build_manifest(
        self,
        records: list[dict]
    ) -> list[dict]:

        manifest = []

        for vector_index, record in enumerate(records):

            text_digest = hashlib.sha256(
                record["text"].encode("utf-8")
            ).hexdigest()

            metadata = record["metadata"]

            manifest.append({

                "vector_index": vector_index,

                "chunk_id": record["chunk_id"],

                "document_id": record.get("document_id"),

                "source_id": record.get("source_id"),

                "chunk_index": record.get("chunk_index"),

                "page_number": record.get("page_number"),

                "text_sha256": text_digest,

                "model_name": self.config.model_name,

                "embedding_dimension": (
                    self.generator.dimension
                ),

                "normalized": (
                    self.config.normalize_embeddings
                ),

                "metadata": metadata

            })

        return manifest

    # -------------------------------------------------
    # SAVE OUTPUTS
    # -------------------------------------------------

    def save_outputs(
        self,
        vectors: list[np.ndarray],
        records: list[dict],
        errors: list[dict],
        skipped_count: int,
        input_count: int
    ) -> dict:

        output_dir = self.config.embeddings_dir

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        if vectors:
            matrix = np.vstack(
                vectors
            ).astype(
                np.float32,
                copy=False
            )

        else:
            matrix = np.empty(
                (0, self.generator.dimension),
                dtype=np.float32
            )

        if matrix.shape != (
            len(records),
            self.generator.dimension
        ):
            raise ValueError(
                "Final embedding matrix shape is invalid."
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                "Final embedding matrix contains "
                "non-finite values."
            )

        manifest = self.build_manifest(
            records
        )

        if len(manifest) != len(matrix):
            raise ValueError(
                "Manifest and embedding matrix row counts differ."
            )

        atomic_save_numpy(
            self.config.vectors_path,
            matrix
        )

        manifest_content = "".join(
            json.dumps(
                item,
                ensure_ascii=False
            ) + "\n"
            for item in manifest
        )

        atomic_write_text(
            self.config.manifest_path,
            manifest_content
        )

        error_content = "".join(
            json.dumps(
                item,
                ensure_ascii=False
            ) + "\n"
            for item in errors
        )

        atomic_write_text(
            self.config.errors_path,
            error_content
        )

        model_configuration = {

            "model_name": self.config.model_name,

            "embedding_dimension": (
                self.generator.dimension
            ),

            "batch_size": self.config.batch_size,

            "normalize_embeddings": (
                self.config.normalize_embeddings
            ),

            "device": self.config.device,

            "framework": "Sentence Transformers",

            "vector_dtype": "float32",

            "created_at": (
                datetime.now(timezone.utc).isoformat()
            )

        }

        atomic_write_text(
            self.config.model_config_path,
            json.dumps(
                model_configuration,
                ensure_ascii=False,
                indent=2
            )
        )

        summary = {

            "run_at": (
                datetime.now(timezone.utc).isoformat()
            ),

            "input_chunks": input_count,

            "embedded_chunks": len(records),

            "failed_chunks": len(errors),

            "skipped_not_retrieval_eligible": skipped_count,

            "embedding_dimension": (
                self.generator.dimension
            ),

            "model_name": self.config.model_name,

            "vector_shape": list(matrix.shape),

            "vector_dtype": str(matrix.dtype),

            "normalized": (
                self.config.normalize_embeddings
            ),

            "success_rate_percent": (
                round(
                    len(records) / input_count * 100,
                    2
                )
                if input_count
                else 0.0
            ),

            "vectors_path": str(
                self.config.vectors_path
            ),

            "manifest_path": str(
                self.config.manifest_path
            ),

            "errors_path": str(
                self.config.errors_path
            ),

            "model_config_path": str(
                self.config.model_config_path
            )

        }

        atomic_write_text(
            self.config.summary_path,
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2
            )
        )

        return summary

    # -------------------------------------------------
    # MAIN EXECUTION
    # -------------------------------------------------

    def run(self) -> dict:

        print("=" * 65)
        print("HIREVERIFY AI - PHASE 4.5 EMBEDDING GENERATION")
        print("=" * 65)

        print(
            f"Model: {self.config.model_name}"
        )

        print(
            f"Expected dimensions: "
            f"{self.config.expected_dimension}"
        )

        chunks, load_errors, skipped_count = (
            self.load_chunks()
        )

        print(
            f"\nEligible chunks loaded: {len(chunks)}"
        )

        print(
            f"Chunks skipped by eligibility: {skipped_count}"
        )

        print(
            f"Input validation errors: {len(load_errors)}"
        )

        vectors, records, errors = (
            self.encode_chunks(
                chunks,
                load_errors
            )
        )

        if not records:
            raise RuntimeError(
                "No chunks were successfully embedded. "
                "Check embedding_errors.jsonl and model configuration."
            )

        summary = self.save_outputs(
            vectors=vectors,
            records=records,
            errors=errors,
            skipped_count=skipped_count,
            input_count=len(chunks) + skipped_count
        )

        print("\n" + "=" * 65)
        print("EMBEDDING GENERATION SUMMARY")
        print("=" * 65)

        print(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2
            )
        )

        return summary


if __name__ == "__main__":

    pipeline = EmbeddingPipeline()

    pipeline.run()
