
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings

from backend.app.rag.embedding_config import EmbeddingConfig


class ChromaVectorStore:
    """
    Persistent ChromaDB vector store for HireVerify AI.

    Uses precomputed Sentence Transformer embeddings.
    It does not generate embeddings itself.

    Uses ChromaDB's Python SegmentAPI to avoid the native Rust
    upsert access violation observed in the Windows environment.
    """

    COLLECTION_NAME = "hireverify_knowledge_base"
    DISTANCE_METRIC = "cosine"
    WRITE_BATCH_SIZE = 1

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
        client: Any | None = None,
    ):
        self.config = config or EmbeddingConfig()
        self.config.validate()

        self.persist_directory = Path(
            persist_directory
            if persist_directory is not None
            else self.config.knowledge_base_dir / "chroma_db"
        )

        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.collection_name = (
            collection_name or self.COLLECTION_NAME
        )

        # Use an injected client for testing when provided.
        if client is not None:
            self.client = client

        else:
            settings = Settings(
                chroma_api_impl="chromadb.api.segment.SegmentAPI",
                is_persistent=True,
                persist_directory=str(self.persist_directory),
                anonymized_telemetry=False,
            )

            self.client = chromadb.Client(settings)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": self.DISTANCE_METRIC,
                "description": (
                    "HireVerify AI knowledge base document chunks"
                ),
                "embedding_model": self.config.model_name,
                "embedding_dimension": self.config.expected_dimension,
            },
        )

        self._validate_collection_configuration()

    # ---------------------------------------------------------
    # COLLECTION VALIDATION
    # ---------------------------------------------------------

    def _validate_collection_configuration(self) -> None:
        metadata = self.collection.metadata or {}

        existing_space = metadata.get("hnsw:space")

        if existing_space and existing_space != self.DISTANCE_METRIC:
            raise ValueError(
                "Existing ChromaDB collection uses an incompatible "
                f"distance metric: {existing_space}. "
                f"Expected: {self.DISTANCE_METRIC}."
            )

        existing_model = metadata.get("embedding_model")

        if existing_model and existing_model != self.config.model_name:
            raise ValueError(
                "Embedding model mismatch. The existing collection "
                f"uses {existing_model}, while the current configuration "
                f"uses {self.config.model_name}."
            )

        existing_dimension = metadata.get("embedding_dimension")

        if (
            existing_dimension is not None
            and int(existing_dimension) != self.config.expected_dimension
        ):
            raise ValueError(
                "Embedding dimension mismatch. "
                f"Collection: {existing_dimension}; "
                f"configured: {self.config.expected_dimension}."
            )

    # ---------------------------------------------------------
    # METADATA CONVERSION
    # ---------------------------------------------------------

    @staticmethod
    def _metadata_value(
        value: Any,
    ) -> str | int | float | bool | None:
        """
        Convert a value into a ChromaDB-compatible scalar.

        None values are omitted.
        Nested values are preserved as JSON strings.
        """

        if value is None:
            return None

        if isinstance(value, (str, int, float, bool)):
            return value

        if isinstance(value, (dict, list, tuple)):
            return json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
            )

        return str(value)

    def prepare_metadata(
        self,
        manifest_record: dict,
    ) -> dict[str, str | int | float | bool]:
        """
        Flatten the original manifest metadata into
        ChromaDB-compatible values.
        """

        original = manifest_record.get("metadata", {})

        if not isinstance(original, dict):
            raise ValueError(
                "Manifest metadata must be a dictionary."
            )

        metadata = {}

        for key, value in original.items():
            if not isinstance(key, str) or not key.strip():
                continue

            converted = self._metadata_value(value)

            if converted is not None:
                metadata[key] = converted

        # Canonical indexing fields override conflicting source fields.
        canonical_fields = {
            "chunk_id": manifest_record.get("chunk_id"),
            "document_id": manifest_record.get("document_id"),
            "source_id": manifest_record.get("source_id"),
            "chunk_index": manifest_record.get("chunk_index"),
            "page_number": manifest_record.get("page_number"),
            "text_sha256": manifest_record.get("text_sha256"),
            "embedding_model": manifest_record.get("model_name"),
            "embedding_dimension": manifest_record.get(
                "embedding_dimension"
            ),
            "normalized": manifest_record.get("normalized"),
        }

        for key, value in canonical_fields.items():
            converted = self._metadata_value(value)

            if converted is not None:
                metadata[key] = converted

        return metadata

    # ---------------------------------------------------------
    # VALIDATE INPUT RECORDS
    # ---------------------------------------------------------

    def validate_record(
        self,
        manifest_record: dict,
        chunk_record: dict,
        vector: np.ndarray,
    ) -> None:
        chunk_id = manifest_record.get("chunk_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError("Invalid chunk_id in manifest.")

        if chunk_record.get("chunk_id") != chunk_id:
            raise ValueError(
                f"Chunk ID mismatch for manifest record {chunk_id}."
            )

        text = chunk_record.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Chunk {chunk_id} has empty or invalid text."
            )

        if manifest_record.get("model_name") != self.config.model_name:
            raise ValueError(
                f"Embedding model mismatch for chunk {chunk_id}."
            )

        if (
            int(manifest_record.get("embedding_dimension", -1))
            != self.config.expected_dimension
        ):
            raise ValueError(
                f"Embedding dimension mismatch for chunk {chunk_id}."
            )

        vector = np.asarray(vector, dtype=np.float32)

        if vector.shape != (self.config.expected_dimension,):
            raise ValueError(
                f"Invalid vector shape for chunk {chunk_id}: "
                f"{vector.shape}."
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                f"Non-finite embedding values for chunk {chunk_id}."
            )

    # ---------------------------------------------------------
    # BATCH UPSERT
    # ---------------------------------------------------------

    
    def upsert_records(
        self,
        manifest_records: list[dict],
        chunk_records: list[dict],
        vectors: np.ndarray,
        batch_size: int | None = None,
    ) -> int:

        if not (
            len(manifest_records)
            == len(chunk_records)
            == len(vectors)
        ):
            raise ValueError(
                "Manifest, chunk, and vector counts do not match."
            )

        if not manifest_records:
            return 0

        batch_size = (
            batch_size
            if batch_size is not None
            else self.WRITE_BATCH_SIZE
        )

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        total_written = 0
        total_records = len(manifest_records)

        for start in range(0, total_records, batch_size):

            end = min(start + batch_size, total_records)

            print(
                f"\nProcessing records {start + 1}-{end} "
                f"of {total_records}",
                flush=True,
            )

            manifest_batch = manifest_records[start:end]
            chunk_batch = chunk_records[start:end]
            vector_batch = vectors[start:end]

            ids = []
            documents = []
            embeddings = []
            metadatas = []

            for manifest, chunk, vector in zip(
                manifest_batch,
                chunk_batch,
                vector_batch,
            ):

                self.validate_record(
                    manifest,
                    chunk,
                    vector,
                )

                ids.append(manifest["chunk_id"])
                documents.append(chunk["text"])

                embeddings.append(
                    np.asarray(
                        vector,
                        dtype=np.float32,
                    ).tolist()
                )

                metadatas.append(
                    self.prepare_metadata(manifest)
                )

            print(
                f"Upserting chunk IDs: {ids}",
                flush=True,
            )

            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            total_written += len(ids)

            print(
                f"Successfully indexed: {total_written}/{total_records}",
                flush=True,
            )

        return total_written


    # ---------------------------------------------------------
    # DOCUMENT LOOKUP
    # ---------------------------------------------------------

    def get_document_chunk_ids(
        self,
        document_id: str,
    ) -> list[str]:

        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        result = self.collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )

        return result.get("ids", [])

    # ---------------------------------------------------------
    # DOCUMENT UPDATE
    # ---------------------------------------------------------

    def replace_document(
        self,
        document_id: str,
        manifest_records: list[dict],
        chunk_records: list[dict],
        vectors: np.ndarray,
    ) -> dict:
        """
        Replace all indexed chunks belonging to one document.

        New chunks are written first. Old chunks not present in the
        replacement are deleted only after the new upsert succeeds.
        """

        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        for record in manifest_records:
            if record.get("document_id") != document_id:
                raise ValueError(
                    "Replacement records contain another document ID."
                )

        if not manifest_records:
            raise ValueError(
                "Cannot replace a document with an empty chunk set."
            )

        old_ids = set(
            self.get_document_chunk_ids(document_id)
        )

        new_ids = {
            record["chunk_id"]
            for record in manifest_records
        }

        if len(new_ids) != len(manifest_records):
            raise ValueError(
                "Replacement contains duplicate chunk IDs."
            )

        written = self.upsert_records(
            manifest_records,
            chunk_records,
            vectors,
        )

        stale_ids = sorted(old_ids - new_ids)

        if stale_ids:
            self.collection.delete(ids=stale_ids)

        return {
            "document_id": document_id,
            "chunks_written": written,
            "stale_chunks_deleted": len(stale_ids),
            "final_chunk_count": len(
                self.get_document_chunk_ids(document_id)
            ),
        }

    # ---------------------------------------------------------
    # DUPLICATE DETECTION
    # ---------------------------------------------------------

    def find_duplicate_documents(
        self,
        manifest_records: list[dict],
    ) -> list[dict]:
        """
        Detect different document IDs that have the same source SHA-256.

        Duplicate documents are reported, not automatically deleted.
        """

        grouped = defaultdict(list)

        for record in manifest_records:
            metadata = record.get("metadata", {})
            digest = metadata.get("sha256")
            document_id = record.get("document_id")

            if digest and document_id:
                grouped[digest].append(document_id)

        duplicates = []

        for digest, document_ids in grouped.items():
            unique_ids = sorted(set(document_ids))

            if len(unique_ids) > 1:
                duplicates.append({
                    "sha256": digest,
                    "document_ids": unique_ids,
                })

        return duplicates

    def find_duplicate_chunks(
        self,
        manifest_records: list[dict],
    ) -> list[dict]:
        """
        Detect identical chunk text hashes across different chunk IDs.
        """

        grouped = defaultdict(list)

        for record in manifest_records:
            digest = record.get("text_sha256")

            if digest:
                grouped[digest].append({
                    "chunk_id": record.get("chunk_id"),
                    "document_id": record.get("document_id"),
                })

        return [
            {
                "text_sha256": digest,
                "chunks": chunks,
            }
            for digest, chunks in grouped.items()
            if len(chunks) > 1
        ]

    # ---------------------------------------------------------
    # DELETE DOCUMENT
    # ---------------------------------------------------------

    def delete_document(
        self,
        document_id: str,
    ) -> dict:
        """
        Delete all chunks associated with a document.
        """

        if not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        existing_ids = self.get_document_chunk_ids(document_id)

        if existing_ids:
            self.collection.delete(ids=existing_ids)

        remaining = self.get_document_chunk_ids(document_id)

        if remaining:
            raise RuntimeError(
                f"Deletion verification failed for {document_id}."
            )

        return {
            "document_id": document_id,
            "deleted_chunks": len(existing_ids),
            "remaining_chunks": len(remaining),
        }

    # ---------------------------------------------------------
    # RE-INDEX DOCUMENT
    # ---------------------------------------------------------

    def reindex_document(
        self,
        document_id: str,
        manifest_records: list[dict],
        chunk_records: list[dict],
        vectors: np.ndarray,
    ) -> dict:
        """
        Re-index a document from its current manifest and vector rows.
        """

        selected = [
            (manifest, chunk, vector)
            for manifest, chunk, vector in zip(
                manifest_records,
                chunk_records,
                vectors,
            )
            if manifest.get("document_id") == document_id
        ]

        if not selected:
            raise ValueError(
                f"No embedding records found for {document_id}."
            )

        selected_manifest = [item[0] for item in selected]
        selected_chunks = [item[1] for item in selected]

        selected_vectors = np.stack(
            [item[2] for item in selected]
        ).astype(np.float32)

        return self.replace_document(
            document_id,
            selected_manifest,
            selected_chunks,
            selected_vectors,
        )

    # ---------------------------------------------------------
    # COLLECTION STATISTICS
    # ---------------------------------------------------------

    def get_stats(self) -> dict:

        return {
            "collection_name": self.collection.name,
            "persist_directory": str(self.persist_directory),
            "distance_metric": self.DISTANCE_METRIC,
            "embedding_model": self.config.model_name,
            "embedding_dimension": self.config.expected_dimension,
            "total_chunks": self.collection.count(),
        }
