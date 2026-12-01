
import json
from datetime import datetime, timezone

import numpy as np

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.embedding_config import EmbeddingConfig


class ChromaIndexPipeline:
    """
    Loads the existing chunks and embeddings and indexes them
    into the persistent ChromaDB collection.
    """

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        store: ChromaVectorStore | None = None,
    ):
        self.config = config or EmbeddingConfig()
        self.config.validate()

        self.store = store or ChromaVectorStore(
            config=self.config
        )

    # ---------------------------------------------------------
    # JSONL LOADER
    # ---------------------------------------------------------

    @staticmethod
    def load_jsonl(path) -> list[dict]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

        records = []

        with path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {path}, line "
                        f"{line_number}: {error}"
                    ) from error

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object at line {line_number}."
                    )

                records.append(record)

        return records

    # ---------------------------------------------------------
    # LOAD AND VALIDATE SOURCE DATA
    # ---------------------------------------------------------

    def load_index_data(self):
        chunks_path = self.config.chunks_path
        manifest_path = self.config.manifest_path
        vectors_path = self.config.vectors_path

        chunks = self.load_jsonl(chunks_path)
        manifest = self.load_jsonl(manifest_path)

        if not vectors_path.exists():
            raise FileNotFoundError(
                f"Embedding matrix not found: {vectors_path}"
            )

        vectors = np.load(
            vectors_path,
            allow_pickle=False,
        )

        if vectors.dtype != np.float32:
            raise ValueError(
                "Embedding matrix must use float32. "
                f"Received: {vectors.dtype}"
            )

        expected_shape = (
            len(manifest),
            self.config.expected_dimension,
        )

        if vectors.shape != expected_shape:
            raise ValueError(
                "Embedding matrix shape does not match manifest. "
                f"Expected {expected_shape}; received {vectors.shape}."
            )

        if len(manifest) != len(chunks):
            raise ValueError(
                "Chunk and embedding manifest counts differ. "
                f"Chunks: {len(chunks)}; manifest: {len(manifest)}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embedding matrix contains NaN or infinite values."
            )

        chunk_map = {}

        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(
                    "A chunk has a missing or invalid chunk_id."
                )

            if chunk_id in chunk_map:
                raise ValueError(
                    f"Duplicate chunk ID in chunks file: {chunk_id}"
                )

            chunk_map[chunk_id] = chunk

        ordered_chunks = []
        seen_manifest_ids = set()

        for expected_index, record in enumerate(manifest):

            chunk_id = record.get("chunk_id")

            if chunk_id in seen_manifest_ids:
                raise ValueError(
                    f"Duplicate chunk ID in manifest: {chunk_id}"
                )

            seen_manifest_ids.add(chunk_id)

            if record.get("vector_index") != expected_index:
                raise ValueError(
                    "Manifest vector_index order is invalid. "
                    f"Expected {expected_index}; "
                    f"received {record.get('vector_index')}."
                )

            if chunk_id not in chunk_map:
                raise ValueError(
                    f"Manifest chunk is missing from chunks file: "
                    f"{chunk_id}"
                )

            chunk = chunk_map[chunk_id]

            if (
                chunk.get("document_id")
                != record.get("document_id")
            ):
                raise ValueError(
                    f"Document ID mismatch for chunk {chunk_id}."
                )

            if (
                chunk.get("source_id")
                != record.get("source_id")
            ):
                raise ValueError(
                    f"Source ID mismatch for chunk {chunk_id}."
                )

            ordered_chunks.append(chunk)

        if seen_manifest_ids != set(chunk_map):
            raise ValueError(
                "Chunks file and embedding manifest contain "
                "different chunk ID sets."
            )

        return manifest, ordered_chunks, vectors

    # ---------------------------------------------------------
    # MAIN INDEXING
    # ---------------------------------------------------------

    def run(self) -> dict:

        print("=" * 65)
        print("HIREVERIFY AI - PHASE 4.6 CHROMADB INDEXING")
        print("=" * 65)

        print("\nLoading chunks, manifest, and embedding matrix...")

        manifest, chunks, vectors = self.load_index_data()

        print(f"Chunks loaded: {len(chunks)}")
        print(f"Manifest records: {len(manifest)}")
        print(f"Embedding matrix: {vectors.shape}")
        print(f"Embedding dtype: {vectors.dtype}")

        print("\nChecking for duplicate source documents...")

        duplicate_documents = (
            self.store.find_duplicate_documents(manifest)
        )

        print(
            "Duplicate source-document groups: "
            f"{len(duplicate_documents)}"
        )

        print("\nChecking for duplicate chunk content...")

        duplicate_chunks = (
            self.store.find_duplicate_chunks(manifest)
        )

        print(
            "Duplicate chunk-content groups: "
            f"{len(duplicate_chunks)}"
        )

        print("\nWriting records to ChromaDB...")

        indexed_count = self.store.upsert_records(
            manifest_records=manifest,
            chunk_records=chunks,
            vectors=vectors,
        )

        stats = self.store.get_stats()

        if stats["total_chunks"] < indexed_count:
            raise RuntimeError(
                "ChromaDB collection count is lower than "
                "the number of records written."
            )

        summary = {
            "indexed_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "collection": stats["collection_name"],

            "persist_directory": stats["persist_directory"],

            "distance_metric": stats["distance_metric"],

            "embedding_model": stats["embedding_model"],

            "embedding_dimension": stats["embedding_dimension"],

            "input_chunks": len(chunks),

            "indexed_chunks_this_run": indexed_count,

            "total_chunks_in_collection": stats["total_chunks"],

            "duplicate_document_groups": len(
                duplicate_documents
            ),

            "duplicate_chunk_groups": len(
                duplicate_chunks
            ),

            "vector_shape": list(vectors.shape),

            "vector_dtype": str(vectors.dtype),

            "status": "SUCCESS",
        }

        summary_path = (
            self.config.embeddings_dir
            / "chroma_index_summary.json"
        )

        summary_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary_path.write_text(
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\n" + "=" * 65)
        print("CHROMADB INDEXING COMPLETED")
        print("=" * 65)

        for key, value in summary.items():
            print(f"{key}: {value}")

        print(f"\nSummary saved to: {summary_path}")

        return summary


def main():
    pipeline = ChromaIndexPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()
