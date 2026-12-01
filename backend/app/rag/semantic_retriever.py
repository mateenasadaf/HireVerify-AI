
from typing import Any

import numpy as np

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.embedding_config import EmbeddingConfig
from backend.app.rag.embedding_generator import EmbeddingGenerator


class SemanticRetriever:
    """
    Semantic retrieval engine for HireVerify AI.

    Converts natural-language queries into embeddings and searches
    the persistent ChromaDB knowledge-base collection.
    """

    DEFAULT_TOP_K = 5
    MAX_TOP_K = 100

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        store: ChromaVectorStore | None = None,
        embedding_generator: Any | None = None,
    ):
        self.config = config or EmbeddingConfig()
        self.config.validate()

        self.store = store or ChromaVectorStore(
            config=self.config
        )

        self.embedding_generator = (
            embedding_generator
            if embedding_generator is not None
            else EmbeddingGenerator(self.config)
        )

        if (
            self.embedding_generator.dimension
            != self.config.expected_dimension
        ):
            raise ValueError(
                "Query embedding dimension does not match "
                "the configured embedding dimension."
            )

    # ---------------------------------------------------------
    # QUERY VALIDATION
    # ---------------------------------------------------------

    @staticmethod
    def validate_query(query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty.")

        return query

    # ---------------------------------------------------------
    # TOP-K VALIDATION
    # ---------------------------------------------------------

    @classmethod
    def validate_top_k(cls, top_k: int) -> int:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if top_k > cls.MAX_TOP_K:
            raise ValueError(
                f"top_k cannot exceed {cls.MAX_TOP_K}."
            )

        return top_k

    # ---------------------------------------------------------
    # METADATA FILTER VALIDATION
    # ---------------------------------------------------------

    @staticmethod
    def validate_filters(
        filters: dict | None,
    ) -> dict | None:

        if filters is None:
            return None

        if not isinstance(filters, dict):
            raise TypeError(
                "Metadata filters must be a dictionary."
            )

        if not filters:
            return None

        for key, value in filters.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    "Metadata filter keys must be non-empty strings."
                )

            if isinstance(value, (dict, list, tuple, set)):
                raise ValueError(
                    f"Filter '{key}' must use a scalar value. "
                    "Nested ChromaDB filter expressions are not "
                    "supported by this retrieval interface."
                )

            if value is None:
                raise ValueError(
                    f"Filter '{key}' cannot have a None value."
                )

            if not isinstance(value, (str, int, float, bool)):
                raise TypeError(
                    f"Unsupported metadata filter value for '{key}'."
                )

        return filters

    # ---------------------------------------------------------
    # QUERY EMBEDDING GENERATION
    # ---------------------------------------------------------

    def generate_query_embedding(
        self,
        query: str,
    ) -> np.ndarray:

        vectors = self.embedding_generator.generate([query])

        vectors = np.asarray(vectors, dtype=np.float32)

        expected_shape = (
            1,
            self.config.expected_dimension,
        )

        if vectors.shape != expected_shape:
            raise ValueError(
                "Invalid query embedding shape. "
                f"Expected {expected_shape}, received {vectors.shape}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Query embedding contains NaN or infinite values."
            )

        if self.config.normalize_embeddings:
            norm = np.linalg.norm(vectors[0])

            if not np.isclose(norm, 1.0, atol=1e-3):
                raise ValueError(
                    "Query embedding is not normalized."
                )

        return vectors[0]

    # ---------------------------------------------------------
    # SOURCE REFERENCE
    # ---------------------------------------------------------

    @staticmethod
    def build_source_reference(
        chunk_id: str,
        metadata: dict,
    ) -> dict:

        return {
            "chunk_id": chunk_id,
            "document_id": metadata.get("document_id"),
            "source_id": metadata.get("source_id"),
            "page_number": metadata.get("page_number"),
            "chunk_index": metadata.get("chunk_index"),
        }

    # ---------------------------------------------------------
    # RESULT FORMATTING
    # ---------------------------------------------------------

    @classmethod
    def format_results(
        cls,
        query_result: dict,
        min_similarity: float | None = None,
    ) -> list[dict]:

        ids = query_result.get("ids") or [[]]
        documents = query_result.get("documents") or [[]]
        metadatas = query_result.get("metadatas") or [[]]
        distances = query_result.get("distances") or [[]]

        result_ids = ids[0] if ids else []
        result_documents = documents[0] if documents else []
        result_metadatas = metadatas[0] if metadatas else []
        result_distances = distances[0] if distances else []

        results = []

        for chunk_id, text, metadata, distance in zip(
            result_ids,
            result_documents,
            result_metadatas,
            result_distances,
        ):
            metadata = metadata or {}

            distance = float(distance)

            # ChromaDB cosine distance = 1 - cosine similarity.
            similarity = max(
                -1.0,
                min(1.0, 1.0 - distance),
            )

            if (
                min_similarity is not None
                and similarity < min_similarity
            ):
                continue

            results.append({
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
                "distance": distance,
                "similarity_score": similarity,
                "source_reference": cls.build_source_reference(
                    chunk_id,
                    metadata,
                ),
            })

        return results

    # ---------------------------------------------------------
    # MAIN RETRIEVAL
    # ---------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        filters: dict | None = None,
        min_similarity: float | None = None,
    ) -> dict:

        query = self.validate_query(query)
        top_k = self.validate_top_k(top_k)
        filters = self.validate_filters(filters)

        if min_similarity is not None:
            if isinstance(min_similarity, bool) or not isinstance(
                min_similarity, (int, float)
            ):
                raise TypeError(
                    "min_similarity must be a number or None."
                )

            if not -1.0 <= min_similarity <= 1.0:
                raise ValueError(
                    "min_similarity must be between -1 and 1."
                )

            min_similarity = float(min_similarity)

        collection = self.store.collection

        collection_count = collection.count()

        if collection_count == 0:
            return {
                "query": query,
                "status": "no_results",
                "message": "The knowledge-base collection is empty.",
                "top_k": top_k,
                "total_results": 0,
                "results": [],
            }

        query_vector = self.generate_query_embedding(query)

        query_arguments = {
            "query_embeddings": [query_vector.tolist()],
            "n_results": min(top_k, collection_count),
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if filters is not None:
            query_arguments["where"] = filters

        raw_results = collection.query(**query_arguments)

        results = self.format_results(
            raw_results,
            min_similarity=min_similarity,
        )

        if not results:
            return {
                "query": query,
                "status": "no_results",
                "message": (
                    "No relevant chunks were found for this query."
                ),
                "top_k": top_k,
                "total_results": 0,
                "results": [],
            }

        return {
            "query": query,
            "status": "success",
            "message": (
                f"Retrieved {len(results)} relevant chunks."
            ),
            "top_k": top_k,
            "total_results": len(results),
            "results": results,
        }
