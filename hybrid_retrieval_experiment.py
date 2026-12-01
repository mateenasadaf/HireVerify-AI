
from __future__ import annotations

import csv
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CHROMA_PATH = (
    Path.home()
    / "AppData"
    / "Local"
    / "Temp"
    / "hireverify_real_record_ekesdcli"
)

COLLECTION_NAME = "hireverify_knowledge_base"

EVALUATION_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_8"
    / "phase_4_8_1_final_report.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase_4_8"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_EMBEDDING_DIMENSION = 384

TOP_K_VALUES = (5, 10)

# Reciprocal Rank Fusion constant
RRF_K = 60

# BM25 parameters
BM25_K1 = 1.5
BM25_B = 0.75

TOKEN_PATTERN = re.compile(
    r"[a-zA-Z0-9]+(?:[+#.]?[a-zA-Z0-9]+)*"
)


# ============================================================
# TEXT TOKENIZATION
# ============================================================

def tokenize(text: str) -> list[str]:
    """Convert text into lowercase lexical tokens."""
    return TOKEN_PATTERN.findall(text.lower())


# ============================================================
# BM25 KEYWORD RETRIEVER
# ============================================================

class BM25:
    """
    Pure Python BM25 implementation.

    BM25 ranks documents based on lexical term matching,
    term frequency, inverse document frequency, and
    document length normalization.
    """

    def __init__(
        self,
        documents: list[str],
        k1: float = BM25_K1,
        b: float = BM25_B,
    ):
        if not documents:
            raise ValueError("BM25 requires at least one document.")

        self.k1 = k1
        self.b = b

        self.tokenized_documents = [
            tokenize(document) for document in documents
        ]

        self.document_lengths = [
            len(tokens) for tokens in self.tokenized_documents
        ]

        self.total_documents = len(documents)

        self.average_document_length = (
            sum(self.document_lengths) / self.total_documents
        )

        self.document_frequency = Counter()

        for tokens in self.tokenized_documents:
            for term in set(tokens):
                self.document_frequency[term] += 1

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.tokenized_documents
        ]

    def score(self, query: str) -> np.ndarray:
        """Calculate BM25 scores for all corpus chunks."""

        query_terms = tokenize(query)

        scores = np.zeros(
            self.total_documents,
            dtype=np.float64,
        )

        if not query_terms:
            return scores

        for term in query_terms:

            document_frequency = self.document_frequency.get(
                term, 0
            )

            if document_frequency == 0:
                continue

            inverse_document_frequency = math.log(
                1
                + (
                    self.total_documents
                    - document_frequency
                    + 0.5
                )
                / (document_frequency + 0.5)
            )

            for index, frequencies in enumerate(
                self.term_frequencies
            ):

                term_frequency = frequencies.get(term, 0)

                if term_frequency == 0:
                    continue

                document_length = self.document_lengths[index]

                length_normalization = (
                    1
                    - self.b
                    + self.b
                    * document_length
                    / max(self.average_document_length, 1)
                )

                denominator = (
                    term_frequency
                    + self.k1 * length_normalization
                )

                term_score = (
                    inverse_document_frequency
                    * term_frequency
                    * (self.k1 + 1)
                    / denominator
                )

                scores[index] += term_score

        return scores


# ============================================================
# LOAD EVALUATION QUERIES
# ============================================================

def load_evaluation_queries() -> list[dict[str, Any]]:

    if not EVALUATION_REPORT.exists():
        raise FileNotFoundError(
            f"Evaluation report not found:\n{EVALUATION_REPORT}"
        )

    with EVALUATION_REPORT.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    queries = report.get("queries")

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "The evaluation report must contain a non-empty "
            "'queries' list."
        )

    normalized_queries = []

    for index, item in enumerate(queries):

        query_text = item.get("query")

        judgments = item.get(
            "document_relevance_judgments"
        )

        if not query_text:
            raise ValueError(
                f"Query {index + 1} is missing its query text."
            )

        if not isinstance(judgments, dict):
            raise ValueError(
                f"Query {index + 1} is missing "
                "'document_relevance_judgments'."
            )

        relevant_document_ids = {
            str(document_id)
            for document_id, judgment in judgments.items()
            if str(judgment).strip().lower() == "relevant"
        }

        if not relevant_document_ids:
            raise ValueError(
                f"No relevant document IDs found for query: "
                f"{query_text}"
            )

        normalized_queries.append(
            {
                "query_id": item.get(
                    "query_id",
                    f"Q{index + 1:02d}",
                ),
                "query": query_text,
                "relevant_document_ids": (
                    relevant_document_ids
                ),
            }
        )

    return normalized_queries


# ============================================================
# LOAD CHROMADB CORPUS
# ============================================================

def load_corpus() -> list[dict[str, Any]]:
    """
    Load chunk text and metadata from the validated
    temporary ChromaDB database.

    This function does not modify ChromaDB.
    """

    if not CHROMA_PATH.exists():
        raise FileNotFoundError(
            f"Validated ChromaDB path not found:\n{CHROMA_PATH}"
        )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    result = collection.get(
        include=[
            "documents",
            "metadatas",
        ]
    )

    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    if not ids or not documents:
        raise RuntimeError(
            "ChromaDB returned no chunk IDs or documents."
        )

    if not (
        len(ids)
        == len(documents)
        == len(metadatas)
    ):
        raise RuntimeError(
            "ChromaDB returned inconsistent corpus lengths."
        )

    records = []

    for index, chunk_id in enumerate(ids):

        metadata = metadatas[index] or {}

        document_id = metadata.get("document_id")

        if not document_id:
            raise ValueError(
                f"Chunk {chunk_id} is missing "
                "metadata.document_id."
            )

        text = documents[index] or ""

        if not text.strip():
            continue

        records.append(
            {
                "chunk_id": str(chunk_id),
                "document_id": str(document_id),
                "text": text,
                "metadata": metadata,
            }
        )

    if not records:
        raise RuntimeError(
            "No usable text chunks were found."
        )

    print(f"Loaded chunks: {len(records)}")

    print(
        "Unique source documents:",
        len({
            record["document_id"]
            for record in records
        }),
    )

    return records


# ============================================================
# EMBEDDING GENERATION
# ============================================================

def generate_corpus_embeddings(
    records: list[dict[str, Any]],
    model: SentenceTransformer,
) -> np.ndarray:
    """
    Generate embeddings for the complete corpus.

    Embeddings are generated in memory using the same model
    that will embed evaluation queries.

    No ChromaDB embeddings are overwritten.
    """

    documents = [
        record["text"]
        for record in records
    ]

    print("\nGenerating corpus embeddings in memory...")

    embeddings = model.encode(
        documents,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    expected_shape = (
        len(records),
        EXPECTED_EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}. "
            f"Expected: {expected_shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Generated embeddings contain non-finite values."
        )

    print(
        f"Corpus embedding shape: {embeddings.shape}"
    )

    return embeddings


# ============================================================
# CHUNK RANKING
# ============================================================

def stable_rank(scores: np.ndarray) -> list[int]:
    """Return chunk indices sorted by descending score."""

    return np.argsort(
        -scores,
        kind="stable",
    ).tolist()


# ============================================================
# DOCUMENT-LEVEL RANKING
# ============================================================

def collapse_chunks_to_documents(
    chunk_ranking: list[int],
    chunk_scores: np.ndarray,
    records: list[dict[str, Any]],
) -> list[str]:
    """
    Convert chunk rankings into document rankings.

    A document is represented by its highest-scoring chunk.
    Each document appears only once.
    """

    best_document_scores: dict[str, float] = {}

    for chunk_index in chunk_ranking:

        document_id = records[chunk_index]["document_id"]

        score = float(chunk_scores[chunk_index])

        if (
            document_id not in best_document_scores
            or score > best_document_scores[document_id]
        ):
            best_document_scores[document_id] = score

    return sorted(
        best_document_scores,
        key=lambda document_id: (
            -best_document_scores[document_id],
            document_id,
        ),
    )


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    semantic_ranking: list[str],
    bm25_ranking: list[str],
    rrf_k: int = RRF_K,
) -> list[str]:
    """
    Combine semantic and BM25 document rankings using RRF.

    RRF score:
        1 / (k + semantic_rank)
        +
        1 / (k + bm25_rank)
    """

    fused_scores: dict[str, float] = {}

    for ranking in (
        semantic_ranking,
        bm25_ranking,
    ):

        for rank, document_id in enumerate(
            ranking,
            start=1,
        ):

            fused_scores[document_id] = (
                fused_scores.get(document_id, 0.0)
                + 1.0 / (rrf_k + rank)
            )

    return sorted(
        fused_scores,
        key=lambda document_id: (
            -fused_scores[document_id],
            document_id,
        ),
    )


# ============================================================
# EVALUATION METRICS
# ============================================================

def evaluate_ranking(
    ranking: list[str],
    relevant_document_ids: set[str],
    k: int,
) -> dict[str, float]:
    """
    Evaluate a document-level ranking.

    Precision:
        Relevant retrieved documents / retrieved documents

    Recall:
        Relevant retrieved documents / all relevant documents

    MRR:
        Reciprocal rank of the first relevant document

    F1:
        Harmonic mean of precision and recall
    """

    selected = ranking[:k]

    retrieved_ids = set(selected)

    relevant_retrieved = (
        retrieved_ids & relevant_document_ids
    )

    precision = (
        len(relevant_retrieved) / len(selected)
        if selected else 0.0
    )

    recall = (
        len(relevant_retrieved)
        / len(relevant_document_ids)
        if relevant_document_ids else 0.0
    )

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(
        selected,
        start=1,
    ):

        if document_id in relevant_document_ids:
            reciprocal_rank = 1.0 / rank
            break

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "f1": f1,
        "relevant_documents_found": float(
            len(relevant_retrieved)
        ),
        "documents_returned": float(len(selected)),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 78)
    print("HIREVERIFY AI")
    print("PHASE 4.8.5 — HYBRID RETRIEVAL EXPERIMENT")
    print("=" * 78)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Load evaluation queries
    # --------------------------------------------------------

    queries = load_evaluation_queries()

    print(
        f"\nEvaluation queries: {len(queries)}"
    )

    # --------------------------------------------------------
    # 2. Load corpus
    # --------------------------------------------------------

    records = load_corpus()

    documents = [
        record["text"]
        for record in records
    ]

    # --------------------------------------------------------
    # 3. Load embedding model
    # --------------------------------------------------------

    print(
        f"\nLoading embedding model: {EMBEDDING_MODEL}"
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    dimension = model.get_embedding_dimension()

    if dimension != EXPECTED_EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension "
            f"{EXPECTED_EMBEDDING_DIMENSION}, got {dimension}."
        )

    # --------------------------------------------------------
    # 4. Generate corpus embeddings
    # --------------------------------------------------------

    normalized_corpus = generate_corpus_embeddings(
        records,
        model,
    )

    # --------------------------------------------------------
    # 5. Initialize BM25
    # --------------------------------------------------------

    print("\nInitializing BM25 keyword retriever...")

    bm25 = BM25(
        documents,
        k1=BM25_K1,
        b=BM25_B,
    )

    print("BM25 initialized successfully.")

    # --------------------------------------------------------
    # 6. Prepare result storage
    # --------------------------------------------------------

    configurations = {
        "semantic": [],
        "bm25": [],
        "hybrid_rrf": [],
    }

    per_query_rows = []

    # --------------------------------------------------------
    # 7. Evaluate every query
    # --------------------------------------------------------

    for query_item in queries:

        query_id = query_item["query_id"]

        query_text = query_item["query"]

        relevant_ids = query_item[
            "relevant_document_ids"
        ]

        print("\n" + "-" * 78)

        print(f"{query_id}: {query_text}")

        # ----------------------------------------------------
        # SEMANTIC RETRIEVAL
        # ----------------------------------------------------

        start = time.perf_counter()

        query_embedding = model.encode(
            query_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        semantic_chunk_scores = (
            normalized_corpus @ query_embedding
        )

        semantic_chunk_ranking = stable_rank(
            semantic_chunk_scores
        )

        semantic_document_ranking = (
            collapse_chunks_to_documents(
                semantic_chunk_ranking,
                semantic_chunk_scores,
                records,
            )
        )

        semantic_latency = (
            time.perf_counter() - start
        ) * 1000

        # ----------------------------------------------------
        # BM25 KEYWORD RETRIEVAL
        # ----------------------------------------------------

        start = time.perf_counter()

        bm25_chunk_scores = bm25.score(
            query_text
        )

        bm25_chunk_ranking = stable_rank(
            bm25_chunk_scores
        )

        bm25_document_ranking = (
            collapse_chunks_to_documents(
                bm25_chunk_ranking,
                bm25_chunk_scores,
                records,
            )
        )

        bm25_latency = (
            time.perf_counter() - start
        ) * 1000

        # ----------------------------------------------------
        # HYBRID RETRIEVAL — RRF
        # ----------------------------------------------------

        start = time.perf_counter()

        hybrid_document_ranking = (
            reciprocal_rank_fusion(
                semantic_document_ranking,
                bm25_document_ranking,
            )
        )

        hybrid_latency = (
            time.perf_counter() - start
        ) * 1000

        # ----------------------------------------------------
        # CONFIGURATION RESULTS
        # ----------------------------------------------------

        rankings = {
            "semantic": (
                semantic_document_ranking,
                semantic_latency,
            ),
            "bm25": (
                bm25_document_ranking,
                bm25_latency,
            ),
            "hybrid_rrf": (
                hybrid_document_ranking,
                hybrid_latency,
            ),
        }

        for method, (
            ranking,
            latency,
        ) in rankings.items():

            row = {
                "query_id": query_id,
                "query": query_text,
                "method": method,
                "latency_ms": latency,
                "relevant_document_count": len(
                    relevant_ids
                ),
            }

            for k in TOP_K_VALUES:

                metrics = evaluate_ranking(
                    ranking,
                    relevant_ids,
                    k,
                )

                for metric_name, value in metrics.items():

                    row[f"{metric_name}@{k}"] = value

            configurations[method].append(row)

            per_query_rows.append(row)

            print(
                f"{method:<12} | "
                f"P@5={row['precision@5']:.4f} | "
                f"R@5={row['recall@5']:.4f} | "
                f"MRR@5={row['mrr@5']:.4f} | "
                f"F1@5={row['f1@5']:.4f} | "
                f"Latency={latency:.2f} ms"
            )

    # ========================================================
    # AGGREGATE RESULTS
    # ========================================================

    summary = {}

    metric_names = [
        "precision",
        "recall",
        "mrr",
        "f1",
    ]

    for method, rows in configurations.items():

        method_summary = {
            "queries_evaluated": len(rows),

            "average_latency_ms": statistics.mean(
                row["latency_ms"]
                for row in rows
            ),

            "median_latency_ms": statistics.median(
                row["latency_ms"]
                for row in rows
            ),
        }

        for k in TOP_K_VALUES:

            for metric in metric_names:

                key = f"{metric}@{k}"

                method_summary[key] = statistics.mean(
                    row[key]
                    for row in rows
                )

        summary[method] = method_summary

    # ========================================================
    # SAVE JSON REPORT
    # ========================================================

    report = {
        "experiment": (
            "Phase 4.8.5 — Explore hybrid retrieval"
        ),

        "corpus_chunks": len(records),

        "unique_documents": len({
            record["document_id"]
            for record in records
        }),

        "evaluation_queries": len(queries),

        "embedding_model": EMBEDDING_MODEL,

        "embedding_dimension": (
            EXPECTED_EMBEDDING_DIMENSION
        ),

        "keyword_method": "BM25",

        "hybrid_method": "Reciprocal Rank Fusion",

        "rrf_k": RRF_K,

        "bm25_parameters": {
            "k1": BM25_K1,
            "b": BM25_B,
        },

        "ranking_unit": "unique_document",

        "top_k_values": list(TOP_K_VALUES),

        "similarity_threshold_applied": False,

        "corpus_embeddings_generated_in_memory": True,

        "chroma_db_writes": False,

        "production_migration": False,

        "metrics": summary,

        "per_query_results": per_query_rows,
    }

    json_path = (
        OUTPUT_DIR
        / "hybrid_retrieval_experiment_report.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
        )

    # ========================================================
    # SAVE COMPARISON CSV
    # ========================================================

    csv_path = (
        OUTPUT_DIR
        / "hybrid_retrieval_comparison.csv"
    )

    columns = [
        "method",
        "queries_evaluated",
        "average_latency_ms",
        "median_latency_ms",
    ]

    for k in TOP_K_VALUES:

        for metric in metric_names:

            columns.append(
                f"{metric}@{k}"
            )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()

        for method, values in summary.items():

            row = {
                "method": method,
                **values,
            }

            writer.writerow(row)

    # ========================================================
    # SAVE PER-QUERY CSV
    # ========================================================

    per_query_path = (
        OUTPUT_DIR
        / "hybrid_retrieval_per_query_results.csv"
    )

    with per_query_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                per_query_rows[0].keys()
            ),
        )

        writer.writeheader()

        writer.writerows(
            per_query_rows
        )

    # ========================================================
    # PRINT FINAL COMPARISON
    # ========================================================

    print("\n" + "=" * 78)

    print("HYBRID RETRIEVAL COMPARISON")

    print("=" * 78)

    print(
        f"{'Method':<14}"
        f"{'P@5':>10}"
        f"{'R@5':>10}"
        f"{'MRR@5':>10}"
        f"{'F1@5':>10}"
        f"{'Latency':>14}"
    )

    for method, values in summary.items():

        print(
            f"{method:<14}"
            f"{values['precision@5']:>10.4f}"
            f"{values['recall@5']:>10.4f}"
            f"{values['mrr@5']:>10.4f}"
            f"{values['f1@5']:>10.4f}"
            f"{values['average_latency_ms']:>11.2f} ms"
        )

    # Select best method by F1@5.
    best_method = max(
        summary,
        key=lambda method: (
            summary[method]["f1@5"],
            summary[method]["recall@5"],
            summary[method]["mrr@5"],
        ),
    )

    print("\nBest method by F1@5:", best_method)

    print("\nGenerated reports:")

    print(json_path)

    print(csv_path)

    print(per_query_path)

    print("\n" + "=" * 78)

    print("EXPERIMENT SAFETY CHECK")

    print("=" * 78)

    print("ChromaDB writes: NONE")

    print("Original evaluation report modified: NO")

    print("Production migration: NOT PERFORMED")

    print("Corpus embeddings: GENERATED IN MEMORY")

    print("Evaluation unit: UNIQUE DOCUMENTS")

    print("\nPhase 4.8.5 experiment execution completed.")


if __name__ == "__main__":
    main()
