
"""
HireVerify AI — Phase 4.8.6
Implement reranking if beneficial

Compares:
1. Semantic retrieval
2. BM25 retrieval
3. Hybrid Reciprocal Rank Fusion (RRF)
4. Cross-encoder reranking of each method's top candidate pool

Evaluation:
- Same 10 queries and document-level relevance judgments as Phase 4.8.1
- Strictly relevant documents count as relevant; partial judgments are excluded
- Top 50 chunks are retrieved as candidates
- Reranked chunks are collapsed to unique documents using the maximum
  cross-encoder score per document
- No ChromaDB writes
- No production index changes

Run from the project root:
    python hybrid_reranking_experiment.py
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATABASE_PATH = Path(
    r"C:\Users\mateena sadaf\AppData\Local\Temp\hireverify_real_record_ekesdcli"
)

COLLECTION_NAME = "hireverify_knowledge_base"

BASELINE_REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_8"
    / "phase_4_8_1_final_report.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase_4_8"

# Selected in Phase 4.8.3.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# General-purpose English cross-encoder reranker.
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

CANDIDATE_POOL_SIZE = 50
RRF_K = 60
RERANK_BATCH_SIZE = 16
RERANK_MAX_LENGTH = 512

TOP_K_VALUES = (5, 10)

RANDOM_SEED = 42

METHODS = ("semantic", "bm25", "hybrid_rrf")


# ============================================================
# UTILITIES
# ============================================================

def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        print(f"WARNING: No rows to write for {path.name}")
        return

    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row.keys()
        )
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"[a-zA-Z0-9]+",
        (text or "").lower(),
    )


def safe_float(value: Any) -> float:
    try:
        result = float(value)
        if math.isfinite(result):
            return result
    except (TypeError, ValueError):
        pass

    return 0.0


# ============================================================
# LOAD EVALUATION QUERIES AND RELEVANCE JUDGMENTS
# ============================================================

def load_evaluation_queries() -> list[dict[str, Any]]:
    if not BASELINE_REPORT_PATH.exists():
        raise FileNotFoundError(
            "Phase 4.8.1 evaluation report not found:\n"
            f"{BASELINE_REPORT_PATH}"
        )

    with BASELINE_REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    queries = report.get("queries")

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "The Phase 4.8.1 report does not contain a valid "
            "'queries' list."
        )

    normalized_queries = []

    for item in queries:
        query_id = item.get("query_id")
        query_text = item.get("query")

        judgments = item.get("document_relevance_judgments", {})

        if not query_id or not query_text:
            raise ValueError(
                "A query is missing query_id or query text."
            )

        if not isinstance(judgments, dict):
            raise ValueError(
                f"Invalid relevance judgments for {query_id}."
            )

        # Match the Phase 4.8.1 binary evaluation policy:
        # only strictly relevant documents count as relevant.
        relevant_documents = {
            str(document_id)
            for document_id, judgment in judgments.items()
            if str(judgment).strip().lower() == "relevant"
        }

        normalized_queries.append(
            {
                "query_id": str(query_id),
                "query": str(query_text),
                "relevance_judgments": judgments,
                "relevant_documents": relevant_documents,
            }
        )

    return normalized_queries


# ============================================================
# LOAD CHROMADB CORPUS
# ============================================================

def load_corpus() -> list[dict[str, Any]]:
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            "Validated temporary ChromaDB path does not exist:\n"
            f"{DATABASE_PATH}\n"
            "The script will not fall back to another database."
        )

    print("Connecting to validated temporary ChromaDB...")
    print(f"Database: {DATABASE_PATH}")
    print(f"Collection: {COLLECTION_NAME}")

    client = chromadb.PersistentClient(
        path=str(DATABASE_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    result = collection.get(
        include=["documents", "metadatas"]
    )

    ids = result.get("ids") or []
    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []

    if not ids or not documents:
        raise RuntimeError(
            "The ChromaDB collection is empty."
        )

    if not (
        len(ids) == len(documents) == len(metadatas)
    ):
        raise RuntimeError(
            "ChromaDB returned mismatched IDs, documents, and metadata."
        )

    corpus = []

    for chunk_id, document_text, metadata in zip(
        ids,
        documents,
        metadatas,
    ):
        metadata = metadata or {}
        document_id = (
            metadata.get("document_id")
            or metadata.get("source_id")
        )

        if not document_id:
            raise ValueError(
                f"Chunk {chunk_id} has no document_id/source_id metadata."
            )

        if not document_text:
            continue

        corpus.append(
            {
                "chunk_id": str(chunk_id),
                "document_id": str(document_id),
                "text": str(document_text),
                "metadata": metadata,
            }
        )

    if not corpus:
        raise RuntimeError(
            "No usable text chunks were found in ChromaDB."
        )

    unique_documents = {
        item["document_id"]
        for item in corpus
    }

    print(f"Loaded chunks: {len(corpus)}")
    print(f"Unique source documents: {len(unique_documents)}")

    return corpus


# ============================================================
# BM25 IMPLEMENTATION
# ============================================================

class SimpleBM25:
    """
    Lightweight BM25 implementation.

    This avoids introducing a new retrieval dependency.
    """

    def __init__(
        self,
        documents: list[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b

        self.tokenized_documents = [
            tokenize(document)
            for document in documents
        ]

        self.document_count = len(
            self.tokenized_documents
        )

        self.document_lengths = [
            len(tokens)
            for tokens in self.tokenized_documents
        ]

        self.average_document_length = (
            sum(self.document_lengths) / self.document_count
            if self.document_count
            else 0.0
        )

        self.term_frequencies = [
            Counter(tokens)
            for tokens in self.tokenized_documents
        ]

        document_frequency = defaultdict(int)

        for tokens in self.tokenized_documents:
            for term in set(tokens):
                document_frequency[term] += 1

        self.idf = {}

        for term, frequency in document_frequency.items():
            self.idf[term] = math.log(
                1
                + (
                    self.document_count
                    - frequency
                    + 0.5
                )
                / (
                    frequency + 0.5
                )
            )

    def score(self, query: str) -> np.ndarray:
        query_terms = tokenize(query)

        scores = np.zeros(
            self.document_count,
            dtype=np.float32,
        )

        if not query_terms:
            return scores

        for index, term_frequencies in enumerate(
            self.term_frequencies
        ):
            document_length = self.document_lengths[index]

            score = 0.0

            for term in query_terms:
                frequency = term_frequencies.get(term, 0)

                if frequency == 0:
                    continue

                idf = self.idf.get(term, 0.0)

                denominator = frequency + self.k1 * (
                    1
                    - self.b
                    + self.b
                    * document_length
                    / max(
                        self.average_document_length,
                        1.0,
                    )
                )

                score += (
                    idf
                    * frequency
                    * (self.k1 + 1)
                    / denominator
                )

            scores[index] = score

        return scores


# ============================================================
# RANKING AND DOCUMENT COLLAPSE
# ============================================================

def top_indices(
    scores: np.ndarray,
    limit: int,
) -> list[int]:
    if len(scores) == 0:
        return []

    limit = min(limit, len(scores))

    # Stable descending ordering.
    return np.argsort(
        -scores,
        kind="stable",
    )[:limit].tolist()


def reciprocal_rank_fusion(
    semantic_ranking: list[int],
    bm25_ranking: list[int],
    rrf_k: int = RRF_K,
) -> list[int]:
    fused_scores = defaultdict(float)

    for ranking in (
        semantic_ranking,
        bm25_ranking,
    ):
        for rank, chunk_index in enumerate(
            ranking,
            start=1,
        ):
            fused_scores[chunk_index] += (
                1.0 / (rrf_k + rank)
            )

    return sorted(
        fused_scores.keys(),
        key=lambda index: fused_scores[index],
        reverse=True,
    )


def collapse_chunks_to_documents(
    ranked_chunk_indices: list[int],
    corpus: list[dict[str, Any]],
    chunk_scores: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """
    Collapse chunk rankings into unique document rankings.

    For ordinary retrieval:
        The first occurrence of a document determines its rank.

    For cross-encoder reranking:
        The maximum cross-encoder score among that document's
        candidate chunks determines its score and rank.
    """

    if chunk_scores is None:
        results = []
        seen_documents = set()

        for chunk_index in ranked_chunk_indices:
            item = corpus[chunk_index]
            document_id = item["document_id"]

            if document_id in seen_documents:
                continue

            seen_documents.add(document_id)

            results.append(
                {
                    "document_id": document_id,
                    "chunk_id": item["chunk_id"],
                    "score": None,
                    "text": item["text"],
                }
            )

        return results

    best_by_document = {}

    for chunk_index, score in chunk_scores.items():
        item = corpus[chunk_index]
        document_id = item["document_id"]

        existing = best_by_document.get(document_id)

        if (
            existing is None
            or score > existing["score"]
        ):
            best_by_document[document_id] = {
                "document_id": document_id,
                "chunk_id": item["chunk_id"],
                "score": float(score),
                "text": item["text"],
            }

    return sorted(
        best_by_document.values(),
        key=lambda item: item["score"],
        reverse=True,
    )


# ============================================================
# METRICS
# ============================================================

def evaluate_ranking(
    ranked_documents: list[dict[str, Any]],
    relevant_documents: set[str],
) -> dict[str, Any]:
    output = {
        "relevant_documents_available": len(
            relevant_documents
        ),
        "unique_documents_returned": len(
            ranked_documents
        ),
    }

    for k in TOP_K_VALUES:
        top_documents = ranked_documents[:k]

        returned_ids = [
            item["document_id"]
            for item in top_documents
        ]

        hits = sum(
            document_id in relevant_documents
            for document_id in returned_ids
        )

        # Slot-normalized precision:
        # missing unique-document slots count as misses.
        precision_slot = hits / k

        # Precision over actual unique documents returned.
        precision_returned = (
            hits / len(returned_ids)
            if returned_ids
            else 0.0
        )

        recall = (
            hits / len(relevant_documents)
            if relevant_documents
            else 0.0
        )

        reciprocal_rank = 0.0

        for rank, document_id in enumerate(
            returned_ids,
            start=1,
        ):
            if document_id in relevant_documents:
                reciprocal_rank = 1.0 / rank
                break

        f1 = (
            2 * precision_slot * recall
            / (precision_slot + recall)
            if precision_slot + recall > 0
            else 0.0
        )

        output[f"hits_at_{k}"] = hits
        output[f"precision_slot_at_{k}"] = precision_slot
        output[f"precision_returned_at_{k}"] = precision_returned
        output[f"recall_at_{k}"] = recall
        output[f"mrr_at_{k}"] = reciprocal_rank
        output[f"f1_at_{k}"] = f1

    return output


def aggregate_metrics(
    per_query_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    aggregate = {}

    metric_names = [
        "precision_slot_at_5",
        "precision_returned_at_5",
        "recall_at_5",
        "mrr_at_5",
        "f1_at_5",
        "precision_slot_at_10",
        "precision_returned_at_10",
        "recall_at_10",
        "mrr_at_10",
        "f1_at_10",
        "candidate_recall_at_50",
        "candidate_unique_documents",
        "candidate_generation_latency_ms",
        "reranking_latency_ms",
        "total_latency_ms",
    ]

    for metric in metric_names:
        values = [
            safe_float(row[metric])
            for row in per_query_rows
            if row.get(metric) is not None
        ]

        aggregate[f"mean_{metric}"] = (
            statistics.mean(values)
            if values
            else 0.0
        )

    return aggregate


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main() -> int:
    print_section("PHASE 4.8.6 — CROSS-ENCODER RERANKING EXPERIMENT")

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Candidate pool size: {CANDIDATE_POOL_SIZE}")
    print(f"Embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"Reranker model: {RERANKER_MODEL_NAME}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Load evaluation data
    # --------------------------------------------------------

    print_section("1. LOAD EVALUATION QUERIES")

    queries = load_evaluation_queries()

    print(f"Evaluation queries: {len(queries)}")

    # --------------------------------------------------------
    # 2. Load corpus
    # --------------------------------------------------------

    print_section("2. LOAD VALIDATED CHROMADB CORPUS")

    corpus = load_corpus()

    texts = [
        item["text"]
        for item in corpus
    ]

    # --------------------------------------------------------
    # 3. Load embedding model and create in-memory embeddings
    # --------------------------------------------------------

    print_section("3. LOAD EMBEDDING MODEL")

    embedding_load_start = time.perf_counter()

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    embedding_model_load_ms = (
        time.perf_counter() - embedding_load_start
    ) * 1000

    print(
        f"Embedding model loaded in "
        f"{embedding_model_load_ms:.2f} ms"
    )

    print("Encoding corpus chunks in memory...")

    corpus_embedding_start = time.perf_counter()

    corpus_embeddings = embedding_model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    corpus_embeddings = np.asarray(
        corpus_embeddings,
        dtype=np.float32,
    )

    if corpus_embeddings.ndim != 2:
        raise RuntimeError(
            "Corpus embeddings must be a 2D matrix."
        )

    if corpus_embeddings.shape[0] != len(corpus):
        raise RuntimeError(
            "Embedding count does not match corpus chunk count."
        )

    corpus_embedding_time_ms = (
        time.perf_counter() - corpus_embedding_start
    ) * 1000

    print(
        f"Corpus embedding shape: {corpus_embeddings.shape}"
    )
    print(
        f"Corpus encoding time: {corpus_embedding_time_ms:.2f} ms"
    )

    # --------------------------------------------------------
    # 4. Build BM25 index in memory
    # --------------------------------------------------------

    print_section("4. BUILD BM25 INDEX")

    bm25_start = time.perf_counter()

    bm25 = SimpleBM25(texts)

    bm25_index_build_ms = (
        time.perf_counter() - bm25_start
    ) * 1000

    print(
        f"BM25 index built in {bm25_index_build_ms:.2f} ms"
    )

    # --------------------------------------------------------
    # 5. Load cross-encoder
    # --------------------------------------------------------

    print_section("5. LOAD CROSS-ENCODER RERANKER")

    reranker_load_start = time.perf_counter()

    reranker = CrossEncoder(
        RERANKER_MODEL_NAME,
        max_length=RERANK_MAX_LENGTH,
    )

    reranker_load_ms = (
        time.perf_counter() - reranker_load_start
    ) * 1000

    print(
        f"Cross-encoder loaded in {reranker_load_ms:.2f} ms"
    )

    # Warm-up call is deliberately excluded from measured
    # per-query reranking latency.
    print("Warming up cross-encoder...")

    reranker.predict(
        [
            (
                "What are the eligibility requirements?",
                "Eligibility requirements and qualifications.",
            )
        ],
        show_progress_bar=False,
    )

    print("Cross-encoder warm-up complete.")

    # --------------------------------------------------------
    # 6. Run retrieval and reranking
    # --------------------------------------------------------

    print_section("6. RUN RETRIEVAL AND RERANKING")

    all_query_rows = []
    all_candidate_rows = []

    total_query_count = len(queries)

    for query_number, query_item in enumerate(
        queries,
        start=1,
    ):
        query_id = query_item["query_id"]
        query_text = query_item["query"]
        relevant_documents = query_item["relevant_documents"]

        print(
            f"\n[{query_number}/{total_query_count}] "
            f"{query_id}: {query_text}"
        )

        # ----------------------------------------------------
        # Semantic candidate generation
        # ----------------------------------------------------

        semantic_start = time.perf_counter()

        query_embedding = embedding_model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

        semantic_scores = (
            corpus_embeddings @ query_embedding
        )

        semantic_ranking = top_indices(
            semantic_scores,
            CANDIDATE_POOL_SIZE,
        )

        semantic_latency_ms = (
            time.perf_counter() - semantic_start
        ) * 1000

        # ----------------------------------------------------
        # BM25 candidate generation
        # ----------------------------------------------------

        bm25_start = time.perf_counter()

        bm25_scores = bm25.score(query_text)

        bm25_ranking = top_indices(
            bm25_scores,
            CANDIDATE_POOL_SIZE,
        )

        bm25_latency_ms = (
            time.perf_counter() - bm25_start
        ) * 1000

        # ----------------------------------------------------
        # Hybrid RRF candidate generation
        # ----------------------------------------------------

        hybrid_start = time.perf_counter()

        hybrid_ranking = reciprocal_rank_fusion(
            semantic_ranking,
            bm25_ranking,
        )

        hybrid_ranking = hybrid_ranking[
            :CANDIDATE_POOL_SIZE
        ]

        hybrid_latency_ms = (
            time.perf_counter() - hybrid_start
        ) * 1000

        rankings = {
            "semantic": (
                semantic_ranking,
                semantic_latency_ms,
            ),
            "bm25": (
                bm25_ranking,
                bm25_latency_ms,
            ),
            "hybrid_rrf": (
                hybrid_ranking,
                semantic_latency_ms
                + bm25_latency_ms
                + hybrid_latency_ms,
            ),
        }

        # ----------------------------------------------------
        # Evaluate each original method and its reranked output
        # ----------------------------------------------------

        for method_name, (
            candidate_ranking,
            candidate_generation_latency_ms,
        ) in rankings.items():

            baseline_documents = collapse_chunks_to_documents(
                candidate_ranking,
                corpus,
            )

            baseline_metrics = evaluate_ranking(
                baseline_documents,
                relevant_documents,
            )

            candidate_document_ids = {
                corpus[index]["document_id"]
                for index in candidate_ranking
            }

            candidate_relevant_count = len(
                candidate_document_ids
                & relevant_documents
            )

            candidate_recall = (
                candidate_relevant_count
                / len(relevant_documents)
                if relevant_documents
                else 0.0
            )

            # ------------------------------------------------
            # Cross-encoder reranking
            # ------------------------------------------------

            rerank_pairs = [
                (
                    query_text,
                    corpus[index]["text"],
                )
                for index in candidate_ranking
            ]

            rerank_start = time.perf_counter()

            rerank_scores = reranker.predict(
                rerank_pairs,
                batch_size=RERANK_BATCH_SIZE,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

            reranking_latency_ms = (
                time.perf_counter() - rerank_start
            ) * 1000

            rerank_scores = np.asarray(
                rerank_scores
            ).reshape(-1)

            if len(rerank_scores) != len(candidate_ranking):
                raise RuntimeError(
                    f"Reranker returned {len(rerank_scores)} "
                    f"scores for {len(candidate_ranking)} candidates."
                )

            chunk_score_map = {
                chunk_index: safe_float(score)
                for chunk_index, score in zip(
                    candidate_ranking,
                    rerank_scores,
                )
            }

            reranked_chunk_indices = sorted(
                candidate_ranking,
                key=lambda index: chunk_score_map[index],
                reverse=True,
            )

            reranked_documents = collapse_chunks_to_documents(
                reranked_chunk_indices,
                corpus,
                chunk_scores=chunk_score_map,
            )

            reranked_metrics = evaluate_ranking(
                reranked_documents,
                relevant_documents,
            )

            total_latency_ms = (
                candidate_generation_latency_ms
                + reranking_latency_ms
            )

            # ------------------------------------------------
            # Per-query result rows
            # ------------------------------------------------

            baseline_row = {
                "query_id": query_id,
                "method": method_name,
                "configuration": "baseline",
                "candidate_pool_size": len(candidate_ranking),
                "candidate_unique_documents": len(
                    candidate_document_ids
                ),
                "candidate_relevant_documents": candidate_relevant_count,
                "candidate_recall_at_50": candidate_recall,
                "candidate_generation_latency_ms": (
                    candidate_generation_latency_ms
                ),
                "reranking_latency_ms": 0.0,
                "total_latency_ms": candidate_generation_latency_ms,
                **baseline_metrics,
            }

            reranked_row = {
                "query_id": query_id,
                "method": method_name,
                "configuration": "cross_encoder_reranked",
                "candidate_pool_size": len(candidate_ranking),
                "candidate_unique_documents": len(
                    candidate_document_ids
                ),
                "candidate_relevant_documents": candidate_relevant_count,
                "candidate_recall_at_50": candidate_recall,
                "candidate_generation_latency_ms": (
                    candidate_generation_latency_ms
                ),
                "reranking_latency_ms": reranking_latency_ms,
                "total_latency_ms": total_latency_ms,
                **reranked_metrics,
            }

            all_query_rows.extend(
                [
                    baseline_row,
                    reranked_row,
                ]
            )

            # ------------------------------------------------
            # Candidate-level evidence
            # ------------------------------------------------

            baseline_rank_by_chunk = {
                chunk_index: rank
                for rank, chunk_index in enumerate(
                    candidate_ranking,
                    start=1,
                )
            }

            reranked_rank_by_chunk = {
                chunk_index: rank
                for rank, chunk_index in enumerate(
                    reranked_chunk_indices,
                    start=1,
                )
            }

            for chunk_index in candidate_ranking:
                item = corpus[chunk_index]
                document_id = item["document_id"]

                all_candidate_rows.append(
                    {
                        "query_id": query_id,
                        "method": method_name,
                        "chunk_id": item["chunk_id"],
                        "document_id": document_id,
                        "is_strictly_relevant": (
                            document_id in relevant_documents
                        ),
                        "baseline_chunk_rank": (
                            baseline_rank_by_chunk[chunk_index]
                        ),
                        "reranked_chunk_rank": (
                            reranked_rank_by_chunk[chunk_index]
                        ),
                        "cross_encoder_score": (
                            chunk_score_map[chunk_index]
                        ),
                    }
                )

            print(
                f"  {method_name:12s} | "
                f"baseline R@5="
                f"{baseline_metrics['recall_at_5']:.3f} | "
                f"reranked R@5="
                f"{reranked_metrics['recall_at_5']:.3f} | "
                f"rerank="
                f"{reranking_latency_ms:.2f} ms"
            )

    # --------------------------------------------------------
    # 7. Aggregate results
    # --------------------------------------------------------

    print_section("7. AGGREGATE RESULTS")

    configurations = [
        ("semantic", "baseline"),
        ("semantic", "cross_encoder_reranked"),
        ("bm25", "baseline"),
        ("bm25", "cross_encoder_reranked"),
        ("hybrid_rrf", "baseline"),
        ("hybrid_rrf", "cross_encoder_reranked"),
    ]

    comparison_rows = []

    for method_name, configuration in configurations:
        matching_rows = [
            row
            for row in all_query_rows
            if row["method"] == method_name
            and row["configuration"] == configuration
        ]

        aggregate = aggregate_metrics(
            matching_rows
        )

        comparison_rows.append(
            {
                "method": method_name,
                "configuration": configuration,
                "query_count": len(matching_rows),
                **aggregate,
            }
        )

    print(
        f"{'Method':<14} "
        f"{'Configuration':<25} "
        f"{'P@5':>8} "
        f"{'R@5':>8} "
        f"{'MRR@5':>8} "
        f"{'F1@5':>8} "
        f"{'Total ms':>11}"
    )

    print("-" * 95)

    for row in comparison_rows:
        print(
            f"{row['method']:<14} "
            f"{row['configuration']:<25} "
            f"{row['mean_precision_slot_at_5']:>8.4f} "
            f"{row['mean_recall_at_5']:>8.4f} "
            f"{row['mean_mrr_at_5']:>8.4f} "
            f"{row['mean_f1_at_5']:>8.4f} "
            f"{row['mean_total_latency_ms']:>11.2f}"
        )

    # --------------------------------------------------------
    # 8. Determine whether reranking was beneficial
    # --------------------------------------------------------

    print_section("8. RERANKING BENEFIT ANALYSIS")

    benefit_analysis = {}

    for method_name in METHODS:
        baseline = next(
            row
            for row in comparison_rows
            if row["method"] == method_name
            and row["configuration"] == "baseline"
        )

        reranked = next(
            row
            for row in comparison_rows
            if row["method"] == method_name
            and row["configuration"] == "cross_encoder_reranked"
        )

        f1_delta = (
            reranked["mean_f1_at_5"]
            - baseline["mean_f1_at_5"]
        )

        recall_delta = (
            reranked["mean_recall_at_5"]
            - baseline["mean_recall_at_5"]
        )

        mrr_delta = (
            reranked["mean_mrr_at_5"]
            - baseline["mean_mrr_at_5"]
        )

        latency_delta = (
            reranked["mean_total_latency_ms"]
            - baseline["mean_total_latency_ms"]
        )

        # Reranking is considered beneficial for this experiment
        # when F1@5 improves and recall@5 does not decrease.
        beneficial = (
            f1_delta > 0
            and recall_delta >= 0
        )

        benefit_analysis[method_name] = {
            "baseline_f1_at_5": baseline["mean_f1_at_5"],
            "reranked_f1_at_5": reranked["mean_f1_at_5"],
            "f1_at_5_delta": f1_delta,
            "recall_at_5_delta": recall_delta,
            "mrr_at_5_delta": mrr_delta,
            "additional_total_latency_ms": latency_delta,
            "beneficial_under_experiment_rule": beneficial,
        }

        print(f"\n{method_name.upper()}")
        print(f"  F1@5 change:     {f1_delta:+.4f}")
        print(f"  Recall@5 change: {recall_delta:+.4f}")
        print(f"  MRR@5 change:    {mrr_delta:+.4f}")
        print(f"  Extra latency:   {latency_delta:+.2f} ms")
        print(
            "  Beneficial:      "
            + ("YES" if beneficial else "NO")
        )

    beneficial_methods = [
        method
        for method, result in benefit_analysis.items()
        if result["beneficial_under_experiment_rule"]
    ]

    if beneficial_methods:
        experiment_conclusion = (
            "RERANKING_SHOWED_BENEFIT_ON_AT_LEAST_ONE_RETRIEVER"
        )
        conclusion_text = (
            "Cross-encoder reranking improved F1@5 without reducing "
            "Recall@5 for: "
            + ", ".join(beneficial_methods)
            + ". This is preliminary evidence, not production approval."
        )
    else:
        experiment_conclusion = (
            "RERANKING_DID_NOT_SHOW_CLEAR_BENEFIT"
        )
        conclusion_text = (
            "Cross-encoder reranking did not improve F1@5 while "
            "preserving Recall@5 for any tested retriever. "
            "Do not add reranking to the production retrieval pipeline "
            "based on this experiment."
        )

    print("\nConclusion:")
    print(conclusion_text)

    # --------------------------------------------------------
    # 9. Save reports
    # --------------------------------------------------------

    print_section("9. SAVE EXPERIMENT REPORTS")

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    report = {
        "phase_task": "4.8.6 Implement reranking if beneficial",
        "experiment_timestamp_utc": timestamp,
        "experiment_status": "COMPLETED",
        "experiment_conclusion": experiment_conclusion,
        "conclusion": conclusion_text,
        "database_path": str(DATABASE_PATH),
        "collection_name": COLLECTION_NAME,
        "index_status": "VALIDATED_TEST_DATABASE",
        "production_migration_performed": False,
        "original_database_modified": False,
        "indexed_chunks": len(corpus),
        "unique_source_documents": len(
            {
                item["document_id"]
                for item in corpus
            }
        ),
        "query_count": len(queries),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "reranker_model": RERANKER_MODEL_NAME,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
        "rrf_k": RRF_K,
        "reranker_batch_size": RERANK_BATCH_SIZE,
        "reranker_max_length": RERANK_MAX_LENGTH,
        "evaluation_method": {
            "relevance_unit": "document",
            "strict_relevance_only": True,
            "partial_relevance_in_binary_metrics": False,
            "candidate_retrieval_unit": "chunk",
            "candidate_pool": CANDIDATE_POOL_SIZE,
            "document_collapse": (
                "Baseline: first occurrence of a document in chunk ranking. "
                "Reranked: maximum cross-encoder score among candidate "
                "chunks belonging to each document."
            ),
            "precision_at_k": (
                "Slot-normalized precision: relevant unique documents "
                "divided by K; missing unique-document slots count as misses."
            ),
            "recall_at_k": (
                "Relevant unique documents retrieved divided by all "
                "strictly relevant documents judged for the query."
            ),
            "mrr_at_k": (
                "Reciprocal rank of the first strictly relevant unique "
                "document within the first K documents."
            ),
            "candidate_recall_at_50": (
                "Relevant unique documents present in the candidate pool "
                "divided by all strictly relevant documents."
            ),
            "latency_measurement": (
                "Candidate generation and cross-encoder scoring are timed "
                "separately. Total latency is their sum. Model loading, "
                "corpus embedding, and warm-up are excluded from per-query "
                "latency."
            ),
        },
        "model_initialization": {
            "embedding_model_load_ms": embedding_model_load_ms,
            "corpus_embedding_time_ms": corpus_embedding_time_ms,
            "bm25_index_build_ms": bm25_index_build_ms,
            "reranker_model_load_ms": reranker_load_ms,
        },
        "retrieval_comparison": comparison_rows,
        "reranking_benefit_analysis": benefit_analysis,
        "per_query_results": all_query_rows,
        "candidate_evidence": all_candidate_rows,
        "safety": {
            "chromadb_writes": 0,
            "production_database_modified": False,
            "existing_phase_4_8_reports_overwritten": False,
            "embeddings_created_in_memory": True,
            "reranking_created_in_memory": True,
        },
        "limitations": [
            "Only 10 manually judged evaluation queries were used.",
            "The corpus contains a limited number of unique source documents.",
            "The cross-encoder is a pretrained general-purpose English "
            "MS MARCO reranker and is not fine-tuned for HireVerify.",
            "Results are preliminary and do not establish production quality.",
            "Candidate recall limits the maximum possible reranking recall.",
            "Per-query latency excludes model loading and corpus/index setup.",
        ],
    }

    report_path = (
        OUTPUT_DIR
        / "reranking_experiment_report.json"
    )

    comparison_path = (
        OUTPUT_DIR
        / "reranking_comparison.csv"
    )

    per_query_path = (
        OUTPUT_DIR
        / "reranking_per_query_results.csv"
    )

    candidate_path = (
        OUTPUT_DIR
        / "reranking_candidate_evidence.csv"
    )

    write_json(
        report_path,
        report,
    )

    write_csv(
        comparison_path,
        comparison_rows,
    )

    write_csv(
        per_query_path,
        all_query_rows,
    )

    write_csv(
        candidate_path,
        all_candidate_rows,
    )

    print(f"\nJSON report:       {report_path}")
    print(f"Comparison CSV:   {comparison_path}")
    print(f"Per-query CSV:    {per_query_path}")
    print(f"Candidate CSV:    {candidate_path}")

    print_section("PHASE 4.8.6 EXPERIMENT FINISHED")

    print("No ChromaDB records were inserted, updated, or deleted.")
    print("No production retrieval configuration was changed.")
    print("Review the comparison report before making a production decision.")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("\nEXPERIMENT FAILED")
        print(f"{type(error).__name__}: {error}")
        raise
