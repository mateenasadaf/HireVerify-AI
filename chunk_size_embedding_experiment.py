"""
HireVerify AI — Chunk Size and Embedding Model Experiments

Purpose:
1. Compare different chunk sizes and overlap values.
2. Compare different sentence-transformer embedding models.
3. Evaluate retrieval using the same queries and relevance labels
   from the corrected Phase 4.8.1 evaluation report.

Safety:
- Uses processed documents as input.
- Uses in-memory NumPy cosine similarity.
- Does NOT modify ChromaDB.
- Does NOT overwrite existing chunks, embeddings, or manifests.
- Saves experiment results under reports/phase_4_8/.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.rag.text_chunker import TextChunker


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

PROCESSED_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "processed"
)

BASELINE_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_8"
    / "phase_4_8_1_final_report.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_8"
)


# ============================================================
# CHUNK SIZE EXPERIMENT CONFIGURATIONS
# ============================================================

CHUNK_CONFIGS = [
    {
        "chunk_size": 800,
        "overlap": 120,
        "label": "800_120",
    },
    {
        "chunk_size": 1200,
        "overlap": 180,
        "label": "1200_180",
    },
    {
        "chunk_size": 1600,
        "overlap": 240,
        "label": "1600_240",
    },
]


# ============================================================
# EMBEDDING MODELS
# ============================================================

EMBEDDING_MODELS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
    "BAAI/bge-small-en-v1.5",
]


TOP_K_VALUES = (5, 10)

BGE_QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


# ============================================================
# LOAD PHASE 4.8.1 EVALUATION QUERIES
# ============================================================

def load_evaluation_queries(
    path: Path,
) -> list[dict[str, Any]]:

    if not path.exists():
        raise FileNotFoundError(
            f"Phase 4.8.1 report not found: {path}\n"
            "Place the corrected evaluation report at "
            "reports/phase_4_8/phase_4_8_1_final_report.json."
        )

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    queries = report.get("queries", [])

    if not queries:
        raise ValueError(
            "No evaluation queries found in the baseline report."
        )

    normalized = []

    for item in queries:

        judgments = item.get(
            "document_relevance_judgments",
            {}
        )

        relevant_ids = sorted(
            doc_id
            for doc_id, judgment in judgments.items()
            if str(judgment).strip().lower() == "relevant"
        )

        if not item.get("query") or not relevant_ids:
            raise ValueError(
                f"Query {item.get('query_id')} is missing "
                "query text or relevant document labels."
            )

        normalized.append({
            "query_id": item["query_id"],
            "query": item["query"],
            "relevant_document_ids": relevant_ids,
        })

    return normalized


# ============================================================
# LOAD PROCESSED DOCUMENTS
# ============================================================

def load_processed_pages(
    processed_dir: Path,
) -> list[dict[str, Any]]:

    if not processed_dir.exists():
        raise FileNotFoundError(
            f"Processed document directory not found: "
            f"{processed_dir}"
        )

    documents = []

    for path in sorted(processed_dir.glob("*.json")):

        try:
            payload = json.loads(
                path.read_text(encoding="utf-8")
            )

        except Exception as exc:
            raise RuntimeError(
                f"Could not read {path}: {exc}"
            ) from exc

        metadata = payload.get("metadata") or {}

        if metadata.get("retrieval_eligible") is not True:
            continue

        pages = payload.get("pages")

        if not isinstance(pages, list) or not pages:
            continue

        source_id = (
            metadata.get("source_id")
            or path.stem
        )

        valid_pages = []

        for page in pages:

            if not isinstance(page, dict):
                continue

            text = page.get("text")

            if not isinstance(text, str) or not text.strip():
                continue

            valid_pages.append({
                "page_number": page.get("page_number"),
                "text": text,
            })

        if valid_pages:

            documents.append({
                "source_id": source_id,
                "document_id": (
                    metadata.get("document_id")
                    or source_id
                ),
                "title": (
                    metadata.get("title")
                    or path.stem
                ),
                "metadata": metadata,
                "pages": valid_pages,
            })

    if not documents:
        raise RuntimeError(
            "No retrieval-eligible processed documents "
            "with page text were found."
        )

    return documents


# ============================================================
# BUILD CHUNKS FOR EACH CONFIGURATION
# ============================================================

def build_chunk_variant(
    documents: list[dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> list[dict[str, Any]]:

    chunker = TextChunker(
        chunk_size=chunk_size,
        overlap=overlap,
    )

    records = []

    for document in documents:

        chunks = chunker.chunk_pages(
            document["pages"]
        )

        for chunk in chunks:

            if not chunk.text.strip():
                continue

            records.append({

                "chunk_id": (
                    f"{document['document_id']}:"
                    f"{chunk.page_number}:"
                    f"{chunk.chunk_index:05d}"
                ),

                "document_id": document["document_id"],

                "source_id": document["source_id"],

                "title": document["title"],

                "page_number": chunk.page_number,

                "chunk_index": chunk.chunk_index,

                "character_count": len(chunk.text),

                "text": chunk.text,

            })

    if not records:
        raise RuntimeError(
            f"No chunks generated for "
            f"{chunk_size}/{overlap}."
        )

    return records


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def metric_for_window(
    retrieved_document_ids: list[str],
    relevant_document_ids: list[str],
    k: int,
) -> dict[str, float | int]:

    window = retrieved_document_ids[:k]

    # Count each document only once.
    unique_docs = list(
        dict.fromkeys(window)
    )

    relevant = set(
        relevant_document_ids
    )

    hits = [
        doc_id
        for doc_id in unique_docs
        if doc_id in relevant
    ]

    precision_returned = (
        len(hits) / len(unique_docs)
        if unique_docs
        else 0.0
    )

    precision_slot = (
        len(hits) / k
    )

    recall = (
        len(hits) / len(relevant)
        if relevant
        else 0.0
    )

    first_relevant_rank = next(
        (
            rank
            for rank, doc_id in enumerate(
                unique_docs,
                start=1
            )
            if doc_id in relevant
        ),
        None,
    )

    reciprocal_rank = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    return {

        "precision_returned": precision_returned,

        "precision_slot_normalized": precision_slot,

        "recall": recall,

        "mrr": reciprocal_rank,

        "unique_documents_returned": len(unique_docs),

        "relevant_documents_available": len(relevant),

    }


# ============================================================
# AGGREGATE METRICS
# ============================================================

def aggregate(
    values: list[dict[str, Any]],
    key: str,
) -> float:

    numbers = [
        float(item[key])
        for item in values
    ]

    return (
        round(statistics.mean(numbers), 4)
        if numbers
        else 0.0
    )


# ============================================================
# MODEL-SPECIFIC QUERY FORMATTING
# ============================================================

def model_query_text(
    model_name: str,
    query: str,
) -> str:

    if model_name == "BAAI/bge-small-en-v1.5":
        return BGE_QUERY_PREFIX + query

    return query


# ============================================================
# EVALUATE ONE CHUNK + EMBEDDING CONFIGURATION
# ============================================================

def evaluate_configuration(
    model_name: str,
    model: Any,
    records: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    device: str,
    batch_size: int,
) -> dict[str, Any]:

    texts = [
        record["text"]
        for record in records
    ]

    # --------------------------------------------------------
    # Generate document embeddings
    # --------------------------------------------------------

    encode_start = time.perf_counter()

    document_vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    document_encode_seconds = (
        time.perf_counter() - encode_start
    )

    document_vectors = np.asarray(
        document_vectors,
        dtype=np.float32,
    )

    if document_vectors.ndim != 2:
        raise ValueError(
            "Document embeddings must be a 2D matrix."
        )

    if document_vectors.shape[0] != len(records):
        raise ValueError(
            "Document embedding count does not match "
            "chunk count."
        )

    if not np.isfinite(document_vectors).all():
        raise ValueError(
            "Document embeddings contain NaN or infinity."
        )

    norms = np.linalg.norm(
        document_vectors,
        axis=1,
    )

    if np.any(norms <= 0):
        raise ValueError(
            "Document embeddings contain zero vectors."
        )

    document_vectors = (
        document_vectors / norms[:, None]
    )

    # --------------------------------------------------------
    # Evaluate queries
    # --------------------------------------------------------

    per_query_rows = []

    metric_rows = {
        k: []
        for k in TOP_K_VALUES
    }

    query_latencies = []

    for query_item in queries:

        query_text = model_query_text(
            model_name,
            query_item["query"],
        )

        query_start = time.perf_counter()

        query_vector = model.encode(
            [query_text],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        )[0]

        # Cosine similarity because vectors are normalized.
        similarities = (
            document_vectors @ query_vector
        )

        ranked_indices = np.argsort(
            -similarities,
            kind="stable",
        )[:10]

        query_latency_ms = (
            time.perf_counter() - query_start
        ) * 1000.0

        query_latencies.append(
            query_latency_ms
        )

        ranked_records = [
            records[int(index)]
            for index in ranked_indices
        ]

        ranked_doc_ids = [
            record["document_id"]
            for record in ranked_records
        ]

        row = {

            "query_id": query_item["query_id"],

            "query": query_item["query"],

            "relevant_document_ids": (
                query_item["relevant_document_ids"]
            ),

            "retrieved_document_ids_top10": (
                ranked_doc_ids
            ),

            "retrieved_chunk_ids_top10": [
                record["chunk_id"]
                for record in ranked_records
            ],

            "top10_similarity_scores": [
                round(
                    float(similarities[int(index)]),
                    6,
                )
                for index in ranked_indices
            ],

            "latency_ms": round(
                query_latency_ms,
                3,
            ),

        }

        for k in TOP_K_VALUES:

            metrics = metric_for_window(
                ranked_doc_ids,
                query_item["relevant_document_ids"],
                k,
            )

            metric_rows[k].append(
                metrics
            )

            for metric_name, metric_value in metrics.items():

                row[
                    f"{metric_name}@{k}"
                ] = metric_value

        per_query_rows.append(row)

    # --------------------------------------------------------
    # Aggregate results
    # --------------------------------------------------------

    aggregate_metrics = {}

    for k in TOP_K_VALUES:

        rows = metric_rows[k]

        aggregate_metrics[f"at_{k}"] = {

            "document_precision_returned": aggregate(
                rows,
                "precision_returned",
            ),

            "document_precision_slot_normalized": aggregate(
                rows,
                "precision_slot_normalized",
            ),

            "document_recall": aggregate(
                rows,
                "recall",
            ),

            "document_mrr": aggregate(
                rows,
                "mrr",
            ),

            "average_unique_documents_returned": aggregate(
                rows,
                "unique_documents_returned",
            ),

            "average_relevant_documents_available": aggregate(
                rows,
                "relevant_documents_available",
            ),

        }

    return {

        "model_name": model_name,

        "embedding_dimension": int(
            document_vectors.shape[1]
        ),

        "device": device,

        "chunk_count": len(records),

        "document_embedding_seconds": round(
            document_encode_seconds,
            3,
        ),

        "mean_query_latency_ms": round(
            statistics.mean(query_latencies),
            3,
        ),

        "median_query_latency_ms": round(
            statistics.median(query_latencies),
            3,
        ),

        "aggregate_metrics": aggregate_metrics,

        "per_query": per_query_rows,

    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="Directory containing processed JSON documents.",
    )

    parser.add_argument(
        "--baseline-report",
        type=Path,
        default=BASELINE_REPORT,
        help="Corrected Phase 4.8.1 evaluation report.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device, such as cpu or cuda.",
    )

    parser.add_argument(
        "--models",
        nargs="*",
        default=EMBEDDING_MODELS,
        help="Optional list of embedding model IDs.",
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError(
            "--batch-size must be positive."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load evaluation data.
    queries = load_evaluation_queries(
        args.baseline_report
    )

    documents = load_processed_pages(
        args.processed_dir
    )

    from sentence_transformers import SentenceTransformer
    import torch

    device = (
        args.device
        or (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    print("=" * 78)
    print(
        "HIREVERIFY AI — CHUNK SIZE AND EMBEDDING EXPERIMENTS"
    )
    print("=" * 78)

    print(
        f"Processed documents: {len(documents)}"
    )

    print(
        f"Evaluation queries: {len(queries)}"
    )

    print(
        f"Device: {device}"
    )

    print(
        f"Embedding models: {len(args.models)}"
    )

    print(
        f"Chunk configurations: {len(CHUNK_CONFIGS)}"
    )

    print(
        "Retrieval: In-memory NumPy cosine similarity"
    )

    print(
        "ChromaDB writes: NONE"
    )

    print()

    all_results = []
    csv_rows = []
    failures = []

    # --------------------------------------------------------
    # Loop through chunk configurations
    # --------------------------------------------------------

    for chunk_config in CHUNK_CONFIGS:

        chunk_size = chunk_config["chunk_size"]
        overlap = chunk_config["overlap"]

        print("-" * 78)

        print(
            f"Building chunks: size={chunk_size}, "
            f"overlap={overlap}"
        )

        records = build_chunk_variant(
            documents,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        print(
            f"Generated chunks: {len(records)}"
        )

        # ----------------------------------------------------
        # Loop through embedding models
        # ----------------------------------------------------

        for model_name in args.models:

            print()
            print(
                f"Embedding model: {model_name}"
            )

            model_start = time.perf_counter()

            try:

                model = SentenceTransformer(
                    model_name,
                    device=device,
                )

                model_load_seconds = (
                    time.perf_counter() - model_start
                )

                result = evaluate_configuration(
                    model_name=model_name,
                    model=model,
                    records=records,
                    queries=queries,
                    device=device,
                    batch_size=args.batch_size,
                )

                result.update({

                    "chunk_size": chunk_size,

                    "overlap": overlap,

                    "chunk_config": chunk_config["label"],

                    "model_load_seconds": round(
                        model_load_seconds,
                        3,
                    ),

                    "status": "success",

                })

                all_results.append(result)

                at5 = result[
                    "aggregate_metrics"
                ]["at_5"]

                at10 = result[
                    "aggregate_metrics"
                ]["at_10"]

                print(
                    f"Completed | "
                    f"Dimension={result['embedding_dimension']} | "
                    f"Chunks={len(records)} | "
                    f"Recall@5={at5['document_recall']:.4f} | "
                    f"MRR@5={at5['document_mrr']:.4f} | "
                    f"Recall@10={at10['document_recall']:.4f} | "
                    f"MRR@10={at10['document_mrr']:.4f} | "
                    f"Latency={result['mean_query_latency_ms']:.2f} ms"
                )

                # Store aggregate metrics for CSV.
                for k in TOP_K_VALUES:

                    metrics = result[
                        "aggregate_metrics"
                    ][f"at_{k}"]

                    csv_rows.append({

                        "chunk_size": chunk_size,

                        "overlap": overlap,

                        "chunk_config": chunk_config["label"],

                        "model_name": model_name,

                        "embedding_dimension": (
                            result["embedding_dimension"]
                        ),

                        "chunk_count": len(records),

                        "k": k,

                        **metrics,

                        "mean_query_latency_ms": (
                            result["mean_query_latency_ms"]
                        ),

                        "median_query_latency_ms": (
                            result["median_query_latency_ms"]
                        ),

                        "document_embedding_seconds": (
                            result["document_embedding_seconds"]
                        ),

                        "model_load_seconds": (
                            result["model_load_seconds"]
                        ),

                    })

                del model

            except Exception as exc:

                failures.append({

                    "chunk_config": chunk_config["label"],

                    "model_name": model_name,

                    "error": repr(exc),

                })

                print(
                    f"FAILED: {exc}"
                )

    # --------------------------------------------------------
    # Rank configurations
    # --------------------------------------------------------

    all_results.sort(
        key=lambda item: (

            item["aggregate_metrics"]["at_5"][
                "document_recall"
            ],

            item["aggregate_metrics"]["at_5"][
                "document_mrr"
            ],

            -item["mean_query_latency_ms"],

        ),
        reverse=True,
    )

    # --------------------------------------------------------
    # Build final JSON report
    # --------------------------------------------------------

    report = {

        "experiment": (
            "Chunk Size and Embedding Model Comparison"
        ),

        "created_at": (
            datetime.now(timezone.utc).isoformat()
        ),

        "evaluation_status": (
            "COMPLETED_WITH_FAILURES"
            if failures
            else "ALL_CONFIGURATIONS_COMPLETED"
        ),

        "processed_directory": str(
            args.processed_dir
        ),

        "baseline_report": str(
            args.baseline_report
        ),

        "documents_used": len(documents),

        "queries_used": len(queries),

        "query_ids": [
            item["query_id"]
            for item in queries
        ],

        "chunk_configurations": CHUNK_CONFIGS,

        "embedding_models_requested": args.models,

        "successful_configurations": len(
            all_results
        ),

        "failed_configurations": failures,

        "evaluation_method": {

            "retrieval": (
                "In-memory NumPy cosine similarity"
            ),

            "relevance_unit": "document",

            "relevance_labels": (
                "Strictly relevant document IDs from "
                "the corrected Phase 4.8.1 report"
            ),

            "precision_returned": (
                "Relevant unique documents in the first K "
                "retrieved chunks divided by unique documents "
                "represented in those K chunks"
            ),

            "precision_slot_normalized": (
                "Relevant unique documents in the first K "
                "retrieved chunks divided by K"
            ),

            "recall": (
                "Relevant unique documents in the first K "
                "retrieved chunks divided by all strictly "
                "relevant documents for the query"
            ),

            "mrr": (
                "Reciprocal rank of the first relevant unique "
                "document within the first K chunk window"
            ),

            "latency": (
                "Query embedding plus in-memory similarity "
                "ranking; excludes model loading and document "
                "embedding generation"
            ),

            "bge_query_instruction": BGE_QUERY_PREFIX,

        },

        "results_ranked": all_results,

        "limitations": [

            "Only 10 manually reviewed queries are available.",

            "Relevance labels are document-level, not chunk-level.",

            "The experiment uses processed page text and the "
            "existing TextChunker implementation.",

            "Model download and loading time are reported "
            "separately from query latency.",

            "The benchmark does not write to ChromaDB or "
            "production embedding files.",

        ],

        "database_write_operations": "NONE",

    }

    # --------------------------------------------------------
    # Save experiment reports
    # --------------------------------------------------------

    json_path = (
        args.output_dir
        / "chunk_size_embedding_experiment_report.json"
    )

    comparison_csv_path = (
        args.output_dir
        / "chunk_size_embedding_comparison.csv"
    )

    per_query_csv_path = (
        args.output_dir
        / "chunk_size_embedding_per_query_results.csv"
    )

    json_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Save configuration comparison CSV
    # --------------------------------------------------------

    if csv_rows:

        with comparison_csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(csv_rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(csv_rows)

    # --------------------------------------------------------
    # Save per-query results CSV
    # --------------------------------------------------------

    per_query_rows = []

    for result in all_results:

        for query_result in result["per_query"]:

            per_query_rows.append({

                "chunk_size": result["chunk_size"],

                "overlap": result["overlap"],

                "chunk_config": result["chunk_config"],

                "model_name": result["model_name"],

                **{
                    key: value
                    for key, value in query_result.items()
                    if key not in {
                        "relevant_document_ids",
                        "retrieved_document_ids_top10",
                        "retrieved_chunk_ids_top10",
                        "top10_similarity_scores",
                    }
                },

                "relevant_document_ids": ";".join(
                    query_result["relevant_document_ids"]
                ),

                "retrieved_document_ids_top10": ";".join(
                    query_result[
                        "retrieved_document_ids_top10"
                    ]
                ),

                "retrieved_chunk_ids_top10": ";".join(
                    query_result[
                        "retrieved_chunk_ids_top10"
                    ]
                ),

                "top10_similarity_scores": ";".join(
                    str(value)
                    for value in query_result[
                        "top10_similarity_scores"
                    ]
                ),

            })

    if per_query_rows:

        with per_query_csv_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(per_query_rows[0].keys()),
            )

            writer.writeheader()
            writer.writerows(per_query_rows)

    # --------------------------------------------------------
    # Final console summary
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print("EXPERIMENT SUMMARY")
    print("=" * 78)

    print(
        f"Successful configurations: {len(all_results)}"
    )

    print(
        f"Failed configurations: {len(failures)}"
    )

    print(
        f"JSON report: {json_path}"
    )

    print(
        f"Comparison CSV: {comparison_csv_path}"
    )

    print(
        f"Per-query CSV: {per_query_csv_path}"
    )

    print(
        "ChromaDB writes: NONE"
    )

    if all_results:

        print()
        print(
            "TOP CONFIGURATIONS "
            "(ranked by Recall@5, MRR@5, then latency)"
        )

        for rank, result in enumerate(
            all_results[:5],
            start=1,
        ):

            at5 = result[
                "aggregate_metrics"
            ]["at_5"]

            at10 = result[
                "aggregate_metrics"
            ]["at_10"]

            print(

                f"{rank}. "

                f"Chunk={result['chunk_size']}/"
                f"{result['overlap']} | "

                f"Model={result['model_name']} | "

                f"Recall@5={at5['document_recall']:.4f} | "

                f"MRR@5={at5['document_mrr']:.4f} | "

                f"Recall@10={at10['document_recall']:.4f} | "

                f"MRR@10={at10['document_mrr']:.4f} | "

                f"Latency={result['mean_query_latency_ms']:.2f} ms"

            )

    return 0 if all_results else 1


if __name__ == "__main__":
    raise SystemExit(main())