"""HireVerify AI - Phase 4.8.1 initial retrieval quality evaluation.

Runs against the already validated Phase 4.6 temporary ChromaDB index.
Does not create, modify, or migrate the production ChromaDB database.

Run from the HireVerify-AI project root using the project's HNSW-compatible
Python environment:
    python phase_4_8_1_initial_retrieval_evaluation.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.embedding_config import EmbeddingConfig
from backend.app.rag.semantic_retriever import SemanticRetriever


PROJECT_ROOT = Path(__file__).resolve().parent
INDEX_SUMMARY_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "chroma_index_summary.json"
OUTPUT_PATH = PROJECT_ROOT / "reports" / "phase_4_8" / "initial_retrieval_baseline.json"

# Provisional document-level relevance judgments. Each expected document ID
# must be checked against its retrieved text during review. These labels are
# not claims that every chunk in a document is relevant to the query.
EVALUATION_QUERIES = [
    {
        "query_id": "Q01",
        "query": "What qualifications and eligibility are prescribed for Labour Officer or Labour Welfare Officer posts?",
        "relevant_document_ids": ["HV-REC-003"],
    },
    {
        "query_id": "Q02",
        "query": "What are the recruitment rules and educational qualifications for Group A and Group B EDP cadre posts?",
        "relevant_document_ids": ["HV-REC-001"],
    },
    {
        "query_id": "Q03",
        "query": "What rules govern recognition of open and distance learning and online degree programmes?",
        "relevant_document_ids": ["HV-ACA-001", "HV-ACA-002", "HV-ACA-010"],
    },
    {
        "query_id": "Q04",
        "query": "What conditions govern awarding a VTU Bachelor of Engineering degree under the 2022 regulations?",
        "relevant_document_ids": ["HV-INS-002"],
    },
    {
        "query_id": "Q05",
        "query": "What degree requirements and academic rules apply under VTU's 2018 OBE CBCS scheme?",
        "relevant_document_ids": ["HV-INS-001"],
    },
    {
        "query_id": "Q06",
        "query": "What is the role of the National Academic Depository in verifying academic awards and certificates?",
        "relevant_document_ids": ["HV-VER-006", "HV-VER-007", "HV-VER-008", "HV-VER-009"],
    },
    {
        "query_id": "Q07",
        "query": "What requirements and guidelines apply to adopting the Choice Based Credit System in universities?",
        "relevant_document_ids": ["HV-ACA-008", "HV-INS-001", "HV-INS-003"],
    },
    {
        "query_id": "Q08",
        "query": "What are the UGC specifications for degree titles and degree nomenclature?",
        "relevant_document_ids": ["HV-ACA-006", "HV-ACA-005", "HV-ACA-010"],
    },
    {
        "query_id": "Q09",
        "query": "What minimum CGPA is required under the sample hiring eligibility policy?",
        "relevant_document_ids": ["HV-SYN-002", "HV-SYN-001"],
    },
    {
        "query_id": "Q10",
        "query": "What eligibility criteria are described in the sample hiring policy?",
        "relevant_document_ids": ["HV-SYN-001", "HV-SYN-002", "HV-SYN-003", "HV-SYN-004"],
    },
]


def load_index_summary() -> dict[str, Any]:
    if not INDEX_SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Index summary not found: {INDEX_SUMMARY_PATH}")

    summary = json.loads(INDEX_SUMMARY_PATH.read_text(encoding="utf-8"))
    if summary.get("index_status") != "VALIDATED_TEST_DATABASE":
        raise RuntimeError(
            "Expected the Phase 4.6 VALIDATED_TEST_DATABASE. "
            f"Found status: {summary.get('index_status')!r}"
        )

    if summary.get("production_migration", {}).get("status") != "NOT_PERFORMED":
        raise RuntimeError(
            "The summary no longer reports production_migration=NOT_PERFORMED. "
            "Stop and review the database target before running this benchmark."
        )

    return summary


def unique_document_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first/highest-ranked chunk for each document."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []

    for result in results:
        document_id = (result.get("metadata") or {}).get("document_id")
        if not document_id or document_id in seen:
            continue
        seen.add(document_id)
        unique.append({
            "document_id": document_id,
            "title": (result.get("metadata") or {}).get("title"),
            "chunk_id": result.get("chunk_id"),
            "page_number": (result.get("metadata") or {}).get("page_number"),
            "similarity_score": result.get("similarity_score"),
            "text_preview": (result.get("text") or "")[:500],
        })

    return unique


def calculate_metrics(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: list[str],
    k: int
) -> dict[str, float]:
    """
    Calculate document-level Precision@K, Recall@K and MRR@K.

    Precision always uses K as its denominator, including when fewer
    than K unique documents are returned.
    """
    top_k_ids = retrieved_doc_ids[:k]
    relevant = set(relevant_doc_ids)

    hits = [
        doc_id for doc_id in top_k_ids
        if doc_id in relevant
    ]

    # Standard fixed-K precision
    precision = len(hits) / k if k > 0 else 0.0

    # Fraction of all known relevant documents retrieved
    recall = len(set(hits)) / len(relevant) if relevant else 0.0

    # Reciprocal rank of the first relevant document
    reciprocal_rank = 0.0

    for rank, doc_id in enumerate(top_k_ids, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / rank
            break

    return {
        f"document_precision_at_{k}": precision,
        f"document_recall_at_{k}": recall,
        f"document_reciprocal_rank_at_{k}": reciprocal_rank,
    }


def main() -> int:
    summary = load_index_summary()
    db_path = Path(summary["database"]["persist_directory"])
    expected_count = int(summary["index_statistics"]["total_chunks"])

    # Critical safety check: do not allow ChromaVectorStore to silently create
    # a new empty directory if the validated temporary index is unavailable.
    if not db_path.is_dir():
        raise FileNotFoundError(
            "The validated temporary ChromaDB directory from the summary was not found:\n"
            f"{db_path}\n"
            "No database was created. Confirm the original Phase 4.6 test directory exists."
        )

    config = EmbeddingConfig(
        model_name=summary["database"]["embedding_model"],
        expected_dimension=int(summary["database"]["embedding_dimension"]),
        knowledge_base_dir=PROJECT_ROOT / "data" / "knowledge_base",
    )

    store = ChromaVectorStore(
        config=config,
        persist_directory=db_path,
        collection_name=summary["database"]["collection_name"],
    )

    actual_count = store.collection.count()
    if actual_count != expected_count:
        raise RuntimeError(
            f"Index count mismatch: expected {expected_count}, found {actual_count}. "
            "Benchmark stopped without modifying the collection."
        )

    retriever = SemanticRetriever(config=config, store=store)
    query_outputs = []
    latencies_ms = []
    metric_rows: dict[int, list[dict[str, float]]] = {5: [], 10: []}

    print("\nPHASE 4.8.1 - INITIAL RETRIEVAL QUALITY")
    print(f"Database: {db_path}")
    print(f"Collection: {store.collection.name}")
    print(f"Indexed chunks: {actual_count}")
    print(f"Embedding model: {config.model_name}")
    print("Retrieval mode: existing semantic retriever; top_k=10; no threshold; no metadata filter")

    for item in EVALUATION_QUERIES:
        started = time.perf_counter()
        response = retriever.retrieve(item["query"], top_k=10)
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies_ms.append(elapsed_ms)

        unique_docs = unique_document_results(response.get("results", []))
        retrieved_ids = [row["document_id"] for row in unique_docs]
        relevant_ids = item["relevant_document_ids"]

        metrics = {}
        for k in (5, 10):
            current = calculate_metrics(retrieved_ids, relevant_ids, k)
            metrics.update(current)
            metric_rows[k].append(current)

        query_result = {
            "query_id": item["query_id"],
            "query": item["query"],
            "provisional_relevant_document_ids": relevant_ids,
            "retrieved_chunk_count": response.get("total_results", 0),
            "retrieved_unique_documents": unique_docs,
            "latency_ms": round(elapsed_ms, 3),
            "metrics": metrics,
            "retriever_status": response.get("status"),
        }
        query_outputs.append(query_result)

        print(f"\n{item['query_id']}: {item['query']}")
        print(f"  latency: {elapsed_ms:.1f} ms | chunks: {response.get('total_results', 0)}")
        print(f"  retrieved docs: {retrieved_ids}")
        print(
            "  P@5={:.3f} R@5={:.3f} MRR@5={:.3f}".format(
                metrics["document_precision_at_5"],
                metrics["document_recall_at_5"],
                metrics["document_reciprocal_rank_at_5"],
            )
        )

    aggregate = {
        "mean_latency_ms": round(statistics.mean(latencies_ms), 3) if latencies_ms else 0.0,
        "median_latency_ms": round(statistics.median(latencies_ms), 3) if latencies_ms else 0.0,
        "metrics_at_5": {
            key: round(statistics.mean(row[key] for row in metric_rows[5]), 4)
            for key in metric_rows[5][0]
        },
        "metrics_at_10": {
            key: round(statistics.mean(row[key] for row in metric_rows[10]), 4)
            for key in metric_rows[10][0]
        },
    }

    output = {
        "phase_task": "4.8.1 Evaluate initial retrieval quality",
        "evaluated_at_epoch_seconds": time.time(),
        "database_path": str(db_path),
        "collection_name": store.collection.name,
        "index_status": summary["index_status"],
        "indexed_chunks": actual_count,
        "embedding_model": config.model_name,
        "embedding_dimension": config.expected_dimension,
        "retrieval_configuration": {
            "retriever": "SemanticRetriever",
            "top_k": 10,
            "similarity_threshold": None,
            "metadata_filter": None,
            "distance_metric": "cosine",
        },
        "evaluation_method": (
            "Document-level metrics over unique retrieved documents; "
            "Precision@K uses a fixed K denominator; relevance labels "
            "are provisional and require human review."
        ),
        "query_count": len(EVALUATION_QUERIES),
        "aggregate": aggregate,
        "queries": query_outputs,
        "limitations": [
            "Provisional relevant-document labels must be manually reviewed against the source text.",
            "Metrics are document-level, not chunk-level, because a reviewed chunk-level qrels set is not yet available.",
            "This benchmark measures the existing index and does not modify any ChromaDB data.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n========== AGGREGATE BASELINE ==========")
    print(json.dumps(aggregate, indent=2))
    print(f"\nSaved report: {OUTPUT_PATH}")
    print("Database writes: NONE (retrieval-only benchmark)")
    print("\nIMPORTANT: Review provisional relevance labels before treating these metrics as final.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\nEVALUATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
