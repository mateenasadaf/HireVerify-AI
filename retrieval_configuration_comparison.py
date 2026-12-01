
import csv
import json
from pathlib import Path
from datetime import datetime, timezone


OUTPUT_DIR = Path("reports/phase_4_8")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# 1. EMBEDDING MODEL COMPARISON
# Chunk size: 1200 characters
# Overlap: 180 characters
# ---------------------------------------------------------

embedding_results = [
    {
        "experiment": "embedding_model",
        "configuration": "all-MiniLM-L6-v2 | 1200/180",
        "chunk_size": 1200,
        "chunk_overlap": 180,
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "recall_at_5": 0.8000,
        "mrr_at_5": 1.0000,
        "recall_at_10": 0.8250,
        "mrr_at_10": 1.0000,
        "latency_ms": 16.87,
    },
    {
        "experiment": "embedding_model",
        "configuration": "BGE-small | 1200/180",
        "chunk_size": 1200,
        "chunk_overlap": 180,
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "recall_at_5": 0.7750,
        "mrr_at_5": 0.9000,
        "recall_at_10": None,
        "mrr_at_10": None,
        "latency_ms": 31.39,
    },
    {
        "experiment": "embedding_model",
        "configuration": "multi-qa-MiniLM | 1200/180",
        "chunk_size": 1200,
        "chunk_overlap": 180,
        "embedding_model": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1",
        "recall_at_5": 0.7500,
        "mrr_at_5": 0.8500,
        "recall_at_10": None,
        "mrr_at_10": None,
        "latency_ms": 24.68,
    },
    {
        "experiment": "embedding_model",
        "configuration": "paraphrase-multilingual | 1200/180",
        "chunk_size": 1200,
        "chunk_overlap": 180,
        "embedding_model": (
            "sentence-transformers/"
            "paraphrase-multilingual-MiniLM-L12-v2"
        ),
        "recall_at_5": 0.6750,
        "mrr_at_5": 0.6833,
        "recall_at_10": None,
        "mrr_at_10": None,
        "latency_ms": 30.23,
    },
]


# ---------------------------------------------------------
# 2. CHUNK SIZE CONFIGURATIONS
# Full comparative metrics are not included here because
# they are not available in the consolidated experiment
# results. These are corpus-size observations only.
# ---------------------------------------------------------

chunk_size_results = [
    {
        "chunk_size": 800,
        "overlap": 120,
        "total_chunks": 1583,
    },
    {
        "chunk_size": 1200,
        "overlap": 180,
        "total_chunks": 1070,
    },
    {
        "chunk_size": 1600,
        "overlap": 240,
        "total_chunks": 827,
    },
]


# ---------------------------------------------------------
# 3. SIMILARITY THRESHOLD EXPERIMENT
# These are offline post-filtering results over the
# original top-10 candidates.
# ---------------------------------------------------------

threshold_results = [
    {
        "threshold": "None",
        "precision_at_5": 0.6250,
        "recall_at_5": 0.6750,
        "mrr_at_5": 0.6833,
        "f1_at_5": 0.6083,
        "recall_at_10": 0.8250,
        "mrr_at_10": 0.7667,
        "retained_results": 100,
        "no_result_queries": 0,
    },
    {
        "threshold": 0.50,
        "precision_at_5": 0.6250,
        "recall_at_5": 0.6750,
        "mrr_at_5": 0.6833,
        "f1_at_5": 0.6083,
        "recall_at_10": 0.8250,
        "mrr_at_10": 0.7667,
        "retained_results": 100,
        "no_result_queries": 0,
    },
    {
        "threshold": 0.55,
        "precision_at_5": 0.6250,
        "recall_at_5": 0.6750,
        "mrr_at_5": 0.6833,
        "f1_at_5": 0.6083,
        "recall_at_10": 0.8250,
        "mrr_at_10": 0.7667,
        "retained_results": 94,
        "no_result_queries": 0,
    },
    {
        "threshold": 0.60,
        "precision_at_5": 0.6583,
        "recall_at_5": 0.6250,
        "mrr_at_5": 0.6833,
        "f1_at_5": 0.6150,
        "recall_at_10": 0.7750,
        "mrr_at_10": 0.7667,
        "retained_results": 78,
        "no_result_queries": 0,
    },
    {
        "threshold": 0.65,
        "precision_at_5": 0.6000,
        "recall_at_5": 0.5250,
        "mrr_at_5": 0.6500,
        "f1_at_5": 0.5333,
        "recall_at_10": 0.5250,
        "mrr_at_10": 0.6500,
        "retained_results": 48,
        "no_result_queries": 0,
    },
    {
        "threshold": 0.70,
        "precision_at_5": 0.4000,
        "recall_at_5": 0.2250,
        "mrr_at_5": 0.4000,
        "f1_at_5": 0.2733,
        "recall_at_10": 0.2250,
        "mrr_at_10": 0.4000,
        "retained_results": 14,
        "no_result_queries": 5,
    },
    {
        "threshold": 0.75,
        "precision_at_5": 0.3000,
        "recall_at_5": 0.1250,
        "mrr_at_5": 0.3000,
        "f1_at_5": 0.1733,
        "recall_at_10": 0.1250,
        "mrr_at_10": 0.3000,
        "retained_results": 6,
        "no_result_queries": 7,
    },
    {
        "threshold": 0.80,
        "precision_at_5": 0.2000,
        "recall_at_5": 0.1000,
        "mrr_at_5": 0.2000,
        "f1_at_5": 0.1333,
        "recall_at_10": 0.1000,
        "mrr_at_10": 0.2000,
        "retained_results": 2,
        "no_result_queries": 8,
    },
    {
        "threshold": 0.85,
        "precision_at_5": 0.0,
        "recall_at_5": 0.0,
        "mrr_at_5": 0.0,
        "f1_at_5": 0.0,
        "recall_at_10": 0.0,
        "mrr_at_10": 0.0,
        "retained_results": 0,
        "no_result_queries": 10,
    },
    {
        "threshold": 0.90,
        "precision_at_5": 0.0,
        "recall_at_5": 0.0,
        "mrr_at_5": 0.0,
        "f1_at_5": 0.0,
        "recall_at_10": 0.0,
        "mrr_at_10": 0.0,
        "retained_results": 0,
        "no_result_queries": 10,
    },
]


# ---------------------------------------------------------
# 4. HYBRID RETRIEVAL EXPERIMENT
# ---------------------------------------------------------

retrieval_results = [
    {
        "experiment": "retrieval",
        "method": "Semantic",
        "configuration": "Semantic baseline",
        "precision_at_5": 0.2800,
        "recall_at_5": 0.8250,
        "mrr_at_5": 1.0000,
        "f1_at_5": 0.3921,
        "latency_ms": 19.64,
        "latency_note": "Semantic retrieval",
    },
    {
        "experiment": "retrieval",
        "method": "BM25",
        "configuration": "BM25 baseline",
        "precision_at_5": 0.3600,
        "recall_at_5": 0.9750,
        "mrr_at_5": 0.9000,
        "f1_at_5": 0.4937,
        "latency_ms": 10.60,
        "latency_note": "BM25 retrieval",
    },
    {
        "experiment": "retrieval",
        "method": "Hybrid RRF",
        "configuration": "Hybrid RRF baseline",
        "precision_at_5": 0.3200,
        "recall_at_5": 0.9250,
        "mrr_at_5": 1.0000,
        "f1_at_5": 0.4492,
        "latency_ms": 30.27,
        "latency_note": (
            "Approximate end-to-end: semantic + BM25 + RRF fusion"
        ),
    },
]


# ---------------------------------------------------------
# 5. RERANKING EXPERIMENT
# ---------------------------------------------------------

reranking_results = [
    {
        "experiment": "reranking",
        "method": "Semantic",
        "configuration": "Semantic baseline",
        "precision_at_5": 0.2800,
        "recall_at_5": 0.8250,
        "mrr_at_5": 1.0000,
        "f1_at_5": 0.3921,
        "latency_ms": 17.43,
    },
    {
        "experiment": "reranking",
        "method": "Semantic",
        "configuration": "Semantic + cross-encoder",
        "precision_at_5": 0.3200,
        "recall_at_5": 0.9000,
        "mrr_at_5": 1.0000,
        "f1_at_5": 0.4429,
        "latency_ms": 3198.94,
    },
    {
        "experiment": "reranking",
        "method": "BM25",
        "configuration": "BM25 baseline",
        "precision_at_5": 0.3600,
        "recall_at_5": 0.9750,
        "mrr_at_5": 0.9000,
        "f1_at_5": 0.4937,
        "latency_ms": 5.92,
    },
    {
        "experiment": "reranking",
        "method": "BM25",
        "configuration": "BM25 + cross-encoder",
        "precision_at_5": 0.3600,
        "recall_at_5": 0.9500,
        "mrr_at_5": 1.0000,
        "f1_at_5": 0.4873,
        "latency_ms": 3599.85,
    },
    {
        "experiment": "reranking",
        "method": "Hybrid RRF",
        "configuration": "Hybrid RRF baseline",
        "precision_at_5": 0.3600,
        "recall_at_5": 0.9750,
        "mrr_at_5": 1.0000,
        "f1_at_5": 0.4937,
        "latency_ms": 23.43,
    },
    {
        "experiment": "reranking",
        "method": "Hybrid RRF",
        "configuration": "Hybrid RRF + cross-encoder",
        "precision_at_5": 0.3800,
        "recall_at_5": 1.0000,
        "mrr_at_5": 1.0000,
        "f1_at_5": 0.5159,
        "latency_ms": 3641.66,
    },
]


# ---------------------------------------------------------
# 6. COMBINED RETRIEVAL COMPARISON
# ---------------------------------------------------------

all_comparisons = retrieval_results + reranking_results

# Avoid duplicate baseline rows in the final comparison.
unique_comparisons = []
seen = set()

for item in all_comparisons:
    key = (
        item["configuration"],
        item["precision_at_5"],
        item["recall_at_5"],
        item["mrr_at_5"],
        item["f1_at_5"],
    )
    if key not in seen:
        seen.add(key)
        unique_comparisons.append(item)


# ---------------------------------------------------------
# 7. FINAL RECOMMENDATIONS
# ---------------------------------------------------------

recommendations = {
    "recommended_embedding_model": (
        "sentence-transformers/all-MiniLM-L6-v2"
    ),
    "recommended_chunk_size": 1200,
    "recommended_chunk_overlap": 180,
    "recommended_standalone_retrieval": "BM25",
    "recommended_similarity_threshold": 0.60,
    "hybrid_retrieval": (
        "Retain as an experimental alternative; "
        "do not make it the default yet."
    ),
    "cross_encoder_reranking": (
        "Do not enable by default due to approximately "
        "3.6-second query latency."
    ),
    "production_migration": "NOT APPROVED",
    "reason": (
        "Evaluation is limited to 10 queries and 21 documents. "
        "Metric definitions and baseline values differ across "
        "some experiment reports. A larger common evaluation "
        "set is required before production migration."
    ),
}


# ---------------------------------------------------------
# 8. METRIC CONSISTENCY NOTES
# ---------------------------------------------------------

metric_caveats = [
    (
        "Phase 4.8.1 and Phase 4.8.4 no-threshold results "
        "do not match exactly. Phase 4.8.1 reported slot-normalized "
        "Precision@5 of 0.28, Recall@5 of 0.675, and MRR@5 of "
        "0.6583. Phase 4.8.4 reported Precision@5 of 0.625, "
        "Recall@5 of 0.675, and MRR@5 of 0.6833."
    ),
    (
        "Phase 4.8.1 also reported returned-document precision "
        "separately from slot-normalized precision. These "
        "definitions must not be treated as interchangeable."
    ),
    (
        "The threshold experiment filters the original top-10 "
        "candidate set. It is not a fresh full-corpus retrieval "
        "run for each threshold."
    ),
    (
        "The hybrid RRF latency of 0.03 ms in its original "
        "experiment represents fusion overhead only. The "
        "approximate end-to-end latency is 30.27 ms using "
        "the reported semantic and BM25 timings."
    ),
    (
        "Reranking latency includes per-query retrieval and "
        "cross-encoder scoring, but excludes model loading. "
        "Model loading and corpus embedding time are separate "
        "one-time costs."
    ),
    (
        "Chunk-size experiment corpus counts are available, "
        "but full per-chunk-size quality metrics are not "
        "included in this consolidated report."
    ),
    (
        "The evaluation uses only 10 queries and 21 unique "
        "documents. Results are preliminary."
    ),
]


# ---------------------------------------------------------
# 9. BUILD FINAL JSON
# ---------------------------------------------------------

final_report = {
    "phase": "4.8.7",
    "title": "Final Retrieval Configuration Comparison",
    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    "evaluation_scope": {
        "evaluation_queries": 10,
        "unique_documents": 21,
        "corpus_chunks": 1070,
        "embedding_dimension": 384,
        "production_database_modified": False,
    },
    "embedding_model_comparison": embedding_results,
    "chunk_size_comparison": chunk_size_results,
    "similarity_threshold_comparison": threshold_results,
    "retrieval_comparison": retrieval_results,
    "reranking_comparison": reranking_results,
    "recommendations": recommendations,
    "metric_caveats": metric_caveats,
}

json_path = OUTPUT_DIR / "phase_4_8_7_final_comparison_report.json"

with json_path.open("w", encoding="utf-8") as file:
    json.dump(final_report, file, indent=4, ensure_ascii=False)


# ---------------------------------------------------------
# 10. EXPORT COMPARISON CSV
# ---------------------------------------------------------

csv_path = OUTPUT_DIR / "phase_4_8_7_retrieval_comparison.csv"

csv_columns = [
    "experiment",
    "method",
    "configuration",
    "precision_at_5",
    "recall_at_5",
    "mrr_at_5",
    "f1_at_5",
    "latency_ms",
    "latency_note",
]

with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=csv_columns)
    writer.writeheader()

    for item in unique_comparisons:
        writer.writerow({
            column: item.get(column)
            for column in csv_columns
        })


# ---------------------------------------------------------
# 11. GENERATE FINAL MARKDOWN REPORT
# ---------------------------------------------------------

md_path = OUTPUT_DIR / "phase_4_8_7_final_decision_report.md"

lines = [
    "# Phase 4.8.7 – Final Retrieval Configuration Comparison",
    "",
    f"Generated: {final_report['generated_at_utc']}",
    "",
    "## 1. Evaluation scope",
    "",
    "- Evaluation queries: 10",
    "- Unique documents: 21",
    "- Corpus chunks: 1,070",
    "- Embedding dimension: 384",
    "- Production database modified: No",
    "",
    "## 2. Embedding model comparison",
    "",
    "| Model | Recall@5 | MRR@5 | Latency (ms) |",
    "|---|---:|---:|---:|",
]

for item in embedding_results:
    lines.append(
        f"| {item['embedding_model']} "
        f"| {item['recall_at_5']:.4f} "
        f"| {item['mrr_at_5']:.4f} "
        f"| {item['latency_ms']:.2f} |"
    )

lines += [
    "",
    "Best tested semantic configuration: all-MiniLM-L6-v2 "
    "with 1,200-character chunks and 180-character overlap.",
    "",
    "## 3. Chunk-size comparison",
    "",
    "| Chunk size | Overlap | Total chunks |",
    "|---:|---:|---:|",
]

for item in chunk_size_results:
    lines.append(
        f"| {item['chunk_size']} | {item['overlap']} "
        f"| {item['total_chunks']} |"
    )

lines += [
    "",
    "Full quality metrics for each chunk-size configuration "
    "were not available in the consolidated results.",
    "",
    "## 4. Similarity threshold comparison",
    "",
    "| Threshold | Precision@5 | Recall@5 | MRR@5 | F1@5 | "
    "Retained | No-result queries |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]

for item in threshold_results:
    lines.append(
        f"| {item['threshold']} "
        f"| {item['precision_at_5']:.4f} "
        f"| {item['recall_at_5']:.4f} "
        f"| {item['mrr_at_5']:.4f} "
        f"| {item['f1_at_5']:.4f} "
        f"| {item['retained_results']} "
        f"| {item['no_result_queries']} |"
    )

lines += [
    "",
    "Threshold 0.60 achieved the highest reported F1@5 "
    "(0.6150) without producing zero-result queries. "
    "This is a provisional threshold, not a production-validated value.",
    "",
    "## 5. Retrieval and reranking comparison",
    "",
    "| Configuration | Precision@5 | Recall@5 | MRR@5 | "
    "F1@5 | Latency (ms) |",
    "|---|---:|---:|---:|---:|---:|",
]

for item in unique_comparisons:
    lines.append(
        f"| {item['configuration']} "
        f"| {item['precision_at_5']:.4f} "
        f"| {item['recall_at_5']:.4f} "
        f"| {item['mrr_at_5']:.4f} "
        f"| {item['f1_at_5']:.4f} "
        f"| {item['latency_ms']:.2f} |"
    )

lines += [
    "",
    "## 6. Final recommendations",
    "",
    f"- Embedding model: "
    f"{recommendations['recommended_embedding_model']}",
    "- Chunk size: 1,200 characters",
    "- Chunk overlap: 180 characters",
    "- Standalone retrieval baseline: BM25",
    "- Provisional similarity threshold: 0.60",
    "- Hybrid retrieval: retain for further evaluation",
    "- Cross-encoder reranking: do not enable by default",
    "- Production migration: not approved",
    "",
    "## 7. Metric consistency and limitations",
    "",
]

for caveat in metric_caveats:
    lines.append(f"- {caveat}")

lines += [
    "",
    "## 8. Final conclusion",
    "",
    "BM25 is the strongest practical standalone retrieval "
    "baseline in the current experiment. The all-MiniLM-L6-v2 "
    "embedding model with 1,200/180 chunking is the preferred "
    "semantic configuration. A 0.60 similarity threshold is "
    "the provisional threshold based on the threshold experiment. "
    "Hybrid retrieval and reranking remain experimental. "
    "No production database migration or production configuration "
    "change is authorized by this evaluation.",
    "",
]

md_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------
# 12. PRINT SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("PHASE 4.8.7 - FINAL COMPARISON COMPLETED")
print("=" * 65)

print("\nRecommended configuration:")
print("Embedding: all-MiniLM-L6-v2")
print("Chunk size: 1200")
print("Chunk overlap: 180")
print("Standalone retrieval: BM25")
print("Provisional threshold: 0.60")
print("Reranking: Not enabled by default")
print("Production migration: NOT APPROVED")

print("\nGenerated files:")

for path in [json_path, csv_path, md_path]:
    print(f"  {path}")

print("\nImportant:")
print("This is a preliminary comparison based on 10 queries.")
print("Metric inconsistencies are documented, not silently merged.")
print("No production database was modified.")

print("\nPHASE 4.8.7 REPORT GENERATION SUCCESSFUL")
