
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_REPORT = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_8"
    / "phase_4_8_1_final_report.json"
)

OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase_4_8"

TOP_K_VALUES = (5, 10)

# None means no threshold.
SIMILARITY_THRESHOLDS = [
    None,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]


def load_evaluation_data():
    if not INPUT_REPORT.exists():
        raise FileNotFoundError(
            f"Evaluation report not found: {INPUT_REPORT}"
        )

    with INPUT_REPORT.open("r", encoding="utf-8") as file:
        report = json.load(file)

    queries = report.get("queries")

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "The evaluation report contains no query records."
        )

    for query in queries:
        if not query.get("query"):
            raise ValueError(
                "An evaluation query is missing its query text."
            )

        if not isinstance(
            query.get("document_relevance_judgments"),
            dict,
        ):
            raise ValueError(
                f"Missing relevance judgments for "
                f"{query.get('query_id')}."
            )

        if not isinstance(query.get("retrieved_chunks"), list):
            raise ValueError(
                f"Missing retrieved_chunks for "
                f"{query.get('query_id')}."
            )

    return report, queries


def get_relevant_documents(query_record):
    judgments = query_record["document_relevance_judgments"]

    # Partial and unjudged documents are excluded from binary metrics.
    return {
        document_id
        for document_id, judgment in judgments.items()
        if judgment == "relevant"
    }


def apply_threshold(chunks, threshold):
    if threshold is None:
        return list(chunks)

    return [
        chunk
        for chunk in chunks
        if float(chunk["similarity_score"]) >= threshold
    ]


def unique_documents(chunks):
    """
    Preserve the original ranking while removing duplicate documents.
    """
    seen = set()
    documents = []

    for chunk in chunks:
        document_id = chunk.get("document_id")

        if not document_id or document_id in seen:
            continue

        seen.add(document_id)
        documents.append(document_id)

    return documents


def calculate_metrics(chunks, relevant_documents, k):
    """
    Metrics use the first K chunks, then deduplicate document IDs.

    Precision returned:
        Relevant unique documents / unique documents returned.

    Slot-normalized precision:
        Relevant unique documents / K.

    Recall:
        Relevant unique documents retrieved / all relevant documents.

    MRR:
        Reciprocal rank of the first relevant unique document.
    """

    top_chunks = chunks[:k]
    retrieved_documents = unique_documents(top_chunks)

    relevant_hits = [
        document_id
        for document_id in retrieved_documents
        if document_id in relevant_documents
    ]

    if retrieved_documents:
        precision = len(relevant_hits) / len(retrieved_documents)
    else:
        precision = 0.0

    slot_precision = len(relevant_hits) / k

    if relevant_documents:
        recall = len(relevant_hits) / len(relevant_documents)
    else:
        recall = 0.0

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(
        retrieved_documents,
        start=1,
    ):
        if document_id in relevant_documents:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "precision_returned": precision,
        "precision_slot_normalized": slot_precision,
        "recall": recall,
        "mrr": reciprocal_rank,
        "unique_documents_returned": len(retrieved_documents),
        "relevant_documents_retrieved": len(relevant_hits),
        "relevant_documents_available": len(relevant_documents),
    }


def calculate_f1(precision, recall):
    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def evaluate_query(query_record, threshold):
    original_chunks = query_record["retrieved_chunks"]

    filtered_chunks = apply_threshold(
        original_chunks,
        threshold,
    )

    relevant_documents = get_relevant_documents(
        query_record
    )

    result = {
        "query_id": query_record.get("query_id"),
        "query": query_record["query"],
        "threshold": threshold,
        "candidate_chunks": len(original_chunks),
        "retained_chunks": len(filtered_chunks),
        "filtered_chunks": (
            len(original_chunks) - len(filtered_chunks)
        ),
        "status": (
            "success" if filtered_chunks else "no_results"
        ),
    }

    for k in TOP_K_VALUES:
        metrics = calculate_metrics(
            filtered_chunks,
            relevant_documents,
            k,
        )

        for metric_name, metric_value in metrics.items():
            result[f"{metric_name}@{k}"] = metric_value

        result[f"f1@{k}"] = calculate_f1(
            metrics["precision_returned"],
            metrics["recall"],
        )

    result["retained_chunk_evidence"] = [
        {
            "rank": rank,
            "chunk_id": chunk.get("chunk_id"),
            "document_id": chunk.get("document_id"),
            "similarity_score": chunk.get("similarity_score"),
            "page_number": chunk.get("page_number"),
        }
        for rank, chunk in enumerate(
            filtered_chunks,
            start=1,
        )
    ]

    return result


def average(values):
    return statistics.mean(values) if values else 0.0


def summarize_configuration(threshold, query_results):
    summary = {
        "threshold": threshold,
        "query_count": len(query_results),
        "no_result_queries": sum(
            result["status"] == "no_results"
            for result in query_results
        ),
        "successful_queries": sum(
            result["status"] == "success"
            for result in query_results
        ),
        "total_candidate_chunks": sum(
            result["candidate_chunks"]
            for result in query_results
        ),
        "total_retained_chunks": sum(
            result["retained_chunks"]
            for result in query_results
        ),
        "total_filtered_chunks": sum(
            result["filtered_chunks"]
            for result in query_results
        ),
    }

    candidate_total = summary["total_candidate_chunks"]

    summary["retention_rate"] = (
        summary["total_retained_chunks"] / candidate_total
        if candidate_total
        else 0.0
    )

    for k in TOP_K_VALUES:
        metric_names = [
            "precision_returned",
            "precision_slot_normalized",
            "recall",
            "mrr",
            "f1",
        ]

        for metric_name in metric_names:
            key = f"{metric_name}@{k}"

            summary[f"mean_{key}"] = average(
                [result[key] for result in query_results]
            )

    return summary


def save_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def save_csv(path, rows):
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)


def choose_recommended_threshold(summaries):
    """
    Select the best threshold using macro F1@5.
    Break ties using Recall@5, MRR@5, then retention rate.
    """

    candidates = [
        item
        for item in summaries
        if item["threshold"] is not None
    ]

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda item: (
            item["mean_f1@5"],
            item["mean_recall@5"],
            item["mean_mrr@5"],
            item["retention_rate"],
        ),
    )


def main():
    print("=" * 78)
    print("HIREVERIFY AI — SIMILARITY THRESHOLD EXPERIMENT")
    print("=" * 78)

    report, queries = load_evaluation_data()

    print(f"Evaluation queries: {len(queries)}")
    print(
        f"Source report: {INPUT_REPORT}"
    )
    print(
        "Threshold configurations:",
        len(SIMILARITY_THRESHOLDS),
    )
    print("Retrieval method: Existing ranked top-10 candidates")
    print("ChromaDB writes: NONE")
    print("Embedding generation: NONE")

    all_summaries = []
    all_query_results = []

    for threshold in SIMILARITY_THRESHOLDS:
        label = (
            "NO_THRESHOLD"
            if threshold is None
            else f"{threshold:.2f}"
        )

        print("\n" + "-" * 78)
        print(f"Evaluating threshold: {label}")

        query_results = [
            evaluate_query(query, threshold)
            for query in queries
        ]

        summary = summarize_configuration(
            threshold,
            query_results,
        )

        all_summaries.append(summary)
        all_query_results.extend(query_results)

        print(
            f"Recall@5={summary['mean_recall@5']:.4f} | "
            f"Precision@5={summary['mean_precision_returned@5']:.4f} | "
            f"MRR@5={summary['mean_mrr@5']:.4f} | "
            f"F1@5={summary['mean_f1@5']:.4f}"
        )

        print(
            f"Recall@10={summary['mean_recall@10']:.4f} | "
            f"MRR@10={summary['mean_mrr@10']:.4f}"
        )

        print(
            f"Retained chunks={summary['total_retained_chunks']} / "
            f"{summary['total_candidate_chunks']} | "
            f"No-result queries={summary['no_result_queries']}"
        )

    baseline = next(
        item
        for item in all_summaries
        if item["threshold"] is None
    )

    recommendation = choose_recommended_threshold(
        all_summaries
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    report_output = {
        "phase_task": "4.8.4 Implement similarity thresholds",
        "experiment_timestamp_utc": timestamp,
        "evaluation_source": str(INPUT_REPORT),
        "evaluation_query_count": len(queries),
        "retrieval_method": (
            "Offline threshold sweep over the original ranked "
            "top-10 retrieved chunks from Phase 4.8.1."
        ),
        "threshold_semantics": (
            "Retain chunks where similarity_score >= threshold."
        ),
        "similarity_metric": (
            "Cosine similarity, calculated as 1 - cosine distance."
        ),
        "evaluation_notes": [
            "Original retrieval ranking is preserved.",
            "Thresholds are applied to the same top-10 candidate chunks.",
            "Partial and unjudged documents are excluded from binary metrics.",
            "No ChromaDB writes or embedding generation were performed.",
            "Latency is not re-measured in this offline experiment.",
            "Results measure threshold filtering over top-10 candidates, "
            "not a fresh full-corpus retrieval for every threshold."
        ],
        "threshold_summaries": all_summaries,
        "baseline_without_threshold": baseline,
        "recommended_threshold_by_macro_f1_at_5": recommendation,
        "per_query_results": all_query_results,
    }

    report_path = (
        OUTPUT_DIR
        / "similarity_threshold_experiment_report.json"
    )

    comparison_path = (
        OUTPUT_DIR
        / "similarity_threshold_comparison.csv"
    )

    per_query_path = (
        OUTPUT_DIR
        / "similarity_threshold_per_query_results.csv"
    )

    save_json(report_path, report_output)
    save_csv(comparison_path, all_summaries)

    # Keep the CSV compact and readable.
    csv_query_results = []

    for result in all_query_results:
        csv_query_results.append({
            key: value
            for key, value in result.items()
            if key != "retained_chunk_evidence"
        })

    save_csv(
        per_query_path,
        csv_query_results,
    )

    print("\n" + "=" * 78)
    print("THRESHOLD EXPERIMENT SUMMARY")
    print("=" * 78)

    print(f"Configurations evaluated: {len(all_summaries)}")
    print(f"Queries evaluated: {len(queries)}")

    if recommendation:
        print(
            "Recommended experimental threshold:",
            recommendation["threshold"],
        )

        print(
            f"Macro F1@5: {recommendation['mean_f1@5']:.4f}"
        )

        print(
            f"Macro Recall@5: "
            f"{recommendation['mean_recall@5']:.4f}"
        )

        print(
            f"Macro MRR@5: "
            f"{recommendation['mean_mrr@5']:.4f}"
        )

        print(
            f"No-result queries: "
            f"{recommendation['no_result_queries']}"
        )

    print("\nGenerated files:")
    print(report_path)
    print(comparison_path)
    print(per_query_path)

    print("\nChromaDB writes: NONE")
    print("Original evaluation report modified: NO")


if __name__ == "__main__":
    main()
