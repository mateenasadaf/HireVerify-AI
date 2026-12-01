
import json
from pathlib import Path

from backend.app.evaluation.recall_evaluator import (
    K_VALUES,
    load_evaluation_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PRECISION_REPORT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_10"
    / "precision_at_k_results.json"
)

MRR_OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_10"
    / "mrr_results.json"
)


def calculate_reciprocal_rank_at_k(
    ranked_document_ids: list[str],
    relevant_document_ids: set[str],
    k: int,
) -> dict:
    """
    Calculate Reciprocal Rank@K.

    The rank is the position of the first relevant document
    in the ranked list. Positions are 1-based.
    """

    if k <= 0:
        raise ValueError("K must be positive.")

    if not relevant_document_ids:
        raise ValueError(
            "Relevant document set cannot be empty."
        )

    top_k_documents = ranked_document_ids[:k]

    first_relevant_rank = None

    for rank, document_id in enumerate(
        top_k_documents,
        start=1,
    ):
        if document_id in relevant_document_ids:
            first_relevant_rank = rank
            break

    reciprocal_rank = (
        1 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    return {
        "reciprocal_rank": reciprocal_rank,
        "first_relevant_rank": first_relevant_rank,
        "first_relevant_document_id": (
            top_k_documents[first_relevant_rank - 1]
            if first_relevant_rank is not None
            else None
        ),
        "k": k,
        "ranked_documents_checked": len(top_k_documents),
        "relevant_document_found": (
            first_relevant_rank is not None
        ),
    }


def load_ranked_retrieval_results() -> dict:
    if not PRECISION_REPORT_FILE.exists():
        raise FileNotFoundError(
            "Precision evaluation report not found: "
            f"{PRECISION_REPORT_FILE}. "
            "Run the Precision@K evaluator first."
        )

    with PRECISION_REPORT_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    if report.get("evaluation_status") != "COMPLETED":
        raise ValueError(
            "Precision evaluation report is not marked "
            "as completed."
        )

    return report


def run_evaluation() -> dict:
    print("=" * 70)
    print("HIREVERIFY AI - MRR EVALUATION")
    print("=" * 70)

    evaluation_records = load_evaluation_data()
    retrieval_report = load_ranked_retrieval_results()

    ranked_results = {
        item["query_id"]: item
        for item in retrieval_report["per_query_results"]
    }

    evaluation_ids = {
        item["query_id"]
        for item in evaluation_records
    }

    ranked_ids = set(ranked_results)

    if evaluation_ids != ranked_ids:
        missing = sorted(evaluation_ids - ranked_ids)
        unexpected = sorted(ranked_ids - evaluation_ids)

        raise ValueError(
            "Evaluation query IDs do not match the "
            "retrieval report. "
            f"Missing: {missing}; unexpected: {unexpected}"
        )

    print(
        f"\nAnswerable queries: {len(evaluation_records)}"
    )
    print(
        "Ranking source: precision_at_k_results.json"
    )

    per_query_results = []

    for index, item in enumerate(
        evaluation_records,
        start=1,
    ):
        query_id = item["query_id"]
        query_text = item["query"]
        relevant_ids = set(
            item["relevant_document_ids"]
        )

        ranked_documents = ranked_results[
            query_id
        ]["ranked_unique_document_ids"]

        print("\n" + "-" * 70)
        print(
            f"[{index}/{len(evaluation_records)}] "
            f"{query_id}: {query_text}"
        )

        query_metrics = {}

        for k in K_VALUES:
            metrics = calculate_reciprocal_rank_at_k(
                ranked_document_ids=ranked_documents,
                relevant_document_ids=relevant_ids,
                k=k,
            )

            query_metrics[f"rr_at_{k}"] = metrics

            rank = metrics["first_relevant_rank"]

            rank_display = (
                str(rank) if rank is not None else "Not found"
            )

            print(
                f"RR@{k}: "
                f"{metrics['reciprocal_rank']:.4f} "
                f"(first relevant rank: {rank_display})"
            )

        per_query_results.append({
            "query_id": query_id,
            "query": query_text,
            "total_relevant_documents": len(relevant_ids),
            "ranked_unique_document_ids": ranked_documents,
            "metrics": query_metrics,
        })

    macro_averages = {}

    for k in K_VALUES:
        metric_key = f"rr_at_{k}"

        values = [
            item["metrics"][metric_key][
                "reciprocal_rank"
            ]
            for item in per_query_results
        ]

        macro_averages[f"mrr_at_{k}"] = (
            sum(values) / len(values)
        )

    report = {
        "evaluation_name": "Mean Reciprocal Rank",
        "evaluation_status": "COMPLETED",
        "evaluation_protocol": {
            "unit_of_evaluation": "document",
            "ranking_source": (
                "precision_at_k_results.json"
            ),
            "ranking_method": (
                "Unique documents ordered by the first "
                "occurrence of their retrieved chunks."
            ),
            "k_values": K_VALUES,
            "aggregation": (
                "macro_average_across_answerable_queries"
            ),
            "unsupported_queries_excluded": True,
            "first_relevant_document_only": True,
        },
        "summary": {
            "answerable_queries_evaluated": len(
                per_query_results
            ),
            "k_values": K_VALUES,
            "macro_average_mrr": macro_averages,
        },
        "per_query_results": per_query_results,
    }

    MRR_OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    MRR_OUTPUT_FILE.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("MRR EVALUATION SUMMARY")
    print("=" * 70)

    for key, value in macro_averages.items():
        print(f"{key}: {value:.4f}")

    print(
        f"\nReport saved to: {MRR_OUTPUT_FILE}"
    )

    print("\nEVALUATION COMPLETED")

    return report


if __name__ == "__main__":
    run_evaluation()
