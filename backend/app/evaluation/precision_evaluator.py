
import json
from pathlib import Path

from backend.app.evaluation.recall_evaluator import (
    K_VALUES,
    OUTPUT_FILE,
    RETRIEVAL_CANDIDATE_COUNT,
    create_retriever,
    load_evaluation_data,
    rank_unique_documents,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

PRECISION_OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_10"
    / "precision_at_k_results.json"
)


def calculate_precision_at_k(
    ranked_document_ids: list[str],
    relevant_document_ids: set[str],
    k: int,
) -> dict:
    """
    Calculate document-level Precision@K.

    The denominator is always K. If fewer than K unique
    documents are returned, the missing positions count
    as non-relevant.
    """

    if k <= 0:
        raise ValueError("K must be positive.")

    if not relevant_document_ids:
        raise ValueError(
            "Relevant document set cannot be empty."
        )

    selected_documents = ranked_document_ids[:k]

    matched_documents = (
        set(selected_documents) & relevant_document_ids
    )

    relevant_count = len(matched_documents)

    precision = relevant_count / k

    return {
        "precision": precision,
        "relevant_documents_found": relevant_count,
        "precision_denominator": k,
        "unique_documents_available": len(
            ranked_document_ids
        ),
        "unique_documents_returned": len(
            selected_documents
        ),
        "fewer_than_k_documents_available": (
            len(ranked_document_ids) < k
        ),
        "retrieved_document_ids": selected_documents,
        "matched_relevant_document_ids": sorted(
            matched_documents
        ),
    }


def run_evaluation() -> dict:
    print("=" * 70)
    print("HIREVERIFY AI - PRECISION@K EVALUATION")
    print("=" * 70)

    evaluation_records = load_evaluation_data()

    print(
        f"\nAnswerable queries: {len(evaluation_records)}"
    )

    retriever, store = create_retriever()

    print(
        f"Validated database chunks: "
        f"{store.collection.count()}"
    )

    print(
        f"Retrieval candidate limit: "
        f"{RETRIEVAL_CANDIDATE_COUNT}"
    )

    per_query_results = []

    for index, item in enumerate(
        evaluation_records,
        start=1,
    ):
        query_id = item["query_id"]
        query_text = item["query"]
        relevant_ids = item["relevant_document_ids"]

        print("\n" + "-" * 70)
        print(
            f"[{index}/{len(evaluation_records)}] "
            f"{query_id}: {query_text}"
        )

        retrieval = retriever.retrieve(
            query=query_text,
            top_k=RETRIEVAL_CANDIDATE_COUNT,
            min_similarity=None,
        )

        if retrieval.get("status") not in (
            "success",
            "no_results",
        ):
            raise RuntimeError(
                f"Retrieval failed for {query_id}: "
                f"{retrieval.get('message')}"
            )

        ranked_documents = rank_unique_documents(
            retrieval.get("results", [])
        )

        print(
            f"Retrieved chunks: "
            f"{retrieval.get('total_results', 0)}"
        )

        print(
            f"Unique documents ranked: "
            f"{len(ranked_documents)}"
        )

        query_metrics = {}

        for k in K_VALUES:
            metrics = calculate_precision_at_k(
                ranked_document_ids=ranked_documents,
                relevant_document_ids=relevant_ids,
                k=k,
            )

            query_metrics[f"precision_at_{k}"] = metrics

            print(
                f"Precision@{k}: "
                f"{metrics['precision']:.4f} "
                f"({metrics['relevant_documents_found']}/{k})"
            )

            if metrics["fewer_than_k_documents_available"]:
                print(
                    f"WARNING: Only "
                    f"{metrics['unique_documents_available']} "
                    f"unique documents available for K={k}."
                )

        per_query_results.append({
            "query_id": query_id,
            "query": query_text,
            "total_relevant_documents": len(relevant_ids),
            "ranked_unique_document_ids": ranked_documents,
            "retrieved_chunks": retrieval.get(
                "total_results", 0
            ),
            "unique_documents_in_candidate_pool": len(
                ranked_documents
            ),
            "metrics": query_metrics,
        })

    macro_averages = {}

    for k in K_VALUES:
        metric_key = f"precision_at_{k}"

        values = [
            item["metrics"][metric_key]["precision"]
            for item in per_query_results
        ]

        macro_averages[metric_key] = (
            sum(values) / len(values)
        )

    insufficient_counts = {
        f"k_{k}": sum(
            item["metrics"][f"precision_at_{k}"][
                "fewer_than_k_documents_available"
            ]
            for item in per_query_results
        )
        for k in K_VALUES
    }

    report = {
        "evaluation_name": "Precision@K",
        "evaluation_status": "COMPLETED",
        "evaluation_protocol": {
            "unit_of_evaluation": "document",
            "ranking_method": (
                "Rank documents by the first occurrence "
                "of any retrieved chunk."
            ),
            "candidate_chunk_limit": (
                RETRIEVAL_CANDIDATE_COUNT
            ),
            "k_values": K_VALUES,
            "aggregation": (
                "macro_average_across_answerable_queries"
            ),
            "precision_denominator": (
                "Fixed K; missing result positions count "
                "as non-relevant."
            ),
            "partial_labels_count_as_relevant": False,
            "unsupported_queries_excluded": True,
        },
        "database": {
            "collection_name": "hireverify_knowledge_base",
            "total_chunks": store.collection.count(),
            "embedding_model": (
                "sentence-transformers/"
                "paraphrase-multilingual-MiniLM-L12-v2"
            ),
            "embedding_dimension": 384,
        },
        "summary": {
            "answerable_queries_evaluated": len(
                per_query_results
            ),
            "k_values": K_VALUES,
            "macro_average_precision": macro_averages,
            "queries_with_fewer_than_k_documents": (
                insufficient_counts
            ),
        },
        "per_query_results": per_query_results,
    }

    PRECISION_OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    PRECISION_OUTPUT_FILE.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("PRECISION@K EVALUATION SUMMARY")
    print("=" * 70)

    for key, value in macro_averages.items():
        print(f"{key}: {value:.4f}")

    print("\nQueries with fewer than K unique documents:")

    for key, value in insufficient_counts.items():
        print(f"{key}: {value}")

    print(
        f"\nReport saved to: {PRECISION_OUTPUT_FILE}"
    )

    print("\nEVALUATION COMPLETED")

    return report


if __name__ == "__main__":
    run_evaluation()
