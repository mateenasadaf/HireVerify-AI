
"""
Citation correctness evaluation for HireVerify AI.

Evaluates generated answers using the existing retrieval,
context-building, citation attachment, and semantic validation
components. Does not modify ChromaDB.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from backend.app.evaluation.recall_evaluator import (
    create_retriever,
    load_evaluation_data,
)
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.grounded_response_generator import (
    GroundedResponseGenerator,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_10"
    / "citation_evaluation_results.json"
)

RETRIEVAL_CANDIDATE_COUNT = 100

VERDICT_KEYS = (
    "supported",
    "unsupported",
    "contradicted",
    "uncertain",
    "missing_citation",
    "invalid_citation",
)


def safe_rate(numerator: int, denominator: int):
    """Return None when a metric has no valid denominator."""
    if denominator == 0:
        return None
    return numerator / denominator


def calculate_query_metrics(response: dict) -> dict:
    """Calculate citation metrics for one generated response."""

    validation = response.get("citation_validation") or {}
    validation_status = validation.get("status", "skipped")

    if validation_status != "completed":
        return {
            "evaluation_status": validation_status,
            "total_claims": 0,
            "valid_citation_claims": 0,
            "citation_coverage": None,
            "citation_validity_rate": None,
            "semantic_accuracy": None,
            "unsupported_claim_rate": None,
            "contradiction_rate": None,
            "uncertain_rate": None,
            "verdict_counts": {},
        }

    verdict_counts = validation.get("verdict_counts") or {}

    counts = {
        key: int(verdict_counts.get(key, 0))
        for key in VERDICT_KEYS
    }

    total_claims = int(validation.get("total_claims", 0))

    valid_citation_claims = (
        total_claims
        - counts["missing_citation"]
        - counts["invalid_citation"]
    )

    semantic_claims_checked = int(
        validation.get("semantic_claims_checked", 0)
    )

    supported = counts["supported"]

    return {
        "evaluation_status": "completed",
        "total_claims": total_claims,
        "valid_citation_claims": valid_citation_claims,
        "citation_coverage": safe_rate(
            valid_citation_claims,
            total_claims,
        ),
        "citation_validity_rate": safe_rate(
            valid_citation_claims,
            total_claims,
        ),
        "semantic_accuracy": safe_rate(
            supported,
            semantic_claims_checked,
        ),
        "unsupported_claim_rate": safe_rate(
            counts["unsupported"],
            semantic_claims_checked,
        ),
        "contradiction_rate": safe_rate(
            counts["contradicted"],
            semantic_claims_checked,
        ),
        "uncertain_rate": safe_rate(
            counts["uncertain"],
            semantic_claims_checked,
        ),
        "verdict_counts": counts,
    }


def aggregate_results(per_query_results: list[dict]) -> dict:
    """Aggregate claim-level metrics across completed validations."""

    completed = [
        item
        for item in per_query_results
        if item["metrics"]["evaluation_status"] == "completed"
    ]

    skipped = [
        item
        for item in per_query_results
        if item["metrics"]["evaluation_status"] == "skipped"
    ]

    failed = [
        item
        for item in per_query_results
        if item["metrics"]["evaluation_status"] == "failed"
    ]

    totals = {
        key: 0
        for key in VERDICT_KEYS
    }

    total_claims = 0
    valid_citation_claims = 0

    for item in completed:
        metrics = item["metrics"]

        total_claims += metrics["total_claims"]
        valid_citation_claims += metrics["valid_citation_claims"]

        for key in VERDICT_KEYS:
            totals[key] += metrics["verdict_counts"].get(key, 0)

    semantic_claims_checked = sum(
        totals[key]
        for key in (
            "supported",
            "unsupported",
            "contradicted",
            "uncertain",
        )
    )

    return {
        "queries_total": len(per_query_results),
        "queries_completed": len(completed),
        "queries_skipped": len(skipped),
        "queries_failed": len(failed),
        "total_claims": total_claims,
        "semantic_claims_checked": semantic_claims_checked,
        "valid_citation_claims": valid_citation_claims,
        "citation_coverage": safe_rate(
            valid_citation_claims,
            total_claims,
        ),
        "citation_validity_rate": safe_rate(
            valid_citation_claims,
            total_claims,
        ),
        "semantic_citation_accuracy": safe_rate(
            totals["supported"],
            semantic_claims_checked,
        ),
        "unsupported_claim_rate": safe_rate(
            totals["unsupported"],
            semantic_claims_checked,
        ),
        "contradiction_rate": safe_rate(
            totals["contradicted"],
            semantic_claims_checked,
        ),
        "uncertain_rate": safe_rate(
            totals["uncertain"],
            semantic_claims_checked,
        ),
        "verdict_counts": totals,
    }


def run_evaluation() -> dict:
    print("=" * 70)
    print("HIREVERIFY AI - CITATION CORRECTNESS EVALUATION")
    print("=" * 70)

    evaluation_records = load_evaluation_data()

    print(f"\nAnswerable queries: {len(evaluation_records)}")

    retriever, store = create_retriever()

    print(f"Validated database chunks: {store.collection.count()}")
    print(f"Retrieval candidate limit: {RETRIEVAL_CANDIDATE_COUNT}")

    context_builder = ContextBuilder()
    response_generator = GroundedResponseGenerator()

    per_query_results = []

    for index, item in enumerate(evaluation_records, start=1):
        query_id = item["query_id"]
        query_text = item["query"]

        print("\n" + "-" * 70)
        print(
            f"[{index}/{len(evaluation_records)}] "
            f"{query_id}: {query_text}"
        )

        try:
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
                    f"Retrieval failed: {retrieval.get('message')}"
                )

            context_result = context_builder.build(retrieval)

            response = response_generator.generate(
                query=query_text,
                context_result=context_result,
            )

            metrics = calculate_query_metrics(response)

            result = {
                "query_id": query_id,
                "query": query_text,
                "response_status": response.get("status"),
                "answer": response.get("answer"),
                "citations": response.get("citations", []),
                "invalid_citations": response.get(
                    "invalid_citations", []
                ),
                "uncited_sources": response.get(
                    "uncited_sources", []
                ),
                "citation_validation": response.get(
                    "citation_validation", {}
                ),
                "metrics": metrics,
                "error": None,
            }

            print(
                "Validation status: "
                f"{metrics['evaluation_status']}"
            )

            print(
                "Citation coverage: "
                f"{metrics['citation_coverage']}"
            )

            print(
                "Semantic accuracy: "
                f"{metrics['semantic_accuracy']}"
            )

        except Exception as exc:
            result = {
                "query_id": query_id,
                "query": query_text,
                "response_status": "failed",
                "answer": None,
                "citations": [],
                "invalid_citations": [],
                "uncited_sources": [],
                "citation_validation": {},
                "metrics": {
                    "evaluation_status": "failed",
                    "total_claims": 0,
                    "valid_citation_claims": 0,
                    "citation_coverage": None,
                    "citation_validity_rate": None,
                    "semantic_accuracy": None,
                    "unsupported_claim_rate": None,
                    "contradiction_rate": None,
                    "uncertain_rate": None,
                    "verdict_counts": {},
                },
                "error": str(exc),
            }

            print(f"Evaluation failed: {exc}")

        per_query_results.append(result)

    summary = aggregate_results(per_query_results)

    report = {
        "evaluation_name": "Citation Correctness",
        "evaluation_status": (
            "COMPLETED"
            if summary["queries_completed"] > 0
            and summary["queries_failed"] == 0
            else "PARTIAL"
        ),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_protocol": {
            "answerable_queries_only": True,
            "retrieval_candidate_limit": RETRIEVAL_CANDIDATE_COUNT,
            "citation_validation": (
                "Existing CitationAccuracyValidator"
            ),
            "citation_validity": (
                "Claim has at least one citation that maps "
                "to an available source in the context."
            ),
            "semantic_accuracy": (
                "Supported claims divided by claims receiving "
                "a semantic verdict."
            ),
            "aggregation": "micro_average_across_claims",
            "skipped_and_failed_validations_counted_as_correct": False,
        },
        "database": {
            "total_chunks": store.collection.count(),
        },
        "summary": summary,
        "per_query_results": per_query_results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("CITATION EVALUATION SUMMARY")
    print("=" * 70)

    print(f"Queries completed: {summary['queries_completed']}")
    print(f"Queries skipped: {summary['queries_skipped']}")
    print(f"Queries failed: {summary['queries_failed']}")
    print(f"Total claims: {summary['total_claims']}")

    print(
        "Citation coverage: "
        f"{summary['citation_coverage']}"
    )

    print(
        "Semantic citation accuracy: "
        f"{summary['semantic_citation_accuracy']}"
    )

    print(
        "Unsupported claim rate: "
        f"{summary['unsupported_claim_rate']}"
    )

    print(
        "Contradiction rate: "
        f"{summary['contradiction_rate']}"
    )

    print(f"\nReport saved: {OUTPUT_FILE}")

    return report


if __name__ == "__main__":
    run_evaluation()
