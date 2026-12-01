
import pytest

from backend.app.evaluation.citation_evaluator import (
    aggregate_results,
    calculate_query_metrics,
    safe_rate,
)


def test_safe_rate_returns_ratio():
    assert safe_rate(8, 10) == 0.8


def test_safe_rate_returns_none_for_zero_denominator():
    assert safe_rate(0, 0) is None


def test_calculate_query_metrics():
    response = {
        "citation_validation": {
            "status": "completed",
            "total_claims": 5,
            "semantic_claims_checked": 3,
            "verdict_counts": {
                "supported": 2,
                "unsupported": 1,
                "contradicted": 0,
                "uncertain": 0,
                "missing_citation": 1,
                "invalid_citation": 1,
            },
        }
    }

    metrics = calculate_query_metrics(response)

    assert metrics["total_claims"] == 5
    assert metrics["valid_citation_claims"] == 3
    assert metrics["citation_coverage"] == 0.6
    assert metrics["semantic_accuracy"] == pytest.approx(2 / 3)
    assert metrics["unsupported_claim_rate"] == pytest.approx(1 / 3)


def test_skipped_validation_is_not_counted_as_correct():
    response = {
        "citation_validation": {
            "status": "skipped",
        }
    }

    metrics = calculate_query_metrics(response)

    assert metrics["evaluation_status"] == "skipped"
    assert metrics["citation_coverage"] is None
    assert metrics["semantic_accuracy"] is None


def test_aggregate_results_excludes_skipped_queries():
    results = [
        {
            "query_id": "Q01",
            "metrics": {
                "evaluation_status": "completed",
                "total_claims": 2,
                "valid_citation_claims": 2,
                "verdict_counts": {
                    "supported": 2,
                    "unsupported": 0,
                    "contradicted": 0,
                    "uncertain": 0,
                    "missing_citation": 0,
                    "invalid_citation": 0,
                },
            },
        },
        {
            "query_id": "Q02",
            "metrics": {
                "evaluation_status": "skipped",
                "total_claims": 0,
                "valid_citation_claims": 0,
                "verdict_counts": {},
            },
        },
    ]

    summary = aggregate_results(results)

    assert summary["queries_total"] == 2
    assert summary["queries_completed"] == 1
    assert summary["queries_skipped"] == 1
    assert summary["total_claims"] == 2
    assert summary["semantic_citation_accuracy"] == 1.0


def test_aggregate_results_counts_contradictions():
    results = [
        {
            "query_id": "Q01",
            "metrics": {
                "evaluation_status": "completed",
                "total_claims": 2,
                "valid_citation_claims": 2,
                "verdict_counts": {
                    "supported": 1,
                    "unsupported": 0,
                    "contradicted": 1,
                    "uncertain": 0,
                    "missing_citation": 0,
                    "invalid_citation": 0,
                },
            },
        },
    ]

    summary = aggregate_results(results)

    assert summary["semantic_citation_accuracy"] == 0.5
    assert summary["contradiction_rate"] == 0.5


def test_aggregate_results_counts_failed_queries_separately():
    results = [
        {
            "query_id": "Q01",
            "metrics": {
                "evaluation_status": "failed",
                "total_claims": 0,
                "valid_citation_claims": 0,
                "verdict_counts": {},
            },
        },
    ]

    summary = aggregate_results(results)

    assert summary["queries_failed"] == 1
    assert summary["queries_completed"] == 0
    assert summary["semantic_citation_accuracy"] is None
