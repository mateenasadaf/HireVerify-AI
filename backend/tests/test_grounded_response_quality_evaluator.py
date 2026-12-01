
import json
from types import SimpleNamespace

import pytest

from backend.app.evaluation.grounded_response_quality_evaluator import (
    GroundedResponseQualityEvaluator,
    QUALITY_DIMENSIONS,
    aggregate_results,
    calculate_average,
)


class MockLLM:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        return SimpleNamespace(content=self.content)


def valid_result():
    return {
        "scores": {
            dimension: {
                "score": 4,
                "reason": f"Good {dimension}.",
            }
            for dimension in QUALITY_DIMENSIONS
        },
        "overall_assessment": "The answer is good.",
    }


def test_evaluate_returns_all_four_quality_dimensions():
    llm = MockLLM(json.dumps(valid_result()))
    evaluator = GroundedResponseQualityEvaluator(llm)

    result = evaluator.evaluate(
        query="What are the eligibility requirements?",
        answer="Candidates must satisfy the stated requirements.",
        context="The policy lists the eligibility requirements.",
    )

    assert set(result["scores"]) == set(QUALITY_DIMENSIONS)
    assert all(
        result["scores"][dimension]["score"] == 4
        for dimension in QUALITY_DIMENSIONS
    )


def test_evaluate_calls_judge_once():
    llm = MockLLM(json.dumps(valid_result()))
    evaluator = GroundedResponseQualityEvaluator(llm)

    evaluator.evaluate(
        query="Question?",
        answer="Answer.",
        context="Evidence.",
    )

    assert len(llm.calls) == 1


def test_invalid_json_is_rejected():
    evaluator = GroundedResponseQualityEvaluator(
        MockLLM("not json")
    )

    with pytest.raises(ValueError, match="invalid JSON"):
        evaluator.evaluate("Question?", "Answer.", "Evidence.")


def test_missing_dimension_is_rejected():
    result = valid_result()
    del result["scores"]["relevance"]

    evaluator = GroundedResponseQualityEvaluator(
        MockLLM(json.dumps(result))
    )

    with pytest.raises(ValueError, match="Missing score"):
        evaluator.evaluate("Question?", "Answer.", "Evidence.")


def test_out_of_range_score_is_rejected():
    result = valid_result()
    result["scores"]["relevance"]["score"] = 6

    evaluator = GroundedResponseQualityEvaluator(
        MockLLM(json.dumps(result))
    )

    with pytest.raises(ValueError, match="integer 1-5"):
        evaluator.evaluate("Question?", "Answer.", "Evidence.")


def test_missing_reason_is_rejected():
    result = valid_result()
    result["scores"]["relevance"]["reason"] = ""

    evaluator = GroundedResponseQualityEvaluator(
        MockLLM(json.dumps(result))
    )

    with pytest.raises(ValueError, match="explanation"):
        evaluator.evaluate("Question?", "Answer.", "Evidence.")


def test_empty_answer_is_rejected():
    evaluator = GroundedResponseQualityEvaluator(
        MockLLM(json.dumps(valid_result()))
    )

    with pytest.raises(ValueError, match="answer"):
        evaluator.evaluate("Question?", " ", "Evidence.")


def test_calculate_average():
    assert calculate_average([4, 5, 3, 4]) == 4.0


def test_calculate_average_empty_list():
    assert calculate_average([]) is None


def test_aggregate_results():
    scores = {
        dimension: {
            "score": 4,
            "reason": "Good.",
        }
        for dimension in QUALITY_DIMENSIONS
    }

    results = [
        {
            "query_id": "Q01",
            "evaluation_status": "completed",
            "scores": scores,
            "overall_score": 4.0,
        },
        {
            "query_id": "Q02",
            "evaluation_status": "failed",
            "scores": None,
            "overall_score": None,
        },
    ]

    summary = aggregate_results(results)

    assert summary["queries_total"] == 2
    assert summary["queries_completed"] == 1
    assert summary["queries_failed"] == 1
    assert summary["overall_average_score"] == 4.0
    assert summary["overall_percentage"] == 80.0
