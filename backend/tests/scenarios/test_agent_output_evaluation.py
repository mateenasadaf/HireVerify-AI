"""Deterministic tests for the agent-output evaluation layer."""

from backend.app.evaluation.agent_output_evaluator import (
    evaluate_agent_outputs,
    evaluate_extraction_output,
    evaluate_qualification_output,
    evaluate_verification_output,
    evaluate_policy_output,
    evaluate_report_output,
)


def sample_state():
    return {
        "extraction": {
            "status": "completed",
            "document_extractions": {"doc-1": {"name": "Example"}},
            "evidence_reports": {"doc-1": {"quality": "ok"}},
            "failed_document_ids": [],
            "skipped_document_ids": [],
            "warnings": [],
        },
        "qualification": {
            "status": "completed",
            "candidate_profile": {"candidate_id": "C1"},
            "job_requirement_analysis": {"requirements": []},
            "matching_results": {"score": 0.8},
            "gap_analysis": {"gaps": []},
            "warnings": [],
        },
        "verification": {
            "status": "completed",
            "consistency_report": {"findings": []},
            "review_recommendations": {"recommendations": []},
            "warnings": [],
        },
        "discrepancies": {
            "status": "completed",
            "discrepancy_result": {"discrepancies": []},
            "warnings": [],
        },
        "rag": {
            "status": "completed",
            "query": "policy query",
            "queries": ["policy query"],
            "retrieval_results": [{"text": "source chunk"}],
            "source_references": [{"source_id": "S1"}],
            "citations": [{"source_id": "S1"}],
            "answers": [{"answer": "grounded response"}],
            "answer": "grounded response",
            "warnings": [],
        },
        "report": {
            "status": "completed",
            "final_report": {"report_id": "R1"},
            "validation_errors": [],
            "evaluation": {"passed_checks": 1, "total_checks": 1},
        },
    }


def check_map(checks):
    return {check.check_id: check for check in checks}


def test_valid_state_passes_all_agent_output_checks():
    result = evaluate_agent_outputs(sample_state())

    assert result["total_checks"] == 21
    assert result["failed_checks"] == 0
    assert result["overall_passed"] is True
    assert result["pass_rate"] == 100.0


def test_aggregated_metrics_are_consistent():
    result = evaluate_agent_outputs(sample_state())

    assert result["passed_checks"] + result["failed_checks"] == result["total_checks"]

    assert set(result["by_agent"]) == {
        "document_extraction",
        "qualification_analysis",
        "document_verification",
        "policy_research",
        "report_generation",
    }

    for metrics in result["by_agent"].values():
        assert metrics["passed"] + metrics["failed"] == metrics["total"]
        assert 0 <= metrics["pass_rate"] <= 100


def test_extraction_completed_without_output_fails_contract_check():
    state = sample_state()
    state["extraction"]["document_extractions"] = {}

    checks = check_map(evaluate_extraction_output(state))

    assert checks["EXTR-002"].passed is False


def test_extraction_evidence_ids_must_align():
    state = sample_state()
    state["extraction"]["evidence_reports"] = {"unknown-doc": {}}

    checks = check_map(evaluate_extraction_output(state))

    assert checks["EXTR-003"].passed is False


def test_failed_and_skipped_document_ids_must_not_overlap():
    state = sample_state()
    state["extraction"]["failed_document_ids"] = ["doc-1"]
    state["extraction"]["skipped_document_ids"] = ["doc-1"]

    checks = check_map(evaluate_extraction_output(state))

    assert checks["EXTR-004"].passed is False


def test_extraction_warnings_must_be_list():
    state = sample_state()
    state["extraction"]["warnings"] = "warning"

    checks = check_map(evaluate_extraction_output(state))

    assert checks["EXTR-005"].passed is False


def test_completed_qualification_requires_core_outputs():
    state = sample_state()
    state["qualification"]["gap_analysis"] = None

    checks = check_map(evaluate_qualification_output(state))

    assert checks["QUAL-002"].passed is False


def test_qualification_warnings_must_be_list():
    state = sample_state()
    state["qualification"]["warnings"] = None

    checks = check_map(evaluate_qualification_output(state))

    assert checks["QUAL-003"].passed is False


def test_verification_completed_requires_consistency_and_recommendations():
    state = sample_state()
    state["verification"]["review_recommendations"] = None

    checks = check_map(evaluate_verification_output(state))

    assert checks["VER-002"].passed is False


def test_verification_and_discrepancy_statuses_must_be_compatible():
    state = sample_state()
    state["discrepancies"]["status"] = "failed"

    checks = check_map(evaluate_verification_output(state))

    assert checks["VER-003"].passed is False


def test_verification_warnings_must_be_list():
    state = sample_state()
    state["verification"]["warnings"] = "warning"

    checks = check_map(evaluate_verification_output(state))

    assert checks["VER-004"].passed is False


def test_policy_completed_requires_query_and_context():
    state = sample_state()
    state["rag"]["queries"] = []
    state["rag"]["query"] = None
    state["rag"]["answers"] = []
    state["rag"]["answer"] = None
    state["rag"]["retrieval_results"] = []

    checks = check_map(evaluate_policy_output(state))

    assert checks["POL-003"].passed is False


def test_policy_collection_structure_is_checked():
    state = sample_state()
    state["rag"]["citations"] = "not-a-list"

    checks = check_map(evaluate_policy_output(state))

    assert checks["POL-002"].passed is False


def test_policy_citation_items_are_structurally_checked():
    state = sample_state()
    state["rag"]["citations"] = ["invalid-item"]

    checks = check_map(evaluate_policy_output(state))

    assert checks["POL-004"].passed is False


def test_policy_warnings_must_be_list():
    state = sample_state()
    state["rag"]["warnings"] = "warning"

    checks = check_map(evaluate_policy_output(state))

    assert checks["POL-005"].passed is False


def test_completed_report_requires_final_report_object():
    state = sample_state()
    state["report"]["final_report"] = None

    checks = check_map(evaluate_report_output(state))

    assert checks["REP-002"].passed is False


def test_completed_report_cannot_have_validation_errors():
    state = sample_state()
    state["report"]["validation_errors"] = ["validation issue"]

    checks = check_map(evaluate_report_output(state))

    assert checks["REP-003"].passed is False


def test_completed_report_requires_evaluation_metadata():
    state = sample_state()
    state["report"]["evaluation"] = None

    checks = check_map(evaluate_report_output(state))

    assert checks["REP-004"].passed is False


def test_empty_state_is_handled_without_exception():
    result = evaluate_agent_outputs({})

    assert result["total_checks"] > 0
    assert result["overall_passed"] is False
    assert result["failed_checks"] > 0


def test_non_dictionary_input_is_handled_without_exception():
    result = evaluate_agent_outputs(None)

    assert result["total_checks"] > 0
    assert result["overall_passed"] is False


def test_failed_extraction_does_not_require_output():
    state = sample_state()
    state["extraction"]["status"] = "failed"
    state["extraction"]["document_extractions"] = {}

    checks = check_map(evaluate_extraction_output(state))

    assert checks["EXTR-002"].passed is True