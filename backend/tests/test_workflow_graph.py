from backend.app.agents.workflow_graph import (
    route_after_extraction,
    route_after_qualification,
    route_after_verification,
    route_after_policy,
    route_after_report,
)


def test_failed_extraction_routes_to_report():
    state = {
        "extraction": {"status": "failed"},
    }

    assert route_after_extraction(state) == "report"


def test_completed_extraction_routes_to_qualification():
    state = {
        "extraction": {"status": "completed"},
    }

    assert route_after_extraction(state) == "qualification"


def test_partial_extraction_routes_to_qualification():
    state = {
        "extraction": {"status": "partial"},
    }

    assert route_after_extraction(state) == "qualification"


def test_failed_qualification_routes_to_report():
    state = {
        "qualification": {"status": "failed"},
    }

    assert route_after_qualification(state) == "report"


def test_successful_qualification_routes_to_verification():
    state = {
        "qualification": {"status": "completed"},
    }

    assert route_after_qualification(state) == "verification"


def test_policy_query_routes_to_policy_research():
    state = {
        "rag": {
            "query": "What are the university degree verification rules?"
        }
    }

    assert route_after_verification(state) == "policy"


def test_policy_queries_list_routes_to_policy_research():
    state = {
        "rag": {
            "queries": [
                "Verify degree requirements",
            ]
        }
    }

    assert route_after_verification(state) == "policy"


def test_no_policy_query_skips_policy():
    state = {
        "rag": {
            "queries": [],
        }
    }

    assert route_after_verification(state) == "report"


def test_policy_node_always_routes_to_report():
    state = {}

    assert route_after_policy(state) == "report"


def test_report_is_terminal():
    state = {}

    assert route_after_report(state) == "end"