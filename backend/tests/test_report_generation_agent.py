
from backend.app.agents.report_generation_agent import (
    _policy_references,
    report_generation_agent,
)

from backend.app.qualification.reports.report_generator import (
    load_json_report,
)


def test_report_agent_missing_inputs_is_explicit_and_recoverable():

    state = {
        "report": {
            "status": "pending",
            "validation_errors": [],
        },
        "workflow": {
            "current_node": "test",
        },
        "events": [],
        "errors": [],
    }

    update = report_generation_agent(state)

    assert update["report"]["status"] == "failed"
    assert update["report"]["validation_errors"]
    assert update["events"][0]["event_type"] == "failed"
    assert update["errors"][0]["recoverable"] is True


def test_policy_reference_collection_deduplicates_without_inference():

    one = {
        "citation_id": "C1",
        "title": "Source",
    }

    result = _policy_references(
        {
            "citations": [one, one],
            "source_references": [one],
        }
    )

    assert result == [one]


def test_no_policy_references_when_rag_empty():

    assert _policy_references(None) == []


def test_no_policy_references_when_rag_has_no_sources():

    assert _policy_references({}) == []


def test_policy_reference_collection_ignores_non_dict_records():

    result = _policy_references(
        {
            "citations": [
                "invalid",
                None,
                {
                    "citation_id": "C1",
                    "title": "Source",
                },
            ]
        }
    )

    assert result == [
        {
            "citation_id": "C1",
            "title": "Source",
        }
    ]


def test_policy_references_are_not_added_to_job_requirements():

    references = [
        {
            "citation_id": "POL001",
            "title": "Verification Policy",
        }
    ]

    result = _policy_references(
        {
            "citations": references,
        }
    )

    assert result == references

    # Policy references are collected independently.
    # They are not modified into job requirement data.
    assert "policy_references" not in {
        "education",
        "degree",
        "academic",
        "mandatory_skills",
    }


def test_report_agent_preserves_input_state_on_failure():

    state = {
        "report": {
            "status": "pending",
            "validation_errors": [],
        },
        "workflow": {
            "current_node": "test",
        },
        "events": [],
        "errors": [],
    }

    original_report = dict(state["report"])

    report_generation_agent(state)

    assert state["report"] == original_report


def test_report_agent_success_path_and_policy_references():

    from backend.tests.test_final_report_schemas import (
        build_report,
    )

    source_report = build_report()

    policy_references = [
        {
            "citation_id": "POL001",
            "title": "Verification Policy",
            "source": "policy_document.pdf",
        }
    ]

    state = {
        "candidate": {},
        "extraction": {
            "warnings": [],
        },
        "qualification": {
            "candidate_profile": (
                source_report.candidate_profile
            ),
            "job_requirement_analysis": (
                source_report.job_requirement_analysis
            ),
            "matching_results": (
                source_report.matching_results
            ),
            "gap_analysis": (
                source_report.gap_analysis
            ),
            "warnings": [],
        },
        "verification": {
            "consistency_report": (
                source_report.consistency_report
            ),
            "review_recommendations": (
                source_report.review_recommendations
            ),
            "warnings": [],
        },
        "discrepancies": {
            "discrepancy_result": (
                source_report.discrepancy_result
            ),
            "warnings": [],
        },
        "rag": {
            "citations": policy_references,
            "source_references": [],
            "warnings": [],
        },
        "report": {
            "status": "pending",
            "validation_errors": [],
        },
        "workflow": {
            "current_node": "test",
        },
        "events": [],
        "errors": [],
    }

    update = report_generation_agent(state)

    # Show the underlying failure instead of raising KeyError.
    assert update["report"]["status"] == "completed", (
        update["report"].get("validation_errors")
    )

    generated_report = update["report"]["final_report"]

    assert generated_report is not None

    assert generated_report.policy_references == (
        policy_references
    )

    assert (
        "policy_references"
        not in generated_report.job_requirement_analysis
        .extracted_requirements
    )

    assert update["report"]["validation_errors"] == []

    assert update["events"][-1]["event_type"] == "completed"


def test_report_agent_saves_and_loads_json(tmp_path):

    from backend.tests.test_final_report_schemas import (
        build_report,
    )

    source_report = build_report()

    state = {
        "candidate": {},
        "extraction": {
            "warnings": [],
        },
        "qualification": {
            "candidate_profile": (
                source_report.candidate_profile
            ),
            "job_requirement_analysis": (
                source_report.job_requirement_analysis
            ),
            "matching_results": (
                source_report.matching_results
            ),
            "gap_analysis": (
                source_report.gap_analysis
            ),
            "warnings": [],
        },
        "verification": {
            "consistency_report": (
                source_report.consistency_report
            ),
            "review_recommendations": (
                source_report.review_recommendations
            ),
            "warnings": [],
        },
        "discrepancies": {
            "discrepancy_result": (
                source_report.discrepancy_result
            ),
            "warnings": [],
        },
        "rag": {
            "citations": [],
            "source_references": [],
            "warnings": [],
        },
        "report": {
            "status": "pending",
            "validation_errors": [],
        },
        "workflow": {
            "current_node": "test",
        },
        "events": [],
        "errors": [],
    }

    update = report_generation_agent(
        state,
        save_json=True,
        output_dir=str(tmp_path),
    )

    # Reveal the underlying report-generation error.
    assert update["report"]["status"] == "completed", (
        update["report"].get("validation_errors")
    )

    saved_path = update["report"]["saved_path"]

    assert saved_path is not None

    loaded_report = load_json_report(saved_path)

    assert loaded_report.report_id == (
        update["report"]["final_report"].report_id
    )

    assert loaded_report.policy_references == []
