
"""Tests for the Phase 5.2 shared LangGraph state contract."""

from backend.app.agents.state_updates import (
    create_initial_state,
    make_workflow_error,
    make_workflow_event,
    merge_state_section,
    require_human_review,
    update_workflow_metadata,
)


def test_initial_state_contains_all_shared_sections():
    state = create_initial_state(
        candidate_id="CAND0001",
        job_id="JOB001",
    )

    assert state["candidate"]["candidate_id"] == "CAND0001"
    assert state["candidate"]["job_id"] == "JOB001"

    assert state["extraction"]["status"] == "pending"
    assert state["qualification"]["status"] == "pending"
    assert state["verification"]["status"] == "pending"
    assert state["rag"]["status"] == "pending"
    assert state["discrepancies"]["status"] == "pending"
    assert state["report"]["status"] == "pending"
    assert state["workflow"]["status"] == "pending"

    assert state["events"] == []
    assert state["errors"] == []


def test_initial_state_copies_input_documents():
    documents = [
        {
            "document_id": "DOC001",
            "document_type": "resume",
        }
    ]

    state = create_initial_state(documents=documents)

    assert state["candidate"]["documents"] == documents

    assert state["candidate"]["documents"] is not documents

    assert (
        state["candidate"]["documents"][0]
        is not documents[0]
    )


def test_section_update_preserves_existing_values_without_mutation():
    state = create_initial_state(candidate_id="CAND0001")

    update = merge_state_section(
        state,
        "extraction",
        {
            "status": "running",
            "failed_document_ids": ["DOC003"],
        },
    )

    assert update["extraction"]["status"] == "running"

    assert update["extraction"]["document_extractions"] == {}

    assert update["extraction"]["failed_document_ids"] == [
        "DOC003"
    ]

    assert state["extraction"]["status"] == "pending"


def test_workflow_metadata_update_preserves_run_id():
    state = create_initial_state(run_id="HV-TEST")

    update = update_workflow_metadata(
        state,
        status="running",
        current_node="document_extraction",
    )

    assert update["workflow"]["run_id"] == "HV-TEST"

    assert update["workflow"]["status"] == "running"

    assert (
        update["workflow"]["current_node"]
        == "document_extraction"
    )


def test_event_and_error_helpers_return_single_items_for_append_reducers():
    event_update = make_workflow_event(
        node="document_extraction",
        event_type="started",
        message="Extraction started.",
    )

    error_update = make_workflow_error(
        node="document_extraction",
        error=ValueError("Invalid document."),
        recoverable=True,
    )

    assert len(event_update["events"]) == 1

    assert (
        event_update["events"][0]["node"]
        == "document_extraction"
    )

    assert len(error_update["errors"]) == 1

    assert (
        error_update["errors"][0]["error_type"]
        == "ValueError"
    )

    assert error_update["errors"][0]["recoverable"] is True


def test_human_review_flag_does_not_create_a_hiring_decision():
    state = create_initial_state()

    update = require_human_review(
        state,
        reason="Conflicting graduation years.",
    )

    assert (
        update["workflow"]["status"]
        == "awaiting_human_review"
    )

    assert (
        update["workflow"]["human_review_required"]
        is True
    )

    assert (
        update["workflow"]["human_review_status"]
        == "pending"
    )

    assert (
        update["events"][0]["event_type"]
        == "human_review_required"
    )
