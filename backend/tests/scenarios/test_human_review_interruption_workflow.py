
"""End-to-end scenario: workflow pauses for human review."""

from uuid import uuid4

from langgraph.types import Interrupt

from backend.app.agents.state_updates import create_initial_state
import backend.app.agents.workflow_graph as workflow_graph


def test_human_review_interruption_workflow(monkeypatch):
    """Incomplete candidate submission must pause at human review."""

    candidate_id = "CAND001"
    job_id = "JOB001"

    thread_id = f"human-review-scenario-{uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    # -----------------------------------------------------
    # Prevent unrelated downstream agents from executing.
    # The incomplete submission should route directly to review.
    # -----------------------------------------------------

    def unexpected_extraction(state):
        raise AssertionError(
            "Extraction must not execute for an incomplete submission."
        )

    def unexpected_qualification(state):
        raise AssertionError(
            "Qualification must not execute before human review."
        )

    def unexpected_verification(state):
        raise AssertionError(
            "Verification must not execute before human review."
        )

    def unexpected_policy(state):
        raise AssertionError(
            "Policy research must not execute before human review."
        )

    def unexpected_report(state):
        raise AssertionError(
            "Report generation must not execute before human review."
        )

    monkeypatch.setattr(
        workflow_graph,
        "document_extraction_agent",
        unexpected_extraction,
    )

    monkeypatch.setattr(
        workflow_graph,
        "qualification_analysis_agent",
        unexpected_qualification,
    )

    monkeypatch.setattr(
        workflow_graph,
        "document_verification_agent",
        unexpected_verification,
    )

    monkeypatch.setattr(
        workflow_graph,
        "policy_research_agent",
        unexpected_policy,
    )

    monkeypatch.setattr(
        workflow_graph,
        "report_generation_agent",
        unexpected_report,
    )

    # -----------------------------------------------------
    # Initial state: deliberately incomplete submission
    # -----------------------------------------------------

    initial_state = create_initial_state(
        candidate_id=candidate_id,
        job_id=job_id,
        documents=[],
    )

    initial_state["candidate"]["job_description"] = {
        "job_id": job_id,
        "job_title": "AI Engineer",
    }

    # -----------------------------------------------------
    # Build and execute the real workflow graph
    # -----------------------------------------------------

    graph = workflow_graph.build_hireverify_graph()

    graph.invoke(
        initial_state,
        config=config,
    )

    # -----------------------------------------------------
    # Checkpoint inspection
    # -----------------------------------------------------

    snapshot = graph.get_state(config)

    assert snapshot is not None
    assert snapshot.values is not None

    paused_state = snapshot.values

    # -----------------------------------------------------
    # INTERRUPT VALIDATION
    # -----------------------------------------------------

    assert snapshot.next == ("human_review",)

    assert snapshot.tasks

    interrupted_tasks = [
        task
        for task in snapshot.tasks
        if task.interrupts
    ]

    assert interrupted_tasks

    interrupts = [
        interrupt_item
        for task in interrupted_tasks
        for interrupt_item in task.interrupts
    ]

    assert interrupts

    interrupt_payload = interrupts[0].value

    assert interrupt_payload["candidate_id"] == candidate_id
    assert interrupt_payload["job_id"] == job_id

    assert "documents" in interrupt_payload

    assert interrupt_payload["documents"] == []

    assert "instructions" in interrupt_payload

    # -----------------------------------------------------
    # HUMAN REVIEW STATE VALIDATION
    # -----------------------------------------------------

    workflow = paused_state["workflow"]

    assert workflow["human_review_required"] is True

    assert workflow["status"] == "awaiting_human_review"

    assert workflow["completed_at"] is None

    # -----------------------------------------------------
    # DOWNSTREAM EXECUTION VALIDATION
    # -----------------------------------------------------

    assert paused_state["report"]["status"] == "pending"

    assert paused_state["extraction"]["status"] == "pending"

    assert paused_state["qualification"]["status"] == "pending"

    assert paused_state["verification"]["status"] == "pending"

    # -----------------------------------------------------
    # EVENT VALIDATION
    # -----------------------------------------------------

    events = paused_state.get("events") or []

    assert any(
        event.get("event_type") == "incomplete_submission"
        for event in events
    )

    # -----------------------------------------------------
    # CHECKPOINT / PAUSE VALIDATION
    # -----------------------------------------------------

    assert snapshot.next == ("human_review",)

    assert interrupts[0].value["candidate_id"] == candidate_id

    print(
        "\nHuman review interruption scenario validated."
    )
