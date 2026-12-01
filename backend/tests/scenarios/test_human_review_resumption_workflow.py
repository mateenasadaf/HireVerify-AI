"""End-to-end scenario: resume a paused human-review workflow."""

from uuid import uuid4

from langgraph.types import Command

from backend.app.agents.state_updates import create_initial_state
import backend.app.agents.workflow_graph as workflow_graph


def test_human_review_resumption_workflow(monkeypatch):
    """A human decision must resume the checkpointed graph."""

    candidate_id = "CAND001"
    job_id = "JOB001"
    thread_id = f"human-review-resumption-{uuid4().hex}"

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    report_execution = []

    # Stub report generation only.
    # The actual human-review node and workflow routing remain real.

    def fake_report_node(state):
        report_execution.append(True)

        return {
            "report": {
                "status": "completed",
                "content": "Scenario test report.",
            }
        }

    monkeypatch.setattr(
        workflow_graph,
        "report_node",
        fake_report_node,
    )

    # Initial incomplete submission

    initial_state = create_initial_state(
        candidate_id=candidate_id,
        job_id=job_id,
        documents=[],
    )

    initial_state["candidate"]["job_description"] = {
        "job_id": job_id,
        "job_title": "AI Engineer",
    }

    initial_state.setdefault("human_review", {})[
        "review_required"
    ] = False

    graph = workflow_graph.build_hireverify_graph()

    # --------------------------------------------------
    # STEP 1: Start workflow and verify interruption
    # --------------------------------------------------

    graph.invoke(
        initial_state,
        config=config,
    )

    paused_snapshot = graph.get_state(config)

    assert paused_snapshot is not None

    assert paused_snapshot.next == ("human_review",)

    assert paused_snapshot.tasks

    assert any(
        task.interrupts
        for task in paused_snapshot.tasks
    )

    assert report_execution == []

    # --------------------------------------------------
    # STEP 2: Resume using the same thread/checkpoint
    # --------------------------------------------------

    human_decision = {
        "decision": "approve",
        "reviewer_id": "REVIEWER001",
        "comments": "Reviewed scenario submission.",
    }

    resumed_result = graph.invoke(
        Command(resume=human_decision),
        config=config,
    )

    # --------------------------------------------------
    # STEP 3: Inspect persisted state after resumption
    # --------------------------------------------------

    resumed_snapshot = graph.get_state(config)

    assert resumed_snapshot is not None

    resumed_state = resumed_snapshot.values

    assert resumed_state is not None

    # The graph must no longer be interrupted.

    assert resumed_snapshot.next == ()

    assert not resumed_snapshot.tasks

    # --------------------------------------------------
    # STEP 4: Validate human decision
    # --------------------------------------------------

    review = resumed_state["human_review"]

    assert review["review_status"] == "approved"

    assert review["review_required"] is True

    assert review["decisions"]

    recorded_decision = review["decisions"][-1]

    assert recorded_decision["decision"] == "approve"

    assert recorded_decision["reviewer_id"] == "REVIEWER001"

    assert recorded_decision["comments"] == (
        "Reviewed scenario submission."
    )

    assert recorded_decision["decision_id"].startswith("HR-")

    assert recorded_decision["timestamp"]

    # --------------------------------------------------
    # STEP 5: Validate workflow metadata
    # --------------------------------------------------

    workflow = resumed_state["workflow"]

    assert workflow["human_review_required"] is False

    assert workflow["human_review_status"] == "completed"

    assert workflow["status"] == "completed"

    assert workflow["completed_at"] is not None

    # --------------------------------------------------
    # STEP 6: Validate downstream routing/execution
    # --------------------------------------------------

    assert report_execution == [True]

    assert resumed_state["report"]["status"] == "completed"

    # --------------------------------------------------
    # STEP 7: Validate review decision event
    # --------------------------------------------------

    events = resumed_state.get("events") or []

    assert any(
        event.get("event_type") == "review_decision"
        and event.get("node") == "human_review"
        for event in events
    )

    # --------------------------------------------------
    # STEP 8: Validate persistence
    # --------------------------------------------------

    persisted_snapshot = graph.get_state(config)

    assert persisted_snapshot.values["human_review"][
        "review_status"
    ] == "approved"

    assert persisted_snapshot.values["workflow"][
        "status"
    ] == "completed"

    print(
        "\nHuman review resumption scenario validated."
    )