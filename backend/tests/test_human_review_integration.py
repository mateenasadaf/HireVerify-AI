
from typing import Any

import pytest

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from backend.app.agents.state import HireVerifyState
from backend.app.agents.human_review import human_review_node


def build_review_test_graph():
    builder = StateGraph(HireVerifyState)

    builder.add_node("human_review", human_review_node)
    builder.add_edge(START, "human_review")
    builder.add_edge("human_review", END)

    checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer), checkpointer


@pytest.mark.parametrize(
    "response,expected_status",
    [
        (
            {
                "decision": "approve",
                "reviewer_id": "reviewer_001",
                "comments": "Approved after review.",
            },
            "approved",
        ),
        (
            {
                "decision": "reject_finding",
                "reviewer_id": "reviewer_001",
                "finding_id": "FINDING_001",
                "comments": "Evidence does not support this finding.",
            },
            "finding_rejected",
        ),
        (
            {
                "decision": "request_documents",
                "reviewer_id": "reviewer_001",
                "requested_documents": ["updated_transcript"],
                "comments": "Please submit the updated transcript.",
            },
            "documents_requested",
        ),
    ],
)
def test_real_interrupt_resume_and_checkpoint(
    response,
    expected_status,
):
    graph, checkpointer = build_review_test_graph()

    config = {
        "configurable": {
            "thread_id": f"review-test-{expected_status}",
        }
    }

    initial_state: HireVerifyState = {
        "candidate": {
            "candidate_id": "CAND001",
            "job_id": "JOB001",
            "documents": [],
        },
        "workflow": {},
        "human_review": {
            "decisions": [],
            "comments": [],
            "requested_documents": [],
            "reviewed_findings": [],
        },
        "events": [],
        "errors": [],
    }

    # Start graph and confirm that it interrupts.
    first_result = graph.invoke(initial_state, config)

    assert "__interrupt__" in first_result

    # Verify checkpoint exists before resuming.
    checkpoint_before_resume = graph.get_state(config)

    assert checkpoint_before_resume is not None
    assert checkpoint_before_resume.values is not None

    # Resume the same graph using the same thread ID.
    resumed_result = graph.invoke(
        Command(resume=response),
        config,
    )

    assert resumed_result["human_review"]["review_status"] == (
        expected_status
    )

    # Verify decision persisted in checkpointed state.
    persisted_state = graph.get_state(config)

    human_review = persisted_state.values["human_review"]

    assert human_review["review_status"] == expected_status
    assert len(human_review["decisions"]) == 1

    decision = human_review["decisions"][0]

    assert decision["decision"] == response["decision"]
    assert decision["reviewer_id"] == response["reviewer_id"]
    assert decision["comments"] == response["comments"]

    # Verify review event was recorded.
    events = persisted_state.values.get("events", [])

    assert any(
        event.get("event_type") == "review_decision"
        for event in events
    )

    if expected_status == "finding_rejected":
        assert (
            human_review["reviewed_findings"][0]["finding_id"]
            == response["finding_id"]
        )

    if expected_status == "documents_requested":
        assert (
            "updated_transcript"
            in human_review["requested_documents"]
        )
