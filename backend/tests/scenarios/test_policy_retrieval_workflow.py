"""End-to-end scenario: policy retrieval through HireVerify workflow."""

from uuid import uuid4

import backend.app.agents.workflow_graph as workflow_graph

from backend.app.agents.state_updates import create_initial_state
from backend.app.agents.policy_research_agent import policy_research_agent


# ---------------------------------------------------------
# Controlled RAG dependencies
# ---------------------------------------------------------

class ScenarioRetriever:
    """Deterministic retrieval dependency for scenario validation."""

    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query, top_k, filters, min_similarity):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "filters": filters,
                "min_similarity": min_similarity,
            }
        )

        return {
            "query": query,
            "status": "success" if self.results else "no_results",
            "message": "Scenario retrieval",
            "top_k": top_k,
            "total_results": len(self.results),
            "results": list(self.results),
        }


class ScenarioResponseGenerator:
    """Controlled grounded-answer generation."""

    def __init__(self):
        self.calls = []

    def generate(self, query, context_result, additional_instructions):
        self.calls.append(
            {
                "query": query,
                "context_result": context_result,
                "additional_instructions": additional_instructions,
            }
        )

        sources = context_result.get("sources") or []

        citations = []

        if sources:
            source = sources[0]

            citations.append(
                {
                    "citation_id": source["citation_id"],
                    "chunk_id": source["chunk_id"],
                    "source_reference": source["source_reference"],
                    "similarity_score": source["similarity_score"],
                }
            )

        return {
            "status": "success" if sources else "no_context",
            "query": query,
            "answer": (
                "The supplied academic policy requires a minimum "
                "CGPA of 7.0 for eligibility [S1]."
                if sources
                else "Insufficient evidence to answer this policy question."
            ),
            "sources": sources,
            "citations": citations,
            "citation_count": len(citations),
        }


# ---------------------------------------------------------
# Scenario policy document
# ---------------------------------------------------------

def scenario_policy_chunk(
    chunk_id,
    text,
    similarity,
):
    metadata = {
        "document_id": f"DOC-{chunk_id}",
        "source_id": f"SRC-{chunk_id}",
        "page_number": 3,
        "chunk_index": 0,
        "title": "AI Programme Academic Eligibility Policy",
        "category": "ACADEMIC_QUALIFICATION_GUIDELINES",
        "source_type": "OFFICIAL",
        "publisher": "Example University",
        "jurisdiction": "Institutional",
        "applicability": "AI Programme",
        "document_date": "2025-01-01",
        "version_or_amendment": "v2",
        "current_status": "ACTIVE",
        "official_url": "https://example.edu/policy",
        "file_name": "academic_eligibility_policy.pdf",
        "is_synthetic": False,
        "is_generated_summary": False,
        "is_draft": False,
        "is_historical": False,
        "requires_caution": False,
    }

    return {
        "chunk_id": chunk_id,
        "text": text,
        "metadata": metadata,
        "distance": 1.0 - similarity,
        "similarity_score": similarity,
        "source_reference": {
            "chunk_id": chunk_id,
            "document_id": metadata["document_id"],
            "source_id": metadata["source_id"],
            "page_number": 3,
            "chunk_index": 0,
        },
    }


# ---------------------------------------------------------
# Main scenario
# ---------------------------------------------------------

def test_policy_retrieval_workflow_end_to_end(monkeypatch):
    """Verification should route through policy retrieval and reporting."""

    candidate_id = "CAND0005"
    job_id = "JOB001"
    run_id = f"HV-POLICY-{uuid4().hex[:12]}"

    config = {
        "configurable": {
            "thread_id": f"policy-scenario-{uuid4().hex}",
        }
    }

    policy_query = (
        "What is the minimum CGPA required for the AI programme?"
    )

    # -----------------------------------------------------
    # Mock upstream workflow agents
    # -----------------------------------------------------

    def mock_extraction_agent(state):
        return {
            "extraction": {
                "status": "completed",
                "document_extractions": {},
                "evidence_reports": {},
                "failed_document_ids": [],
                "skipped_document_ids": [],
                "warnings": [],
            }
        }

    def mock_qualification_agent(state):
        return {
            "qualification": {
                "status": "completed",
                "results": [],
                "warnings": [],
            }
        }

    def mock_verification_agent(state):
        return {
            "verification": {
                "status": "completed",
                "discrepancies": [],
                "warnings": [],
            },
            "rag": {
                "queries": [policy_query],
                "warnings": [],
            },
        }

    def mock_report_agent(state):
        return {
            "report": {
                "status": "completed",
                "candidate_id": candidate_id,
                "job_id": job_id,
                "summary": "Scenario report generated.",
                "warnings": [],
            }
        }

    # -----------------------------------------------------
    # Actual policy research agent with controlled dependencies
    # -----------------------------------------------------

    chunks = [
        scenario_policy_chunk(
            "POLICY-CHUNK-001",
            (
                "The minimum CGPA required for the AI programme "
                "is 7.0."
            ),
            0.90,
        ),
        scenario_policy_chunk(
            "POLICY-CHUNK-002",
            (
                "The AI programme application process includes "
                "academic eligibility assessment."
            ),
            0.75,
        ),
    ]

    retriever = ScenarioRetriever(chunks)
    response_generator = ScenarioResponseGenerator()

    def mock_policy_agent(state):
        return policy_research_agent(
            state,
            retriever=retriever,
            response_generator=response_generator,
        )

    monkeypatch.setattr(
        workflow_graph,
        "document_extraction_agent",
        mock_extraction_agent,
    )

    monkeypatch.setattr(
        workflow_graph,
        "qualification_analysis_agent",
        mock_qualification_agent,
    )

    monkeypatch.setattr(
        workflow_graph,
        "document_verification_agent",
        mock_verification_agent,
    )

    monkeypatch.setattr(
        workflow_graph,
        "policy_research_agent",
        mock_policy_agent,
    )

    monkeypatch.setattr(
        workflow_graph,
        "report_generation_agent",
        mock_report_agent,
    )

    # -----------------------------------------------------
    # Initial workflow state
    # -----------------------------------------------------

    initial_state = create_initial_state(
        candidate_id=candidate_id,
        job_id=job_id,
    )

    initial_state["candidate"] = {
        "candidate_id": candidate_id,
        "job_id": job_id,
        "documents": [
            {
                "document_id": "DOC-POLICY-RESUME",
                "candidate_id": candidate_id,
                "document_type": "resume",
                "file_name": "CAND0005_resume.pdf",
                "status": "ingested",
            },
            {
                "document_id": "DOC-POLICY-TRANSCRIPT",
                "candidate_id": candidate_id,
                "document_type": "transcript",
                "file_name": "CAND0005_transcript.pdf",
                "status": "ingested",
            },
            {
                "document_id": "DOC-POLICY-CERTIFICATE",
                "candidate_id": candidate_id,
                "document_type": "certificate",
                "file_name": "CAND0005_certificate.pdf",
                "status": "ingested",
            },
        ],
        "job_description": {
            "job_id": job_id,
            "job_title": "AI Engineer",
        },
    }

    initial_state["workflow"]["run_id"] = run_id

    initial_state["workflow"]["status"] = "pending"

    initial_state["workflow"]["human_review_required"] = False

    initial_state.setdefault("human_review", {})["review_required"] = False

    initial_state["rag"]["queries"] = []

    # -----------------------------------------------------
    # Execute workflow
    # -----------------------------------------------------

    graph = workflow_graph.build_hireverify_graph()

    graph.invoke(
        initial_state,
        config=config,
    )

    snapshot = graph.get_state(config)

    assert snapshot is not None
    assert snapshot.values is not None

    final_state = snapshot.values

    # -----------------------------------------------------
    # POLICY RESEARCH STATUS
    # -----------------------------------------------------

    rag = final_state["rag"]

    assert rag["status"] == "completed"

    assert rag["last_query"] == policy_query

    assert len(rag["answers"]) == 1

    assert rag["answers"][0]["status"] == "success"

    assert "7.0" in rag["answer"]

    # -----------------------------------------------------
    # RETRIEVAL VALIDATION
    # -----------------------------------------------------

    assert len(retriever.calls) == 1

    assert retriever.calls[0]["query"] == policy_query

    assert retriever.calls[0]["filters"] == {
        "retrieval_eligible": True,
    }

    assert retriever.calls[0]["top_k"] == 30

    retrieval = rag["retrieval_results"][0]

    assert retrieval["reranking"]["applied"] is True

    assert retrieval["final_top_k"] == 10

    assert len(retrieval["results"]) > 0

    # -----------------------------------------------------
    # SOURCE AND CITATION VALIDATION
    # -----------------------------------------------------

    assert len(rag["source_references"]) > 0

    assert len(rag["citations"]) > 0

    source = rag["source_references"][0]

    assert source["source_metadata"]["title"] == (
        "AI Programme Academic Eligibility Policy"
    )

    assert source["source_metadata"]["current_status"] == "ACTIVE"

    assert source["source_metadata"]["is_synthetic"] is False

    citation = rag["citations"][0]

    assert citation["source_metadata"]["title"] == (
        "AI Programme Academic Eligibility Policy"
    )

    assert citation["source_reference"]["publisher"] == (
        "Example University"
    )

    # -----------------------------------------------------
    # RESPONSE GENERATION VALIDATION
    # -----------------------------------------------------

    assert len(response_generator.calls) == 1

    assert response_generator.calls[0]["query"] == policy_query

    assert len(
        response_generator.calls[0]["context_result"]["sources"]
    ) > 0

    # -----------------------------------------------------
    # WORKFLOW VALIDATION
    # -----------------------------------------------------

    assert final_state["extraction"]["status"] == "completed"

    assert final_state["qualification"]["status"] == "completed"

    assert final_state["verification"]["status"] == "completed"

    assert final_state["report"]["status"] == "completed"

    assert final_state["workflow"]["run_id"] == run_id

    assert final_state["workflow"]["status"] == "completed"

    assert final_state["workflow"]["human_review_required"] is False

    assert final_state["human_review"]["review_required"] is False

    # -----------------------------------------------------
    # EVENT VALIDATION
    # -----------------------------------------------------

    events = final_state.get("events") or []

    assert any(
        event.get("node") == "policy_research"
        and event.get("event_type") == "node_completed"
        for event in events
    )

    assert any(
        event.get("event_type") == "completed"
        and event.get("node") == "policy_research_agent"
        for event in events
    )

    assert any(
        event.get("node") == "report_generation"
        and event.get("event_type") == "node_completed"
        for event in events
    )