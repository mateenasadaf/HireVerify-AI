from backend.app.agents.policy_research_agent import policy_research_agent
from backend.app.agents.state_updates import create_initial_state
from backend.app.rag.result_reranker import PolicyResultReranker


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query, top_k, filters, min_similarity):
        self.calls.append({
            "query": query,
            "top_k": top_k,
            "filters": filters,
            "min_similarity": min_similarity,
        })
        return {
            "query": query,
            "status": "success" if self.results else "no_results",
            "message": "fake retrieval",
            "top_k": top_k,
            "total_results": len(self.results),
            "results": list(self.results),
        }


class FakeResponseGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, query, context_result, additional_instructions):
        self.calls.append({
            "query": query,
            "context_result": context_result,
            "additional_instructions": additional_instructions,
        })
        sources = context_result["sources"]
        citations = []
        if sources:
            source = sources[0]
            citations.append({
                "citation_id": source["citation_id"],
                "chunk_id": source["chunk_id"],
                "source_reference": source["source_reference"],
                "similarity_score": source["similarity_score"],
            })
        return {
            "status": "success" if sources else "no_context",
            "query": query,
            "answer": "The policy states the minimum CGPA is 7.0 [S1]." if sources else "Insufficient evidence.",
            "sources": sources,
            "citations": citations,
            "citation_count": len(citations),
        }


def _retrieval_chunk(
    chunk_id,
    text,
    similarity,
    *,
    title="Academic Policy",
    is_synthetic=False,
):
    metadata = {
        "document_id": f"DOC-{chunk_id}",
        "source_id": f"SRC-{chunk_id}",
        "page_number": 3,
        "chunk_index": 0,
        "title": title,
        "category": "ACADEMIC_QUALIFICATION_GUIDELINES",
        "source_type": "SYNTHETIC" if is_synthetic else "OFFICIAL",
        "publisher": "Example University",
        "jurisdiction": "Institutional",
        "document_date": "2025-01-01",
        "version_or_amendment": "v2",
        "current_status": "ACTIVE",
        "is_synthetic": is_synthetic,
        "requires_caution": is_synthetic,
        "official_url": "https://example.edu/policy",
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


def test_policy_agent_retrieves_reranks_generates_answer_and_updates_state():
    state = create_initial_state(candidate_id="CAND0001", job_id="JOB001")
    state["rag"]["queries"] = ["What is the minimum CGPA for the AI programme?"]

    # The second chunk has slightly lower semantic similarity but much
    # stronger lexical coverage, so the hybrid reranker should move it up.
    chunks = [
        _retrieval_chunk("chunk-a", "General admissions overview and application dates.", 0.90),
        _retrieval_chunk("chunk-b", "Minimum CGPA for the AI programme is 7.0.", 0.80, is_synthetic=True),
    ]
    retriever = FakeRetriever(chunks)
    generator = FakeResponseGenerator()

    update = policy_research_agent(
        state,
        retriever=retriever,
        response_generator=generator,
    )

    rag = update["rag"]
    assert rag["status"] == "completed"
    assert rag["last_query"] == state["rag"]["queries"][0]
    assert rag["answer"].endswith("[S1].")
    assert len(rag["answers"]) == 1
    assert rag["retrieval_results"][0]["results"][0]["chunk_id"] == "chunk-b"
    assert rag["retrieval_results"][0]["reranking"]["applied"] is True
    assert retriever.calls[0]["filters"] == {"retrieval_eligible": True}
    assert retriever.calls[0]["top_k"] == 30
    assert rag["retrieval_results"][0]["final_top_k"] == 10
    assert rag["source_references"][0]["source_reference"]["title"] == "Academic Policy"
    assert rag["citations"][0]["source_metadata"]["is_synthetic"] is True
    assert "do not present as official current policy" in generator.calls[0]["additional_instructions"]
    assert update["workflow"]["current_node"] == "policy_research_agent"
    assert [event["event_type"] for event in update["events"]] == ["started", "completed"]


def test_policy_agent_accepts_explicit_query_and_preserves_multiple_query_results():
    state = create_initial_state(candidate_id="CAND0002")
    retriever = FakeRetriever([_retrieval_chunk("chunk-1", "The policy explains eligibility.", 0.82)])
    generator = FakeResponseGenerator()

    update = policy_research_agent(
        state,
        query="Explain the eligibility policy",
        retriever=retriever,
        response_generator=generator,
    )

    assert update["rag"]["queries"] == ["Explain the eligibility policy"]
    assert len(update["rag"]["answers"]) == 1
    assert retriever.calls[0]["query"] == "Explain the eligibility policy"


def test_policy_agent_skips_when_no_question_is_provided():
    state = create_initial_state(candidate_id="CAND0003")

    update = policy_research_agent(state)

    assert update["rag"]["status"] == "skipped"
    assert update["rag"]["answers"] == []
    assert update["events"][0]["event_type"] == "skipped"


def test_policy_agent_records_retrieval_failure_without_changing_review_status():
    state = create_initial_state(candidate_id="CAND0004")
    state["rag"]["queries"] = ["What is the policy?"]

    class BrokenRetriever:
        def retrieve(self, *args, **kwargs):
            raise RuntimeError("ChromaDB unavailable")

    update = policy_research_agent(state, retriever=BrokenRetriever())

    assert update["rag"]["status"] == "failed"
    assert "ChromaDB unavailable" in update["rag"]["last_error"]
    assert update["workflow"]["human_review_required"] is False
    assert update["errors"][0]["node"] == "policy_research_agent"


def test_policy_reranker_uses_semantic_and_lexical_relevance():
    reranker = PolicyResultReranker()
    results = [
        {"chunk_id": "semantic", "text": "General admissions overview.", "similarity_score": 0.90},
        {"chunk_id": "lexical", "text": "Minimum CGPA for the AI programme is 7.0.", "similarity_score": 0.80},
    ]

    ranked = reranker.rerank("minimum CGPA for AI programme", results)

    assert ranked[0]["chunk_id"] == "lexical"
    assert ranked[0]["reranked_rank"] == 1
    assert ranked[0]["original_rank"] == 2
    assert ranked[0]["rerank_score"] > ranked[1]["rerank_score"]
