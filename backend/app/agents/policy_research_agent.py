"""Policy research agent for HireVerify AI.

Connects the existing Phase 4 ChromaDB retrieval and grounded-response
pipeline to the shared HireVerify workflow state. It answers policy
questions only from retrieved knowledge-base evidence and preserves
source/citation metadata in the RAG state section.
"""

from __future__ import annotations

from typing import Any

from backend.app.agents.state import HireVerifyState
from backend.app.agents.state_updates import (
    make_workflow_error,
    make_workflow_event,
    merge_state_section,
    update_workflow_metadata,
)
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.result_reranker import PolicyResultReranker


NODE_NAME = "policy_research_agent"
DEFAULT_TOP_K = 10
RERANK_CANDIDATE_MULTIPLIER = 3
MAX_RERANK_CANDIDATES = 100


_SOURCE_METADATA_FIELDS = (
    "title",
    "category",
    "source_type",
    "publisher",
    "jurisdiction",
    "applicability",
    "document_date",
    "version_or_amendment",
    "current_status",
    "official_url",
    "file_name",
    "local_path",
    "is_synthetic",
    "is_generated_summary",
    "is_draft",
    "is_historical",
    "requires_caution",
)


def _unique_strings(values: Any) -> list[str]:
    """Normalize a list of query strings without changing their order."""

    if not isinstance(values, (list, tuple)):
        return []

    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        query = value.strip()
        if query not in seen:
            seen.add(query)
            output.append(query)
    return output


def _resolve_queries(
    state: HireVerifyState,
    query: str | None,
) -> list[str]:
    """Resolve explicit question input or questions already in RAG state."""

    if query is not None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        return [query.strip()]

    rag_state = state.get("rag") or {}
    single_query = rag_state.get("query")
    if isinstance(single_query, str) and single_query.strip():
        return [single_query.strip()]

    return _unique_strings(rag_state.get("queries"))


def _source_metadata(metadata: Any) -> dict[str, Any]:
    """Keep only useful, serializable source provenance fields."""

    if not isinstance(metadata, dict):
        return {}
    return {
        key: metadata[key]
        for key in _SOURCE_METADATA_FIELDS
        if key in metadata and metadata[key] is not None
    }


def _enrich_context_sources(
    context_result: dict[str, Any],
    retrieval_result: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Attach document provenance to context source labels and citations."""

    chunks_by_id = {
        item.get("chunk_id"): item
        for item in retrieval_result.get("results", [])
        if isinstance(item, dict) and item.get("chunk_id") is not None
    }

    enriched_sources: list[dict[str, Any]] = []
    for source in context_result.get("sources", []):
        if not isinstance(source, dict):
            continue
        enriched = dict(source)
        chunk = chunks_by_id.get(source.get("chunk_id"), {})
        metadata = _source_metadata(chunk.get("metadata"))
        source_reference = dict(source.get("source_reference") or {})
        source_reference.update(metadata)
        enriched["source_reference"] = source_reference
        enriched["source_metadata"] = metadata
        enriched["rerank_score"] = chunk.get("rerank_score")
        enriched["original_rank"] = chunk.get("original_rank")
        enriched["reranked_rank"] = chunk.get("reranked_rank")
        enriched_sources.append(enriched)

    enriched_context = dict(context_result)
    enriched_context["sources"] = enriched_sources
    return enriched_context, enriched_sources


def _source_metadata_instructions(sources: list[dict[str, Any]]) -> str:
    """Tell the generator how to interpret provenance without inventing authority."""

    lines = [
        "Source provenance notes (metadata, not additional policy rules):"
    ]
    for source in sources:
        metadata = source.get("source_metadata") or {}
        label = source.get("citation_id", "source")
        title = metadata.get("title") or metadata.get("file_name") or "Untitled source"
        details = [f"title={title}"]
        for field in (
            "category",
            "source_type",
            "publisher",
            "jurisdiction",
            "document_date",
            "version_or_amendment",
            "current_status",
        ):
            value = metadata.get(field)
            if value is not None:
                details.append(f"{field}={value}")
        if metadata.get("is_synthetic") or metadata.get("requires_caution"):
            details.append("CAUTION: sample/draft/historical/generated source; do not present as official current policy")
        lines.append(f"[{label}] " + "; ".join(details))

    lines.append(
        "Do not treat a sample, draft, historical, or generated source as an official current policy. "
        "If sources conflict or their authority/current status is unclear, state that limitation."
    )
    return "\n".join(lines)


def _enrich_citations(
    response: dict[str, Any],
    sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ensure citation records carry the full source reference metadata."""

    source_by_chunk = {
        source.get("chunk_id"): source
        for source in sources
        if source.get("chunk_id") is not None
    }
    output = dict(response)
    citations = []
    for citation in response.get("citations", []):
        if not isinstance(citation, dict):
            continue
        enriched = dict(citation)
        source = source_by_chunk.get(citation.get("chunk_id"))
        if source:
            enriched["source_reference"] = source.get("source_reference")
            enriched["source_metadata"] = source.get("source_metadata")
        citations.append(enriched)
    output["citations"] = citations
    return output


def _failure_update(
    state: HireVerifyState,
    error: Exception,
) -> dict[str, Any]:
    """Record policy-research failure without changing hiring/review status."""

    rag_state = state.get("rag") or {}
    warnings = list(rag_state.get("warnings") or [])
    message = str(error)
    if message not in warnings:
        warnings.append(message)

    return {
        **merge_state_section(
            state,
            "rag",
            {
                "status": "failed",
                "warnings": warnings,
                "last_error": message,
                "answers": [],
                "answer": None,
                "citations": [],
                "source_references": [],
                "retrieval_results": [],
            },
        ),
        **update_workflow_metadata(state, current_node=NODE_NAME),
        **make_workflow_event(
            node=NODE_NAME,
            event_type="failed",
            message="Policy research could not be completed.",
            details={"error": message},
        ),
        **make_workflow_error(
            node=NODE_NAME,
            error=error,
            recoverable=True,
        ),
    }


def policy_research_agent(
    state: HireVerifyState,
    *,
    query: str | None = None,
    retriever: Any | None = None,
    context_builder: Any | None = None,
    response_generator: Any | None = None,
    reranker: Any | None = None,
    top_k: int = DEFAULT_TOP_K,
    filters: dict[str, Any] | None = None,
    min_similarity: float | None = None,
) -> dict[str, Any]:
    """Answer policy question(s) and return a partial HireVerify state update.

    Questions may be passed directly with ``query`` or preloaded into
    ``state['rag']['queries']``. Dependencies are injectable for isolated
    tests; production defaults reuse the existing Phase 4 RAG components.
    """

    try:
        queries = _resolve_queries(state, query)
        if not queries:
            rag_update = merge_state_section(
                state,
                "rag",
                {
                    "status": "skipped",
                    "warnings": list((state.get("rag") or {}).get("warnings") or [])
                    + ["No policy question was supplied to the policy research agent."],
                    "answers": [],
                    "answer": None,
                    "citations": [],
                    "source_references": [],
                    "retrieval_results": [],
                    "last_query": None,
                    "last_error": None,
                },
            )
            return {
                **rag_update,
                **update_workflow_metadata(state, current_node=NODE_NAME),
                **make_workflow_event(
                    node=NODE_NAME,
                    event_type="skipped",
                    message="Policy research skipped because no question was supplied.",
                ),
            }

        if retriever is None:
            from backend.app.rag.semantic_retriever import SemanticRetriever
            retriever = SemanticRetriever()
        active_retriever = retriever
        active_context_builder = context_builder or ContextBuilder()
        active_response_generator = response_generator
        active_reranker = reranker or PolicyResultReranker()

        if filters is not None and not isinstance(filters, dict):
            raise TypeError("filters must be a dictionary or None.")
        effective_filters = {"retrieval_eligible": True}
        if filters:
            if filters.get("retrieval_eligible") is False:
                raise ValueError(
                    "Policy retrieval cannot include documents marked retrieval_eligible=False."
                )
            effective_filters.update(filters)

        prior_rag = state.get("rag") or {}
        warnings = list(prior_rag.get("warnings") or [])
        all_retrieval_results: list[dict[str, Any]] = []
        all_answers: list[dict[str, Any]] = []
        all_source_references: list[dict[str, Any]] = []
        all_citations: list[dict[str, Any]] = []
        query_failures = 0
        unsupported_count = 0

        started_event = make_workflow_event(
            node=NODE_NAME,
            event_type="started",
            message="Policy research agent started.",
            details={"query_count": len(queries)},
        )

        for current_query in queries:
            # Retrieve a wider candidate pool, then rerank down to the
            # requested final top-k so reranking can improve ordering and
            # recover lexically strong chunks just below the initial cutoff.
            candidate_top_k = min(
                top_k * RERANK_CANDIDATE_MULTIPLIER,
                MAX_RERANK_CANDIDATES,
            )
            retrieval = active_retriever.retrieve(
                current_query,
                top_k=candidate_top_k,
                filters=effective_filters,
                min_similarity=min_similarity,
            )
            if not isinstance(retrieval, dict):
                raise TypeError("SemanticRetriever.retrieve() must return a dictionary.")

            retrieved_chunks = retrieval.get("results") or []
            reranked_chunks = active_reranker.rerank(
                current_query,
                retrieved_chunks,
                top_k=top_k,
            )
            retrieval = {
                **retrieval,
                "results": reranked_chunks,
                "total_results": len(reranked_chunks),
                "candidate_top_k": candidate_top_k,
                "final_top_k": top_k,
                "reranking": {
                    "applied": True,
                    "method": "semantic_similarity_plus_query_term_overlap",
                },
            }

            context_result = active_context_builder.build(retrieval)
            context_result, enriched_sources = _enrich_context_sources(
                context_result,
                retrieval,
            )

            additional_instructions = _source_metadata_instructions(
                enriched_sources
            )
            if active_response_generator is None:
                from backend.app.rag.grounded_response_generator import GroundedResponseGenerator
                active_response_generator = GroundedResponseGenerator()

            response = active_response_generator.generate(
                query=current_query,
                context_result=context_result,
                additional_instructions=additional_instructions,
            )
            if not isinstance(response, dict):
                raise TypeError("GroundedResponseGenerator.generate() must return a dictionary.")

            response = _enrich_citations(response, enriched_sources)
            response_status = response.get("status", "failed")
            if response_status in {"unsupported", "no_context"}:
                unsupported_count += 1
            elif response_status != "success":
                query_failures += 1
                warning = (
                    f"Policy question could not be completed: {current_query} "
                    f"(status={response_status})."
                )
                if warning not in warnings:
                    warnings.append(warning)

            all_retrieval_results.append(retrieval)
            all_answers.append(response)

            for source in enriched_sources:
                all_source_references.append({
                    "query": current_query,
                    **source,
                })
            for citation in response.get("citations", []):
                all_citations.append({
                    "query": current_query,
                    **citation,
                })

        final_status = (
            "completed"
            if query_failures == 0
            else "partial"
            if query_failures < len(queries)
            else "failed"
        )
        # Unsupported/no-context answers are completed research outcomes:
        # the system correctly declined to invent unsupported policy details.
        for answer in all_answers:
            if answer.get("status") in {"unsupported", "no_context"}:
                warning = (
                    "One or more policy questions had insufficient retrieved evidence; "
                    "the response was safely marked unsupported."
                )
                if warning not in warnings:
                    warnings.append(warning)

        rag_update = merge_state_section(
            state,
            "rag",
            {
                "queries": queries,
                "last_query": queries[-1],
                "retrieval_results": all_retrieval_results,
                "answers": all_answers,
                "answer": all_answers[-1].get("answer") if all_answers else None,
                "citations": all_citations,
                "source_references": all_source_references,
                "status": final_status,
                "warnings": warnings,
                "last_error": None,
            },
        )

        completed_event = make_workflow_event(
            node=NODE_NAME,
            event_type="completed",
            message="Policy research agent completed.",
            details={
                "query_count": len(queries),
                "answer_count": len(all_answers),
                "source_count": len(all_source_references),
                "citation_count": len(all_citations),
                "unsupported_count": unsupported_count,
                "failed_count": query_failures,
            },
        )

        return {
            **rag_update,
            **update_workflow_metadata(state, current_node=NODE_NAME),
            "events": [
                *started_event.get("events", []),
                *completed_event.get("events", []),
            ],
        }

    except Exception as error:
        return _failure_update(state, error)
