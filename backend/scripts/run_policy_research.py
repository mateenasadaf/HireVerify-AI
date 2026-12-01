"""Run one real policy question against the existing HireVerify ChromaDB index.

This script is read-only with respect to the knowledge base. It refuses to
create a new empty database when the expected persistent index is missing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"
CHROMA_DB_DIR = KNOWLEDGE_BASE_DIR / "chroma_db_validated"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ask a policy question using the existing HireVerify knowledge base."
    )
    parser.add_argument("--query", required=True, help="Natural-language policy question.")
    parser.add_argument("--top-k", type=int, default=10, help="Number of chunks to retrieve (default: 10).")
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Optional cosine similarity threshold between -1 and 1.",
    )
    args = parser.parse_args()

    if not CHROMA_DB_DIR.is_dir():
        parser.error(
            f"Existing ChromaDB directory was not found: {CHROMA_DB_DIR}. "
            "The runner will not create or rebuild the knowledge base."
        )

    from backend.app.agents.policy_research_agent import policy_research_agent
    from backend.app.agents.state_updates import create_initial_state
    import chromadb
    from chromadb.config import Settings

    from backend.app.rag.chroma_store import ChromaVectorStore
    from backend.app.rag.embedding_config import EmbeddingConfig
    from backend.app.rag.grounded_response_generator import GroundedResponseGenerator
    from backend.app.rag.semantic_retriever import SemanticRetriever

    config = EmbeddingConfig(knowledge_base_dir=KNOWLEDGE_BASE_DIR)
    client = chromadb.Client(
        Settings(
            chroma_api_impl="chromadb.api.segment.SegmentAPI",
            is_persistent=True,
            persist_directory=str(CHROMA_DB_DIR),
            anonymized_telemetry=False,
        )
    )
    try:
        existing_collection = client.get_collection(
            name=ChromaVectorStore.COLLECTION_NAME
        )
    except Exception as error:
        parser.error(
            "The expected ChromaDB collection does not exist. "
            "No collection was created or rebuilt. "
            f"Details: {error}"
        )

    collection_count = existing_collection.count()
    if collection_count <= 0:
        parser.error(
            "The existing ChromaDB collection is empty. "
            "No indexing or database rebuild was attempted."
        )

    store = ChromaVectorStore(
        config=config,
        persist_directory=CHROMA_DB_DIR,
        client=client,
    )
    retriever = SemanticRetriever(config=config, store=store)
    response_generator = GroundedResponseGenerator()

    state = create_initial_state()
    state["rag"]["queries"] = [args.query]

    update = policy_research_agent(
        state,
        retriever=retriever,
        response_generator=response_generator,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
    )

    rag = update.get("rag", {})
    print("========== HIREVERIFY POLICY RESEARCH ==========")
    print(f"Question          : {args.query}")
    print(f"ChromaDB chunks   : {collection_count}")
    print(f"Agent status      : {rag.get('status')}")
    print("\nANSWER")
    print(rag.get("answer") or "No answer was generated.")

    print("\nSOURCES")
    sources = rag.get("source_references") or []
    if not sources:
        print("No source references returned.")
    for index, source in enumerate(sources, start=1):
        reference = source.get("source_reference") or {}
        metadata = source.get("source_metadata") or {}
        print(f"[{source.get('citation_id', index)}] {metadata.get('title') or reference.get('file_name') or 'Untitled source'}")
        print(
            "    "
            + json.dumps(
                {
                    "source_id": reference.get("source_id"),
                    "document_id": reference.get("document_id"),
                    "page_number": reference.get("page_number"),
                    "category": metadata.get("category"),
                    "source_type": metadata.get("source_type"),
                    "publisher": metadata.get("publisher"),
                    "jurisdiction": metadata.get("jurisdiction"),
                    "document_date": metadata.get("document_date"),
                    "version_or_amendment": metadata.get("version_or_amendment"),
                    "current_status": metadata.get("current_status"),
                    "official_url": metadata.get("official_url"),
                    "is_synthetic": metadata.get("is_synthetic"),
                    "requires_caution": metadata.get("requires_caution"),
                },
                ensure_ascii=False,
            )
        )

    warnings = rag.get("warnings") or []
    if warnings:
        print("\nWARNINGS")
        for warning in warnings:
            print(f"- {warning}")

    if rag.get("status") == "failed":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
