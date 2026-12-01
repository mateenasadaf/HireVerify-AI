
import json
from pathlib import Path
from typing import Any

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.embedding_config import EmbeddingConfig
from backend.app.rag.semantic_retriever import SemanticRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[3]

QUERY_FILE = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_10"
    / "rag_evaluation_queries.json"
)

JUDGMENT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_10"
    / "relevance_judgments.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "phase_4_10"
    / "recall_at_k_results.json"
)

VALIDATED_DB_PATH = Path(
    r"C:\Users\mateena sadaf\AppData\Local\Temp"
    r"\hireverify_real_record_ekesdcli"
)

COLLECTION_NAME = "hireverify_knowledge_base"

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

EXPECTED_CHUNK_COUNT = 1070

K_VALUES = [1, 3, 5, 10]

RETRIEVAL_CANDIDATE_COUNT = 100


# ---------------------------------------------------------
# JSON LOADING
# ---------------------------------------------------------

def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Required evaluation file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object in {path.name}."
        )

    return data


def extract_document_ids(value: Any) -> set[str]:
    """
    Supports document IDs represented as:
    - A list of document ID strings.
    - A dictionary whose keys are document IDs.
    - A list of objects containing document_id or id.
    """

    if isinstance(value, dict):
        return {
            str(document_id)
            for document_id in value
            if str(document_id).strip()
        }

    if isinstance(value, list):
        document_ids = set()

        for item in value:
            if isinstance(item, str) and item.strip():
                document_ids.add(item)

            elif isinstance(item, dict):
                document_id = (
                    item.get("document_id")
                    or item.get("id")
                )

                if document_id:
                    document_ids.add(str(document_id))

        return document_ids

    return set()


def load_evaluation_data() -> list[dict]:
    query_data = load_json(QUERY_FILE)
    judgment_data = load_json(JUDGMENT_FILE)

    queries = query_data.get("queries")
    judgments = judgment_data.get("queries")

    if not isinstance(queries, list) or not queries:
        raise ValueError(
            "Evaluation query file must contain a non-empty "
            "'queries' list."
        )

    if not isinstance(judgments, list) or not judgments:
        raise ValueError(
            "Relevance judgment file must contain a non-empty "
            "'queries' list."
        )

    judgment_map = {}

    for item in judgments:
        query_id = item.get("query_id")

        if not query_id:
            raise ValueError(
                "Every relevance judgment must contain query_id."
            )

        if query_id in judgment_map:
            raise ValueError(
                f"Duplicate relevance judgment: {query_id}"
            )

        judgment_map[query_id] = item

    evaluation_records = []
    seen_query_ids = set()

    for query in queries:
        query_id = query.get("query_id")
        query_text = query.get("query")
        answerability = query.get("expected_answerability")

        if not query_id or not query_text:
            raise ValueError(
                "Every evaluation query needs query_id and query."
            )

        if query_id in seen_query_ids:
            raise ValueError(
                f"Duplicate evaluation query: {query_id}"
            )

        seen_query_ids.add(query_id)

        if answerability == "unsupported":
            continue

        if answerability != "answerable":
            raise ValueError(
                f"Unexpected answerability for {query_id}: "
                f"{answerability}"
            )

        judgment = judgment_map.get(query_id)

        if judgment is None:
            raise ValueError(
                f"Missing relevance judgment for {query_id}."
            )

        if judgment.get("query") != query_text:
            raise ValueError(
                f"Query text mismatch for {query_id}."
            )

        relevant_ids = extract_document_ids(
            judgment.get("relevant_documents")
        )

        if not relevant_ids:
            raise ValueError(
                f"No relevant documents labeled for {query_id}."
            )

        evaluation_records.append({
            "query_id": query_id,
            "query": query_text,
            "relevant_document_ids": relevant_ids,
        })

    if not evaluation_records:
        raise ValueError(
            "No answerable evaluation queries were found."
        )

    return evaluation_records


# ---------------------------------------------------------
# DOCUMENT-LEVEL RANKING
# ---------------------------------------------------------

def rank_unique_documents(
    retrieval_results: list[dict],
) -> list[str]:
    """
    Converts chunk rankings into document rankings.

    A document receives the rank of its first retrieved chunk.
    Duplicate chunks from the same document are ignored.
    """

    ranked_documents = []
    seen_documents = set()

    for result in retrieval_results:
        metadata = result.get("metadata") or {}
        document_id = metadata.get("document_id")

        if not document_id:
            continue

        document_id = str(document_id)

        if document_id not in seen_documents:
            seen_documents.add(document_id)
            ranked_documents.append(document_id)

    return ranked_documents


# ---------------------------------------------------------
# RECALL@K
# ---------------------------------------------------------

def calculate_recall_at_k(
    ranked_document_ids: list[str],
    relevant_document_ids: set[str],
    k: int,
) -> dict:
    if k <= 0:
        raise ValueError("K must be positive.")

    if not relevant_document_ids:
        raise ValueError(
            "Relevant document set cannot be empty."
        )

    selected_documents = ranked_document_ids[:k]

    retrieved_relevant = (
        set(selected_documents) & relevant_document_ids
    )

    recall = (
        len(retrieved_relevant)
        / len(relevant_document_ids)
    )

    return {
        "recall": recall,
        "relevant_documents_found": len(retrieved_relevant),
        "total_relevant_documents": len(
            relevant_document_ids
        ),
        "unique_documents_returned": len(
            selected_documents
        ),
        "retrieved_document_ids": selected_documents,
        "matched_relevant_document_ids": sorted(
            retrieved_relevant
        ),
    }


# ---------------------------------------------------------
# CHROMADB INITIALIZATION
# ---------------------------------------------------------

def create_retriever() -> tuple[SemanticRetriever, ChromaVectorStore]:
    if not VALIDATED_DB_PATH.is_dir():
        raise FileNotFoundError(
            "Validated ChromaDB directory not found: "
            f"{VALIDATED_DB_PATH}"
        )

    config = EmbeddingConfig(
        model_name=EMBEDDING_MODEL,
        expected_dimension=384,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    store = ChromaVectorStore(
        config=config,
        persist_directory=VALIDATED_DB_PATH,
        collection_name=COLLECTION_NAME,
    )

    stats = store.get_stats()

    if stats["total_chunks"] != EXPECTED_CHUNK_COUNT:
        raise RuntimeError(
            "Incorrect ChromaDB detected. "
            f"Expected {EXPECTED_CHUNK_COUNT} chunks, "
            f"found {stats['total_chunks']}."
        )

    if stats["embedding_model"] != EMBEDDING_MODEL:
        raise RuntimeError(
            "Embedding model mismatch in validated database."
        )

    retriever = SemanticRetriever(
        config=config,
        store=store,
    )

    return retriever, store


# ---------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------

def run_evaluation() -> dict:
    print("=" * 70)
    print("HIREVERIFY AI - RECALL@K EVALUATION")
    print("=" * 70)

    evaluation_records = load_evaluation_data()

    print(
        f"\nAnswerable queries: {len(evaluation_records)}"
    )

    retriever, store = create_retriever()

    print(
        f"Validated database chunks: "
        f"{store.collection.count()}"
    )

    print(
        f"Embedding model: {EMBEDDING_MODEL}"
    )

    print(
        f"Retrieval candidate limit: "
        f"{RETRIEVAL_CANDIDATE_COUNT}"
    )

    per_query_results = []

    for index, item in enumerate(
        evaluation_records,
        start=1,
    ):
        query_id = item["query_id"]
        query_text = item["query"]
        relevant_ids = item["relevant_document_ids"]

        print("\n" + "-" * 70)
        print(
            f"[{index}/{len(evaluation_records)}] "
            f"{query_id}: {query_text}"
        )

        retrieval = retriever.retrieve(
            query=query_text,
            top_k=RETRIEVAL_CANDIDATE_COUNT,
            min_similarity=None,
        )

        if retrieval.get("status") not in (
            "success",
            "no_results",
        ):
            raise RuntimeError(
                f"Retrieval failed for {query_id}: "
                f"{retrieval.get('message')}"
            )

        ranked_documents = rank_unique_documents(
            retrieval.get("results", [])
        )

        print(
            f"Retrieved chunks: "
            f"{retrieval.get('total_results', 0)}"
        )

        print(
            f"Unique documents ranked: "
            f"{len(ranked_documents)}"
        )

        query_metrics = {}

        for k in K_VALUES:
            metrics = calculate_recall_at_k(
                ranked_document_ids=ranked_documents,
                relevant_document_ids=relevant_ids,
                k=k,
            )

            query_metrics[f"recall_at_{k}"] = metrics

            print(
                f"Recall@{k}: "
                f"{metrics['recall']:.4f} "
                f"({metrics['relevant_documents_found']}/"
                f"{metrics['total_relevant_documents']})"
            )

        per_query_results.append({
            "query_id": query_id,
            "query": query_text,
            "total_relevant_documents": len(relevant_ids),
            "ranked_unique_document_ids": ranked_documents,
            "retrieved_chunks": retrieval.get(
                "total_results", 0
            ),
            "unique_documents_in_candidate_pool": len(
                ranked_documents
            ),
            "metrics": query_metrics,
        })

    # Macro-average: each answerable query contributes equally.
    macro_averages = {}

    for k in K_VALUES:
        metric_key = f"recall_at_{k}"

        values = [
            item["metrics"][metric_key]["recall"]
            for item in per_query_results
        ]

        macro_averages[metric_key] = (
            sum(values) / len(values)
        )

    report = {
        "evaluation_name": "Recall@K",
        "evaluation_status": "COMPLETED",
        "evaluation_protocol": {
            "unit_of_evaluation": "document",
            "ranking_method": (
                "Rank documents by the first occurrence "
                "of any retrieved chunk."
            ),
            "candidate_chunk_limit": RETRIEVAL_CANDIDATE_COUNT,
            "k_values": K_VALUES,
            "aggregation": "macro_average_across_queries",
            "relevance_policy": (
                "Only documents labeled relevant count as "
                "relevant. Partial labels are not counted."
            ),
            "unsupported_queries_excluded": True,
        },
        "database": {
            "persist_directory": str(VALIDATED_DB_PATH),
            "collection_name": COLLECTION_NAME,
            "total_chunks": store.collection.count(),
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimension": 384,
        },
        "summary": {
            "answerable_queries_evaluated": len(
                per_query_results
            ),
            "k_values": K_VALUES,
            "macro_average_recall": macro_averages,
        },
        "per_query_results": per_query_results,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FILE.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("RECALL@K EVALUATION SUMMARY")
    print("=" * 70)

    for key, value in macro_averages.items():
        print(f"{key}: {value:.4f}")

    print(f"\nReport saved to: {OUTPUT_FILE}")
    print("\nEVALUATION COMPLETED")

    return report


if __name__ == "__main__":
    run_evaluation()
