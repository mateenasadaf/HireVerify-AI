
from backend.app.rag.semantic_retriever import SemanticRetriever


def main():
    print("=" * 60)
    print("HIREVERIFY AI - SEMANTIC RETRIEVAL TEST")
    print("=" * 60)

    retriever = SemanticRetriever()

    print("\nCollection statistics:")
    print(retriever.store.get_stats())

    query = input("\nEnter a semantic search query: ").strip()

    if not query:
        print("Query cannot be empty.")
        return

    results = retriever.retrieve(
        query=query,
        top_k=5
    )

    print("\nRetrieval status:", results["status"])
    print("Total results:", results["total_results"])

    for index, result in enumerate(results["results"], start=1):
        print("\n" + "-" * 60)
        print(f"RESULT {index}")
        print("-" * 60)
        print("Similarity:", result["similarity_score"])
        print("Chunk ID:", result["chunk_id"])
        print("Document ID:", result["source_reference"]["document_id"])
        print("Source ID:", result["source_reference"]["source_id"])
        print("Text:")
        print(result["text"])


if __name__ == "__main__":
    main()
