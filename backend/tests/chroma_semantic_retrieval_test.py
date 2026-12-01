
from backend.app.rag.semantic_retriever import SemanticRetriever


def main():
    retriever = SemanticRetriever()

    print("=" * 65)
    print("HIREVERIFY AI - SEMANTIC RETRIEVAL TEST")
    print("=" * 65)

    print("\nCollection statistics:")
    print(retriever.store.get_stats())

    queries = [
        "What are the minimum academic qualifications?",
        "What are the recruitment eligibility requirements?",
        "Which documents are required for candidate verification?",
    ]

    for query in queries:
        print("\n" + "-" * 65)
        print("QUERY:", query)

        result = retriever.retrieve(
            query=query,
            top_k=5,
        )

        print("\nStatus:", result["status"])
        print("Results:", result["total_results"])

        for index, item in enumerate(result["results"], start=1):
            reference = item["source_reference"]

            print(f"\nResult {index}")
            print("Chunk ID:", reference["chunk_id"])
            print("Document ID:", reference["document_id"])
            print("Page:", reference["page_number"])
            print("Similarity:", round(item["similarity_score"], 4))
            print("Text:", item["text"][:500])


if __name__ == "__main__":
    main()
