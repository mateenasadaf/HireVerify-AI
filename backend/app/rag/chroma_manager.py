
import argparse
import json

from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.chroma_store import ChromaVectorStore


def main():
    parser = argparse.ArgumentParser(
        description="HireVerify AI ChromaDB management"
    )

    parser.add_argument(
        "--action",
        required=True,
        choices=[
            "status",
            "delete",
            "reindex",
        ],
    )

    parser.add_argument(
        "--document-id",
        help="Document ID required for delete and reindex.",
    )

    args = parser.parse_args()

    store = ChromaVectorStore()

    if args.action == "status":
        result = store.get_stats()

    elif args.action == "delete":
        if not args.document_id:
            parser.error("--document-id is required for delete.")

        result = store.delete_document(args.document_id)

    elif args.action == "reindex":
        if not args.document_id:
            parser.error("--document-id is required for reindex.")

        pipeline = ChromaIndexPipeline(store=store)

        manifest, chunks, vectors = pipeline.load_index_data()

        result = store.reindex_document(
            document_id=args.document_id,
            manifest_records=manifest,
            chunk_records=chunks,
            vectors=vectors,
        )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
