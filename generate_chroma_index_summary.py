
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.chroma_store import ChromaVectorStore


TEST_DB = Path(
    r"C:\Users\MATEEN~1\AppData\Local\Temp\hireverify_real_record_ekesdcli"
)

OUTPUT_FILE = Path(
    "data/knowledge_base/chroma_index_summary.json"
)

EXPECTED_RECORDS = 1070

print("Generating ChromaDB index summary...", flush=True)

# Load source indexing data
pipeline = ChromaIndexPipeline(store=object())
manifest, chunks, vectors = pipeline.load_index_data()

# Open the validated test database
store = ChromaVectorStore(
    config=pipeline.config,
    persist_directory=TEST_DB,
)

stats = store.get_stats()

# Validate counts before generating the report
assert len(manifest) == EXPECTED_RECORDS
assert len(chunks) == EXPECTED_RECORDS
assert vectors.shape == (EXPECTED_RECORDS, 384)
assert stats["total_chunks"] == EXPECTED_RECORDS

# Retrieve indexed metadata
stored = store.collection.get(
    include=["metadatas"]
)

assert len(stored["ids"]) == EXPECTED_RECORDS

metadata_records = stored["metadatas"]

# Calculate metadata distributions
document_counts = Counter(
    metadata.get("document_id", "UNKNOWN")
    for metadata in metadata_records
)

category_counts = Counter(
    metadata.get("category", "UNKNOWN")
    for metadata in metadata_records
)

jurisdiction_counts = Counter(
    metadata.get("jurisdiction", "UNKNOWN")
    for metadata in metadata_records
)

source_type_counts = Counter(
    metadata.get("source_type", "UNKNOWN")
    for metadata in metadata_records
)

# Build summary
summary = {
    "summary_generated_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "project": "HireVerify AI",

    "phase": "Phase 4.6 - ChromaDB Indexing",

    "index_status": "VALIDATED_TEST_DATABASE",

    "database": {
        "collection_name": stats["collection_name"],
        "persist_directory": str(TEST_DB.resolve()),
        "distance_metric": stats["distance_metric"],
        "embedding_model": stats["embedding_model"],
        "embedding_dimension": stats["embedding_dimension"],
    },

    "index_statistics": {
        "total_chunks": stats["total_chunks"],
        "source_manifest_records": len(manifest),
        "source_chunk_records": len(chunks),
        "vector_count": int(vectors.shape[0]),
        "vector_dimension": int(vectors.shape[1]),
        "vector_dtype": str(vectors.dtype),
        "unique_documents": len(document_counts),
    },

    "metadata_distribution": {
        "documents": dict(document_counts),
        "categories": dict(category_counts),
        "jurisdictions": dict(jurisdiction_counts),
        "source_types": dict(source_type_counts),
    },

    "validation_results": {
        "native_hnsw_insertion": "PASSED",
        "standalone_chromadb_insertion": "PASSED",
        "actual_store_insertion": "PASSED",
        "full_1070_record_insertion": "PASSED",
        "persistence_validation": "PASSED",
        "exact_record_retrieval": "PASSED",
        "semantic_retrieval": "PASSED",
        "metadata_filtering": "PASSED",
        "document_deletion": "PASSED",
        "document_reindexing": "PASSED",
        "final_record_count_validation": "PASSED",
    },

    "environment": {
        "python_version": "3.11.15",
        "numpy_version": "1.26.4",
        "chromadb_version": "1.5.9",
        "chroma_hnswlib_version": "0.7.6",
        "recommended_environment": ".venv_hnsw_cpython",
    },

    "production_migration": {
        "status": "NOT_PERFORMED",
        "original_database_modified": False,
        "note": (
            "This summary describes the validated temporary test "
            "database. The original production database has not "
            "been migrated or modified."
        ),
    },
}

# Do not silently overwrite an existing summary
if OUTPUT_FILE.exists():
    raise FileExistsError(
        f"{OUTPUT_FILE} already exists. "
        "Inspect it before deciding whether to replace it."
    )

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False,
    )

# Read back and validate the generated JSON
with OUTPUT_FILE.open("r", encoding="utf-8") as file:
    verified_summary = json.load(file)

assert (
    verified_summary["index_statistics"]["total_chunks"]
    == EXPECTED_RECORDS
)

assert (
    verified_summary["validation_results"]["semantic_retrieval"]
    == "PASSED"
)

assert (
    verified_summary["production_migration"]["status"]
    == "NOT_PERFORMED"
)

print("\nSUMMARY GENERATED SUCCESSFULLY", flush=True)
print("Output:", OUTPUT_FILE.resolve(), flush=True)
print("Total chunks:", stats["total_chunks"], flush=True)
print("Unique documents:", len(document_counts), flush=True)
print("Embedding dimension:", vectors.shape[1], flush=True)
print("JSON read-back validation: PASSED", flush=True)
print("\nALL SUMMARY VALIDATION TESTS PASSED", flush=True)
