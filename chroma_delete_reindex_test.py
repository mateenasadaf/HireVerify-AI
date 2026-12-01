
import shutil
import tempfile
from pathlib import Path

from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.chroma_store import ChromaVectorStore


SOURCE_DB = Path(
    r"C:\Users\MATEEN~1\AppData\Local\Temp\hireverify_real_record_ekesdcli"
)

TARGET_DOCUMENT_ID = "HV-REC-001"
EXPECTED_TOTAL_CHUNKS = 1070


print("Starting delete and reindex validation...", flush=True)

# --------------------------------------------------
# 1. Load the original indexing data
# --------------------------------------------------

pipeline = ChromaIndexPipeline(store=object())
manifest, chunks, vectors = pipeline.load_index_data()

print("Source manifest records:", len(manifest), flush=True)
print("Source chunk records:", len(chunks), flush=True)
print("Source vectors:", vectors.shape, flush=True)

assert len(manifest) == len(chunks) == vectors.shape[0]

# Identify the target document's expected chunk IDs.
expected_ids = {
    record["chunk_id"]
    for record in manifest
    if record.get("document_id") == TARGET_DOCUMENT_ID
}

assert expected_ids, f"No source chunks found for {TARGET_DOCUMENT_ID}"

print(
    f"Expected chunks for {TARGET_DOCUMENT_ID}:",
    len(expected_ids),
    flush=True,
)

# --------------------------------------------------
# 2. Create an isolated database copy
# --------------------------------------------------

assert SOURCE_DB.exists(), f"Source database not found: {SOURCE_DB}"

test_parent = Path(
    tempfile.mkdtemp(prefix="hireverify_delete_reindex_")
)

WORK_DB = test_parent / "chroma_db"

shutil.copytree(SOURCE_DB, WORK_DB)

print("\nIsolated database copy:", WORK_DB, flush=True)

# All destructive operations below affect only WORK_DB.

store = ChromaVectorStore(
    config=pipeline.config,
    persist_directory=WORK_DB,
)

collection = store.collection

initial_count = store.get_stats()["total_chunks"]

assert initial_count == EXPECTED_TOTAL_CHUNKS

print("Initial database count:", initial_count, flush=True)

# --------------------------------------------------
# 3. Test document deletion
# --------------------------------------------------

print("\nTesting document deletion...", flush=True)

delete_result = store.delete_document(TARGET_DOCUMENT_ID)

print("Delete result:", delete_result, flush=True)

remaining = collection.get(
    where={"document_id": TARGET_DOCUMENT_ID},
    include=["metadatas"],
)

assert len(remaining["ids"]) == 0, (
    "Document chunks still exist after deletion"
)

after_delete_count = store.get_stats()["total_chunks"]

assert after_delete_count == initial_count - len(expected_ids)

print("DOCUMENT DELETION PASSED", flush=True)
print("Chunks after deletion:", after_delete_count, flush=True)

# --------------------------------------------------
# 4. Test document reindexing
# --------------------------------------------------

print("\nTesting document reindexing...", flush=True)

reindex_result = store.reindex_document(
    document_id=TARGET_DOCUMENT_ID,
    manifest_records=manifest,
    chunk_records=chunks,
    vectors=vectors,
)

print("Reindex result:", reindex_result, flush=True)

restored = collection.get(
    where={"document_id": TARGET_DOCUMENT_ID},
    include=["metadatas"],
)

restored_ids = set(restored["ids"])

assert restored_ids == expected_ids, (
    f"Reindexed IDs do not match source IDs. "
    f"Expected {len(expected_ids)}, got {len(restored_ids)}"
)

print("DOCUMENT REINDEXING PASSED", flush=True)
print("Restored chunks:", len(restored_ids), flush=True)

# --------------------------------------------------
# 5. Verify final database integrity
# --------------------------------------------------

final_count = store.get_stats()["total_chunks"]

assert final_count == EXPECTED_TOTAL_CHUNKS, (
    f"Expected {EXPECTED_TOTAL_CHUNKS} chunks, found {final_count}"
)

assert final_count == initial_count

print("\nInitial count:", initial_count, flush=True)
print("Final count:", final_count, flush=True)

print("\nDELETE TEST PASSED", flush=True)
print("REINDEX TEST PASSED", flush=True)
print("FINAL COUNT VALIDATION PASSED", flush=True)
print("\nALL DELETE AND REINDEX TESTS PASSED", flush=True)
print("Original test database was not modified.", flush=True)
