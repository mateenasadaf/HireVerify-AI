
import copy
import shutil
from pathlib import Path

from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.chroma_store import ChromaVectorStore

backup_dir = Path("data/knowledge_base/chroma_db_backup")
test_dir = Path("data/knowledge_base/chroma_db_diagnostic")

if not backup_dir.exists():
    raise FileNotFoundError("Database backup not found.")

if test_dir.exists():
    raise FileExistsError(
        "Diagnostic database already exists. Do not overwrite it."
    )

print("Creating diagnostic copy...", flush=True)
shutil.copytree(backup_dir, test_dir)

print("Loading actual indexing data...", flush=True)
pipeline = ChromaIndexPipeline(store=object())
manifest, chunks, vectors = pipeline.load_index_data()

store = ChromaVectorStore(
    config=pipeline.config,
    persist_directory=test_dir,
)

original_id = manifest[0]["chunk_id"]

existing = store.collection.get(
    ids=[original_id],
    include=["metadatas"],
)

print("Original ID:", original_id, flush=True)
print("Original ID exists:", bool(existing["ids"]), flush=True)
print("Chunks before test:", store.get_stats()["total_chunks"], flush=True)

# Create a diagnostic record with a new, unique ID.
test_manifest = copy.deepcopy(manifest[0])
test_chunk = copy.deepcopy(chunks[0])

new_id = "DIAGNOSTIC-NEW-ID-00001"

test_manifest["chunk_id"] = new_id
test_chunk["chunk_id"] = new_id

print("Testing insertion with a new ID...", flush=True)

written = store.upsert_records(
    manifest_records=[test_manifest],
    chunk_records=[test_chunk],
    vectors=vectors[:1],
    batch_size=1,
)

print("Records written:", written, flush=True)
print("Chunks after test:", store.get_stats()["total_chunks"], flush=True)
print("NEW ID INSERT TEST PASSED", flush=True)
