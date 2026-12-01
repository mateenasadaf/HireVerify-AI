
import tempfile
from pathlib import Path

from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.chroma_store import ChromaVectorStore

print("Loading actual HireVerify AI indexing data...", flush=True)

# Load the real data without opening the existing ChromaDB store.
pipeline = ChromaIndexPipeline(store=object())
manifest, chunks, vectors = pipeline.load_index_data()

print("Total records:", len(manifest), flush=True)
print("Testing chunk:", manifest[0]["chunk_id"], flush=True)
print("Vector shape:", vectors[0].shape, flush=True)

# Create a completely separate temporary database.
test_dir = Path(tempfile.mkdtemp(prefix="hireverify_real_record_"))

print("Temporary database:", test_dir, flush=True)

test_store = ChromaVectorStore(
    config=pipeline.config,
    persist_directory=test_dir,
)

print("Attempting to insert the actual first record...", flush=True)

written = test_store.upsert_records(
    manifest_records=manifest,
    chunk_records=chunks,
    vectors=vectors,
    batch_size=1,
)

print("Records written:", written, flush=True)
print("Collection statistics:", test_store.get_stats(), flush=True)

assert written == 1070
assert test_store.get_stats()["total_chunks"] == 1070

print("ACTUAL RECORD TEST PASSED", flush=True)
