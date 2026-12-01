
from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.chroma_store import ChromaVectorStore

print("Loading actual indexing data...", flush=True)

pipeline = ChromaIndexPipeline(store=object())
manifest, chunks, vectors = pipeline.load_index_data()

print("Total records:", len(manifest), flush=True)

print("Opening existing ChromaDB...", flush=True)
store = ChromaVectorStore()

before = store.get_stats()["total_chunks"]
print("Chunks before test:", before, flush=True)

print("Testing one actual record...", flush=True)

written = store.upsert_records(
    manifest_records=manifest[:1],
    chunk_records=chunks[:1],
    vectors=vectors[:1],
    batch_size=1,
)

after = store.get_stats()["total_chunks"]

print("Records written:", written, flush=True)
print("Chunks after test:", after, flush=True)

assert written == 1
assert after == before + 1

print("EXISTING DATABASE WRITE TEST PASSED", flush=True)
