
from pathlib import Path

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.embedding_config import EmbeddingConfig


TEST_DIR = Path(
    "data/knowledge_base/chroma_batch_threshold_test"
)

# Never overwrite an earlier diagnostic database.
if TEST_DIR.exists():
    raise RuntimeError(
        f"Test directory already exists: {TEST_DIR}. "
        "Choose a new directory name before running."
    )

print("Loading actual HireVerify indexing data...", flush=True)

config = EmbeddingConfig()

store = ChromaVectorStore(
    config=config,
    persist_directory=TEST_DIR,
)

pipeline = ChromaIndexPipeline(
    config=config,
    store=store,
)

manifest, chunks, vectors = pipeline.load_index_data()

print("Total records:", len(manifest), flush=True)
print("Vector shape:", vectors.shape, flush=True)
print("Collection metadata:", store.collection.metadata, flush=True)
print("Initial collection count:", store.collection.count(), flush=True)

# Stage 1: Insert 99 records.
print("\nSTAGE 1: INSERTING FIRST 99 RECORDS", flush=True)

written = store.upsert_records(
    manifest_records=manifest[:99],
    chunk_records=chunks[:99],
    vectors=vectors[:99],
    batch_size=99,
)

print("Written:", written, flush=True)
print("Collection count:", store.collection.count(), flush=True)

# Stage 2: Insert the 100th record separately.
print("\nSTAGE 2: INSERTING THE 100TH RECORD", flush=True)
print("This tests the HNSW batch threshold.", flush=True)

written = store.upsert_records(
    manifest_records=manifest[99:100],
    chunk_records=chunks[99:100],
    vectors=vectors[99:100],
    batch_size=1,
)

print("Written:", written, flush=True)
print("Final collection count:", store.collection.count(), flush=True)

print("\nBATCH THRESHOLD TEST COMPLETED", flush=True)
