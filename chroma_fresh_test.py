
import tempfile
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings

print("Starting isolated ChromaDB test...", flush=True)

test_dir = Path(tempfile.mkdtemp(prefix="chroma_isolation_"))
print(f"Temporary database: {test_dir}", flush=True)

settings = Settings(
    chroma_api_impl="chromadb.api.segment.SegmentAPI",
    is_persistent=True,
    persist_directory=str(test_dir),
    anonymized_telemetry=False,
)

print("Creating ChromaDB client...", flush=True)
client = chromadb.Client(settings)

print("Creating collection...", flush=True)
collection = client.get_or_create_collection(
    name="isolation_test",
    metadata={"hnsw:space": "cosine"},
)

print("Preparing test vector...", flush=True)
vector = np.random.default_rng(42).normal(
    size=384
).astype(np.float32)

print("Attempting upsert...", flush=True)
collection.upsert(
    ids=["test-001"],
    documents=["This is an isolated ChromaDB test."],
    embeddings=[vector.tolist()],
    metadatas=[{"document_id": "test-doc-001"}],
)

print("UPSERT SUCCESSFUL", flush=True)
print("Collection count:", collection.count(), flush=True)

print("ISOLATED TEST PASSED", flush=True)
