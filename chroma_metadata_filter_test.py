
from pathlib import Path

from backend.app.rag.chroma_store import ChromaVectorStore
from backend.app.rag.embedding_config import EmbeddingConfig

TEST_DB = Path(
    r"C:\Users\MATEEN~1\AppData\Local\Temp\hireverify_real_record_ekesdcli"
)

print("Starting metadata filtering validation...", flush=True)

store = ChromaVectorStore(
    config=EmbeddingConfig(),
    persist_directory=TEST_DB,
)

collection = store.collection

# Test 1: Filter by document_id
result = collection.get(
    where={"document_id": "HV-REC-001"},
    include=["metadatas"],
)

assert len(result["ids"]) > 0
assert all(
    metadata["document_id"] == "HV-REC-001"
    for metadata in result["metadatas"]
)

print(
    "DOCUMENT ID FILTER PASSED:",
    len(result["ids"]),
    "records",
    flush=True,
)

# Test 2: Filter by category
result = collection.get(
    where={"category": "Recruitment and HR"},
    include=["metadatas"],
)

assert len(result["ids"]) > 0
assert all(
    metadata["category"] == "Recruitment and HR"
    for metadata in result["metadatas"]
)

print(
    "CATEGORY FILTER PASSED:",
    len(result["ids"]),
    "records",
    flush=True,
)

# Test 3: Filter by jurisdiction
result = collection.get(
    where={"jurisdiction": "India"},
    include=["metadatas"],
)

assert len(result["ids"]) > 0
assert all(
    metadata["jurisdiction"] == "India"
    for metadata in result["metadatas"]
)

print(
    "JURISDICTION FILTER PASSED:",
    len(result["ids"]),
    "records",
    flush=True,
)

# Test 4: Combined metadata filters
result = collection.get(
    where={
        "$and": [
            {"document_id": "HV-REC-001"},
            {"jurisdiction": "India"},
        ]
    },
    include=["metadatas"],
)

assert len(result["ids"]) > 0
assert all(
    metadata["document_id"] == "HV-REC-001"
    and metadata["jurisdiction"] == "India"
    for metadata in result["metadatas"]
)

print(
    "COMBINED METADATA FILTER PASSED:",
    len(result["ids"]),
    "records",
    flush=True,
)

print("\nALL METADATA FILTER TESTS PASSED", flush=True)
