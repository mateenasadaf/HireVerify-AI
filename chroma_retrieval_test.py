
from pathlib import Path

from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.chroma_store import ChromaVectorStore


# This is the temporary database containing all 1,070 records.
TEST_DB = Path(
    r"C:\Users\MATEEN~1\AppData\Local\Temp\hireverify_real_record_ekesdcli"
)

print("Starting ChromaDB retrieval validation...", flush=True)

# Load source data to obtain a known embedding and chunk ID.
pipeline = ChromaIndexPipeline(store=object())
manifest, chunks, vectors = pipeline.load_index_data()

print("Source records:", len(manifest), flush=True)

# Reopen the existing test database.
store = ChromaVectorStore(
    config=pipeline.config,
    persist_directory=TEST_DB,
)

# 1. Validate persistence and record count.
stats = store.get_stats()

print("\nCollection statistics:", stats, flush=True)

assert stats["total_chunks"] == 1070, (
    f"Expected 1070 records, found {stats['total_chunks']}"
)

print("PERSISTENCE CHECK PASSED", flush=True)

# 2. Retrieve a known record by its exact chunk ID.
expected_id = manifest[0]["chunk_id"]

stored = store.collection.get(
    ids=[expected_id],
    include=["documents", "metadatas"],
)

assert len(stored["ids"]) == 1
assert stored["ids"][0] == expected_id
assert stored["documents"][0].strip()

print("\nExact record retrieval:", stored["ids"][0], flush=True)
print("Stored text:", stored["documents"][0][:200], flush=True)
print("Stored metadata:", stored["metadatas"][0], flush=True)

print("EXACT RETRIEVAL CHECK PASSED", flush=True)

# 3. Perform semantic similarity search using a known embedding.
query_vector = vectors[0].tolist()

results = store.collection.query(
    query_embeddings=[query_vector],
    n_results=5,
    include=["documents", "metadatas", "distances"],
)

result_ids = results["ids"][0]
result_documents = results["documents"][0]
result_metadata = results["metadatas"][0]
result_distances = results["distances"][0]

assert len(result_ids) == 5
assert expected_id in result_ids
assert all(document.strip() for document in result_documents)
assert all(
    -1e-5 <= distance <= 2.0
    for distance in result_distances
)

print("\nTop 5 similarity search results:", flush=True)

for rank, (chunk_id, document, metadata, distance) in enumerate(
    zip(
        result_ids,
        result_documents,
        result_metadata,
        result_distances,
    ),
    start=1,
):
    print(f"\nRank: {rank}", flush=True)
    print(f"Chunk ID: {chunk_id}", flush=True)
    print(f"Distance: {distance:.6f}", flush=True)
    print(f"Document ID: {metadata.get('document_id')}", flush=True)
    print(f"Text: {document[:200]}", flush=True)

print("\nSEMANTIC RETRIEVAL CHECK PASSED", flush=True)

print("\nALL RETRIEVAL TESTS PASSED", flush=True)
