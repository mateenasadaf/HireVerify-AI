
import tempfile
import numpy as np
import chromadb

print("ChromaDB:", chromadb.__version__, flush=True)
print("NumPy:", np.__version__, flush=True)

# Load actual HireVerify embeddings
vectors = np.load("hnsw_test_vectors.npy")
vectors = np.asarray(vectors, dtype=np.float32)

print("Vectors:", vectors.shape, flush=True)

# Create a completely separate temporary database
test_path = tempfile.mkdtemp(prefix="hireverify_chroma_cpython_")
print("Temporary DB:", test_path, flush=True)

client = chromadb.PersistentClient(path=test_path)

collection = client.create_collection(
    name="hnsw_cpython_test",
    metadata={"hnsw:space": "cosine"},
)

# Insert the first 99 records
print("\nTEST 1: INSERT FIRST 99 RECORDS", flush=True)

collection.upsert(
    ids=[f"test-{i}" for i in range(99)],
    documents=[f"Test document {i}" for i in range(99)],
    embeddings=vectors[:99].tolist(),
    metadatas=[{"record": i} for i in range(99)],
)

print("First 99 inserted successfully.", flush=True)
print("Count:", collection.count(), flush=True)

# Insert the 100th record separately
print("\nTEST 2: INSERT THE 100TH RECORD", flush=True)

collection.upsert(
    ids=["test-99"],
    documents=["Test document 99"],
    embeddings=vectors[99:100].tolist(),
    metadatas=[{"record": 99}],
)

print("100th record inserted successfully.", flush=True)
print("Final count:", collection.count(), flush=True)

assert collection.count() == 100

print("\nCHROMADB TEST PASSED", flush=True)
