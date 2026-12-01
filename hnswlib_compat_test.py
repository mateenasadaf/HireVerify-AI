
import sys
import numpy as np
import hnswlib

mode = sys.argv[1] if len(sys.argv) > 1 else "synthetic"

print("NumPy:", np.__version__, flush=True)
print("Test mode:", mode, flush=True)

if mode == "synthetic":
    rng = np.random.default_rng(42)
    vectors = rng.random((99, 384), dtype=np.float32)

elif mode == "actual1":
    vectors = np.load("hnsw_test_vectors.npy")
    vectors = np.ascontiguousarray(vectors[:1], dtype=np.float32)

elif mode == "actual99":
    vectors = np.load("hnsw_test_vectors.npy")
    vectors = np.ascontiguousarray(vectors[:99], dtype=np.float32)

else:
    raise ValueError("Unknown test mode")

labels = np.arange(len(vectors), dtype=np.int64)

print("Vector shape:", vectors.shape, flush=True)

index = hnswlib.Index(space="cosine", dim=384)

index.init_index(
    max_elements=1000,
    ef_construction=100,
    M=16,
)

index.set_num_threads(1)

print("Starting HNSW insertion...", flush=True)

index.add_items(vectors, labels)

print("INSERTION SUCCESSFUL", flush=True)
print("Stored vectors:", index.get_current_count(), flush=True)
