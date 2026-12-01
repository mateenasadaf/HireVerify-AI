
import numpy as np
import hnswlib

from backend.app.rag.chroma_pipeline import ChromaIndexPipeline
from backend.app.rag.embedding_config import EmbeddingConfig


print("NumPy:", np.__version__, flush=True)
print("Loading actual HireVerify embeddings...", flush=True)

pipeline = ChromaIndexPipeline(
    config=EmbeddingConfig()
)

_, _, vectors = pipeline.load_index_data()

vectors = np.asarray(vectors[:100], dtype=np.float32)
labels = np.arange(100, dtype=np.int64)

print("Vectors:", vectors.shape, flush=True)
print("Dtype:", vectors.dtype, flush=True)

# TEST A: Add all 100 vectors in one native HNSW operation.
print("\nTEST A: ADD 100 VECTORS IN ONE CALL", flush=True)

index_a = hnswlib.Index(
    space="cosine",
    dim=384,
)

index_a.init_index(
    max_elements=1000,
    ef_construction=100,
    M=16,
)

index_a.set_num_threads(1)

index_a.add_items(
    vectors,
    labels,
)

print("TEST A PASSED", flush=True)
print("Element count:", index_a.get_current_count(), flush=True)

# TEST B: Add 99, then add the 100th separately.
print("\nTEST B: ADD 99 + 1 VECTORS", flush=True)

index_b = hnswlib.Index(
    space="cosine",
    dim=384,
)

index_b.init_index(
    max_elements=1000,
    ef_construction=100,
    M=16,
)

index_b.set_num_threads(1)

index_b.add_items(
    vectors[:99],
    labels[:99],
)

print("First 99 passed", flush=True)

index_b.add_items(
    vectors[99:100],
    labels[99:100],
)

print("TEST B PASSED", flush=True)
print("Element count:", index_b.get_current_count(), flush=True)

print("\nALL NATIVE HNSW TESTS PASSED", flush=True)
