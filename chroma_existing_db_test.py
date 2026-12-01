
from backend.app.rag.chroma_store import ChromaVectorStore

print("Opening existing ChromaDB...", flush=True)

store = ChromaVectorStore()

print("Reading collection statistics...", flush=True)

stats = store.get_stats()

print("Existing database statistics:")
print(stats)

print("EXISTING DATABASE READ TEST PASSED", flush=True)
