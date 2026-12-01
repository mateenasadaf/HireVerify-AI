
import inspect
import chromadb

from backend.app.rag.chroma_store import ChromaVectorStore

print("ChromaDB version:", chromadb.__version__)

print(
    "Loaded file:",
    inspect.getfile(ChromaVectorStore),
)

store = ChromaVectorStore()

print(
    "Client type:",
    type(store.client),
)

print(
    "Internal server type:",
    type(store.client._server),
)

print(
    "Internal server module:",
    type(store.client._server).__module__,
)

print("Backend inspection completed.")
