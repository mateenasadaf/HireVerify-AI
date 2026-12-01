import chromadb
import tempfile

print("ChromaDB version:", chromadb.__version__)

with tempfile.TemporaryDirectory() as temp_dir:
    client = chromadb.PersistentClient(path=temp_dir)

    collection = client.create_collection(name="smoke_test")

    print("Collection created.")

    collection.upsert(
        ids=["test-1"],
        documents=["This is a test document."],
        embeddings=[[1.0, 0.0, 0.0]],
        metadatas=[{"source": "test"}]
    )

    print("UPSERT SUCCESSFUL")
    print("Stored records:", collection.count())
