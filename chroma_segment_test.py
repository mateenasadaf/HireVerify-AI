import chromadb
import tempfile
from chromadb.config import Settings

print("ChromaDB version:", chromadb.__version__)

settings = Settings(
    anonymized_telemetry=False,
    chroma_api_impl="chromadb.api.segment.SegmentAPI",
)

with tempfile.TemporaryDirectory() as temp_dir:
    settings.is_persistent = True
    settings.persist_directory = temp_dir

    client = chromadb.Client(settings)

    collection = client.create_collection(name="segment_test")

    print("Collection created using SegmentAPI.")

    collection.upsert(
        ids=["test-1"],
        documents=["This is a test document."],
        embeddings=[[1.0, 0.0, 0.0]],
        metadatas=[{"source": "test"}],
    )

    print("UPSERT SUCCESSFUL")
    print("Stored records:", collection.count())

