
import inspect
from pathlib import Path

from chromadb.segment.impl.vector.local_persistent_hnsw import (
    PersistentLocalHnswSegment,
    PersistentData,
)

print("PERSISTENT HNSW SEGMENT")
print("Class:", PersistentLocalHnswSegment)
print("Source:", inspect.getsourcefile(PersistentLocalHnswSegment))
print("MRO:", PersistentLocalHnswSegment.__mro__)

print("\nMETADATA CONSTANTS")

for cls in PersistentLocalHnswSegment.__mro__:
    if "METADATA_FILE" in cls.__dict__:
        print(cls.__name__, "=", cls.__dict__["METADATA_FILE"])

print("\nPERSISTENT DATA CLASS")
print("Source:", inspect.getsourcefile(PersistentData))
print("Attributes:", [
    name for name in dir(PersistentData)
    if "file" in name.lower() or "metadata" in name.lower()
])

methods = [
    "_get_storage_folder",
    "_get_metadata_file",
    "_index_exists",
    "_init_index",
    "_persist",
]

for method_name in methods:
    method = getattr(PersistentLocalHnswSegment, method_name, None)

    print(f"\n{'=' * 60}")
    print("METHOD:", method_name)
    print("=" * 60)

    if method is None:
        print("NOT FOUND")
        continue

    try:
        print(inspect.getsource(method))
    except Exception as exc:
        print("SOURCE ERROR:", repr(exc))

print("\nACTUAL DATABASE DIRECTORY CONTENTS")

directory = Path("data/knowledge_base/chroma_db")

for path in sorted(directory.rglob("*")):
    if path.is_file():
        print(path.relative_to(directory), "|", path.stat().st_size)

print("\nMETADATA CHECK COMPLETED")
