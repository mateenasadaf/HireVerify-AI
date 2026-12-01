
from pathlib import Path
import importlib.metadata
import hashlib

directories = {
    "ORIGINAL": Path("data/knowledge_base/chroma_db"),
    "BACKUP": Path("data/knowledge_base/chroma_db_backup"),
    "DIAGNOSTIC": Path("data/knowledge_base/chroma_db_diagnostic"),
}

print("PACKAGE VERSIONS")
for package in ["chromadb", "chroma-hnswlib", "numpy"]:
    try:
        print(f"{package}: {importlib.metadata.version(package)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")

for label, directory in directories.items():
    print(f"\n{'=' * 60}")
    print(label, "-", directory)
    print("=" * 60)

    if not directory.exists():
        print("DIRECTORY DOES NOT EXIST")
        continue

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue

        relative = path.relative_to(directory)
        size = path.stat().st_size

        print(f"{relative} | {size:,} bytes")

        if path.name in {
            "header.bin",
            "index_metadata.pickle",
            "chroma.sqlite3-journal",
        }:
            data = path.read_bytes()
            print("  SHA256:", hashlib.sha256(data).hexdigest())
            print("  First 32 bytes:", data[:32].hex())

print("\nCOMPARISON COMPLETED")
