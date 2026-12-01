
import sqlite3
from pathlib import Path

db_dir = Path("data/knowledge_base/chroma_db_backup")
db_path = db_dir / "chroma.sqlite3"

print("DATABASE FILES", flush=True)

for path in sorted(db_dir.rglob("*")):
    if path.is_file():
        print(
            f"{path.relative_to(db_dir)} | {path.stat().st_size:,} bytes",
            flush=True,
        )

print("\nSEGMENT METADATA", flush=True)

connection = sqlite3.connect(
    f"file:{db_path.resolve().as_posix()}?mode=ro",
    uri=True,
)

try:
    cursor = connection.cursor()

    cursor.execute("PRAGMA table_info(segments)")
    print("Segments schema:", cursor.fetchall(), flush=True)

    cursor.execute("""
        SELECT id, type, scope, collection
        FROM segments
    """)

    for row in cursor.fetchall():
        print(row, flush=True)

    print("\nCOLLECTION RECORDS", flush=True)

    cursor.execute("""
        SELECT id, name, dimension, database_id
        FROM collections
    """)

    for row in cursor.fetchall():
        print(row, flush=True)

finally:
    connection.close()

print("\nSEGMENT INSPECTION COMPLETED", flush=True)
