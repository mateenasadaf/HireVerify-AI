
import sqlite3
from pathlib import Path

db_path = Path(
    "data/knowledge_base/chroma_db_backup/chroma.sqlite3"
)

if not db_path.exists():
    raise FileNotFoundError(f"SQLite database not found: {db_path}")

print("Checking:", db_path.resolve(), flush=True)

connection = sqlite3.connect(
    f"file:{db_path.resolve().as_posix()}?mode=ro",
    uri=True,
)

try:
    cursor = connection.cursor()

    print("\nSQLite integrity check:", flush=True)
    cursor.execute("PRAGMA integrity_check")
    print(cursor.fetchall(), flush=True)

    print("\nDatabase tables:", flush=True)
    cursor.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
        ORDER BY name
    """)

    tables = [row[0] for row in cursor.fetchall()]

    for table in tables:
        print("-", table)

    print("\nDatabase table row counts:", flush=True)

    for table in tables:
        safe_name = table.replace('"', '""')
        cursor.execute(f'SELECT COUNT(*) FROM "{safe_name}"')
        print(f"{table}: {cursor.fetchone()[0]}")

finally:
    connection.close()

print("\nSQLITE INTEGRITY TEST COMPLETED", flush=True)
