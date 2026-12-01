
from pathlib import Path
import zipfile

PROJECT_ROOT = Path.cwd()
OUTPUT_ZIP = PROJECT_ROOT / "HireVerify-AI-source.zip"

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    ".venv_hnsw_cpython",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "node_modules",
    ".next",
    "dist",
    "build",
    "coverage",
    ".coverage",
    "site-packages",
    "logs",
    "temp",
    "tmp",
}

EXCLUDED_FILES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    ".env.test",
    "llm_metrics.db",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".log",
}

EXCLUDED_PATH_PARTS = {
    "data/uploads",
    "data/processed",
    "data/raw",
    "data/interim",
    "data/extracted",
    "data/chunks",
    "data/vector_store",
    "data/embeddings",
    "models",
    "checkpoints",
}

def should_exclude(path: Path):
    relative = path.relative_to(PROJECT_ROOT)
    relative_str = relative.as_posix()

    if any(part in EXCLUDED_DIRS for part in relative.parts):
        return True

    if relative.name in EXCLUDED_FILES:
        return True

    if relative.suffix.lower() in EXCLUDED_SUFFIXES:
        return True

    if any(
        relative_str == excluded
        or relative_str.startswith(excluded + "/")
        for excluded in EXCLUDED_PATH_PARTS
    ):
        return True

    if relative.name.startswith(".env"):
        return True

    return False


def create_zip():
    files_added = 0

    with zipfile.ZipFile(
        OUTPUT_ZIP,
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as zipf:

        for path in PROJECT_ROOT.rglob("*"):

            if not path.is_file():
                continue

            if path == OUTPUT_ZIP:
                continue

            if should_exclude(path):
                continue

            relative_path = path.relative_to(PROJECT_ROOT)

            zipf.write(
                path,
                arcname=f"HireVerify-AI/{relative_path.as_posix()}"
            )

            files_added += 1

    print("\nZIP CREATED SUCCESSFULLY")
    print(f"Location: {OUTPUT_ZIP}")
    print(f"Files included: {files_added}")


if __name__ == "__main__":
    create_zip()
