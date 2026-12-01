
from pathlib import Path
import zipfile

PROJECT_ROOT = Path.cwd()
OUTPUT_ZIP = PROJECT_ROOT / "HireVerify-AI-debug.zip"

# Directories containing the backend workflow and related code
INCLUDE_DIRS = [
    "backend/app",
    "backend/tests",
]

# Important root-level project files
INCLUDE_ROOT_FILES = [
    "README.md",
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "setup.py",
    "tox.ini",
    ".gitignore",
]

# Exclude caches, environments and generated files
EXCLUDED_DIRS = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "venv",
    "env",
    ".venv_hnsw_cpython",
    "node_modules",
    ".next",
    "dist",
    "build",
    "site-packages",
    "coverage",
}

EXCLUDED_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".pyd",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".log",
    ".zip",
}

EXCLUDED_NAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    ".env.test",
    "llm_metrics.db",
}

# Sensitive or generated data directories
EXCLUDED_PATHS = {
    "data",
    "models",
    "checkpoints",
    "logs",
    "uploads",
    "processed",
    "raw",
    "interim",
    "vector_store",
    "embeddings",
    "chunks",
}

def should_exclude(path: Path):
    relative = path.relative_to(PROJECT_ROOT)
    parts = relative.parts

    # Exclude environment/cache directories
    if any(part in EXCLUDED_DIRS for part in parts):
        return True

    # Exclude sensitive files
    if path.name in EXCLUDED_NAMES:
        return True

    if path.name.startswith(".env"):
        return True

    # Exclude generated binaries, databases and logs
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True

    # Exclude generated data and model directories
    if any(part in EXCLUDED_PATHS for part in parts):
        return True

    return False


def collect_files():
    files = set()

    # Collect files from the backend application
    for directory in INCLUDE_DIRS:

        directory_path = PROJECT_ROOT / directory

        if not directory_path.exists():
            print(f"WARNING: Directory not found: {directory}")
            continue

        for path in directory_path.rglob("*"):

            if not path.is_file():
                continue

            if should_exclude(path):
                continue

            files.add(path)

    # Include important root-level files
    for filename in INCLUDE_ROOT_FILES:

        path = PROJECT_ROOT / filename

        if path.exists() and path.is_file():
            if not should_exclude(path):
                files.add(path)

    # Include backend-level configuration files
    backend_path = PROJECT_ROOT / "backend"

    if backend_path.exists():

        for path in backend_path.iterdir():

            if not path.is_file():
                continue

            if path.suffix.lower() in {
                ".toml",
                ".yaml",
                ".yml",
                ".ini",
                ".md",
                ".txt",
            }:

                if not should_exclude(path):
                    files.add(path)

    return sorted(files)


def create_zip():

    files = collect_files()
    files_added = 0

    with zipfile.ZipFile(
        OUTPUT_ZIP,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6
    ) as zipf:

        for path in files:

            if path == OUTPUT_ZIP:
                continue

            relative_path = path.relative_to(PROJECT_ROOT)

            zipf.write(
                path,
                arcname=f"HireVerify-AI/{relative_path.as_posix()}"
            )

            files_added += 1

    print("\n" + "=" * 50)
    print("DEBUG ZIP CREATED SUCCESSFULLY")
    print("=" * 50)
    print(f"Location: {OUTPUT_ZIP}")
    print(f"Files included: {files_added}")
    print(f"ZIP size: {OUTPUT_ZIP.stat().st_size / (1024 * 1024):.2f} MB")
    print("=" * 50)


if __name__ == "__main__":
    create_zip()
