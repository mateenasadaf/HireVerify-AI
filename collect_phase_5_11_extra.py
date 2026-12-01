
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ZIP_NAME = "phase_5_11_extra.zip"

INCLUDE_ROOT_FILES = [
    "README.md",
    "README.txt",
    "main.py",
    "app.py",
    "run.py",
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "docker-compose.yml",
    "Dockerfile",
]

SCAN_DIRS = [
    "backend",
    "frontend",
    "src",
]

EXCLUDED_DIRS = {
    ".git",
    ".venv",
    ".venv_hnsw_cpython",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "data",
    "uploads",
    "models",
    "chroma",
    "chromadb",
}

EXCLUDED_FILES = {
    ".env",
    ".env.local",
    ".env.production",
    "secrets.json",
    "credentials.json",
}

def excluded(path):
    if path.name in EXCLUDED_FILES:
        return True

    if path.suffix.lower() in {
        ".db", ".sqlite", ".sqlite3", ".pyc",
    }:
        return True

    if any(part in EXCLUDED_DIRS for part in path.parts):
        return True

    return False


files = set()

for name in INCLUDE_ROOT_FILES:
    path = ROOT / name
    if path.is_file() and not excluded(path):
        files.add(path)

# Collect files directly inside backend root
backend_root = ROOT / "backend"

if backend_root.exists():
    for path in backend_root.iterdir():
        if path.is_file() and not excluded(path):
            if path.suffix.lower() in {
                ".py", ".toml", ".yaml", ".yml",
                ".ini", ".cfg", ".md", ".txt", ".json",
            }:
                files.add(path)

# Scan relevant backend and frontend source
for directory in SCAN_DIRS:
    base = ROOT / directory

    if not base.exists():
        continue

    for path in base.rglob("*"):
        if not path.is_file() or excluded(path):
            continue

        if path.suffix.lower() in {
            ".py", ".toml", ".yaml", ".yml",
            ".ini", ".cfg", ".md", ".txt", ".json",
            ".js", ".ts", ".tsx", ".jsx",
        }:
            files.add(path)

files = sorted(files)

zip_path = ROOT / ZIP_NAME

with zipfile.ZipFile(
    zip_path,
    "w",
    compression=zipfile.ZIP_DEFLATED,
) as archive:

    for path in files:
        archive.write(path, path.relative_to(ROOT))

print("=" * 60)
print("PHASE 5.11 SUPPLEMENTAL COLLECTION")
print("=" * 60)

for path in files:
    print(path.relative_to(ROOT))

print("=" * 60)
print("Total files:", len(files))
print("ZIP created:", zip_path)
print("=" * 60)
