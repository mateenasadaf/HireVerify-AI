
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ZIP_NAME = "phase_5_11_review.zip"

# Exact core files
EXACT_FILES = [
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    ".gitignore",

    # Core workflow
    "backend/app/agents/workflow_graph.py",
    "backend/app/agents/state.py",
    "backend/app/agents/state_updates.py",
    "backend/app/agents/human_review.py",
    "backend/app/agents/workflow_finalizer.py",

    # Agent implementations
    "backend/app/agents/document_extraction_agent.py",
    "backend/app/agents/qualification_analysis_agent.py",
    "backend/app/agents/document_verification_agent.py",
    "backend/app/agents/policy_research_agent.py",
    "backend/app/agents/report_generation_agent.py",
]

# Relevant directories to scan
DIRECTORIES = [
    "backend/app/agents",
    "backend/app/api",
    "backend/app/routes",
    "backend/app/services",
    "backend/app/orchestration",
    "backend/app",
    "backend/tests",
]

# Relevant file patterns
PATTERNS = [
    "*.py",
    "*.toml",
    "*.yaml",
    "*.yml",
    "*.ini",
    "*.cfg",
    "*.md",
    "*.txt",
    "*.json",
    "*.sql",
]

# Sensitive/unnecessary directories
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

# Sensitive/unnecessary files
EXCLUDED_FILES = {
    ".env",
    ".env.local",
    ".env.production",
    "secrets.json",
    "credentials.json",
}

def is_excluded(path: Path):
    if path.name in EXCLUDED_FILES:
        return True

    if path.name.endswith(".db") or path.name.endswith(".sqlite"):
        return True

    if path.name.endswith(".sqlite3"):
        return True

    if path.name.endswith(".pyc"):
        return True

    if any(part in EXCLUDED_DIRS for part in path.parts):
        return True

    return False


files = set()

# Collect exact files
for relative_path in EXACT_FILES:
    path = ROOT / relative_path

    if path.is_file() and not is_excluded(path):
        files.add(path)

# Collect relevant Python/config/docs files
for directory in DIRECTORIES:
    base = ROOT / directory

    if not base.exists():
        continue

    for pattern in PATTERNS:
        for path in base.rglob(pattern):

            if not path.is_file():
                continue

            if is_excluded(path):
                continue

            # Keep test files and workflow-related modules.
            if directory == "backend/tests":
                files.add(path)
            elif directory == "backend/app":
                files.add(path)
            else:
                files.add(path)

# Deduplicate and sort
files = sorted(files)

zip_path = ROOT / ZIP_NAME

with zipfile.ZipFile(
    zip_path,
    "w",
    compression=zipfile.ZIP_DEFLATED,
) as archive:

    for file in files:
        relative = file.relative_to(ROOT)
        archive.write(file, relative)

print("=" * 60)
print("PHASE 5.11 FILE COLLECTION")
print("=" * 60)

for file in files:
    print(file.relative_to(ROOT))

print("=" * 60)
print(f"Total files collected: {len(files)}")
print(f"ZIP created: {zip_path}")
print("=" * 60)
