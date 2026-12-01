
"""Generate and validate qualification profiles for extracted candidates."""


import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Add project root so that backend imports work when running this script.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.qualification.candidate_profile_builder import (
    build_candidate_profile,
    validate_candidate_profile,
)

DOCUMENT_DIRECTORIES = {
    "resume": PROJECT_ROOT / "data/processed/extraction/resume",
    "transcript": PROJECT_ROOT / "data/processed/extraction/transcript",
    "certificate": PROJECT_ROOT / "data/processed/extraction/certificate",
}

OUTPUT_DIRECTORY = PROJECT_ROOT / "data/processed/qualification"
REPORT_PATH = PROJECT_ROOT / "reports/qualification_profile_batch_report.json"

FILENAME_PATTERN = re.compile(
    r"^(?P<candidate_id>CAND\d+)_(?P<document_type>resume|transcript|certificate)_structured\.json$",
    re.IGNORECASE,
)


def discover_candidate_files():
    candidates = {}

    for document_type, directory in DOCUMENT_DIRECTORIES.items():
        if not directory.exists():
            print(f"WARNING: Missing directory: {directory}")
            continue

        for path in directory.glob("*_structured.json"):
            match = FILENAME_PATTERN.match(path.name)
            if not match:
                continue

            candidate_id = match.group("candidate_id").upper()
            matched_type = match.group("document_type").lower()

            if matched_type == document_type:
                candidates.setdefault(candidate_id, {})[document_type] = path

    return dict(sorted(candidates.items()))


def load_document(path):
    with path.open("r", encoding="utf-8") as file:
        document = json.load(file)

    if not isinstance(document, dict):
        raise ValueError(f"Expected a JSON object: {path}")

    return document


def process_candidate(candidate_id, paths, overwrite=False):
    output_path = (
        OUTPUT_DIRECTORY / f"{candidate_id}_qualification_profile.json"
    )

    if output_path.exists() and not overwrite:
        return {
            "candidate_id": candidate_id,
            "status": "skipped",
            "reason": "Output already exists. Use --overwrite to regenerate.",
        }

    documents = {}
    missing_documents = []

    for document_type in DOCUMENT_DIRECTORIES:
        path = paths.get(document_type)

        if path is None:
            documents[document_type] = None
            missing_documents.append(document_type)
        else:
            documents[document_type] = load_document(path)

    profile = build_candidate_profile(
        resume_document=documents["resume"],
        transcript_document=documents["transcript"],
        certificate_document=documents["certificate"],
        expected_candidate_id=candidate_id,
    )

    errors = validate_candidate_profile(
        profile,
        expected_candidate_id=candidate_id,
    )

    mismatches = [
        warning for warning in profile.warnings
        if "Candidate ID mismatch" in warning
    ]
    errors.extend(mismatches)

    if errors:
        return {
            "candidate_id": candidate_id,
            "status": "failed",
            "errors": errors,
            "missing_documents": missing_documents,
        }

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(
            profile.model_dump(mode="json"),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return {
        "candidate_id": candidate_id,
        "status": "success",
        "output": str(output_path.relative_to(PROJECT_ROOT)),
        "missing_documents": missing_documents,
        "warning_count": len(profile.warnings),
        "record_counts": {
            "education": len(profile.education),
            "skills": len(profile.skills),
            "academic_scores": len(profile.academic_scores),
            "experience": len(profile.experience),
            "certifications": len(profile.certifications),
        },
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build candidate qualification profiles."
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--candidate-ids", nargs="*")
    args = parser.parse_args()

    candidates = discover_candidate_files()

    if args.candidate_ids:
        requested = {item.upper() for item in args.candidate_ids}
        candidates = {
            candidate_id: paths
            for candidate_id, paths in candidates.items()
            if candidate_id in requested
        }

    print(f"Discovered candidates: {len(candidates)}")

    if not candidates:
        print("No matching candidate extraction files found.")
        return

    results = []

    for candidate_id, paths in candidates.items():
        try:
            result = process_candidate(
                candidate_id,
                paths,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            result = {
                "candidate_id": candidate_id,
                "status": "failed",
                "errors": [f"{type(exc).__name__}: {exc}"],
            }

        results.append(result)
        print(f"{candidate_id}: {result['status'].upper()}")

    counts = Counter(item["status"] for item in results)
    successful = [
        item for item in results if item["status"] == "success"
    ]

    report = {
        "phase": "3.4",
        "task": "Candidate Qualification Profiling",
        "total_candidates_discovered": len(candidates),
        "successful": counts.get("success", 0),
        "failed": counts.get("failed", 0),
        "skipped": counts.get("skipped", 0),
        "profiles_with_warnings": sum(
            item.get("warning_count", 0) > 0 for item in successful
        ),
        "missing_document_counts": {
            document_type: sum(
                document_type in item.get("missing_documents", [])
                for item in results
            )
            for document_type in DOCUMENT_DIRECTORIES
        },
        "results": results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== BATCH SUMMARY ==========")
    print("Discovered:", report["total_candidates_discovered"])
    print("Successful:", report["successful"])
    print("Failed:", report["failed"])
    print("Skipped:", report["skipped"])
    print("Profiles with warnings:", report["profiles_with_warnings"])
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
