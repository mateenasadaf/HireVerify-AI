import json
from pathlib import Path

from backend.app.agents.qualification_analysis_agent import qualification_analysis_agent
from backend.app.extraction.schemas import SCHEMA_BY_TYPE

ROOT = Path.cwd()
CID, JID = "CAND0001", "JOB001"
TYPES = ("resume", "transcript", "certificate")


def read_json(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def plain(value):
    if hasattr(value, "model_dump"):
        return plain(value.model_dump(mode="json"))
    if hasattr(value, "value"):
        return plain(value.value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value if isinstance(value, (str, int, float, bool)) or value is None else str(value)


def field(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def main():
    if not (ROOT / "backend").is_dir() or not (ROOT / "data").is_dir():
        raise RuntimeError("Run from the HireVerify-AI project root.")

    docs, extractions = [], {}
    print("PHASE 5.4 REAL-DATA TEST | CAND0001 + JOB001")

    for doc_type in TYPES:
        ingestion = read_json(
            ROOT / "data/processed/ingestion" / doc_type / f"{CID}_{doc_type}.json"
        )
        structured = read_json(
            ROOT / "data/processed/extraction" / doc_type /
            f"{CID}_{doc_type}_structured.json"
        )

        if ingestion.get("candidate_id") != CID or ingestion.get("document_type") != doc_type:
            raise ValueError(f"Ingestion identity/type mismatch: {doc_type}")
        metadata, data = structured.get("metadata", {}), structured.get("data")
        if metadata.get("candidate_id") != CID or metadata.get("document_type") != doc_type:
            raise ValueError(f"Structured extraction identity/type mismatch: {doc_type}")
        if not isinstance(data, dict):
            raise ValueError(f"Missing structured data object: {doc_type}")

        # Revalidate persisted extraction with the same Pydantic schema as Phase 5.3.
        validated = SCHEMA_BY_TYPE[doc_type].model_validate(data)

        # Phase 5.3's _document_id() falls back to file_name.
        document_id = ingestion.get("document_id") or ingestion.get("file_name") or ingestion.get("file_path")
        if not document_id:
            raise ValueError(f"No document identifier: {doc_type}")

        docs.append({
            "document_id": str(document_id),
            "candidate_id": CID,
            "file_name": ingestion.get("file_name"),
            "file_path": ingestion.get("file_path"),
            "document_type": doc_type,
            "status": "extracted",
            "page_count": ingestion.get("page_count"),
            "metadata": ingestion.get("metadata", {}),
        })
        extractions[str(document_id)] = validated
        print(f"[OK] {doc_type}: validated; document_id={document_id}")

    job = read_json(ROOT / "data/processed/ingestion/job_descriptions" / f"{JID}.json")
    if job.get("job_id") != JID or not job.get("pages"):
        raise ValueError("JOB001 identity or page-level text is invalid.")
    print(f"[OK] Job: {job.get('job_metadata', {}).get('title', JID)}")

    state = {
        "candidate": {
            "candidate_id": CID,
            "job_id": JID,
            "documents": docs,
            "job_description": job,
        },
        "extraction": {
            "document_extractions": extractions,
            "status": "completed",
            "failed_document_ids": [],
            "skipped_document_ids": [],
            "warnings": [],
        },
        "qualification": {},
        "workflow": {},
        "events": [],
        "errors": [],
    }

    print("\nRunning qualification_analysis_agent...")
    updates = qualification_analysis_agent(state)
    q = updates.get("qualification", {})
    workflow = updates.get("workflow", {})
    print("Qualification status:", q.get("status"))

    if q.get("status") != "completed":
        print("[FAIL] Agent did not complete.")
        print("Warnings:", json.dumps(plain(q.get("warnings", [])), indent=2))
        print("Errors:", json.dumps(plain(updates.get("errors", [])), indent=2))
        return 1

    profile = q.get("candidate_profile")
    job_analysis = q.get("job_requirement_analysis")
    matching = q.get("matching_results")
    gaps = q.get("gap_analysis")
    summary = field(matching, "summary")
    matches = field(matching, "requirement_matches", []) or []

    print("\nCandidate:", field(profile, "candidate_name"))
    print("Job title:", field(job_analysis, "job_title"))
    print("Matching summary:")
    for key in ("total_requirements", "matched", "partially_matched", "not_evidenced", "needs_review"):
        print(f"  {key}: {field(summary, key, 'N/A')}")

    print("\nRequirement matches:")
    evidence_matches = 0
    for i, match in enumerate(matches, 1):
        item = plain(match)
        if isinstance(item, dict):
            evidence_keys = [
                k for k, v in item.items()
                if any(token in k.lower() for token in ("evidence", "source", "reference")) and v
            ]
            evidence_matches += bool(evidence_keys)
            label = item.get("requirement") or item.get("requirement_text") or item.get("original_text") or item.get("name") or "Requirement"
            print(f"  {i}. {label} -> {item.get('status', 'N/A')}; evidence fields: {evidence_keys}")
        else:
            print(f"  {i}. {item}")

    print(f"\nMatches with evidence/source fields: {evidence_matches}")
    print("Gap summary:", json.dumps(plain(field(gaps, "summary")), indent=2))
    print("Warnings:", json.dumps(plain(q.get("warnings", [])), indent=2))
    print("Workflow/review state:", json.dumps(plain(workflow), indent=2))
    print("Events:", json.dumps(plain(updates.get("events", [])), indent=2))

    total = field(summary, "total_requirements", 0)
    if len(docs) != 3 or len(extractions) != 3 or not total:
        print("\n[FAIL] Agent ran, but the integration acceptance checks were not met.")
        return 1

    print("\n[PASS] Phase 5.4 real-data integration completed with requirement matches.")
    print("Review warnings, evidence fields and human-review state above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
