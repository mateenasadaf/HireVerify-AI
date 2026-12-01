from pathlib import Path


def build_document_metadata(
    record: dict,
    file_path: Path,
    sha256: str
) -> dict:

    source_id = (
        record.get("source_id") or ""
    ).strip()

    title = (
        record.get("title") or file_path.name
    ).strip()

    category = (
        record.get("category") or ""
    ).strip()

    source_type = (
        record.get("source_type") or ""
    ).strip()

    status = (
        record.get("current_status") or ""
    ).strip()

    notes = record.get("notes") or ""

    combined_text = (
        status + " " + title + " " + notes
    ).upper()

    # -----------------------------------------
    # DOCUMENT CLASSIFICATION
    # -----------------------------------------

    is_synthetic = (
        source_type.upper() == "SYNTHETIC"
        or category.upper() == "SAMPLE_POLICY"
    )

    is_generated_summary = (
        file_path.name.lower() == "nad_verifier_faq.pdf"
        or "ASSISTANT-GENERATED" in combined_text
        or "GENERATED SUMMARY" in combined_text
    )

    is_draft = "DRAFT" in combined_text

    is_historical = "HISTORICAL" in combined_text

    is_archived = "ARCHIVED" in combined_text

    is_rejected = "REJECTED" in combined_text

    is_unverified = (
        "UNVERIFIED" in combined_text
        or source_id.upper().startswith("HV-LEAD-")
    )

    requires_caution = (
        is_synthetic
        or is_generated_summary
        or is_draft
        or is_historical
    )

    retrieval_eligible = not (
        is_archived
        or is_rejected
        or is_unverified
    )

    # -----------------------------------------
    # METADATA
    # -----------------------------------------

    metadata = {

        "source_id": source_id,
        "document_id": source_id,

        "title": title,
        "category": category,
        "source_type": source_type,

        "publisher": record.get("publisher") or None,
        "jurisdiction": record.get("jurisdiction") or None,

        "task": record.get("task") or None,
        "applicability": record.get("applicability") or None,

        "document_date": record.get("document_date") or None,

        "version_or_amendment": (
            record.get("version_or_amendment") or None
        ),

        "current_status": status or None,

        "official_url": record.get("official_url") or None,
        "retrieved_on": record.get("retrieved_on") or None,

        "local_path": file_path.as_posix(),
        "file_name": file_path.name,

        "file_type": (
            file_path.suffix.lower().lstrip(".")
        ),

        "sha256": sha256,

        "is_synthetic": is_synthetic,
        "is_generated_summary": is_generated_summary,

        "is_draft": is_draft,
        "is_historical": is_historical,

        "requires_caution": requires_caution,

        "retrieval_eligible": retrieval_eligible,

        "provenance_notes": notes or None
    }

    return metadata