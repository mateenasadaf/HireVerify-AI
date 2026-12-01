import csv

from backend.app.rag.text_cleaner import clean_text

from backend.app.rag.text_chunker import (
    TextChunker
)

from backend.app.rag.document_loader import (
    RegistryDocumentLoader
)

from backend.app.rag.metadata_builder import (
    build_document_metadata
)


# =========================================================
# TEXT CLEANER TEST
# =========================================================

def test_clean_text_preserves_paragraphs():

    result = clean_text(
        " A   B \r\n\r\n C "
    )

    assert result == "A B\n\nC"


# =========================================================
# TEXT CHUNKER TEST
# =========================================================

def test_chunker_preserves_page_and_size():

    chunker = TextChunker(
        chunk_size=120,
        overlap=10
    )

    chunks = chunker.chunk_pages([

        {
            "page_number": 4,
            "text": "Policy sentence. " * 40
        }

    ])

    assert chunks

    assert all(
        len(chunk.text) <= 120
        for chunk in chunks
    )

    assert all(
        chunk.page_number == 4
        for chunk in chunks
    )


# =========================================================
# REGISTRY LOADER TEST
# =========================================================

def test_registry_loader_skips_leads_and_missing_files(
    tmp_path
):

    kb = tmp_path / "knowledge_base"

    (kb / "manifests").mkdir(parents=True)
    (kb / "raw").mkdir()

    (kb / "raw" / "present.txt").write_text(
        "policy",
        encoding="utf-8"
    )

    rows = [

        {
            "source_id": "HV-001",
            "current_status": "ACTIVE",
            "suggested_local_path": "raw/present.txt"
        },

        {
            "source_id": "HV-LEAD-001",
            "current_status": "UNVERIFIED LEAD",
            "suggested_local_path": "raw/present.txt"
        },

        {
            "source_id": "HV-002",
            "current_status": "ACTIVE",
            "suggested_local_path": "raw/missing.pdf"
        }

    ]

    registry_path = (
        kb / "manifests" / "source_registry.csv"
    )

    with registry_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    loader = RegistryDocumentLoader(kb)

    selected, skipped = (
        loader.eligible_local_records()
    )

    assert [
        row["source_id"]
        for row in selected
    ] == ["HV-001"]

    assert len(skipped) == 2


# =========================================================
# GENERATED SUMMARY METADATA TEST
# =========================================================

def test_nad_generated_summary_flagged(tmp_path):

    file_path = (
        tmp_path / "nad_verifier_faq.pdf"
    )

    file_path.touch()

    metadata = build_document_metadata(

        {
            "source_id": "HV-VER-007",
            "title": "NAD FAQ",
            "category": "DOCUMENT_VERIFICATION",
            "source_type": "official",
            "current_status": "ACTIVE"
        },

        file_path,

        "abc"

    )

    assert metadata["is_generated_summary"] is True

    assert metadata["requires_caution"] is True