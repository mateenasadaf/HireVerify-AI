import csv
import hashlib
import json
import os
import tempfile

from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

from backend.app.rag.document_loader import (
    RegistryDocumentLoader
)

from backend.app.rag.text_extractor import (
    PolicyTextExtractor
)

from backend.app.rag.text_cleaner import (
    clean_text
)

from backend.app.rag.text_chunker import (
    TextChunker
)

from backend.app.rag.metadata_builder import (
    build_document_metadata
)


# =========================================================
# SHA-256 CALCULATION
# =========================================================

def sha256_file(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


# =========================================================
# SAFE FILE WRITING
# =========================================================

def atomic_write(path: Path, content: str):
    """
    Write to a temporary file first, then replace the target.
    This reduces the risk of incomplete output files.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_name = None

    try:

        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            delete=False
        ) as temp_file:

            temp_file.write(content)
            temp_name = temp_file.name

        os.replace(
            temp_name,
            path
        )

    finally:

        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


# =========================================================
# KNOWLEDGE BASE PROCESSING PIPELINE
# =========================================================

class KnowledgeBaseProcessingPipeline:

    def __init__(
        self,
        knowledge_base_dir="data/knowledge_base",
        chunk_size=1200,
        overlap=180
    ):

        self.kb_dir = Path(
            knowledge_base_dir
        ).resolve()

        self.loader = RegistryDocumentLoader(
            self.kb_dir
        )

        self.extractor = PolicyTextExtractor()

        self.chunker = TextChunker(
            chunk_size=chunk_size,
            overlap=overlap
        )

        self.processed_dir = (
            self.kb_dir / "processed"
        )

        self.chunks_dir = (
            self.kb_dir / "chunks"
        )

        self.manifests_dir = (
            self.kb_dir / "manifests"
        )

    # =====================================================
    # MAIN PIPELINE
    # =====================================================

    def run(self):

        records, skipped = (
            self.loader.eligible_local_records()
        )

        chunks_all = []
        report = []

        success_count = 0
        failed_count = 0

        # ---------------------------------------------
        # PROCESS EACH DOCUMENT
        # ---------------------------------------------

        for row in records:

            source_id = row["source_id"].strip()

            file_path = Path(
                row["_absolute_path"]
            )

            print(
                f"\nProcessing: {source_id} - {file_path.name}"
            )

            try:

                # STEP 1: SHA-256
                digest = sha256_file(file_path)

                expected_hash = (
                    row.get("sha256") or ""
                ).strip().lower()

                hash_matches = (
                    not expected_hash
                    or digest.lower() == expected_hash
                )

                # STEP 2: EXTRACT TEXT
                raw_pages, extraction = (
                    self.extractor.extract(file_path)
                )

                # STEP 3: CLEAN TEXT
                pages = []

                for page in raw_pages:

                    pages.append({
                        "page_number": page["page_number"],
                        "text": clean_text(page["text"])
                    })

                # STEP 4: BUILD METADATA
                metadata = build_document_metadata(
                    row,
                    file_path,
                    digest
                )

                metadata.update({

                    "registry_sha256": (
                        expected_hash or None
                    ),

                    "registry_hash_matches": hash_matches,

                    "hash_warning": (
                        None
                        if hash_matches
                        else "SHA-256 differs from registry value"
                    ),

                    "extraction": extraction

                })

                # STEP 5: CHUNK TEXT
                chunks = self.chunker.chunk_pages(
                    pages
                )

                serialized_chunks = []

                for chunk in chunks:

                    chunk_id = (
                        f"{source_id}:"
                        f"{digest[:12]}:"
                        f"{chunk.chunk_index:05d}"
                    )

                    item = {

                        "chunk_id": chunk_id,

                        "document_id": source_id,
                        "source_id": source_id,

                        "chunk_index": chunk.chunk_index,

                        "text": chunk.text,

                        "character_count": (
                            chunk.character_count
                        ),

                        "page_number": chunk.page_number,

                        "metadata": metadata

                    }

                    serialized_chunks.append(item)
                    chunks_all.append(item)

                # STEP 6: SAVE PROCESSED DOCUMENT
                document = {

                    "schema_version": "1.0",

                    "processed_at": (
                        datetime.now(timezone.utc).isoformat()
                    ),

                    "metadata": metadata,

                    "pages": pages,

                    "chunk_count": len(serialized_chunks),

                    "chunks": serialized_chunks

                }

                output_path = (
                    self.processed_dir
                    / f"{source_id}.json"
                )

                atomic_write(
                    output_path,
                    json.dumps(
                        document,
                        ensure_ascii=False,
                        indent=2
                    )
                )

                success_count += 1

                # STEP 7: ADD REPORT RECORD
                report.append({

                    "source_id": source_id,

                    "title": metadata["title"],

                    "file_name": file_path.name,

                    "status": extraction["loader_status"],

                    "page_count": extraction["page_count"],

                    "character_count": sum(
                        len(page["text"])
                        for page in pages
                    ),

                    "chunk_count": len(serialized_chunks),

                    "sha256": digest,

                    "registry_hash_matches": hash_matches,

                    "retrieval_eligible": (
                        metadata["retrieval_eligible"]
                    ),

                    "warning": (
                        metadata["hash_warning"]
                        or (
                            "No extractable text; OCR is not implemented"
                            if extraction["loader_status"] == "NO_TEXT"
                            else ""
                        )
                    ),

                    "error": ""

                })

                print(
                    f"  Status: {extraction['loader_status']}"
                )

                print(
                    f"  Chunks: {len(serialized_chunks)}"
                )

            except Exception as error:

                failed_count += 1

                report.append({

                    "source_id": source_id,

                    "title": row.get("title", ""),

                    "file_name": file_path.name,

                    "status": "FAILED",

                    "page_count": 0,

                    "character_count": 0,

                    "chunk_count": 0,

                    "sha256": "",

                    "registry_hash_matches": False,

                    "retrieval_eligible": False,

                    "warning": "",

                    "error": str(error)

                })

                print(
                    f"  FAILED: {error}"
                )

        # =================================================
        # SAVE ALL CHUNKS AS JSONL
        # =================================================

        jsonl_content = "".join(
            json.dumps(
                chunk,
                ensure_ascii=False
            ) + "\n"
            for chunk in chunks_all
        )

        atomic_write(
            self.chunks_dir / "chunks.jsonl",
            jsonl_content
        )

        # =================================================
        # SAVE PROCESSING REPORT
        # =================================================

        fields = [

            "source_id",
            "title",
            "file_name",
            "status",
            "page_count",
            "character_count",
            "chunk_count",
            "sha256",
            "registry_hash_matches",
            "retrieval_eligible",
            "warning",
            "error"

        ]

        csv_buffer = StringIO()

        writer = csv.DictWriter(
            csv_buffer,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(report)

        atomic_write(
            self.manifests_dir / "processing_report.csv",
            csv_buffer.getvalue()
        )

        # =================================================
        # SAVE SUMMARY
        # =================================================

        summary = {

            "run_at": (
                datetime.now(timezone.utc).isoformat()
            ),

            "registry_local_records_selected": len(records),

            "documents_processed": success_count,

            "documents_failed": failed_count,

            "documents_skipped": len(skipped),

            "chunks_created": len(chunks_all),

            "skipped_reasons": [

                {
                    "source_id": source_id,
                    "reason": reason
                }

                for source_id, reason in skipped

            ],

            "report_path": (
                "manifests/processing_report.csv"
            ),

            "chunks_path": (
                "chunks/chunks.jsonl"
            )

        }

        atomic_write(
            self.manifests_dir / "processing_summary.json",
            json.dumps(
                summary,
                ensure_ascii=False,
                indent=2
            )
        )

        return summary


# =========================================================
# COMMAND-LINE EXECUTION
# =========================================================

if __name__ == "__main__":

    result = KnowledgeBaseProcessingPipeline().run()

    print("\n" + "=" * 60)
    print("HIREVERIFY AI - PHASE 4.3 PROCESSING SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            result,
            indent=2
        )
    )