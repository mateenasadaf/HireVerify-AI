
"""
HireVerify AI - PDF Ingestion Module

Responsibilities:
- Open PDF documents safely.
- Extract text page by page.
- Preserve page numbers.
- Capture basic PDF metadata.
- Identify PDFs with little or no extractable text.
- Return a consistent result structure.

OCR is intentionally not implemented here.
Scanned-document OCR will be a later task.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pymupdf


# ---------------------------------------------------------
# RESULT STRUCTURES
# ---------------------------------------------------------

@dataclass
class PageContent:
    page_number: int
    text: str
    character_count: int


@dataclass
class PDFLoadResult:
    file_name: str
    file_path: str
    status: str
    page_count: int = 0
    total_characters: int = 0
    pages: list[PageContent] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    is_probably_scanned: bool = False
    error: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert the result into a JSON-serializable dictionary."""

        return {
            "file_name": self.file_name,
            "file_path": self.file_path,
            "status": self.status,
            "page_count": self.page_count,
            "total_characters": self.total_characters,
            "pages": [
                {
                    "page_number": page.page_number,
                    "text": page.text,
                    "character_count": page.character_count,
                }
                for page in self.pages
            ],
            "metadata": self.metadata,
            "is_probably_scanned": self.is_probably_scanned,
            "error": self.error,
        }


# ---------------------------------------------------------
# PDF LOADER
# ---------------------------------------------------------

class PDFLoader:
    """
    Extract text and metadata from a PDF using PyMuPDF.
    """

    def __init__(self, minimum_text_characters: int = 20):
        self.minimum_text_characters = minimum_text_characters

    def load(self, file_path: str | Path) -> PDFLoadResult:

        path = Path(file_path)

        # Check whether the path exists.
        if not path.exists():

            return PDFLoadResult(
                file_name=path.name,
                file_path=str(path),
                status="ERROR",
                error="File does not exist.",
            )

        # Check that the input is a PDF.
        if path.suffix.lower() != ".pdf":

            return PDFLoadResult(
                file_name=path.name,
                file_path=str(path),
                status="ERROR",
                error="Unsupported file type. Expected a PDF.",
            )

        try:
            with pymupdf.open(path) as document:

                # Handle password-protected documents.
                if document.needs_pass:

                    return PDFLoadResult(
                        file_name=path.name,
                        file_path=str(path),
                        status="ERROR",
                        error="PDF is password protected.",
                    )

                if len(document) == 0:

                    return PDFLoadResult(
                        file_name=path.name,
                        file_path=str(path),
                        status="ERROR",
                        error="PDF contains no pages.",
                    )

                extracted_pages = []
                total_characters = 0

                # Extract text page by page.
                for page_index, page in enumerate(document):

                    page_text = page.get_text(
                        "text",
                        sort=True,
                    ).strip()

                    character_count = len(page_text)

                    extracted_pages.append(
                        PageContent(
                            page_number=page_index + 1,
                            text=page_text,
                            character_count=character_count,
                        )
                    )

                    total_characters += character_count

                # Capture basic metadata.
                raw_metadata = document.metadata or {}

                metadata = {
                    "title": raw_metadata.get("title") or None,
                    "author": raw_metadata.get("author") or None,
                    "subject": raw_metadata.get("subject") or None,
                    "creator": raw_metadata.get("creator") or None,
                    "producer": raw_metadata.get("producer") or None,
                    "creation_date": raw_metadata.get("creationDate") or None,
                    "modification_date": raw_metadata.get("modDate") or None,
                }

                # Low text volume may indicate a scanned PDF.
                # This is a heuristic, not definitive scan detection.
                probably_scanned = (
                    total_characters < self.minimum_text_characters
                )

                if probably_scanned:
                    status = "NO_TEXT"
                else:
                    status = "SUCCESS"

                return PDFLoadResult(
                    file_name=path.name,
                    file_path=str(path.resolve()),
                    status=status,
                    page_count=len(document),
                    total_characters=total_characters,
                    pages=extracted_pages,
                    metadata=metadata,
                    is_probably_scanned=probably_scanned,
                )

        except Exception as error:

            return PDFLoadResult(
                file_name=path.name,
                file_path=str(path),
                status="ERROR",
                error=f"Unable to process PDF: {str(error)}",
            )


# ---------------------------------------------------------
# CONVENIENCE FUNCTION
# ---------------------------------------------------------

def load_pdf(file_path: str | Path) -> PDFLoadResult:
    """
    Simple function for other modules to call.

    Example:
        result = load_pdf("data/raw/resumes/CAND0001_resume.pdf")
    """

    loader = PDFLoader()
    return loader.load(file_path)


# ---------------------------------------------------------
# MANUAL TEST
# ---------------------------------------------------------

if __name__ == "__main__":

    import json

    sample_pdf = (
        Path(__file__).resolve().parents[3]
        / "data"
        / "raw"
        / "resumes"
        / "CAND0001_resume.pdf"
    )

    result = load_pdf(sample_pdf)

    print("=" * 60)
    print("HIREVERIFY AI - PDF INGESTION TEST")
    print("=" * 60)

    print(f"File       : {result.file_name}")
    print(f"Status     : {result.status}")
    print(f"Pages      : {result.page_count}")
    print(f"Characters : {result.total_characters}")
    print(f"Scanned?   : {result.is_probably_scanned}")

    if result.error:
        print(f"Error      : {result.error}")

    print("\nEXTRACTED PAGE CONTENT")
    print("-" * 60)

    for page in result.pages:
        print(f"\nPage {page.page_number}")
        print(page.text[:1500])

    # Save a JSON copy for inspection.
    if result.status in {"SUCCESS", "NO_TEXT"}:

        output_path = (
            Path(__file__).resolve().parents[3]
            / "data"
            / "processed"
            / "CAND0001_resume_extracted.json"
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(
                result.to_dict(),
                file,
                indent=4,
                ensure_ascii=False,
            )

        print(f"\nJSON output saved to: {output_path}")
