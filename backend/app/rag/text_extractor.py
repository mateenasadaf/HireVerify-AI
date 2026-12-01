from pathlib import Path

from backend.app.ingestion.pdf_loader import PDFLoader


class PolicyTextExtractor:
    """
    Extract text from policy documents.

    Supported formats:
    - PDF
    - TXT
    - DOCX
    """

    def __init__(self):
        self.pdf_loader = PDFLoader()

    def extract(self, file_path):

        path = Path(file_path)
        suffix = path.suffix.lower()

        # -----------------------------------------
        # PDF EXTRACTION
        # -----------------------------------------

        if suffix == ".pdf":

            result = self.pdf_loader.load(path)

            if result.status == "ERROR":
                raise ValueError(
                    result.error or "PDF extraction failed"
                )

            pages = [
                {
                    "page_number": page.page_number,
                    "text": page.text
                }
                for page in result.pages
            ]

            metadata = {
                "loader_status": result.status,
                "page_count": result.page_count,
                "total_characters": result.total_characters,
                "is_probably_scanned": result.is_probably_scanned,
                "file_metadata": result.metadata
            }

            return pages, metadata

        # -----------------------------------------
        # TXT EXTRACTION
        # -----------------------------------------

        if suffix == ".txt":

            text = path.read_text(
                encoding="utf-8-sig",
                errors="replace"
            )

            pages = [
                {
                    "page_number": None,
                    "text": text
                }
            ]

            metadata = {
                "loader_status": (
                    "SUCCESS" if text.strip() else "NO_TEXT"
                ),
                "page_count": None,
                "total_characters": len(text),
                "is_probably_scanned": False,
                "file_metadata": {}
            }

            return pages, metadata

        # -----------------------------------------
        # DOCX EXTRACTION
        # -----------------------------------------

        if suffix == ".docx":

            from docx import Document

            document = Document(path)

            blocks = [
                paragraph.text
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            ]

            # Extract table contents too.
            for table in document.tables:

                for row in table.rows:

                    row_text = " | ".join(
                        cell.text.strip()
                        for cell in row.cells
                    )

                    blocks.append(row_text)

            text = "\n\n".join(blocks)

            pages = [
                {
                    "page_number": None,
                    "text": text
                }
            ]

            metadata = {
                "loader_status": (
                    "SUCCESS" if text.strip() else "NO_TEXT"
                ),
                "page_count": None,
                "total_characters": len(text),
                "is_probably_scanned": False,
                "file_metadata": {}
            }

            return pages, metadata

        raise ValueError(
            f"Unsupported file type: {suffix}"
        )