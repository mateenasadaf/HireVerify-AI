
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


# =========================================================
# SOURCE TRACKING MODELS
# =========================================================

class SourcePage(BaseModel):
    """Represents one page of an ingested document."""

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(ge=1)
    text: str
    character_count: int = Field(ge=0)

    def validate_character_count(self):
        return len(self.text) == self.character_count


class SourceDocument(BaseModel):
    """Page-aware representation of an ingested document."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    document_type: str
    file_name: str
    file_path: str | None = None

    status: str
    page_count: int = Field(ge=0)
    total_characters: int = Field(ge=0)

    pages: list[SourcePage]

    is_probably_scanned: bool = False


# =========================================================
# SOURCE TRACKER
# =========================================================

class SourceTracker:
    """
    Loads ingestion JSON and preserves page-level source
    information for evidence matching.
    """

    VALID_DOCUMENT_TYPES = {
        "resume",
        "transcript",
        "certificate",
    }

    @staticmethod
    def load_source(
        ingestion_path: str | Path,
    ) -> SourceDocument:

        ingestion_path = Path(ingestion_path)

        if not ingestion_path.exists():
            raise FileNotFoundError(
                f"Ingestion file not found: {ingestion_path}"
            )

        if ingestion_path.suffix.lower() != ".json":
            raise ValueError(
                "Source tracking requires an ingestion JSON file."
            )

        with open(
            ingestion_path,
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

        if data.get("status") != "SUCCESS":
            raise ValueError(
                f"Document ingestion was not successful: "
                f"{data.get('status')}"
            )

        document_type = data.get("document_type")

        if document_type not in SourceTracker.VALID_DOCUMENT_TYPES:
            raise ValueError(
                f"Unsupported document type: {document_type}"
            )

        raw_pages = data.get("pages", [])

        if not raw_pages:
            raise ValueError(
                "No page-level text available for evidence tracking."
            )

        pages = []

        for page in raw_pages:

            page_number = page.get("page_number")
            page_text = page.get("text", "")

            if not isinstance(page_number, int) or page_number < 1:
                raise ValueError(
                    "Invalid page number in ingestion JSON."
                )

            if not isinstance(page_text, str):
                raise ValueError(
                    f"Invalid page text on page {page_number}."
                )

            pages.append(
                SourcePage(
                    page_number=page_number,
                    text=page_text,
                    character_count=len(page_text),
                )
            )

        pages.sort(key=lambda page: page.page_number)

        if len({page.page_number for page in pages}) != len(pages):
            raise ValueError(
                "Duplicate page numbers found in ingestion JSON."
            )

        source = SourceDocument(
            candidate_id=data["candidate_id"],
            document_type=document_type,
            file_name=data["file_name"],
            file_path=data.get("file_path"),
            status=data["status"],
            page_count=data["page_count"],
            total_characters=sum(
                len(page.text) for page in pages
            ),
            pages=pages,
            is_probably_scanned=data.get(
                "is_probably_scanned",
                False,
            ),
        )

        if source.page_count != len(source.pages):
            raise ValueError(
                "Page count does not match the page records."
            )

        return source

    @staticmethod
    def get_page(
        source: SourceDocument,
        page_number: int,
    ) -> SourcePage:

        for page in source.pages:
            if page.page_number == page_number:
                return page

        raise ValueError(
            f"Page {page_number} does not exist "
            f"in {source.file_name}."
        )

    @staticmethod
    def get_all_text(
        source: SourceDocument,
    ) -> str:
        """Return page text while preserving page boundaries."""

        return "\n\n".join(
            page.text for page in source.pages
        )
