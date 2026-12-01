from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class TextChunk:
    """Represents one chunk of a source document."""

    chunk_index: int
    text: str
    page_number: Optional[int]
    character_count: int

    def to_dict(self):
        return asdict(self)


class TextChunker:
    """
    Recursively split page text using a separator hierarchy.

    Separator priority:
    1. Paragraph boundaries
    2. Line boundaries
    3. Sentence boundaries
    4. Word boundaries
    5. Character-level fallback

    Chunks are generated independently for each page.
    Consecutive chunks from the same page preserve the
    configured character overlap.
    """

    SEPARATORS = (
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        "; ",
        ", ",
        " ",
    )

    def __init__(
        self,
        chunk_size: int = 1200,
        overlap: int = 180,
    ):
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool):
            raise TypeError("chunk_size must be an integer")

        if not isinstance(overlap, int) or isinstance(overlap, bool):
            raise TypeError("overlap must be an integer")

        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "overlap must be non-negative and smaller than chunk_size"
            )

        self.chunk_size = chunk_size
        self.overlap = overlap

    def _find_split_end(self, text: str, start: int) -> int:
        """
        Find a natural split boundary within the chunk-size limit.

        Prefer larger structural separators. If no suitable
        separator exists, split at the character limit.
        """

        hard_end = min(
            start + self.chunk_size,
            len(text),
        )

        if hard_end == len(text):
            return hard_end

        # Avoid producing unnecessarily small chunks.
        minimum_boundary = start + max(
            self.chunk_size // 2,
            self.overlap + 1,
        )

        for separator in self.SEPARATORS:
            position = text.rfind(
                separator,
                minimum_boundary,
                hard_end,
            )

            if position != -1:
                boundary = position + len(separator)

                if boundary > start:
                    return boundary

        # Character-level fallback for long words or unbroken text.
        return hard_end

    def _split(self, text: str) -> list[str]:
        """
        Split one page into bounded chunks.

        The next chunk starts exactly `overlap` characters
        before the previous chunk ends.
        """

        if not isinstance(text, str):
            raise TypeError("Page text must be a string")

        text = text.strip()

        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = self._find_split_end(
                text,
                start,
            )

            if end <= start:
                raise RuntimeError(
                    "Text splitter failed to advance."
                )

            chunk_text = text[start:end]

            if not chunk_text:
                raise RuntimeError(
                    "Text splitter generated an empty chunk."
                )

            if len(chunk_text) > self.chunk_size:
                raise RuntimeError(
                    "Generated chunk exceeds configured chunk_size."
                )

            chunks.append(chunk_text)

            if end >= text_length:
                break

            next_start = end - self.overlap

            if next_start <= start:
                raise RuntimeError(
                    "Text splitter failed to advance after overlap."
                )

            start = next_start

        return chunks

    def chunk_pages(self, pages) -> list[TextChunk]:
        """
        Chunk pages independently.

        Expected input:
        [
            {"page_number": 1, "text": "..."},
            {"page_number": 2, "text": "..."}
        ]

        Chunk indices remain continuous across the document.
        Page numbers are preserved on every chunk.
        """

        if not isinstance(pages, (list, tuple)):
            raise TypeError("pages must be a list or tuple")

        chunks = []
        chunk_index = 0

        for page in pages:
            if not isinstance(page, dict):
                raise TypeError("Each page must be a dictionary")

            page_number = page.get("page_number")
            page_text = page.get("text", "")

            if page_number is not None:
                if (
                    not isinstance(page_number, int)
                    or isinstance(page_number, bool)
                    or page_number < 1
                ):
                    raise ValueError(
                        "page_number must be a positive integer or None"
                    )

            if not isinstance(page_text, str):
                raise TypeError(
                    f"Text for page {page_number} must be a string"
                )

            page_chunks = self._split(page_text)

            for chunk_text in page_chunks:
                chunks.append(
                    TextChunk(
                        chunk_index=chunk_index,
                        text=chunk_text,
                        page_number=page_number,
                        character_count=len(chunk_text),
                    )
                )

                chunk_index += 1

        return chunks