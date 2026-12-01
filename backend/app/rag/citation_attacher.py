
import re
from typing import Any


class CitationAttacher:
    """
    Attaches structured source metadata to citation markers in a generated answer.

    Expected citation format: [S1], [S2], etc.
    Expected source fields:
        citation_id
        chunk_id
        source_reference
        similarity_score
    """

    CITATION_PATTERN = re.compile(r"\[(S\d+)\]")

    @staticmethod
    def _validate_answer(answer: Any) -> str:
        if not isinstance(answer, str):
            raise TypeError("answer must be a string")

        answer = answer.strip()

        if not answer:
            raise ValueError("answer cannot be empty")

        return answer

    @staticmethod
    def _validate_sources(sources: Any) -> list:
        if not isinstance(sources, list):
            raise TypeError("sources must be a list")

        validated_sources = []
        seen_ids = set()

        for index, source in enumerate(sources):
            if not isinstance(source, dict):
                raise TypeError(
                    f"source at index {index} must be a dictionary"
                )

            citation_id = source.get("citation_id")

            if not isinstance(citation_id, str) or not re.fullmatch(
                r"S\d+", citation_id
            ):
                raise ValueError(
                    f"source at index {index} has an invalid citation_id"
                )

            if citation_id in seen_ids:
                raise ValueError(
                    f"duplicate citation_id found: {citation_id}"
                )

            seen_ids.add(citation_id)
            validated_sources.append(source)

        return validated_sources

    def attach(
        self,
        answer: str,
        sources: list
    ) -> dict:
        """
        Match answer citation markers to retrieved source metadata.

        Unknown citation markers are reported separately. They are not
        silently mapped to another source.
        """

        answer = self._validate_answer(answer)
        sources = self._validate_sources(sources)

        source_map = {
            source["citation_id"]: source
            for source in sources
        }

        # Preserve the order in which citation markers appear.
        citation_ids = self.CITATION_PATTERN.findall(answer)

        unique_citation_ids = list(dict.fromkeys(citation_ids))

        citations = []
        invalid_citations = []

        for citation_id in unique_citation_ids:
            source = source_map.get(citation_id)

            if source is None:
                invalid_citations.append(citation_id)
                continue

            citations.append({
                "citation_id": citation_id,
                "chunk_id": source.get("chunk_id"),
                "source_reference": source.get("source_reference"),
                "similarity_score": source.get("similarity_score"),
            })

        cited_ids = set(unique_citation_ids)

        uncited_sources = [
            source["citation_id"]
            for source in sources
            if source["citation_id"] not in cited_ids
        ]

        return {
            "status": "success",
            "answer": answer,
            "citations": citations,
            "citation_count": len(citations),
            "invalid_citations": invalid_citations,
            "uncited_sources": uncited_sources,
        }
