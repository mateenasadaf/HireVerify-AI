
from typing import Any


class ContextBuilder:
    """
    Builds grounded LLM context from SemanticRetriever results.

    Each included chunk receives a source label such as [S1].
    The label is mapped to the original chunk and source reference
    so that later response-generation code can attach citations.
    """

    DEFAULT_MAX_CHUNKS = 10
    DEFAULT_MAX_CONTEXT_CHARS = 20000

    def __init__(
        self,
        max_chunks: int = DEFAULT_MAX_CHUNKS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    ):
        self.max_chunks = self._validate_positive_integer(
            max_chunks, "max_chunks"
        )
        self.max_context_chars = self._validate_positive_integer(
            max_context_chars, "max_context_chars"
        )

    @staticmethod
    def _validate_positive_integer(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{name} must be greater than zero.")

        return value

    @staticmethod
    def _validate_retrieval_result(
        retrieval_result: dict,
    ) -> None:
        if not isinstance(retrieval_result, dict):
            raise TypeError("retrieval_result must be a dictionary.")

        if "status" not in retrieval_result:
            raise ValueError("Retrieval result must contain a status field.")

        if "results" not in retrieval_result:
            raise ValueError("Retrieval result must contain a results field.")

        if not isinstance(retrieval_result["results"], list):
            raise TypeError("Retrieval results must be a list.")

    @staticmethod
    def _get_source_reference(chunk: dict) -> dict:
        source_reference = chunk.get("source_reference")

        if source_reference is not None:
            if not isinstance(source_reference, dict):
                raise TypeError("source_reference must be a dictionary.")

            return {
                "chunk_id": source_reference.get("chunk_id")
                or chunk.get("chunk_id"),
                "document_id": source_reference.get("document_id"),
                "source_id": source_reference.get("source_id"),
                "page_number": source_reference.get("page_number"),
                "chunk_index": source_reference.get("chunk_index"),
            }

        metadata = chunk.get("metadata") or {}

        if not isinstance(metadata, dict):
            raise TypeError("Chunk metadata must be a dictionary.")

        return {
            "chunk_id": chunk.get("chunk_id"),
            "document_id": metadata.get("document_id"),
            "source_id": metadata.get("source_id"),
            "page_number": metadata.get("page_number"),
            "chunk_index": metadata.get("chunk_index"),
        }

    @staticmethod
    def _format_source_details(source_reference: dict) -> str:
        fields = [
            ("Document ID", source_reference.get("document_id")),
            ("Source ID", source_reference.get("source_id")),
            ("Page", source_reference.get("page_number")),
            ("Chunk ID", source_reference.get("chunk_id")),
        ]

        details = [
            f"{label}: {value}"
            for label, value in fields
            if value is not None
        ]

        return " | ".join(details) if details else "Source details unavailable"

    def build(self, retrieval_result: dict) -> dict:
        """
        Convert retrieved chunks into formatted LLM context.

        Returns:
            {
                "status": "success" | "no_results",
                "query": str | None,
                "context": str,
                "sources": list,
                "total_retrieved": int,
                "included_chunks": int,
                "omitted_chunks": int
            }
        """

        self._validate_retrieval_result(retrieval_result)

        query = retrieval_result.get("query")
        retrieved_chunks = retrieval_result["results"]

        total_retrieved = len(retrieved_chunks)

        if retrieval_result["status"] != "success" or not retrieved_chunks:
            return {
                "status": "no_results",
                "query": query,
                "context": "",
                "sources": [],
                "total_retrieved": total_retrieved,
                "included_chunks": 0,
                "omitted_chunks": total_retrieved,
            }

        context_sections = []
        sources = []
        current_length = 0

        for chunk in retrieved_chunks[:self.max_chunks]:
            if not isinstance(chunk, dict):
                raise TypeError("Each retrieved chunk must be a dictionary.")

            chunk_text = chunk.get("text")

            if not isinstance(chunk_text, str):
                raise TypeError("Retrieved chunk text must be a string.")

            chunk_text = chunk_text.strip()

            if not chunk_text:
                continue

            source_reference = self._get_source_reference(chunk)

            citation_id = f"S{len(sources) + 1}"
            source_details = self._format_source_details(source_reference)

            section = (
                f"[{citation_id}]\n"
                f"Source: {source_details}\n"
                f"Content:\n{chunk_text}"
            )

            separator_length = 2 if context_sections else 0
            required_length = separator_length + len(section)

            if current_length + required_length > self.max_context_chars:
                break

            context_sections.append(section)
            current_length += required_length

            sources.append({
                "citation_id": citation_id,
                "chunk_id": chunk.get("chunk_id"),
                "source_reference": source_reference,
                "similarity_score": chunk.get("similarity_score"),
            })

        context = "\n\n".join(context_sections)

        included_chunks = len(sources)

        return {
            "status": "success" if included_chunks else "no_results",
            "query": query,
            "context": context,
            "sources": sources,
            "total_retrieved": total_retrieved,
            "included_chunks": included_chunks,
            "omitted_chunks": total_retrieved - included_chunks,
        }
