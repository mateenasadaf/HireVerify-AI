"""Lightweight hybrid reranking for policy retrieval results.

The initial ChromaDB ordering is semantic. This reranker combines the
semantic similarity score with query-term coverage to move chunks that
also contain the question's key terms higher without discarding the
original semantic score or source metadata.
"""

from __future__ import annotations

import re
from numbers import Real
from typing import Any


class PolicyResultReranker:
    """Rerank retrieved chunks using semantic and lexical relevance."""

    SEMANTIC_WEIGHT = 0.80
    LEXICAL_WEIGHT = 0.20

    _TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
    _STOP_WORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can",
        "for", "from", "how", "i", "in", "is", "it", "of", "on",
        "or", "the", "to", "what", "when", "where", "which",
        "who", "why", "with", "does", "do", "under", "about",
    }

    @classmethod
    def _tokens(cls, text: str) -> set[str]:
        return {
            token.casefold()
            for token in cls._TOKEN_PATTERN.findall(text)
            if token.casefold() not in cls._STOP_WORDS
        }

    def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        *,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return copied results ordered by hybrid relevance score."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(results, list):
            raise TypeError("results must be a list.")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer or None.")

        query_tokens = self._tokens(query)
        ranked: list[tuple[int, dict[str, Any]]] = []

        for original_rank, item in enumerate(results, start=1):
            if not isinstance(item, dict):
                raise TypeError("Each retrieval result must be a dictionary.")

            similarity = item.get("similarity_score", 0.0)
            if isinstance(similarity, bool) or not isinstance(similarity, Real):
                raise ValueError(
                    f"Result at index {original_rank - 1} has an invalid similarity_score."
                )
            similarity = max(-1.0, min(1.0, float(similarity)))

            text = item.get("text", "")
            if not isinstance(text, str):
                raise TypeError("Retrieval result text must be a string.")

            if query_tokens:
                document_tokens = self._tokens(text)
                lexical_score = len(query_tokens & document_tokens) / len(query_tokens)
            else:
                lexical_score = 0.0

            # Keep semantic relevance dominant; lexical overlap is a
            # secondary signal for policy names, thresholds and terms.
            semantic_normalized = (similarity + 1.0) / 2.0
            rerank_score = (
                self.SEMANTIC_WEIGHT * semantic_normalized
                + self.LEXICAL_WEIGHT * lexical_score
            )

            enriched = dict(item)
            enriched["original_rank"] = original_rank
            enriched["lexical_score"] = round(lexical_score, 6)
            enriched["rerank_score"] = round(rerank_score, 6)
            ranked.append((original_rank, enriched))

        ranked.sort(
            key=lambda pair: (-pair[1]["rerank_score"], pair[0])
        )

        output = []
        for reranked_rank, (_, item) in enumerate(ranked, start=1):
            item["reranked_rank"] = reranked_rank
            output.append(item)

        return output[:top_k] if top_k is not None else output
