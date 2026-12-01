
"""
Unsupported-question handling for HireVerify AI.

Checks whether retrieved knowledge-base evidence is sufficient
to proceed with grounded response generation.

This component does not call an LLM or modify ChromaDB.
"""

from numbers import Real
from typing import Any


class UnsupportedQuestionHandler:
    """Determines whether retrieved evidence is sufficient."""

    DEFAULT_MIN_SIMILARITY = 0.60

    UNSUPPORTED_MESSAGE = (
        "I could not find sufficient relevant information in the "
        "available knowledge base to answer this question reliably. "
        "Please try rephrasing your question or provide the relevant "
        "policy or institutional document."
    )

    def __init__(
        self,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ):
        if isinstance(min_similarity, bool) or not isinstance(
            min_similarity, Real
        ):
            raise TypeError("min_similarity must be a numeric value.")

        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError(
                "min_similarity must be between 0.0 and 1.0."
            )

        self.min_similarity = float(min_similarity)

    @staticmethod
    def _validate_context_result(context_result: Any) -> dict:
        if not isinstance(context_result, dict):
            raise TypeError("context_result must be a dictionary.")

        required_fields = {"status", "context", "sources"}
        missing_fields = required_fields - set(context_result)

        if missing_fields:
            raise ValueError(
                "Context result is missing required fields: "
                + ", ".join(sorted(missing_fields))
            )

        if not isinstance(context_result["status"], str):
            raise TypeError("Context status must be a string.")

        if not isinstance(context_result["context"], str):
            raise TypeError("Context must be a string.")

        if not isinstance(context_result["sources"], list):
            raise TypeError("Context sources must be a list.")

        return context_result

    @staticmethod
    def _validate_similarity_score(source: dict, index: int) -> float:
        score = source.get("similarity_score")

        if isinstance(score, bool) or not isinstance(score, Real):
            raise ValueError(
                f"Source at index {index} has an invalid "
                "or missing similarity_score."
            )

        score = float(score)

        if not -1.0 <= score <= 1.0:
            raise ValueError(
                f"Source at index {index} has a similarity_score "
                "outside the valid range [-1.0, 1.0]."
            )

        return score

    def evaluate(self, context_result: dict) -> dict:
        """
        Evaluate retrieved evidence before response generation.

        Returns:
            {
                "is_supported": bool,
                "reason": str,
                "message": str | None,
                "min_similarity": float,
                "best_similarity": float | None
            }
        """

        context_result = self._validate_context_result(
            context_result
        )

        if context_result["status"] != "success":
            return self._unsupported(
                reason="no_retrieval_results",
                best_similarity=None,
            )

        if not context_result["context"].strip():
            return self._unsupported(
                reason="empty_context",
                best_similarity=None,
            )

        sources = context_result["sources"]

        if not sources:
            return self._unsupported(
                reason="no_sources",
                best_similarity=None,
            )

        scores = []

        for index, source in enumerate(sources):
            if not isinstance(source, dict):
                raise TypeError(
                    f"Source at index {index} must be a dictionary."
                )

            scores.append(
                self._validate_similarity_score(source, index)
            )

        best_similarity = max(scores)

        if best_similarity < self.min_similarity:
            return self._unsupported(
                reason="insufficient_similarity",
                best_similarity=best_similarity,
            )

        return {
            "is_supported": True,
            "reason": "sufficient_retrieval_evidence",
            "message": None,
            "min_similarity": self.min_similarity,
            "best_similarity": best_similarity,
        }

    def _unsupported(
        self,
        reason: str,
        best_similarity: float | None,
    ) -> dict:
        return {
            "is_supported": False,
            "reason": reason,
            "message": self.UNSUPPORTED_MESSAGE,
            "min_similarity": self.min_similarity,
            "best_similarity": best_similarity,
        }
