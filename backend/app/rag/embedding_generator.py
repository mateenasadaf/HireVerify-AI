
from typing import Any

import numpy as np

from backend.app.rag.embedding_config import (
    EmbeddingConfig
)


class SentenceTransformerEncoder:
    """
    Wrapper around SentenceTransformer.

    The model is loaded only when the encoder is initialized.
    """

    def __init__(
        self,
        config: EmbeddingConfig
    ):

        config.validate()

        try:
            from sentence_transformers import (
                SentenceTransformer
            )

        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it using: "
                "pip install sentence-transformers"
            ) from error

        self.config = config

        self.model = SentenceTransformer(
            config.model_name,
            device=config.device
        )

        # Use the updated SentenceTransformer API.
        self.dimension = (
            self.model.get_embedding_dimension()
        )

        if self.dimension is None:
            raise RuntimeError(
                "Could not determine embedding dimension."
            )

        if self.dimension != config.expected_dimension:
            raise ValueError(
                f"Model dimension mismatch. "
                f"Expected {config.expected_dimension}, "
                f"received {self.dimension}."
            )

    def encode(
        self,
        texts: list[str]
    ) -> np.ndarray:
        """
        Convert a batch of text chunks into vectors.
        """

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        vectors = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=(
                self.config.normalize_embeddings
            )
        )

        return np.asarray(
            vectors,
            dtype=np.float32
        )


class EmbeddingGenerator:
    """
    Validates and generates embeddings using an encoder.
    """

    def __init__(
        self,
        config: EmbeddingConfig,
        encoder: Any | None = None
    ):

        config.validate()

        self.config = config

        self.encoder = (
            encoder
            if encoder is not None
            else SentenceTransformerEncoder(config)
        )

        self.dimension = int(
            self.encoder.dimension
        )

        if self.dimension != config.expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: "
                f"expected {config.expected_dimension}, "
                f"received {self.dimension}."
            )

    def validate_vectors(
        self,
        vectors: np.ndarray,
        expected_rows: int
    ) -> np.ndarray:
        """
        Validate embedding matrix structure and values.
        """

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        if vectors.ndim != 2:
            raise ValueError(
                "Embedding output must be a 2D matrix."
            )

        if vectors.shape[0] != expected_rows:
            raise ValueError(
                "Embedding row count mismatch. "
                f"Expected {expected_rows}, "
                f"received {vectors.shape[0]}."
            )

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                "Embedding dimension mismatch. "
                f"Expected {self.dimension}, "
                f"received {vectors.shape[1]}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embeddings contain NaN or infinite values."
            )

        norms = np.linalg.norm(
            vectors,
            axis=1
        )

        if np.any(norms <= 0):
            raise ValueError(
                "Embedding output contains zero vectors."
            )

        if self.config.normalize_embeddings:
            if not np.allclose(
                norms,
                1.0,
                atol=1e-3
            ):
                raise ValueError(
                    "Embeddings are not normalized "
                    "as configured."
                )

        return vectors

    def generate(
        self,
        texts: list[str]
    ) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        vectors = self.encoder.encode(texts)

        return self.validate_vectors(
            vectors,
            expected_rows=len(texts)
        )
