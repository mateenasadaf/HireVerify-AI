
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EmbeddingConfig:
    """
    Configuration for HireVerify AI embedding generation.
    """

    model_name: str = (
        "sentence-transformers/"
        "paraphrase-multilingual-MiniLM-L12-v2"
    )

    expected_dimension: int = 384

    batch_size: int = 32

    normalize_embeddings: bool = True

    show_progress_bar: bool = True

    device: str | None = None

    knowledge_base_dir: Path = Path(
        "data/knowledge_base"
    )

    @property
    def chunks_path(self) -> Path:
        return (
            self.knowledge_base_dir
            / "chunks"
            / "chunks.jsonl"
        )

    @property
    def embeddings_dir(self) -> Path:
        return (
            self.knowledge_base_dir
            / "embeddings"
        )

    @property
    def vectors_path(self) -> Path:
        return (
            self.embeddings_dir
            / "embeddings.npy"
        )

    @property
    def manifest_path(self) -> Path:
        return (
            self.embeddings_dir
            / "embedding_manifest.jsonl"
        )

    @property
    def errors_path(self) -> Path:
        return (
            self.embeddings_dir
            / "embedding_errors.jsonl"
        )

    @property
    def summary_path(self) -> Path:
        return (
            self.embeddings_dir
            / "embedding_summary.json"
        )

    @property
    def model_config_path(self) -> Path:
        return (
            self.embeddings_dir
            / "model_config.json"
        )

    def validate(self) -> None:
        if not self.model_name.strip():
            raise ValueError(
                "Embedding model name cannot be empty."
            )

        if self.expected_dimension <= 0:
            raise ValueError(
                "Expected embedding dimension must be positive."
            )

        if self.batch_size <= 0:
            raise ValueError(
                "Batch size must be positive."
            )
