"""Local sentence-transformer model loading and embedding helpers."""

from typing import Any

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_embedding_model() -> Any:
    """Load the sentence-transformer model locally (downloaded on first use)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def create_embeddings(texts: list[str], model: Any) -> np.ndarray:
    """Encode text into normalized float32 vectors for cosine retrieval."""
    if not texts:
        raise ValueError("At least one paragraph or query is required.")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)
