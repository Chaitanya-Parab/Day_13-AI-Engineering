"""FAISS retrieval with cosine scoring and paragraph metadata filters."""

from collections.abc import Collection
from typing import Any

import faiss
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from pdf_processor import Paragraph


class ParagraphSearch:
    """Search paragraph embeddings while keeping their metadata aligned."""

    def __init__(
        self, paragraphs: list[Paragraph], embeddings: np.ndarray
    ) -> None:
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(paragraphs):
            raise ValueError("Each paragraph must have exactly one embedding.")
        if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
            raise ValueError("Embeddings must have a non-zero dimension and be finite.")
        if not paragraphs:
            raise ValueError("At least one paragraph is required to build the index.")

        self.paragraphs = paragraphs
        self.embeddings = np.ascontiguousarray(normalize(vectors, norm="l2"))
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.3,
        document_ids: Collection[str] | None = None,
        page_numbers: Collection[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the highest-scoring matches that pass filters and threshold."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between -1.0 and 1.0.")

        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.embeddings.shape[1]:
            raise ValueError("The query embedding dimension does not match the index.")
        if not np.isfinite(query).all():
            raise ValueError("The query embedding must contain only finite values.")
        query = np.ascontiguousarray(normalize(query, norm="l2"))

        # Fetch the complete ranking so filters are applied before top-k.
        _, faiss_indices = self.index.search(query, len(self.paragraphs))
        candidate_indices = [
            int(index)
            for index in faiss_indices[0]
            if index >= 0
            and (document_ids is None or self.paragraphs[int(index)]["document_id"] in document_ids)
            and (page_numbers is None or self.paragraphs[int(index)]["page_number"] in page_numbers)
        ]
        if not candidate_indices:
            return []

        scores = cosine_similarity(
            query, self.embeddings[candidate_indices]
        )[0]
        ranked = sorted(
            zip(candidate_indices, scores),
            key=lambda result: (-float(result[1]), result[0]),
        )

        results = []
        for paragraph_index, score in ranked:
            similarity = float(score)
            if similarity < threshold:
                continue
            result = dict(self.paragraphs[paragraph_index])
            result["similarity_score"] = similarity
            results.append(result)
            if len(results) == top_k:
                break

        return results
