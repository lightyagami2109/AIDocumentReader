from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

import faiss
import numpy as np


@dataclass
class RAGStore:
    """
    Super simple in-memory store (good enough for a student demo).
    Keeps FAISS index + matching chunk texts.
    """

    index: Optional[faiss.IndexFlatIP] = None
    chunks: Optional[List[str]] = None
    embeddings: Optional[np.ndarray] = None  # (n, dim) float32, normalized

    def is_ready(self) -> bool:
        return self.index is not None and self.chunks is not None and len(self.chunks) > 0

    def build(self, embeddings: np.ndarray, chunks: List[str]) -> None:
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be 2D (n, dim)")
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Chunks count must match embeddings count")

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # inner product (works like cosine if normalized)
        self.index.add(embeddings)
        self.chunks = chunks
        self.embeddings = embeddings

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[int, float, str]]:
        if not self.is_ready():
            raise RuntimeError("RAG store not ready. Upload a PDF first.")

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)

        scores, idxs = self.index.search(query_embedding, top_k)
        results: List[Tuple[int, float, str]] = []
        for i, score in zip(idxs[0].tolist(), scores[0].tolist()):
            if i == -1:
                continue
            results.append((i, float(score), self.chunks[i]))
        return results

