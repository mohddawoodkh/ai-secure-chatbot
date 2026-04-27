"""
FAISS-backed vector store + retrieval pipeline.

The store is persisted to disk so it survives restarts.
MMR (Maximal Marginal Relevance) de-duplicates semantically
redundant chunks to improve answer quality.
"""

from __future__ import annotations

import json
import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.schemas import RetrievedChunk

logger = get_logger(__name__)
settings = get_settings()

_DIMENSION = 1536  # text-embedding-3-small output dim


class FAISSVectorStore:
    """
    Wraps a flat L2 FAISS index with a parallel metadata store.
    Supports incremental adds and disk persistence.
    """

    def __init__(self, index_path: str) -> None:
        self._index_path = Path(index_path)
        self._meta_path = self._index_path.with_suffix(".meta.pkl")
        self._index: faiss.Index
        self._texts: List[str] = []
        self._metadatas: List[Dict[str, Any]] = []
        self._load_or_create()

    # ── Public API ────────────────────────────────────────────────────────────

    def add(
        self,
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        vectors = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._texts.extend(texts)
        self._metadatas.extend(metadatas)
        self._persist()
        logger.info("vector_store_add", count=len(texts), total=len(self._texts))

    def search(
        self, query_embedding: List[float], top_k: int = 5
    ) -> List[RetrievedChunk]:
        if len(self._texts) == 0:
            return []

        vector = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(vector)

        k = min(top_k * 2, len(self._texts))  # over-fetch for MMR
        distances, indices = self._index.search(vector, k)

        candidates: List[Tuple[int, float]] = [
            (int(idx), float(dist))
            for idx, dist in zip(indices[0], distances[0])
            if idx != -1
        ]

        selected = self._mmr(query_embedding, candidates, top_k=top_k)

        return [
            RetrievedChunk(
                content=self._texts[idx],
                source=self._metadatas[idx].get("source", "unknown"),
                score=round(score, 4),
                page=self._metadatas[idx].get("page"),
            )
            for idx, score in selected
        ]

    @property
    def document_count(self) -> int:
        return len(self._texts)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _load_or_create(self) -> None:
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        idx_file = self._index_path.with_suffix(".index")

        if idx_file.exists() and self._meta_path.exists():
            self._index = faiss.read_index(str(idx_file))
            with open(self._meta_path, "rb") as f:
                meta = pickle.load(f)
            self._texts = meta["texts"]
            self._metadatas = meta["metadatas"]
            logger.info("vector_store_loaded", docs=len(self._texts))
        else:
            self._index = faiss.IndexFlatIP(_DIMENSION)  # inner product on normalized = cosine
            logger.info("vector_store_created_fresh")

    def _persist(self) -> None:
        idx_file = self._index_path.with_suffix(".index")
        faiss.write_index(self._index, str(idx_file))
        with open(self._meta_path, "wb") as f:
            pickle.dump({"texts": self._texts, "metadatas": self._metadatas}, f)

    def _mmr(
        self,
        query_embedding: List[float],
        candidates: List[Tuple[int, float]],
        top_k: int,
        lambda_mult: float = 0.6,
    ) -> List[Tuple[int, float]]:
        """Maximal Marginal Relevance to diversify results."""
        if not candidates:
            return []

        q = np.array(query_embedding, dtype="float32")
        selected: List[Tuple[int, float]] = []
        remaining = list(candidates)

        while remaining and len(selected) < top_k:
            if not selected:
                best = max(remaining, key=lambda x: x[1])
            else:
                selected_vecs = np.array(
                    [self._get_vector(idx) for idx, _ in selected], dtype="float32"
                )
                best_score = -np.inf
                best = remaining[0]
                for idx, rel_score in remaining:
                    v = self._get_vector(idx)
                    redundancy = float(np.max(selected_vecs @ v))
                    score = lambda_mult * rel_score - (1 - lambda_mult) * redundancy
                    if score > best_score:
                        best_score = score
                        best = (idx, rel_score)

            selected.append(best)
            remaining = [r for r in remaining if r[0] != best[0]]

        return selected

    def _get_vector(self, idx: int) -> np.ndarray:
        """Reconstruct stored vector from FAISS (works for Flat indexes)."""
        vec = np.zeros((_DIMENSION,), dtype="float32")
        self._index.reconstruct(idx, vec)
        return vec


@lru_cache(maxsize=1)
def get_vector_store() -> FAISSVectorStore:
    return FAISSVectorStore(settings.FAISS_INDEX_PATH)
