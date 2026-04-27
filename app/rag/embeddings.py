"""
Embedding service wrapper.

Wraps the OpenAI embeddings API with batching, retry logic, and
a thin caching layer so repeated identical strings don't cost tokens.
"""

from __future__ import annotations

import asyncio
import hashlib
from functools import lru_cache
from typing import List

from openai import AsyncOpenAI

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

_EMBED_BATCH_SIZE = 512  # OpenAI max is 2048 inputs, keep conservative


class EmbeddingService:
    def __init__(self) -> None:
        self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        self._model = settings.EMBEDDING_MODEL
        self._cache: dict[str, List[float]] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    async def embed(self, text: str) -> List[float]:
        """Embed a single string (cached)."""
        key = self._hash(text)
        if key not in self._cache:
            self._cache[key] = (await self._embed_batch([text]))[0]
        return self._cache[key]

    async def embed_many(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of strings, batching as needed."""
        results: List[List[float]] = [[] for _ in texts]
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        for i, text in enumerate(texts):
            key = self._hash(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            batches = [
                uncached_texts[i : i + _EMBED_BATCH_SIZE]
                for i in range(0, len(uncached_texts), _EMBED_BATCH_SIZE)
            ]
            embeddings: List[List[float]] = []
            for batch in batches:
                embeddings.extend(await self._embed_batch(batch))

            for idx, (orig_idx, text) in enumerate(zip(uncached_indices, uncached_texts)):
                self._cache[self._hash(text)] = embeddings[idx]
                results[orig_idx] = embeddings[idx]

        return results

    # ── Internals ─────────────────────────────────────────────────────────────

    async def _embed_batch(self, texts: List[str], retries: int = 3) -> List[List[float]]:
        for attempt in range(retries):
            try:
                response = await self._client.embeddings.create(
                    model=self._model,
                    input=texts,
                    encoding_format="float",
                )
                return [item.embedding for item in response.data]
            except Exception as exc:
                if attempt == retries - 1:
                    logger.error("embedding_failed", error=str(exc), attempt=attempt)
                    raise
                await asyncio.sleep(2**attempt)
        return []  # unreachable

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
