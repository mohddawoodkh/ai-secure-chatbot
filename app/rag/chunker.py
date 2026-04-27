"""
Text chunking strategies for the RAG ingestion pipeline.

Uses a recursive character splitter with configurable size and overlap,
preserving sentence boundaries where possible to improve retrieval quality.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    content: str
    index: int
    source: str
    page: int | None = None
    char_start: int = 0
    char_end: int = 0


class RecursiveCharacterChunker:
    """
    Splits text by progressively smaller delimiters until chunks are
    within the target size. Mirrors LangChain's strategy but is
    self-contained with no extra dependency.
    """

    _SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ── Public API ────────────────────────────────────────────────────────────

    def split(self, text: str, source: str, page: int | None = None) -> List[Chunk]:
        """Split *text* into overlapping chunks."""
        raw = self._recursive_split(text, self._SEPARATORS)
        merged = self._merge_splits(raw)
        return [
            Chunk(
                content=c,
                index=i,
                source=source,
                page=page,
                char_start=text.find(c),
                char_end=text.find(c) + len(c),
            )
            for i, c in enumerate(merged)
        ]

    # ── Internals ─────────────────────────────────────────────────────────────

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if not separators:
            return [text]

        sep, *rest = separators
        splits = re.split(re.escape(sep), text) if sep else list(text)

        result: List[str] = []
        for split in splits:
            if len(split) <= self.chunk_size:
                result.append(split)
            else:
                result.extend(self._recursive_split(split, rest))
        return [s for s in result if s.strip()]

    def _merge_splits(self, splits: List[str]) -> List[str]:
        """Combine small splits into chunks respecting size + overlap."""
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for split in splits:
            split_len = len(split)
            if current_len + split_len > self.chunk_size and current:
                chunks.append(" ".join(current))
                # Keep overlap
                while current and current_len > self.chunk_overlap:
                    removed = current.pop(0)
                    current_len -= len(removed)
            current.append(split)
            current_len += split_len

        if current:
            chunks.append(" ".join(current))

        return chunks
