"""
Document ingestion pipeline.

Supports PDF and plain-text files.  Extracted text is chunked, embedded,
and persisted to the FAISS index so it can be retrieved at query time.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import List, Tuple

import pypdf

from app.core.config import get_settings
from app.core.logging import get_logger
from app.rag.chunker import Chunk, RecursiveCharacterChunker
from app.rag.embeddings import get_embedding_service
from app.rag.retriever import get_vector_store

logger = get_logger(__name__)
settings = get_settings()


class DocumentIngestionPipeline:
    """
    Orchestrates the full ingestion flow:
      file bytes → text extraction → chunking → embedding → index upsert
    """

    def __init__(self) -> None:
        self._chunker = RecursiveCharacterChunker(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        self._embedding_svc = get_embedding_service()
        self._vector_store = get_vector_store()

    async def ingest(self, filename: str, content: bytes) -> Tuple[int, str]:
        """
        Returns (chunks_created, status_message).
        Raises on unrecoverable errors.
        """
        suffix = Path(filename).suffix.lower()

        if suffix == ".pdf":
            pages = self._extract_pdf(content, filename)
        elif suffix in {".txt", ".md", ".rst"}:
            pages = [(content.decode("utf-8", errors="replace"), None)]
        else:
            raise ValueError(f"Unsupported file type: {suffix!r}")

        all_chunks: List[Chunk] = []
        for text, page_num in pages:
            chunks = self._chunker.split(text, source=filename, page=page_num)
            all_chunks.extend(chunks)

        if not all_chunks:
            return 0, "No text content found in document"

        texts = [c.content for c in all_chunks]
        embeddings = await self._embedding_svc.embed_many(texts)

        metadatas = [
            {"source": c.source, "page": c.page, "chunk_index": c.index}
            for c in all_chunks
        ]
        self._vector_store.add(texts, embeddings, metadatas)

        logger.info(
            "ingestion_complete",
            filename=filename,
            chunks=len(all_chunks),
        )
        return len(all_chunks), "ok"

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_pdf(content: bytes, filename: str) -> List[Tuple[str, int]]:
        pages: List[Tuple[str, int]] = []
        try:
            reader = pypdf.PdfReader(io.BytesIO(content))
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append((text, page_num))
        except Exception as exc:
            logger.warning("pdf_extraction_error", filename=filename, error=str(exc))
        return pages


_pipeline: DocumentIngestionPipeline | None = None


def get_ingestion_pipeline() -> DocumentIngestionPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = DocumentIngestionPipeline()
    return _pipeline
