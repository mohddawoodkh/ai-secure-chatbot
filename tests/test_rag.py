"""
Unit tests for the RAG chunker.  No external dependencies.
"""

import pytest

from app.rag.chunker import RecursiveCharacterChunker


@pytest.fixture
def chunker() -> RecursiveCharacterChunker:
    return RecursiveCharacterChunker(chunk_size=200, chunk_overlap=20)


def test_short_text_single_chunk(chunker: RecursiveCharacterChunker) -> None:
    text = "Hello world."
    chunks = chunker.split(text, source="test.txt")
    assert len(chunks) == 1
    assert chunks[0].content == "Hello world."


def test_long_text_multiple_chunks(chunker: RecursiveCharacterChunker) -> None:
    text = " ".join(["word"] * 500)  # 2500 chars
    chunks = chunker.split(text, source="long.txt")
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.content) <= chunker.chunk_size + 50  # allow small overrun


def test_chunk_metadata(chunker: RecursiveCharacterChunker) -> None:
    chunks = chunker.split("Some text here.", source="doc.pdf", page=3)
    assert all(c.source == "doc.pdf" for c in chunks)
    assert all(c.page == 3 for c in chunks)
    assert chunks[0].index == 0


def test_chunk_indices_sequential(chunker: RecursiveCharacterChunker) -> None:
    text = ". ".join([f"Sentence number {i}" for i in range(50)])
    chunks = chunker.split(text, source="test.txt")
    for i, chunk in enumerate(chunks):
        assert chunk.index == i


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        RecursiveCharacterChunker(chunk_size=100, chunk_overlap=100)


def test_empty_text_returns_no_chunks(chunker: RecursiveCharacterChunker) -> None:
    chunks = chunker.split("   \n\n  ", source="empty.txt")
    assert chunks == []
