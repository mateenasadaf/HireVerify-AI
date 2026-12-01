import pytest

from backend.app.rag.text_chunker import TextChunker


def test_empty_text_returns_no_chunks():
    chunker = TextChunker()

    assert chunker._split("") == []
    assert chunker._split("   ") == []


def test_short_text_returns_one_chunk():
    chunker = TextChunker(
        chunk_size=1200,
        overlap=180,
    )

    text = "This is a short policy document."

    chunks = chunker._split(text)

    assert chunks == [text]


def test_chunk_size_is_never_exceeded():
    chunker = TextChunker(
        chunk_size=200,
        overlap=40,
    )

    text = "This is a long sentence. " * 100

    chunks = chunker._split(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_configured_overlap_is_preserved():
    chunker = TextChunker(
        chunk_size=200,
        overlap=40,
    )

    text = " ".join(
        f"policyword{i}" for i in range(100)
    )

    chunks = chunker._split(text)

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        assert previous[-40:] == current[:40]


def test_default_overlap_is_preserved():
    chunker = TextChunker()

    text = " ".join(
        f"regulationword{i}" for i in range(300)
    )

    chunks = chunker._split(text)

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        assert previous[-180:] == current[:180]


def test_long_unbroken_text_uses_character_fallback():
    chunker = TextChunker(
        chunk_size=100,
        overlap=20,
    )

    text = "A" * 350

    chunks = chunker._split(text)

    assert all(len(chunk) <= 100 for chunk in chunks)

    for previous, current in zip(chunks, chunks[1:]):
        assert previous[-20:] == current[:20]


def test_paragraph_boundaries_are_preferred():
    chunker = TextChunker(
        chunk_size=200,
        overlap=30,
    )

    paragraph_one = "First paragraph. " * 6
    paragraph_two = "Second paragraph. " * 6
    paragraph_three = "Third paragraph. " * 6

    text = (
        paragraph_one.strip()
        + "\n\n"
        + paragraph_two.strip()
        + "\n\n"
        + paragraph_three.strip()
    )

    chunks = chunker._split(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_pages_are_chunked_independently():
    chunker = TextChunker(
        chunk_size=100,
        overlap=20,
    )

    pages = [
        {
            "page_number": 1,
            "text": "Page one content. " * 30,
        },
        {
            "page_number": 2,
            "text": "Page two content. " * 30,
        },
    ]

    chunks = chunker.chunk_pages(pages)

    page_one_chunks = [
        chunk for chunk in chunks
        if chunk.page_number == 1
    ]

    page_two_chunks = [
        chunk for chunk in chunks
        if chunk.page_number == 2
    ]

    assert page_one_chunks
    assert page_two_chunks

    assert all(
        chunk.page_number == 1
        for chunk in page_one_chunks
    )

    assert all(
        chunk.page_number == 2
        for chunk in page_two_chunks
    )

    for previous, current in zip(
        page_one_chunks,
        page_one_chunks[1:],
    ):
        assert previous.text[-20:] == current.text[:20]

    for previous, current in zip(
        page_two_chunks,
        page_two_chunks[1:],
    ):
        assert previous.text[-20:] == current.text[:20]


def test_chunk_indices_are_continuous_across_pages():
    chunker = TextChunker(
        chunk_size=100,
        overlap=20,
    )

    pages = [
        {
            "page_number": 1,
            "text": "First page. " * 30,
        },
        {
            "page_number": 2,
            "text": "Second page. " * 30,
        },
    ]

    chunks = chunker.chunk_pages(pages)

    indices = [
        chunk.chunk_index for chunk in chunks
    ]

    assert indices == list(range(len(chunks)))


def test_character_count_matches_chunk_text():
    chunker = TextChunker(
        chunk_size=150,
        overlap=30,
    )

    pages = [
        {
            "page_number": 1,
            "text": "A policy statement. " * 50,
        }
    ]

    chunks = chunker.chunk_pages(pages)

    for chunk in chunks:
        assert chunk.character_count == len(chunk.text)


def test_invalid_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=50, overlap=10)


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, overlap=100)


def test_negative_overlap_is_rejected():
    with pytest.raises(ValueError):
        TextChunker(chunk_size=200, overlap=-1)


def test_non_string_page_text_is_rejected():
    chunker = TextChunker()

    with pytest.raises(TypeError):
        chunker.chunk_pages([
            {
                "page_number": 1,
                "text": None,
            }
        ])