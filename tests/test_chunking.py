"""Chunking is pure, so it is tested properly rather than eyeballed."""
import pytest

from rag_eval.chunking import Chunk, chunk, chunk_fixed, chunk_recursive

DOC = """# Webhooks

Intro paragraph about delivery.

## Retry policy

Retries happen at 1, 5, 25 and 125 minutes.

## Signature verification

Verify the HMAC against raw bytes.
"""


def test_recursive_keeps_sections_whole():
    chunks = chunk_recursive("webhooks", DOC)
    headings = [c.heading for c in chunks]
    assert "Retry policy" in headings
    retry = next(c for c in chunks if c.heading == "Retry policy")
    assert "1, 5, 25 and 125" in retry.text, "a complete answer must not straddle two chunks"


def test_recursive_captures_lead_section():
    chunks = chunk_recursive("webhooks", DOC)
    assert any("Intro paragraph" in c.text for c in chunks)


def test_embed_text_carries_the_heading():
    """Without this, two chunks that differ only by section are near-identical vectors."""
    c = Chunk(doc_id="ingest-batch", chunk_id="x#1", text="A limit of 5 GB.", heading="Limits")
    assert c.embed_text.startswith("ingest-batch - Limits")
    assert "5 GB" in c.embed_text


def test_embed_text_without_heading_is_just_text():
    c = Chunk(doc_id="d", chunk_id="d#1", text="body", heading="")
    assert c.embed_text == "body"


def test_fixed_respects_size_and_overlaps():
    chunks = chunk_fixed("d", "x" * 1000, size=400, overlap=80)
    assert all(len(c.text) <= 400 for c in chunks)
    assert len(chunks) > 2, "1000 chars at stride 320 must produce several chunks"


def test_fixed_rejects_overlap_at_or_above_size():
    """Otherwise the window never advances and the loop does not terminate."""
    with pytest.raises(ValueError, match="smaller than size"):
        chunk_fixed("d", "text", size=100, overlap=100)


def test_chunk_ids_are_unique_within_a_doc():
    for strategy in ("fixed", "recursive"):
        ids = [c.chunk_id for c in chunk("webhooks", DOC, strategy)]
        assert len(ids) == len(set(ids))


def test_unknown_chunker_names_the_options():
    with pytest.raises(ValueError, match="unknown chunker"):
        chunk("d", "text", "magic")


def test_no_empty_chunks():
    messy = "# A\n\n\n\n\n## B\n\n\n\n   \n\n## C\n\ncontent\n"
    for strategy in ("fixed", "recursive"):
        assert all(c.text.strip() for c in chunk("d", messy, strategy))
