"""Chunking strategies.

There is more than one here on purpose. Chunk size and boundary choice change retrieval
quality more than most model choices do, and the only way to know which is better for a
given corpus is to measure both. `evals/run_evals.py` sweeps these and prints the numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    heading: str

    @property
    def embed_text(self) -> str:
        """What actually gets embedded.

        The heading is prepended so a chunk carries its own context. Without it, a chunk
        reading 'A single job accepts a file up to 5 GB' is indistinguishable between the
        batch and streaming documents, which is exactly the confusion the eval set probes.
        """
        return f"{self.doc_id} - {self.heading}\n\n{self.text}" if self.heading else self.text


def _norm(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.strip())


def _sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) pairs, keeping the lead section."""
    out: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []
    for line in _norm(text).splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            if buf and "".join(buf).strip():
                out.append((heading, "\n".join(buf).strip()))
            heading = m.group(2).strip()
            buf = []
        else:
            buf.append(line)
    if buf and "".join(buf).strip():
        out.append((heading, "\n".join(buf).strip()))
    return out


def chunk_fixed(doc_id: str, text: str, size: int = 400, overlap: int = 80) -> list[Chunk]:
    """Fixed character windows, ignoring document structure.

    The naive baseline. It is here to be beaten, and to show by how much.
    """
    body = _norm(text)
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    start = 0
    while start < len(body):
        window = body[start : start + size]
        if window.strip():
            chunks.append(
                Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#f{len(chunks)}",
                      text=window.strip(), heading="")
            )
        if start + size >= len(body):
            break
        start += size - overlap
    return chunks


def chunk_recursive(doc_id: str, text: str, size: int = 600, overlap: int = 100) -> list[Chunk]:
    """Respect headings first, then paragraphs, then fall back to characters.

    Sections smaller than `size` stay whole, which keeps a complete answer in one chunk
    instead of straddling two.
    """
    chunks: list[Chunk] = []
    for heading, body in _sections(text):
        if len(body) <= size:
            chunks.append(
                Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#r{len(chunks)}",
                      text=body, heading=heading)
            )
            continue
        # too long: pack paragraphs up to `size`, carrying overlap between pieces
        parts: list[str] = []
        current = ""
        for para in re.split(r"\n\s*\n", body):
            para = para.strip()
            if not para:
                continue
            if current and len(current) + len(para) + 2 > size:
                parts.append(current)
                current = (current[-overlap:] + "\n\n" + para) if overlap else para
            else:
                current = f"{current}\n\n{para}" if current else para
        if current:
            parts.append(current)
        for part in parts:
            chunks.append(
                Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#r{len(chunks)}",
                      text=part.strip(), heading=heading)
            )
    return chunks


CHUNKERS = {"fixed": chunk_fixed, "recursive": chunk_recursive}


def chunk(doc_id: str, text: str, strategy: str) -> list[Chunk]:
    try:
        fn = CHUNKERS[strategy]
    except KeyError:
        raise ValueError(f"unknown chunker {strategy!r}; have {sorted(CHUNKERS)}") from None
    return fn(doc_id, text)
