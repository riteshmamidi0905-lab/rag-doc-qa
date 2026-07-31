"""Document chunking utilities.

Splits long documents into overlapping, sentence-aware chunks so that retrieval
returns coherent passages rather than arbitrary mid-sentence fragments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    """A retrievable passage of text with provenance back to its source doc."""

    text: str
    doc_id: str
    chunk_id: str
    metadata: Dict[str, object] = field(default_factory=dict)


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def chunk_text(
    text: str,
    doc_id: str,
    max_words: int = 120,
    overlap_sentences: int = 1,
    metadata: Dict[str, object] | None = None,
) -> List[Chunk]:
    """Chunk a document into sentence-aware windows.

    Sentences are packed into a chunk until ``max_words`` is reached; the next
    chunk restarts with ``overlap_sentences`` trailing sentences so context is
    not lost at boundaries.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    current: List[str] = []
    current_words = 0
    idx = 0

    def flush() -> None:
        nonlocal current, current_words, idx
        if not current:
            return
        chunk = Chunk(
            text=" ".join(current),
            doc_id=doc_id,
            chunk_id=f"{doc_id}::{idx}",
            metadata=dict(metadata or {}),
        )
        chunks.append(chunk)
        idx += 1

    for sentence in sentences:
        words = len(sentence.split())
        if current and current_words + words > max_words:
            flush()
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(s.split()) for s in current)
        current.append(sentence)
        current_words += words
    flush()
    return chunks
