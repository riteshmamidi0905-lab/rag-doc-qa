"""Retriever: wraps the index over a corpus of chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .chunking import Chunk
from .index import TfidfIndex


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever:
    """Indexes chunks and returns the most relevant ones for a query."""

    def __init__(self) -> None:
        self._index = TfidfIndex()
        self._chunks: Dict[str, Chunk] = {}

    def add_chunks(self, chunks: List[Chunk]) -> None:
        for ch in chunks:
            if ch.chunk_id in self._chunks:
                raise ValueError(f"Duplicate chunk_id: {ch.chunk_id}")
            self._chunks[ch.chunk_id] = ch
            self._index.add(ch.chunk_id, ch.text)

    def __len__(self) -> int:
        return len(self._chunks)

    def retrieve(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        results = self._index.search(query, top_k=top_k)
        return [RetrievedChunk(chunk=self._chunks[cid], score=score) for cid, score in results]
