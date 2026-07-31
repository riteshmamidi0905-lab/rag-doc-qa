"""ragqa — a small, dependency-light Retrieval-Augmented Q&A engine.

The package implements the full RAG loop end to end:

    documents --> chunking --> TF-IDF index --> retrieval --> answer

It runs fully offline with a from-scratch TF-IDF retriever and an extractive
answerer (no API keys required), and exposes a pluggable ``generator`` hook so
an LLM can be dropped in for abstractive answers when desired.
"""

from .chunking import Chunk, chunk_text
from .index import TfidfIndex
from .retriever import Retriever, RetrievedChunk
from .pipeline import RAGPipeline, Answer

__all__ = [
    "Chunk",
    "chunk_text",
    "TfidfIndex",
    "Retriever",
    "RetrievedChunk",
    "RAGPipeline",
    "Answer",
]

__version__ = "0.1.0"
