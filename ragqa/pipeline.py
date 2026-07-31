"""RAGPipeline: ingest documents, retrieve context, and answer questions.

By default it produces an *extractive* answer (the best-supported sentences from
retrieved context) so the system is fully offline and citable. Supply a
``generator`` callable ``(question, context) -> str`` to switch to an LLM-backed
*abstractive* answer while keeping the same retrieval + citation scaffolding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .chunking import Chunk, chunk_text, split_sentences
from .index import tokenize
from .retriever import Retriever, RetrievedChunk

GeneratorFn = Callable[[str, str], str]


@dataclass
class Answer:
    question: str
    answer: str
    sources: List[str]
    retrieved: List[RetrievedChunk] = field(default_factory=list)
    confidence: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "confidence": round(self.confidence, 4),
            "retrieved": [
                {"chunk_id": r.chunk.chunk_id, "score": round(r.score, 4)}
                for r in self.retrieved
            ],
        }


class RAGPipeline:
    def __init__(
        self,
        generator: Optional[GeneratorFn] = None,
        max_words: int = 120,
        top_k: int = 4,
    ) -> None:
        self.retriever = Retriever()
        self.generator = generator
        self.max_words = max_words
        self.top_k = top_k

    def ingest(self, doc_id: str, text: str, metadata: Optional[Dict[str, object]] = None) -> int:
        chunks = chunk_text(text, doc_id=doc_id, max_words=self.max_words, metadata=metadata)
        self.retriever.add_chunks(chunks)
        return len(chunks)

    def ingest_many(self, docs: Dict[str, str]) -> int:
        return sum(self.ingest(doc_id, text) for doc_id, text in docs.items())

    def _extractive_answer(self, question: str, retrieved: List[RetrievedChunk]) -> str:
        """Pick the sentences from retrieved context that best overlap the query."""
        q_terms = set(tokenize(question))
        scored_sentences: List[tuple[float, str]] = []
        for r in retrieved:
            for sent in split_sentences(r.chunk.text):
                s_terms = set(tokenize(sent))
                if not s_terms:
                    continue
                overlap = len(q_terms & s_terms) / len(q_terms) if q_terms else 0.0
                # Weight by the chunk's retrieval score so context from the best
                # chunk is favored on ties.
                scored_sentences.append((overlap * (0.5 + r.score), sent))
        if not scored_sentences:
            return "I couldn't find an answer in the provided documents."
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top = [s for score, s in scored_sentences[:2] if score > 0]
        return " ".join(top) if top else "I couldn't find an answer in the provided documents."

    def query(self, question: str) -> Answer:
        retrieved = self.retriever.retrieve(question, top_k=self.top_k)
        if not retrieved:
            msg = (
                "No documents have been ingested yet."
                if len(self.retriever) == 0
                else "I couldn't find an answer in the provided documents."
            )
            return Answer(question=question, answer=msg,
                          sources=[], retrieved=[], confidence=0.0)

        context = "\n\n".join(f"[{r.chunk.chunk_id}] {r.chunk.text}" for r in retrieved)
        if self.generator is not None:
            answer_text = self.generator(question, context)
        else:
            answer_text = self._extractive_answer(question, retrieved)

        sources = sorted({r.chunk.doc_id for r in retrieved})
        confidence = retrieved[0].score if retrieved else 0.0
        return Answer(
            question=question,
            answer=answer_text,
            sources=sources,
            retrieved=retrieved,
            confidence=confidence,
        )
