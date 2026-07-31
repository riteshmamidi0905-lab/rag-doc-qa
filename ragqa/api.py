"""FastAPI service exposing the RAG pipeline over HTTP.

Run:
    pip install fastapi uvicorn
    uvicorn ragqa.api:app --reload

Endpoints:
    POST /ingest   {"doc_id": "...", "text": "..."}      -> chunks indexed
    POST /query    {"question": "..."}                    -> answer + sources
    GET  /health

FastAPI is imported lazily so the core library and its tests have no web
dependency.
"""

from __future__ import annotations

from typing import List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Install web extras to use the API: pip install fastapi uvicorn pydantic"
    ) from exc

from .pipeline import RAGPipeline

app = FastAPI(title="ragqa", version="0.1.0",
              description="Retrieval-Augmented Q&A over your documents.")
_pipeline = RAGPipeline()


class IngestRequest(BaseModel):
    doc_id: str
    text: str


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int
    total_chunks: int


class QueryRequest(BaseModel):
    question: str


class SourceHit(BaseModel):
    chunk_id: str
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    confidence: float
    retrieved: List[SourceHit]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": len(_pipeline.retriever)}


@app.post("/ingest", response_model=IngestResponse)
def ingest(req: IngestRequest) -> IngestResponse:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")
    n = _pipeline.ingest(req.doc_id, req.text)
    return IngestResponse(doc_id=req.doc_id, chunks_indexed=n,
                          total_chunks=len(_pipeline.retriever))


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")
    result = _pipeline.query(req.question)
    return QueryResponse(
        question=result.question,
        answer=result.answer,
        sources=result.sources,
        confidence=round(result.confidence, 4),
        retrieved=[SourceHit(chunk_id=r.chunk.chunk_id, score=round(r.score, 4))
                   for r in result.retrieved],
    )
