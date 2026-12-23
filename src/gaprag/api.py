"""FastAPI service exposing the RAG pipeline.

Endpoints:
- ``GET  /health``      — liveness + whether an index is present (no model load).
- ``POST /chat``        — ask a question; returns answer, citations and the request trace.
- ``POST /chat/stream`` — same, as Server-Sent Events: one event per graph node, then ``done``.
- ``POST /ingest``      — (re)build the vector index from the corpus.

Pass the returned ``session_id`` back to continue a conversation.
"""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .ingest import ingest
from .memory import InMemoryConversationRepository
from .observability import configure_logging
from .rag import RAGPipeline, RAGResponse, build_pipeline

_pipeline: RAGPipeline | None = None
_conversations = InMemoryConversationRepository()  # outlives pipeline rebuilds on /ingest


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(json_logs=get_settings().json_logs)
    yield


app = FastAPI(
    title="Observable RAG",
    version=__version__,
    description="Evaluated, observable RAG service.",
    lifespan=lifespan,
)


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = build_pipeline(conversations=_conversations)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _pipeline


# -- schemas ------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, examples=["What is RAG and when should I use it?"])
    top_k: int | None = Field(default=None, ge=1, le=20)
    session_id: str | None = Field(default=None, max_length=64)


class CitationModel(BaseModel):
    chunk_id: str
    source: str
    heading: str
    score: float
    snippet: str


class TraceModel(BaseModel):
    request_id: str
    route: str
    route_reason: str
    retrieved_ids: list[str]
    router_ms: float
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str
    embedding_model: str
    prompt_version: str
    guardrails: list[str]
    cost_usd: float


class ChatResponse(BaseModel):
    answer: str
    route: str
    session_id: str
    citations: list[CitationModel]
    trace: TraceModel


def _to_response(result: RAGResponse) -> ChatResponse:
    return ChatResponse(
        answer=result.answer,
        route=result.route,
        session_id=result.session_id,
        citations=[CitationModel(**c.__dict__) for c in result.citations],
        # Extra trace fields (query, answer) are dropped: already in request/response.
        trace=TraceModel.model_validate(result.trace.to_dict()),
    )


# -- endpoints ----------------------------------------------------------------
@app.get("/")
def root() -> dict:
    return {"name": "Observable RAG", "version": __version__, "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    index_ready = (settings.index_dir / "chunks.json").exists()
    return {
        "status": "ok",
        "index_ready": index_ready,
        "llm_provider": settings.llm_provider,
        "embedding_provider": settings.embedding_provider,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    session_id = request.session_id or uuid.uuid4().hex
    result = get_pipeline().answer(request.query, top_k=request.top_k, session_id=session_id)
    return _to_response(result)


@app.post("/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    """SSE progress per graph node (``route``, ``retrieve``, ...), then ``done``.

    ponytail: node-level events, not token-level; the answer arrives whole in the
    ``generate`` event. Token streaming needs a ``stream()`` method on each provider.
    Note API Gateway HTTP API + Lambda buffers the body, so SSE only streams on a
    long-running server (Uvicorn/containers).
    """
    pipeline = get_pipeline()  # fail with 503 before the stream starts
    session_id = request.session_id or uuid.uuid4().hex

    def events():
        for node, update in pipeline.stream(request.query, request.top_k, session_id):
            if node == "done":
                data = _to_response(update).model_dump()
            else:  # retrieved chunks are summarized as ids; the full list comes in "done"
                data = {
                    k: [rc.chunk.id for rc in v] if k == "retrieved" else v
                    for k, v in update.items()
                }
            yield f"event: {node}\ndata: {json.dumps(data)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/ingest")
def rebuild_index() -> dict:
    global _pipeline
    stats = ingest()
    _pipeline = None  # force rebuild on next request so the new index is picked up
    return stats.__dict__
