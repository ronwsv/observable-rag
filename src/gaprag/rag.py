"""The RAG service facade: send a message, get an answer.

:class:`RAGPipeline` hides the LangGraph orchestrator (:mod:`gaprag.graph`) behind
``answer()`` / ``stream()``. It owns what surrounds a single graph run: loading and
saving conversation history, creating the request trace, and emitting it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from .config import Settings, get_settings
from .graph import build_rag_graph
from .memory import ConversationRepository, InMemoryConversationRepository
from .observability import RequestTrace
from .prompts import PROMPT_VERSION
from .providers import (
    EmbeddingProvider,
    LLMProvider,
    ResilientLLM,
    build_embedding_provider,
    build_llm_provider,
)
from .retriever import CrossEncoderReranker, Retriever
from .router import Router
from .store import VectorStore


@dataclass
class Citation:
    chunk_id: str
    source: str
    heading: str
    score: float
    snippet: str


@dataclass
class RAGResponse:
    answer: str
    route: str
    citations: list[Citation] = field(default_factory=list)
    trace: RequestTrace | None = None
    session_id: str | None = None


class RAGPipeline:
    """End-to-end RAG: guardrails, agentic routing, grounded retrieval + generation."""

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        router: Router | None = None,
        top_k: int = 4,
        small_llm: LLMProvider | None = None,
        conversations: ConversationRepository | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.small_llm = small_llm or llm
        self.router = router or Router(self.small_llm)
        self.top_k = top_k
        self.conversations = conversations or InMemoryConversationRepository()
        self.graph = build_rag_graph(retriever, llm, self.router, self.small_llm)

    def stream(
        self, query: str, top_k: int | None = None, session_id: str | None = None
    ) -> Iterator[tuple[str, dict | RAGResponse]]:
        """Yield ``(node, update)`` as each graph node finishes, then ``("done", RAGResponse)``."""
        state = {
            "query": query,
            "top_k": top_k or self.top_k,
            "history": self.conversations.history(session_id) if session_id else [],
            "trace": RequestTrace(
                query=query,
                session_id=session_id or "",
                model=getattr(self.llm, "model", ""),
                embedding_model=getattr(self.retriever.embedder, "model", ""),
                prompt_version=PROMPT_VERSION,
            ),
        }
        for step in self.graph.stream(state, stream_mode="updates"):
            for node, update in step.items():
                state.update(update or {})
                yield node, update or {}
        yield "done", self._finish(state, session_id)

    def answer(
        self, query: str, top_k: int | None = None, session_id: str | None = None
    ) -> RAGResponse:
        *_, (_, response) = self.stream(query, top_k=top_k, session_id=session_id)
        return response

    def _finish(self, state: dict, session_id: str | None) -> RAGResponse:
        trace: RequestTrace = state["trace"]
        trace.route, trace.answer = state["route"], state["answer"]
        trace.emit()
        if session_id and trace.route != "blocked":
            self.conversations.append(session_id, state["query"], trace.answer)
        citations = [
            Citation(
                chunk_id=rc.chunk.id,
                source=rc.chunk.source,
                heading=rc.chunk.heading,
                score=rc.score,
                snippet=rc.chunk.text[:160].strip(),
            )
            for rc in state.get("retrieved", [])
        ]
        return RAGResponse(trace.answer, trace.route, citations, trace, session_id)


def build_pipeline(
    settings: Settings | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
    llm: LLMProvider | None = None,
    conversations: ConversationRepository | None = None,
) -> RAGPipeline:
    """Construct a pipeline from settings, loading the persisted index from disk."""
    settings = settings or get_settings()
    embedder = embedder or build_embedding_provider(
        settings.embedding_provider, settings.embedding_model, region=settings.aws_region
    )
    small_llm = llm
    if llm is None:

        def make(model: str) -> LLMProvider:
            return build_llm_provider(
                settings.llm_provider,
                model,
                ollama_base_url=settings.ollama_base_url,
                timeout=settings.request_timeout,
                region=settings.aws_region,
            )

        fallback = make(settings.llm_fallback_model) if settings.llm_fallback_model else None
        llm = small_llm = ResilientLLM(
            make(settings.llm_model), fallback, retries=settings.llm_retries
        )
        if settings.llm_small_model:  # a failing small model falls back to the main one
            small_llm = ResilientLLM(
                make(settings.llm_small_model), llm, retries=settings.llm_retries
            )
    store = VectorStore.load(settings.index_dir)
    retriever = build_retriever(settings, store, embedder)
    return RAGPipeline(
        retriever,
        llm,
        Router(small_llm),
        top_k=settings.top_k,
        small_llm=small_llm,
        conversations=conversations,
    )


def build_retriever(settings: Settings, store: VectorStore, embedder: EmbeddingProvider):
    """The retriever the settings ask for. Shared by the pipeline and the eval harness."""
    if settings.retriever == "langchain":
        from .langchain_retriever import LangChainRetriever

        return LangChainRetriever(store.chunks, embedder)
    reranker = CrossEncoderReranker(settings.reranker_model) if settings.reranker_model else None
    return Retriever(store, embedder, hybrid=settings.hybrid_search, reranker=reranker)
