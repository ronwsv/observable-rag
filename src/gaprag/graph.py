"""LangGraph orchestration — the core of the application.

The orchestrator controls the flow; the LLM only reasons where a node asks it to::

    START → input_guard ─(blocked)──────────────────────────────→ END
                 └─→ route ─(direct)───────────→ generate ───────→ END
                        └─(retrieve)→ retrieve → generate → output_guard → END

Each node has a single responsibility and returns a partial state update. The
per-request :class:`~gaprag.observability.RequestTrace` travels in the state, and
every node records its own step (latency, tokens, guardrail flags) on it.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .guardrails import BLOCKED_ANSWER, check_input, check_output
from .observability import RequestTrace, timer
from .prompts import ANSWER_SYSTEM, DIRECT_SYSTEM
from .providers import LLMProvider
from .retriever import RetrievedChunk, Retriever
from .router import Router


class RagState(TypedDict, total=False):
    """Conversation/journey state threaded through the graph."""

    query: str
    history: list[dict]  # prior turns from the ConversationRepository
    top_k: int
    trace: RequestTrace
    route: str  # "blocked" | "retrieve" | "direct"
    retrieved: list[RetrievedChunk]
    answer: str


def _format_history(history: list[dict]) -> str:
    if not history:
        return ""
    lines = [f"{turn['role'].capitalize()}: {turn['content']}" for turn in history]
    return "Conversation so far:\n" + "\n".join(lines) + "\n\n"


def _retrieval_query(state: RagState) -> str:
    # ponytail: a follow-up ("and its cost?") is searched together with the previous
    # user question; swap for an LLM condense-question step if topic switches hurt recall.
    previous = [t["content"] for t in state.get("history", []) if t["role"] == "user"]
    return f"{previous[-1]} {state['query']}" if previous else state["query"]


def build_rag_graph(
    retriever: Retriever,
    llm: LLMProvider,
    router: Router | None = None,
    small_llm: LLMProvider | None = None,
):
    """Build and compile the RAG agent. ``small_llm`` answers the ``direct`` route."""
    small_llm = small_llm or llm
    router = router or Router(small_llm)

    def input_guard(state: RagState) -> dict:
        violation = check_input(state["query"])
        if violation is None:
            return {"route": "pending"}
        state["trace"].guardrails.append(violation)
        return {"route": "blocked", "answer": BLOCKED_ANSWER}

    def route(state: RagState) -> dict:
        trace = state["trace"]
        with timer() as elapsed:
            decision = router.route(state["query"])
        trace.router_ms, trace.route_reason = elapsed(), decision.reason
        if decision.usage:
            u = decision.usage
            trace.record(u.model or trace.model, u.prompt_tokens, u.completion_tokens)
        return {"route": decision.action}

    def retrieve(state: RagState) -> dict:
        trace = state["trace"]
        with timer() as elapsed:
            retrieved = retriever.retrieve(_retrieval_query(state), k=state.get("top_k", 4))
        trace.retrieval_ms = elapsed()
        trace.retrieved_ids = [rc.chunk.id for rc in retrieved]
        return {"retrieved": retrieved}

    def generate(state: RagState) -> dict:
        trace = state["trace"]
        history = _format_history(state.get("history", []))
        if state["route"] == "retrieve":
            context = "\n\n".join(
                f"[{rc.chunk.id}] ({rc.chunk.heading})\n{rc.chunk.text}"
                for rc in state.get("retrieved", [])
            )
            model, system = llm, ANSWER_SYSTEM
            user = f"{history}Context:\n{context}\n\nQuestion: {state['query']}"
        else:
            model, system, user = small_llm, DIRECT_SYSTEM, history + state["query"]
        with timer() as elapsed:
            result = model.complete(system, user, temperature=0.0)
        trace.generation_ms = elapsed()
        trace.model = result.model or trace.model
        trace.record(trace.model, result.prompt_tokens, result.completion_tokens)
        return {"answer": result.text}

    def output_guard(state: RagState) -> dict:
        answer, flags = check_output(state["answer"], state["trace"].retrieved_ids)
        state["trace"].guardrails.extend(flags)
        return {"answer": answer}

    builder = StateGraph(RagState)
    for name, node in [
        ("input_guard", input_guard),
        ("route", route),
        ("retrieve", retrieve),
        ("generate", generate),
        ("output_guard", output_guard),
    ]:
        builder.add_node(name, node)
    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard", lambda s: END if s["route"] == "blocked" else "route"
    )
    builder.add_conditional_edges(
        "route", lambda s: "retrieve" if s["route"] == "retrieve" else "generate"
    )
    builder.add_edge("retrieve", "generate")
    builder.add_conditional_edges(
        "generate", lambda s: "output_guard" if s["route"] == "retrieve" else END
    )
    builder.add_edge("output_guard", END)
    return builder.compile()
