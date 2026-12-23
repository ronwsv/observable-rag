"""Query router — the agent/tool-use layer.

Before retrieving, an LLM decides between two "tools": search the knowledge base
(``retrieve``) or answer directly (``direct``). This skips retrieval for small talk
and pure-reasoning requests, saving latency and cost, and avoids polluting simple
answers with irrelevant context. The model must reply with strict JSON; if parsing
fails for any reason, the router degrades gracefully to a safe heuristic.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .prompts import ROUTER_SYSTEM
from .providers import LLMProvider, LLMResult

ACTIONS = {"retrieve", "direct"}

_SMALLTALK = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|thx|bye|good (morning|afternoon|evening))\b", re.I
)
_JSON_RE = re.compile(r"\{.*\}", re.S)


@dataclass
class Route:
    action: str
    reason: str
    usage: LLMResult | None = None  # the router's own LLM call, for cost tracing


def _heuristic(query: str) -> Route:
    if _SMALLTALK.match(query):
        return Route("direct", "matched small-talk pattern")
    return Route("retrieve", "default to retrieval for informational queries")


class Router:
    """LLM-based router with a deterministic heuristic fallback."""

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def route(self, query: str) -> Route:
        try:
            result = self.llm.complete(ROUTER_SYSTEM, query, temperature=0.0)
        except Exception:
            return _heuristic(query)
        route = _parse(result.text) or _heuristic(query)
        route.usage = result  # tokens were spent even when the reply was unusable
        return route


def _parse(text: str) -> Route | None:
    match = _JSON_RE.search(text)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        action = str(data.get("action", "")).lower().strip()
    except (ValueError, AttributeError):
        return None
    if action not in ACTIONS:
        return None
    return Route(action, str(data.get("reason", "")).strip() or "llm decision")
