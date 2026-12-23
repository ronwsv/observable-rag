"""Conversation memory behind a Repository, so the store is a swappable detail.

The orchestrator only sees :class:`ConversationRepository`; today it is backed by
process memory, tomorrow by Redis (short-term) or a document DB (history/audit)
without touching the graph.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Protocol


class ConversationRepository(Protocol):
    def history(self, session_id: str) -> list[dict]:
        """Past turns, oldest first: ``[{"role": "user"|"assistant", "content": ...}]``."""
        ...

    def append(self, session_id: str, user: str, assistant: str) -> None: ...


class InMemoryConversationRepository:
    """Keeps the last ``max_turns`` exchanges per session.

    ponytail: per-process memory; sessions are lost on restart and not shared across
    replicas/Lambda containers. Swap for a Redis-backed repository before scaling out.
    """

    def __init__(self, max_turns: int = 5) -> None:
        self._sessions: dict[str, deque] = defaultdict(lambda: deque(maxlen=max_turns * 2))

    def history(self, session_id: str) -> list[dict]:
        return list(self._sessions.get(session_id, ()))

    def append(self, session_id: str, user: str, assistant: str) -> None:
        turns = self._sessions[session_id]
        turns.append({"role": "user", "content": user})
        turns.append({"role": "assistant", "content": assistant})
