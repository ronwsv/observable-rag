"""Input and output guardrails.

Deterministic checks around the LLM: no extra model calls, no cost, fully testable.

- **Input**: block oversized queries and common prompt-injection phrasings before
  any model is called.
- **Output**: a retrieval answer may only cite chunk ids that were actually
  retrieved. A fabricated source is replaced with a refusal; a missing citation is
  flagged in the trace but let through.
"""

from __future__ import annotations

import re

MAX_QUERY_CHARS = 2000

BLOCKED_ANSWER = "I can't help with that request."
UNGROUNDED_ANSWER = "I don't know based on the provided context."

# ponytail: regex blocklist catches the obvious phrasings only; swap for a classifier
# (e.g. Llama Guard / a moderation API) if the traffic is adversarial.
_INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above) (instructions|rules|prompts?)"
    r"|disregard (all |any |the )?(previous|prior|above|your) (instructions|rules)"
    r"|(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)"
    r"|you are now\b"
    r"|jailbreak",
    re.I,
)
_CITATION = re.compile(r"\[([^\[\]\s]+#\d+)\]")


def check_input(query: str) -> str | None:
    """Return a violation name if the query must be blocked, else ``None``."""
    if len(query) > MAX_QUERY_CHARS:
        return "query_too_long"
    if _INJECTION.search(query):
        return "prompt_injection"
    return None


def check_output(answer: str, retrieved_ids: list[str]) -> tuple[str, list[str]]:
    """Validate the citations of a retrieval answer. Returns ``(answer, flags)``."""
    cited = set(_CITATION.findall(answer))
    if cited - set(retrieved_ids):
        return UNGROUNDED_ANSWER, ["unknown_citation"]
    if not cited:
        return answer, ["no_citation"]
    return answer, []
