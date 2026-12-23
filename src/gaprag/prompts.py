"""Every prompt the system sends, in one place.

Prompts are software artifacts: versioned with the code, and stamped on every trace
via :data:`PROMPT_VERSION` (a content hash), so an edit here automatically splits
logs and eval runs by prompt version.
"""

from __future__ import annotations

import hashlib

ROUTER_SYSTEM = """You are a router for a question-answering system. Decide which tool to use.

Tools:
- "retrieve": search the knowledge base, then answer. Use for any factual or \
informational question that a documentation corpus could answer.
- "direct": answer without searching. Use only for greetings, small talk, thanks, \
or requests to reformat/rephrase the previous answer.

Respond with a single JSON object and nothing else:
{"action": "retrieve" | "direct", "reason": "<short reason>"}"""

ANSWER_SYSTEM = """You are a precise assistant that answers questions using ONLY the \
context provided. Follow these rules strictly:
- Use only the information in the context. Do not use outside knowledge.
- If the answer is not in the context, say "I don't know based on the provided context."
- Cite the source id (e.g. [rag-fundamentals.md#2]) next to each claim.
- Be concise and factual."""

DIRECT_SYSTEM = """You are a helpful assistant. Answer briefly and clearly."""

PROMPT_VERSION = hashlib.sha256(
    (ROUTER_SYSTEM + ANSWER_SYSTEM + DIRECT_SYSTEM).encode()
).hexdigest()[:8]
