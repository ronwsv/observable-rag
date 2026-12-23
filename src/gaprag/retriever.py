"""Retriever: dense search, optionally fused with BM25 keyword search and re-ranked.

- **Dense**: embed the query, cosine search in the vector store.
- **Hybrid** (``GAPRAG_HYBRID_SEARCH``): also rank by BM25 and merge both lists with
  Reciprocal Rank Fusion, so exact terms (names, acronyms, error codes) the embedding
  blurs still surface.
- **Re-rank** (``GAPRAG_RERANKER_MODEL``): a cross-encoder rescores the fused
  candidates against the query before the top ``k`` are kept.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .chunking import Chunk
from .providers import EmbeddingProvider
from .store import VectorStore

_TOKEN = re.compile(r"\w+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class RetrievedChunk:
    """A retrieved chunk together with its similarity score."""

    chunk: Chunk
    score: float


class BM25:
    """Okapi BM25 over the chunk texts. Built in memory at startup (corpus-sized)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = [Counter(_tokens(t)) for t in texts]
        lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        n = len(self.docs)
        df = Counter(term for d in self.docs for term in d)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1 = k1
        self.norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1.0))

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.docs))
        for term in set(_tokens(query)):
            if term in self.idf:
                tf = np.array([d[term] for d in self.docs], dtype=float)
                scores += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm)
        return scores


def rrf(rankings: list[list[tuple[Chunk, float]]], k: int = 60) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion: sum 1/(k + rank) per chunk across rankings."""
    fused: dict[str, tuple[Chunk, float]] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking):
            prev = fused.get(chunk.id, (chunk, 0.0))[1]
            fused[chunk.id] = (chunk, prev + 1.0 / (k + rank + 1))
    return sorted(fused.values(), key=lambda pair: -pair[1])


class CrossEncoderReranker:
    """Re-score (query, passage) pairs with a sentence-transformers cross-encoder."""

    def __init__(self, model: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError('Re-ranker needs: pip install -e ".[local]"') from exc
        self.model = model
        self._encoder = CrossEncoder(model)

    def rerank(self, query: str, hits: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
        if not hits:
            return hits
        scores = self._encoder.predict([(query, chunk.text) for chunk, _ in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda pair: -float(pair[1]))
        return [(chunk, round(float(score), 4)) for (chunk, _), score in ranked]


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        *,
        hybrid: bool = False,
        reranker: CrossEncoderReranker | None = None,
        candidates: int = 20,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self._bm25 = BM25([c.embedding_text for c in store.chunks]) if hybrid else None

    def retrieve(self, query: str, k: int = 4) -> list[RetrievedChunk]:
        # Widen the candidate pool only when a later stage can reorder it.
        n = max(k, self.candidates) if (self._bm25 or self.reranker) else k
        hits = self.store.search(self.embedder.embed([query])[0], k=n)
        if self._bm25 is not None:
            scores = self._bm25.scores(query)
            top = [i for i in np.argsort(-scores)[:n] if scores[i] > 0]
            keyword = [(self.store.chunks[i], float(scores[i])) for i in top]
            hits = rrf([hits, keyword])[:n]
        if self.reranker is not None:
            hits = self.reranker.rerank(query, hits)
        return [RetrievedChunk(chunk=chunk, score=round(score, 4)) for chunk, score in hits[:k]]
