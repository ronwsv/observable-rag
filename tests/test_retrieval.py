import numpy as np

from gaprag.chunking import Chunk
from gaprag.providers import HashEmbedding
from gaprag.retriever import BM25, Retriever, rrf


def test_embeddings_are_unit_normalized():
    emb = HashEmbedding()
    vecs = emb.embed(["hello world", "faiss vector search"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_retriever_finds_relevant_document(store, embedder):
    retriever = Retriever(store, embedder)
    results = retriever.retrieve("What is the FAISS IndexFlatIP index?", k=4)
    assert results
    assert any(r.chunk.source == "embeddings-and-vector-search.md" for r in results)


def test_scores_are_sorted_descending(store, embedder):
    for retriever in (Retriever(store, embedder), Retriever(store, embedder, hybrid=True)):
        results = retriever.retrieve("chunk overlap", k=5)
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)


def test_bm25_ranks_exact_term_first():
    bm25 = BM25(["dense vectors and cosine", "IndexFlatIP is a FAISS index", "chunk overlap"])
    assert int(np.argmax(bm25.scores("IndexFlatIP"))) == 1


def test_rrf_rewards_agreement_between_rankings():
    a, b, c = (Chunk(id=i, source="s", heading="h", text="t") for i in "abc")
    fused = rrf([[(a, 0.9), (b, 0.8)], [(b, 5.0), (c, 1.0)]])
    assert [chunk.id for chunk, _ in fused] == ["b", "a", "c"]


def test_hybrid_retriever_finds_relevant_document(store, embedder):
    results = Retriever(store, embedder, hybrid=True).retrieve("FAISS IndexFlatIP", k=4)
    assert results[0].chunk.source == "embeddings-and-vector-search.md"
