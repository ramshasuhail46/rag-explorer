"""Tests for vector_store.py.
"""
import numpy as np
import pandas as pd
import pytest

from rag_explorer.vector_store import VectorStore


@pytest.fixture
def store():
    """Three hand-made unit vectors, so the right answers are easy to work out."""
    store = VectorStore()
    chunks = pd.DataFrame({"chunk_id": ["a", "b", "c"], "title": ["A", "B", "C"]})
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    store.add(chunks, vectors)
    return store


def test_search_returns_closest_first(store):
    results = store.search(np.array([1.0, 0.0], dtype=np.float32), k=3)
    assert results["chunk_id"].tolist() == ["a", "c"]  # "b" has score 0, so it is dropped
    assert results["score"].tolist() == pytest.approx([1.0, 0.6])
    assert results["rank"].tolist() == [1, 2]


def test_search_respects_k(store):
    assert len(store.search(np.array([0.6, 0.8], dtype=np.float32), k=1)) == 1


def test_k_larger_than_store_returns_every_match(store):
    assert len(store.search(np.array([0.6, 0.8], dtype=np.float32), k=10)) == 3


def test_search_empty_store_raises():
    with pytest.raises(ValueError, match="Nothing is indexed"):
        VectorStore().search(np.array([1.0]), k=1)


def test_search_invalid_k(store):
    with pytest.raises(ValueError):
        store.search(np.array([1.0, 0.0]), k=0)


def test_add_mismatched_lengths_raises():
    with pytest.raises(ValueError, match="one vector per chunk"):
        VectorStore().add(pd.DataFrame({"chunk_id": ["a"]}), np.zeros((2, 3)))


def test_faiss_matches_a_plain_numpy_search():
    """Baseline: FAISS must return the same top chunks as cosine similarity worked out by hand."""
    rng = np.random.default_rng(0)
    vectors = rng.random((200, 50), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)  # unit length, like TF-IDF vectors
    query = vectors[7]

    store = VectorStore()
    store.add(pd.DataFrame({"chunk_id": [f"c{i}" for i in range(200)]}), vectors)
    results = store.search(query, k=10)

    expected_scores = vectors @ query                        # cosine similarity with every vector
    expected_order = np.argsort(expected_scores)[::-1][:10]  # the 10 best, best first
    assert results["chunk_id"].tolist() == [f"c{i}" for i in expected_order]
    assert results["score"].tolist() == pytest.approx(expected_scores[expected_order].tolist(), abs=1e-4)
    assert results["chunk_id"].iloc[0] == "c7"               # a vector is closest to itself
