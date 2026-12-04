"""Vector store: keeps every chunk's vector and finds the closest ones with FAISS.

FAISS (Facebook AI Similarity Search) is a library for searching vectors.
We use IndexFlatIP, an exact inner-product index. All vectors have length 1,
so the inner product is the cosine similarity. For millions of vectors, FAISS
also has approximate indexes (IVF, HNSW) that would only change one line here.
"""
import faiss
import numpy as np
import pandas as pd


class VectorStore:
    """Holds the chunk table and a FAISS index of their vectors (row i = chunk i)."""

    def __init__(self):
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.chunks = pd.DataFrame()
        self.index = None

    @property
    def size(self) -> int:
        """Number of chunks stored."""
        return len(self.chunks)

    def add(self, chunks: pd.DataFrame, vectors: np.ndarray) -> None:
        """Replace the stored chunks and vectors, and build a new FAISS index."""
        if len(chunks) != len(vectors):
            raise ValueError("Need exactly one vector per chunk")
        self.chunks = chunks.reset_index(drop=True)
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)  # FAISS needs float32
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

    def search(self, query_vector: np.ndarray, k: int) -> pd.DataFrame:
        """Return the k chunks most similar to the query, best first."""
        if self.size == 0:
            raise ValueError("Nothing is indexed yet. Process some documents first.")
        if k <= 0:
            raise ValueError("k must be positive")

        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, positions = self.index.search(query, min(k, self.size))

        results = self.chunks.iloc[positions[0]].copy()
        results["score"] = np.round(scores[0], 4)
        results["rank"] = range(1, len(results) + 1)
        return results[results["score"] > 0]       # drop chunks with nothing in common
