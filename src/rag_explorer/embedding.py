"""Embedders: turn text into vectors (lists of numbers).

Texts with similar content get vectors that point in a similar direction,
so a question can be compared with every chunk using cosine similarity.

    Embedder         the base class every embedder follows
    TfidfEmbedder    fast, runs offline, works on exact word matches

TF-IDF: each position in the vector is one word from the vocabulary. A word
gets a high value when it appears often in this chunk (TF) but rarely in
other chunks (IDF), i.e. when it says something specific about the chunk.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# ======================================================================
# The interface
# ======================================================================

class Embedder(ABC):
    """Turns a list of texts into an array of vectors, one row per text.

    Every row is scaled to length 1 ("normalised"), so the cosine similarity
    of two vectors is simply their dot product.
    """

    name: str = "base"

    @abstractmethod
    def fit(self, texts: list[str]) -> None:
        """Learn anything needed from the chunks (some embedders need nothing)."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an array of shape (number of texts, vector size)."""

    @abstractmethod
    def describe(self, vector_size: int) -> str:
        """One or two sentences explaining how this embedder makes its vectors."""

    def feature_names(self, vector_size: int) -> list[str]:
        """A name for every position in a vector. By default just the position number."""
        return [str(position) for position in range(vector_size)]

    def explain_vector(self, vector: np.ndarray) -> pd.DataFrame:
        """A small table that shows what is inside one vector.

        By default: the first 10 numbers. Subclasses can show something
        more meaningful (TF-IDF shows its highest-weighted words).
        """
        first = vector[:10]
        return pd.DataFrame({"position": range(len(first)), "value": first.round(3)})


# ======================================================================
# Tf-idf
# ======================================================================

class TfidfEmbedder(Embedder):
    """Word-based vectors built from the chunks' own vocabulary."""

    name = "TF-IDF"

    def __init__(self, max_words: int = 3000):
        # Keep the 3000 most useful words so the vectors stay a manageable size.
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=max_words)
        self.is_fitted = False

    def fit(self, texts: list[str]) -> None:
        """Learn the vocabulary and how rare each word is."""
        if not texts:
            raise ValueError("Need at least one text to learn a vocabulary")
        self.vectorizer.fit(texts)
        self.is_fitted = True

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Call fit() before embed()")
        # TfidfVectorizer already normalises each row to length 1.
        return self.vectorizer.transform(texts).toarray().astype(np.float32)

    def vocabulary_size(self) -> int:
        return len(self.vectorizer.vocabulary_)

    def top_words(self, vector: np.ndarray, n: int = 8) -> list[tuple[str, float]]:
        """The words with the highest weight in one vector (to show what it 'means')."""
        words = self.vectorizer.get_feature_names_out()
        best = vector.argsort()[::-1][:n]
        return [(words[i], round(float(vector[i]), 3)) for i in best if vector[i] > 0]

    def feature_names(self, vector_size: int) -> list[str]:
        """Position i of a TF-IDF vector belongs to word i of the vocabulary."""
        return list(self.vectorizer.get_feature_names_out())

    def describe(self, vector_size: int) -> str:
        return (f"TF-IDF learned a vocabulary of **{self.vocabulary_size():,} words** from the chunks. "
                "Each chunk becomes a vector with one number per word: high when the word is frequent "
                "in this chunk but rare in the others.")

    def explain_vector(self, vector: np.ndarray) -> pd.DataFrame:
        """The words with the highest weight (empty if none of the words are in the vocabulary)."""
        return pd.DataFrame(self.top_words(vector), columns=["word", "weight"])
