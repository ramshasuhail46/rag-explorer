"""Tests for the TF-IDF embedder and the Embedder base class."""
import numpy as np
import pytest

from rag_explorer.embedding import Embedder, TfidfEmbedder

TEXTS = [
    "transformers use self attention",
    "convolutional networks classify images",
    "agents learn from reward signals",
]


def test_tfidf_shape_and_unit_length():
    embedder = TfidfEmbedder()
    embedder.fit(TEXTS)
    vectors = embedder.embed(TEXTS)

    assert vectors.shape == (3, embedder.vocabulary_size())
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_tfidf_same_text_has_similarity_one():
    embedder = TfidfEmbedder()
    embedder.fit(TEXTS)
    a, b = embedder.embed([TEXTS[0], TEXTS[0]])
    assert a @ b == pytest.approx(1.0)


def test_tfidf_unknown_words_give_zero_vector():
    embedder = TfidfEmbedder()
    embedder.fit(TEXTS)
    assert not embedder.embed(["zzzqqq"]).any()


def test_tfidf_top_words():
    embedder = TfidfEmbedder()
    embedder.fit(TEXTS)
    words = [word for word, _ in embedder.top_words(embedder.embed([TEXTS[1]])[0])]
    assert set(words) == {"convolutional", "networks", "classify", "images"}


def test_tfidf_embed_before_fit_raises():
    with pytest.raises(ValueError, match="fit"):
        TfidfEmbedder().embed(["hello"])


def test_tfidf_fit_empty_raises():
    with pytest.raises(ValueError):
        TfidfEmbedder().fit([])


def test_base_embedder_cannot_be_created():
    with pytest.raises(TypeError):
        Embedder()


def test_tfidf_describe_mentions_vocabulary():
    embedder = TfidfEmbedder()
    embedder.fit(["cats chase mice", "dogs chase cats"])
    assert "vocabulary" in embedder.describe(vector_size=4)


def test_tfidf_explain_vector_shows_words():
    embedder = TfidfEmbedder()
    embedder.fit(["cats chase mice", "dogs chase cats"])
    table = embedder.explain_vector(embedder.embed(["mice"])[0])
    assert table["word"].tolist() == ["mice"]


def test_tfidf_feature_names_are_the_vocabulary_in_vector_order():
    embedder = TfidfEmbedder()
    embedder.fit(["cats chase mice", "dogs chase cats"])
    vector = embedder.embed(["mice"])[0]
    names = embedder.feature_names(len(vector))
    assert len(names) == len(vector)
    assert names[vector.argmax()] == "mice"


def test_default_explain_vector_shows_first_numbers():
    class TinyEmbedder(Embedder):
        """The smallest possible embedder, to test the base class's own code."""

        def fit(self, texts):
            pass

        def embed(self, texts):
            return np.ones((len(texts), 3))

        def describe(self, vector_size):
            return "tiny"

    table = TinyEmbedder().explain_vector(np.array([0.1, 0.2, 0.3]))
    assert table["value"].tolist() == [0.1, 0.2, 0.3]
    assert TinyEmbedder().feature_names(3) == ["0", "1", "2"]
