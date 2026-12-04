"""Tests for pipeline.py: all the parts working together (TF-IDF and a fake generator)."""
import numpy as np
import pytest
from fakes import FakeGenerator

from rag_explorer.chunking import FixedSizeChunker, SentenceChunker
from rag_explorer.config import CHUNKER_CHOICES, RAGConfig
from rag_explorer.embedding import TfidfEmbedder
from rag_explorer.pipeline import NO_SOURCES_ANSWER, RAGPipeline


@pytest.fixture
def pipeline():
    return RAGPipeline(RAGConfig(chunk_size=50, overlap=10, k=3))


# ---------- pipeline ----------

def test_make_chunker_follows_the_config():
    assert isinstance(RAGPipeline.make_chunker(RAGConfig(chunker="fixed")), FixedSizeChunker)
    assert isinstance(RAGPipeline.make_chunker(RAGConfig(chunker="sentence")), SentenceChunker)


def test_every_chunker_choice_can_be_made():
    for name in CHUNKER_CHOICES:
        assert RAGPipeline.make_chunker(RAGConfig(chunker=name)) is not None


def test_tfidf_is_the_default_embedder(pipeline):
    assert isinstance(pipeline.embedder, TfidfEmbedder)


def test_any_embedder_can_be_passed_in():
    embedder = TfidfEmbedder(max_words=10)
    assert RAGPipeline(RAGConfig(), embedder=embedder).embedder is embedder


def test_steps_one_by_one(pipeline, docs):
    chunks = pipeline.chunk(docs)
    vectors = pipeline.embed(chunks)
    pipeline.store_vectors(chunks, vectors)

    assert len(vectors) == len(chunks)
    assert pipeline.store.size == len(chunks)


def test_build_index_then_answer(pipeline, docs):
    pipeline.build_index(docs)
    sources = pipeline.retrieve(pipeline.embed_question("How do agents learn from reward?"))
    answer = pipeline.generate("How do agents learn from reward?", sources, FakeGenerator())

    assert sources.iloc[0]["doc_id"] == "d4"
    assert answer == "Answer based on [1] Reinforcement learning"
    assert len(sources) <= 3


def test_k_can_be_changed_per_question(pipeline, docs):
    pipeline.build_index(docs)
    assert len(pipeline.retrieve(pipeline.embed_question("models"), k=1)) == 1
    assert pipeline.config.k == 3  # the config itself is not changed


def test_embed_question_matches_the_chunk_vectors(pipeline, docs):
    chunks = pipeline.build_index(docs)
    assert pipeline.embed_question("reward").shape == pipeline.store.vectors[0].shape
    assert len(chunks) == pipeline.store.size


def test_question_with_no_match(pipeline, docs):
    pipeline.build_index(docs)
    sources = pipeline.retrieve(pipeline.embed_question("zzzqqq"))
    answer = pipeline.generate("zzzqqq", sources, FakeGenerator())
    assert sources.empty
    assert answer == NO_SOURCES_ANSWER


def test_ask_before_indexing_raises(pipeline):
    with pytest.raises(ValueError, match="Nothing is indexed"):
        pipeline.retrieve(np.zeros(3))


def test_chunk_with_no_documents_raises(pipeline, docs):
    with pytest.raises(ValueError, match="No documents"):
        pipeline.chunk(docs.iloc[0:0])


def test_empty_question_raises(pipeline, docs):
    pipeline.build_index(docs)
    with pytest.raises(ValueError, match="question"):
        pipeline.embed_question("   ")


def test_retrieval_finds_the_relevant_document(pipeline, docs):
    pipeline.build_index(docs)
    sources = pipeline.retrieve(pipeline.embed_question("hallucination in language models"), k=2)
    assert sources.iloc[0]["doc_id"] == "d2"
