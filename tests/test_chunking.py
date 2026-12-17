"""Tests for chunking.py: the text helpers and the chunkers.
"""
import pytest

from rag_explorer.chunking import (
    CHUNK_COLUMNS,
    Chunker,
    FixedSizeChunker,
    SentenceChunker,
    count_words,
    shared_words,
    split_sentences,
    words_in,
)


def test_split_sentences():
    assert split_sentences("One. Two!  Three?") == ["One.", "Two!", "Three?"]
    assert split_sentences("   ") == []


def test_count_words():
    assert count_words("a  b\nc") == 3


def test_words_in_ignores_case_and_punctuation():
    assert words_in("Hello, hello world!") == {"hello", "world"}


def test_shared_words_ignores_case_punctuation_and_stop_words():
    assert shared_words("How do Agents learn?", "The agents learn, and how!") == {"agents", "learn"}


# ---------- FixedSizeChunker ----------

def test_fixed_example_from_docstring():
    assert FixedSizeChunker(chunk_size=4, overlap=1).split("a b c d e f g") == ["a b c d", "d e f g"]


def test_fixed_no_overlap():
    assert FixedSizeChunker(chunk_size=3, overlap=0).split("a b c d e") == ["a b c", "d e"]


def test_fixed_short_text_is_one_chunk():
    assert FixedSizeChunker(chunk_size=10, overlap=2).split("only three words") == ["only three words"]


def test_fixed_empty_text_gives_no_chunks():
    assert FixedSizeChunker(chunk_size=10, overlap=2).split("   ") == []


@pytest.mark.parametrize("size, overlap", [(0, 0), (-5, 0), (10, 10), (10, -1)])
def test_fixed_invalid_settings(size, overlap):
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=size, overlap=overlap)


# ---------- SentenceChunker ----------

def test_sentence_keeps_sentences_whole():
    text = "One two three. Four five six. Seven eight nine."
    assert SentenceChunker(max_words=6).split(text) == ["One two three. Four five six.", "Seven eight nine."]


def test_sentence_longer_than_limit_stays_whole():
    text = "This single sentence has more words than the limit."
    assert SentenceChunker(max_words=3).split(text) == [text]


def test_sentence_empty_text():
    assert SentenceChunker(max_words=5).split("") == []


def test_sentence_invalid_size():
    with pytest.raises(ValueError):
        SentenceChunker(max_words=0)


# ---------- the chunk table (shared base class) ----------

def test_chunk_table_columns_and_ids(docs):
    chunks = FixedSizeChunker(chunk_size=3, overlap=0).chunk(docs)

    assert list(chunks.columns) == CHUNK_COLUMNS
    assert chunks.iloc[0]["chunk_id"] == "d1#1"
    assert set(chunks["doc_id"]) == set(docs["id"])
    assert (chunks["n_words"] <= 3).all()


def test_chunk_empty_docs_gives_empty_table(docs):
    chunks = SentenceChunker().chunk(docs.iloc[0:0])
    assert chunks.empty
    assert list(chunks.columns) == CHUNK_COLUMNS


def test_base_chunker_cannot_be_created():
    with pytest.raises(TypeError):
        Chunker()
