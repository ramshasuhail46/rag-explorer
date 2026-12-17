"""Chunkers: split every document into short pieces.

Why chunk? A long document covers many topics. Splitting it into short
chunks means a search can return just the part that answers the question.

    Chunker            the base class: does the table work, subclasses only decide HOW to split one text
    FixedSizeChunker   cut every N words, with some overlap
    SentenceChunker    group whole sentences so no sentence is cut in half

The small text helpers at the top are also used by the offline generator.
"""
import re
from abc import ABC, abstractmethod

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# A sentence ends with . ! or ? followed by whitespace.
# ======================================================================
# Text helpers
# ======================================================================

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split a text into sentences, dropping empty pieces."""
    return [sentence.strip() for sentence in SENTENCE_END.split(text) if sentence.strip()]


def count_words(text: str) -> int:
    """Number of words in a text (words are separated by whitespace)."""
    return len(text.split())


def words_in(text: str) -> set[str]:
    """The lowercase words in a text, without punctuation."""
    return set(re.findall(r"\w+", text.lower()))


def shared_words(question: str, text: str) -> set[str]:
    """The words a question and a text have in common, ignoring common English words (as TF-IDF does).

    TF-IDF can only match a question to a text through words like these.
    """
    return (words_in(question) & words_in(text)) - ENGLISH_STOP_WORDS


# ======================================================================
# Chunkers
# ======================================================================

CHUNK_COLUMNS = ["chunk_id", "doc_id", "title", "text", "n_words"]


class Chunker(ABC):
    """Splits every document in a table into chunks.

    The base class does the table work (looping over documents and building
    the chunk table). Each subclass only decides HOW to split one text.
    """

    def chunk(self, docs: pd.DataFrame) -> pd.DataFrame:
        """Return a table with one row per chunk (columns: CHUNK_COLUMNS)."""
        rows = []
        for doc in docs.itertuples():
            for number, piece in enumerate(self.split(doc.text), start=1):
                rows.append(
                    {
                        "chunk_id": f"{doc.id}#{number}",
                        "doc_id": doc.id,
                        "title": doc.title,
                        "text": piece,
                        "n_words": count_words(piece),
                    }
                )
        return pd.DataFrame(rows, columns=CHUNK_COLUMNS)

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """Split one text into a list of chunk strings."""


class FixedSizeChunker(Chunker):
    """Splits text into windows of `chunk_size` words.

    Neighbouring chunks share `overlap` words, so a sentence cut at the
    border of one chunk still appears whole in the next one.

    Example with chunk_size=4, overlap=1:
        "a b c d e f g"  ->  ["a b c d", "d e f g"]
    """

    def __init__(self, chunk_size: int = 200, overlap: int = 40):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be at least 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, text: str) -> list[str]:
        words = text.split()
        step = self.chunk_size - self.overlap  # how far the window moves each time
        chunks = []
        for start in range(0, len(words), step):
            chunks.append(" ".join(words[start:start + self.chunk_size]))
            if start + self.chunk_size >= len(words):  # this window reached the end
                break
        return chunks


class SentenceChunker(Chunker):
    """Adds whole sentences to a chunk until it would exceed `max_words`."""

    def __init__(self, max_words: int = 200):
        if max_words <= 0:
            raise ValueError("max_words must be positive")
        self.max_words = max_words

    def split(self, text: str) -> list[str]:
        chunks, current, current_words = [], [], 0
        for sentence in split_sentences(text):
            n_words = count_words(sentence)
            # Start a new chunk if this sentence would make the current one too long.
            if current and current_words + n_words > self.max_words:
                chunks.append(" ".join(current))
                current, current_words = [], 0
            current.append(sentence)
            current_words += n_words

        if current:  # don't forget the last chunk
            chunks.append(" ".join(current))
        return chunks
