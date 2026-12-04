"""Tests for data.py: the raw-file reader and loading the arXiv papers."""
import pandas as pd
import pytest

from rag_explorer.data import (
    DEFAULT_COLUMNS,
    DOC_COLUMNS,
    DataLoadError,
    DataReader,
    JsonLinesReader,
    load_arxiv,
)


@pytest.fixture
def write_json(tmp_path):
    """Save a table as a JSON Lines file (like the arXiv dump) and return its path."""
    def write(table: pd.DataFrame):
        path = tmp_path / "docs.json"
        table.to_json(path, orient="records", lines=True)
        return path
    return write


# ---------- normal cases ----------

def test_json_reader_reads_all_rows(tiny_docs, write_json):
    df = pd.concat(JsonLinesReader().read_chunks(write_json(tiny_docs)))

    assert len(df) == 5
    assert list(df.columns) == list(DEFAULT_COLUMNS)
    assert pd.api.types.is_string_dtype(df["id"])


def test_reader_drops_extra_columns(tiny_docs, write_json):
    df = pd.concat(JsonLinesReader().read_chunks(write_json(tiny_docs.assign(authors="someone"))))
    assert "authors" not in df.columns


def test_reader_splits_into_chunks(tiny_docs, write_json):
    chunks = list(JsonLinesReader(chunk_size=2).read_chunks(write_json(tiny_docs)))
    assert [len(c) for c in chunks] == [2, 2, 1]


# ---------- invalid inputs ----------

def test_missing_column_raises(tiny_docs, write_json):
    with pytest.raises(DataLoadError, match="abstract"):
        list(JsonLinesReader().read_chunks(write_json(tiny_docs.drop(columns=["abstract"]))))


@pytest.mark.parametrize("size", [0, -5])
def test_invalid_chunk_size_raises(size):
    with pytest.raises(ValueError):
        JsonLinesReader(chunk_size=size)


def test_base_class_cannot_be_created():
    with pytest.raises(TypeError):
        DataReader()


# ---------- arXiv ----------

def test_load_arxiv_renames_the_abstract(tiny_docs, tmp_path):
    path = tmp_path / "docs.csv"
    tiny_docs.to_csv(path, index=False)

    docs = load_arxiv(path)

    assert list(docs.columns) == DOC_COLUMNS
    assert docs.loc[0, "text"].startswith("Transformers")


def test_load_arxiv_limit(tiny_docs, tmp_path):
    path = tmp_path / "docs.csv"
    tiny_docs.to_csv(path, index=False)
    assert len(load_arxiv(path, limit=2)) == 2


def test_load_arxiv_missing_file(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        load_arxiv(tmp_path / "missing.csv")
