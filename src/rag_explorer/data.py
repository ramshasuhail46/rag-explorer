"""Getting data into the app.

    DataLoadError, DataValidationError   errors with a clear message
    DataReader, JsonLinesReader          stream the huge raw arXiv file in pieces (for scripts/prepare_data.py)
    load_arxiv                           the cleaned arXiv CSV -> the document table the pipeline uses

The document table has three columns:

    id      the arXiv id of the paper
    title   the paper's title
    text    its abstract (this is what gets chunked and searched)
"""
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

# ======================================================================
# Errors
# ======================================================================

class DataLoadError(Exception):
    """Raised when data cannot be read or no usable rows are found."""


class DataValidationError(Exception):
    """Raised when a table is missing columns or has no rows."""


# ======================================================================
# Streaming the raw arxiv dump
# ======================================================================

DEFAULT_COLUMNS = ("id", "title", "abstract", "categories", "update_date")


class DataReader(ABC):
    """Yield the file's rows as DataFrame chunks"""

    def __init__(self, columns: tuple[str, ...] = DEFAULT_COLUMNS, chunk_size: int = 50_000):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.columns = list(columns)
        self.chunk_size = chunk_size

    @abstractmethod
    def read_chunks(self, path: Path) -> Iterator[pd.DataFrame]:
        """Yield DataFrame chunks from the file at the given path"""

    def _select_columns(self, chunk: pd.DataFrame) -> pd.DataFrame:
        """Select only the specified columns from the DataFrame chunk"""
        missing = set(self.columns) - set(chunk.columns)

        if missing:
            raise DataLoadError(f"Missing columns in the data: {missing}")

        return chunk[self.columns]


class JsonLinesReader(DataReader):
    """Reads JSON Lines files (one JSON object per line), e.g. the arXiv dump."""

    def read_chunks(self, path: Path) -> Iterator[pd.DataFrame]:
        with pd.read_json(path, lines=True, chunksize=self.chunk_size,
                          dtype={"id": str}) as reader:
            for chunk in reader:
                yield self._select_columns(chunk)


# ======================================================================
# Loading documents for the app
# ======================================================================

DOC_COLUMNS = ["id", "title", "text"]


def load_arxiv(path: str | Path, limit: int | None = None) -> pd.DataFrame:
    """Load the cleaned arXiv papers (made by scripts/prepare_data.py).

    `limit` keeps only the first N papers, which makes indexing faster.
    """
    path = Path(path)
    if not path.exists():
        raise DataLoadError(f"File not found: {path}. Run scripts/prepare_data.py first.")

    papers = pd.read_csv(path, dtype={"id": str}, nrows=limit)
    papers = papers.rename(columns={"abstract": "text"})  # the abstract is the paper's text
    return papers[DOC_COLUMNS]
