"""Things every part of the app needs: file paths, labels and the shared data types."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from rag_explorer.config import RAGConfig
from rag_explorer.pipeline import RAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARXIV_CSV = PROJECT_ROOT / "data" / "processed" / "docs.csv"
CLEANING_REPORT_CSV = PROJECT_ROOT / "data" / "processed" / "cleaning_report.csv"
QUESTIONS_CSV = PROJECT_ROOT / "data" / "eval" / "questions.csv"

CHUNKER_LABELS = {
    "fixed": "Fixed size (N words, with overlap)",
    "sentence": "Sentences (keeps sentences whole)",
}
ANSWER_CHOICES = ["OpenAI", "Offline (extractive)"]


@dataclass(frozen=True)
class Settings:
    """Everything chosen in the sidebar."""

    config: RAGConfig      # chunking, embedding and retrieval settings
    n_papers: int          # how many arXiv papers to use
    answer_with: str       # one of ANSWER_CHOICES

    def index_fingerprint(self) -> tuple:
        """Everything that changes the index. If it changes, the documents must be processed again."""
        c = self.config
        return (self.n_papers, c.chunker, c.chunk_size, c.overlap)


@dataclass
class BuiltIndex:
    """The result of 'Process documents', kept in st.session_state between reruns."""

    pipeline: RAGPipeline
    docs: pd.DataFrame
    chunks: pd.DataFrame
    vectors: np.ndarray
    fingerprint: tuple
    timings: dict[str, float] = field(default_factory=dict)  # seconds per step
