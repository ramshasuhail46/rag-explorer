"""All the settings of the RAG pipeline in one place.

Other modules read their settings from a RAGConfig object instead of
using hard-coded numbers, so changing a setting only happens here
(or in the app's sidebar).
"""
from dataclasses import dataclass

CHUNKER_CHOICES = ["fixed", "sentence"]  # must match the chunkers in RAGPipeline.make_chunker


@dataclass(frozen=True)
class RAGConfig:
    """Settings for chunking, retrieval and generation.

    frozen=True: a config cannot be changed after it is created, so no part of
    the program can secretly change the settings another part is using.
    """

    chunker: str = "fixed"            # how to split documents: "fixed" or "sentence"
    chunk_size: int = 200             # maximum words per chunk
    overlap: int = 40                 # words shared by neighbouring chunks (fixed chunker only)
    k: int = 5                        # how many chunks to retrieve for each question
    llm_model: str = "gpt-5.4-mini"   # OpenAI model that writes the answer

    def __post_init__(self) -> None:
        """Check the settings as soon as the object is created."""
        if self.chunker not in CHUNKER_CHOICES:
            raise ValueError(f"chunker must be one of {CHUNKER_CHOICES}")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap must be at least 0 and smaller than chunk_size")
        if not 1 <= self.k <= 50:
            raise ValueError("k must be between 1 and 50")
