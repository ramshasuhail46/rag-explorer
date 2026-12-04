"""The RAG pipeline: connects all the parts together.

Indexing (done once, and again when the settings change):
    documents --chunk--> chunks --embed--> vectors --store--> vector store

Answering (for every question):
    question --embed--> question vector --retrieve--> top chunks --generate--> answer

Each step is its own method, so the app can run them one by one and show
what happens at every step.

The pipeline only depends on the abstract Chunker, Embedder and Generator
classes, never on a specific one (the Dependency Inversion principle).
TF-IDF is the default embedder, but any Embedder can be passed in.
The generator is passed in for each answer, so the app can switch between
OpenAI and the offline generator without rebuilding the index.
"""
import numpy as np
import pandas as pd

from rag_explorer.chunking import Chunker, FixedSizeChunker, SentenceChunker
from rag_explorer.config import RAGConfig
from rag_explorer.embedding import Embedder, TfidfEmbedder
from rag_explorer.generation import Generator
from rag_explorer.vector_store import VectorStore

NO_SOURCES_ANSWER = "No relevant passages found for this question."


class RAGPipeline:
    """Builds the search index and answers questions."""

    def __init__(self, config: RAGConfig, embedder: Embedder | None = None):
        self.config = config
        self.chunker = self.make_chunker(config)
        self.embedder = embedder or TfidfEmbedder()
        self.store = VectorStore()

    @staticmethod
    def make_chunker(config: RAGConfig) -> Chunker:
        """Create the chunker named in the config (a new chunker only needs one new line here)."""
        chunkers = {
            "fixed": lambda: FixedSizeChunker(config.chunk_size, config.overlap),
            "sentence": lambda: SentenceChunker(config.chunk_size),  # sentences never overlap
        }
        return chunkers[config.chunker]()

    # ---------- indexing steps ----------

    def chunk(self, docs: pd.DataFrame) -> pd.DataFrame:
        """Step 1: split every document into chunks."""
        if docs.empty:
            raise ValueError("No documents to process")
        return self.chunker.chunk(docs)

    def embed(self, chunks: pd.DataFrame) -> np.ndarray:
        """Step 2: turn every chunk into a vector."""
        texts = (chunks["title"] + ". " + chunks["text"]).tolist()
        self.embedder.fit(texts)
        return self.embedder.embed(texts)

    def store_vectors(self, chunks: pd.DataFrame, vectors: np.ndarray) -> None:
        """Step 3: save the chunks and vectors so they can be searched."""
        self.store.add(chunks, vectors)

    def build_index(self, docs: pd.DataFrame) -> pd.DataFrame:
        """Run steps 1-3 in one go. Returns the chunk table."""
        chunks = self.chunk(docs)
        self.store_vectors(chunks, self.embed(chunks))
        return chunks

    # ---------- answering steps ----------

    def embed_question(self, question: str) -> np.ndarray:
        """Step 4: turn the question into a vector, the same way as the chunks."""
        if not question.strip():
            raise ValueError("Please type a question")
        return self.embedder.embed([question])[0]

    def retrieve(self, query_vector: np.ndarray, k: int | None = None) -> pd.DataFrame:
        """Step 5: find the k chunks closest to the question vector (k from the config by default)."""
        return self.store.search(query_vector, k or self.config.k)

    def generate(self, question: str, sources: pd.DataFrame, generator: Generator) -> str:
        """Step 6: write an answer from the retrieved chunks with the given generator."""
        if sources.empty:
            return NO_SOURCES_ANSWER
        return generator.generate(question, sources)
