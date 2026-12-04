"""Test doubles: simple stand-ins for real parts, so tests run fast and offline."""
import pandas as pd

from rag_explorer.generation import Generator


class FakeGenerator(Generator):
    """Returns a fixed answer that cites the top source. Never calls an API."""

    name = "Fake"

    def generate(self, question: str, sources: pd.DataFrame) -> str:
        if sources.empty:
            return "No context provided."
        return f"Answer based on [1] {sources.iloc[0]['title']}"
