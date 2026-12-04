"""Tests for the generators. No test calls the real OpenAI API."""
from types import SimpleNamespace

import pandas as pd
import pytest
from fakes import FakeGenerator

from rag_explorer.generation import (
    INSTRUCTIONS,
    NOT_FOUND,
    ExtractiveGenerator,
    Generator,
    OpenAIGenerator,
    build_prompt,
    cited_numbers,
    cited_sources,
)


@pytest.fixture
def sources():
    """What the retriever returns: ranked chunks."""
    return pd.DataFrame(
        {
            "rank": [1, 2],
            "title": ["Transformers", "Hallucination"],
            "text": ["Transformers use attention. They model sequences.", "Retrieval reduces hallucination."],
        }
    )


class FakeOpenAIClient:
    """Records what would be sent to OpenAI and returns a fixed answer."""

    def __init__(self):
        self.sent = None
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.sent = kwargs
        return SimpleNamespace(output_text="fake answer [1]")


def test_prompt_numbers_passages_and_ends_with_question(sources):
    prompt = build_prompt("What is attention?", sources)
    assert "[1] Transformers\nTransformers use attention" in prompt
    assert "[2] Hallucination\nRetrieval reduces" in prompt
    assert prompt.endswith("Question: What is attention?")


def test_instructions_contain_the_key_rules():
    assert "ONLY the numbered passages" in INSTRUCTIONS
    assert NOT_FOUND in INSTRUCTIONS


# ---------- finding citations in an answer ----------

@pytest.mark.parametrize(
    "answer, expected",
    [
        ("Attention helps [2]. Also [1][2].", [2, 1]),
        ("Both say so [1, 3].", [1, 3]),
        ("No citations here.", []),
        (NOT_FOUND, []),
    ],
)
def test_cited_numbers(answer, expected):
    assert cited_numbers(answer) == expected


def test_cited_sources_keeps_only_cited_rows_in_order(sources):
    used = cited_sources("Fact [2]. Another fact [1].", sources)
    assert used["title"].tolist() == ["Hallucination", "Transformers"]


def test_cited_sources_ignores_numbers_not_retrieved(sources):
    used = cited_sources("Made-up citation [7].", sources)
    assert used.empty


def test_openai_generator_sends_prompt(sources):
    generator = OpenAIGenerator(model="test-model")
    generator.client = FakeOpenAIClient()  # replace the real client

    answer = generator.generate("What is attention?", sources)

    assert answer == "fake answer [1]"
    assert generator.client.sent["model"] == "test-model"
    assert "What is attention?" in generator.client.sent["input"]


def test_extractive_picks_sentence_matching_question(sources):
    answer = ExtractiveGenerator().generate("What do they model?", sources)
    assert "- They model sequences. [1]" in answer
    assert "Transformers use attention" not in answer


def test_extractive_falls_back_to_first_sentence(sources):
    answer = ExtractiveGenerator().generate("zzz", sources)
    assert "- Transformers use attention. [1]" in answer


def test_extractive_limits_sources(sources):
    answer = ExtractiveGenerator(max_sources=1).generate("q", sources)
    assert "[2]" not in answer


def test_extractive_no_sources():
    assert ExtractiveGenerator().generate("q", pd.DataFrame()) == "No relevant passages found."


def test_fake_generator_cites_top_source(sources):
    assert FakeGenerator().generate("q", sources) == "Answer based on [1] Transformers"


def test_base_generator_cannot_be_created():
    with pytest.raises(TypeError):
        Generator()


def test_extractive_handles_empty_chunk_text():
    sources = pd.DataFrame({"rank": [1], "title": ["t"], "text": [""]})
    assert ExtractiveGenerator().generate("q", sources).endswith("[1]")
