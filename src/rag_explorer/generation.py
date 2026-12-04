"""Generators: write the answer from the retrieved chunks.

    Generator             the base class every generator follows
    OpenAIGenerator       asks a GPT model, using the prompt below
    ExtractiveGenerator   offline answer, no API key: copies the best sentence of each top chunk

Prompt design (why the instructions look like this):
    - A clear role and audience, so the tone is right.
    - A fixed structure (direct answer, then bullet points), so answers are easy to read.
    - A citation after every fact, so each claim can be checked against a source.
    - "Only use the passages" and an exact "not found" reply, to stop made-up answers.
"""
import re
from abc import ABC, abstractmethod

import pandas as pd
from openai import OpenAI

from rag_explorer.chunking import split_sentences, words_in

# ======================================================================
# The interface
# ======================================================================

class Generator(ABC):
    """Writes an answer to a question from the retrieved chunks."""

    name: str = "base"

    @abstractmethod
    def generate(self, question: str, sources: pd.DataFrame) -> str:
        """`sources` has the columns rank, title and text (from the vector store search)."""


# ======================================================================
# The prompt and its citations
# ======================================================================

NOT_FOUND = "I could not find the answer in the documents."

INSTRUCTIONS = f"""You are a research assistant helping a university student.
Answer the question using ONLY the numbered passages you are given.

How to write the answer:
1. Start with a direct answer to the question in one or two sentences.
2. Then explain the key points as a short bulleted list (2 to 5 bullets), in plain language.
3. Put the passage number in square brackets right after every fact, like [2].
   If several passages support a fact, cite all of them, like [1][3].
4. Only cite passages that really support the point. Ignore passages that are off-topic.
5. If the passages only partly answer the question, answer what you can and then say what is missing.
6. If the passages do not answer the question at all, reply exactly: "{NOT_FOUND}"
7. Never add facts from outside the passages and never invent citations.

Keep the whole answer under 200 words."""


def build_prompt(question: str, sources: pd.DataFrame) -> str:
    """Put the retrieved chunks and the question into one prompt.

    Each chunk gets a number like [1] (its rank) so the answer can cite it,
    plus its title so the model knows which paper it came from.
    """
    passages = "\n\n".join(
        f"[{row.rank}] {row.title}\n{row.text}" for row in sources.itertuples()
    )
    return f"Passages:\n\n{passages}\n\nQuestion: {question}"


def cited_numbers(answer: str) -> list[int]:
    """The passage numbers cited in an answer, in the order they first appear.

    Understands both "[1][3]" and "[1, 3]".
    """
    numbers = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        for number in group.split(","):
            if int(number) not in numbers:
                numbers.append(int(number))
    return numbers


def cited_sources(answer: str, sources: pd.DataFrame) -> pd.DataFrame:
    """Only the retrieved chunks that the answer actually cites, in citation order."""
    numbers = [n for n in cited_numbers(answer) if n in set(sources["rank"])]
    return sources.set_index("rank").loc[numbers].reset_index()


# ======================================================================
# Offline generator
# ======================================================================

class ExtractiveGenerator(Generator):
    """Builds an answer from sentences copied out of the top chunks."""

    name = "Offline (extractive)"

    def __init__(self, max_sources: int = 3):
        self.max_sources = max_sources

    def best_sentence(self, text: str, question: str) -> str:
        """The sentence that shares the most words with the question (the first one if there is a tie)."""
        question_words = words_in(question)
        sentences = split_sentences(text) or [text]  # a chunk always has at least one "sentence"
        return max(sentences, key=lambda sentence: len(question_words & words_in(sentence)))

    def generate(self, question: str, sources: pd.DataFrame) -> str:
        if sources.empty:
            return "No relevant passages found."
        lines = ["Most relevant sentences from the documents:"]
        for row in sources.head(self.max_sources).itertuples():
            lines.append(f"- {self.best_sentence(row.text, question)} [{row.rank}]")
        return "\n".join(lines)


# ======================================================================
# Openai generator
# ======================================================================

class OpenAIGenerator(Generator):
    """Sends the prompt to the OpenAI API and returns the model's answer."""

    name = "OpenAI"

    def __init__(self, model: str):
        self.model = model
        self.client = None  # created on first use, so the app can start without an API key

    def generate(self, question: str, sources: pd.DataFrame) -> str:
        if self.client is None:
            self.client = OpenAI()  # reads OPENAI_API_KEY from the environment (.env)
        response = self.client.responses.create(
            model=self.model,
            instructions=INSTRUCTIONS,
            input=build_prompt(question, sources),
        )
        return response.output_text
