"""Tab 2: ask a question, see the answer, the sources it used and every step behind it."""
from dataclasses import dataclass

import numpy as np
import openai
import pandas as pd
import streamlit as st

from rag_explorer import charts
from rag_explorer.chunking import shared_words
from rag_explorer.generation import ExtractiveGenerator, Generator, OpenAIGenerator, build_prompt, cited_sources
from shared import BuiltIndex, Settings, highlight

OPENAI_FAILED = "OpenAI did not answer, so an offline answer is shown. Check OPENAI_API_KEY in .env. ({error})"


@dataclass
class AnswerResult:
    """Everything about one answered question, kept so it can be shown again after a rerun."""

    question: str
    query_vector: np.ndarray
    sources: pd.DataFrame
    answer: str
    prompt: str
    generator_name: str
    note: str = ""  # a warning to show above the answer, if any


def make_generator(answer_with: str, model: str) -> Generator:
    """Create the generator chosen in the sidebar."""
    choices = {
        "OpenAI": lambda: OpenAIGenerator(model),
        "Offline (extractive)": ExtractiveGenerator,
    }
    return choices[answer_with]()


def show(settings: Settings) -> None:
    index: BuiltIndex | None = st.session_state.get("index")
    if index is None:
        st.info("Open the **Documents** tab and click **Process documents** first.")
        return

    with st.form("ask_form"):
        question = st.text_input("Your question", placeholder="e.g. How can a computer understand natural language?")
        asked = st.form_submit_button("Ask", type="primary")
    if asked:
        answer_question(index, question, settings)

    if "last_answer" in st.session_state:
        show_answer(index, st.session_state.last_answer)


def answer_question(index: BuiltIndex, question: str, settings: Settings) -> None:
    """Run the answering steps and keep the result for display."""
    pipeline = index.pipeline
    try:
        query_vector = pipeline.embed_question(question)
        sources = pipeline.retrieve(query_vector, k=settings.config.k)
    except ValueError as error:  # e.g. an empty question
        st.warning(str(error))
        return

    generator = make_generator(settings.answer_with, settings.config.llm_model)
    note = ""
    with st.spinner(f"Writing the answer with {generator.name}..."):
        try:
            answer = pipeline.generate(question, sources, generator)
        except openai.OpenAIError as error:  # no key, wrong key or no internet
            generator = ExtractiveGenerator()
            answer = pipeline.generate(question, sources, generator)
            note = OPENAI_FAILED.format(error=error)

    prompt = build_prompt(question, sources) if not sources.empty else ""
    st.session_state.last_answer = AnswerResult(question, query_vector, sources, answer, prompt,
                                                generator.name, note)


def show_answer(index: BuiltIndex, result: AnswerResult) -> None:
    st.subheader("Answer")
    if result.note:
        st.warning(result.note)
    st.markdown(result.answer)
    st.caption(f"Written by: {result.generator_name}")
    show_sources_used(result)

    st.markdown("#### What happened behind the scenes")
    show_question_vector(index, result)
    show_retrieval(index, result)
    with st.expander("Step 3 · The prompt sent to the model"):
        st.write("The retrieved chunks are numbered so the answer can cite them like [1].")
        st.code(result.prompt or "(no prompt: nothing was retrieved)", language=None, wrap_lines=True)


def show_sources_used(result: AnswerResult) -> None:
    """List only the passages the answer cites, with a link and the passage text (shared words highlighted)."""
    st.markdown("#### Sources used")
    sources = result.sources
    used = cited_sources(result.answer, sources) if not sources.empty else sources
    if used.empty:
        st.caption("The answer does not cite any passage.")
        return

    st.caption("Highlighted words appear in both your question and the passage. TF-IDF found the passage "
               "through these words.")
    for row in used.itertuples():
        with st.expander(f"[{row.rank}]  {row.title}  ·  similarity {row.score:.2f}"):
            st.markdown(f"[Open the paper on arXiv](https://arxiv.org/abs/{row.doc_id})")
            words = shared_words(result.question, f"{row.title} {row.text}")
            st.markdown(highlight(f"{row.title}. {row.text}", words))


def show_question_vector(index: BuiltIndex, result: AnswerResult) -> None:
    embedder = index.pipeline.embedder
    with st.expander("Step 1 · Turning the question into a vector"):
        st.write(f"The question is embedded with the same {embedder.name} embedder as the chunks, "
                 "so the two can be compared.")
        explanation = embedder.explain_vector(result.query_vector)
        if explanation.empty:
            st.write("None of the question's words are in the vocabulary, so nothing can match.")
        else:
            st.dataframe(explanation, hide_index=True)


def show_retrieval(index: BuiltIndex, result: AnswerResult) -> None:
    sources = result.sources
    with st.expander(f"Step 2 · Retrieving the {len(sources)} most similar chunks", expanded=True):
        if sources.empty:
            st.write("No chunk shares anything with the question.")
            return
        st.plotly_chart(charts.retrieval_scores(sources), width="stretch")
        matched = sources.assign(shared_words=[", ".join(sorted(shared_words(result.question, f"{r.title} {r.text}")))
                                               for r in sources.itertuples()])
        st.dataframe(matched[["rank", "score", "shared_words", "title", "text"]], hide_index=True)
        st.caption("shared_words: the words a chunk has in common with your question. More shared rare words "
                   "give a higher score.")
        st.plotly_chart(charts.embedding_map(index.vectors, index.chunks, result.query_vector), width="stretch")
        st.caption("The star is your question. The retrieved chunks are the stored vectors closest to it.")
