"""Tab 4: score how often retrieval finds the right paper for the labelled questions."""
import pandas as pd
import streamlit as st

from rag_explorer import charts
from rag_explorer.config import CHUNKER_CHOICES, RAGConfig
from rag_explorer.data import load_arxiv
from rag_explorer.evaluation import Evaluator, load_questions, split_answerable, summarize
from shared import ARXIV_CSV, QUESTIONS_CSV, Settings

K_CHOICES = [1, 3, 5, 10]


def show(settings: Settings) -> None:
    if not (ARXIV_CSV.exists() and QUESTIONS_CSV.exists()):
        st.info("The arXiv data or data/eval/questions.csv is missing.")
        return

    all_questions = load_questions(QUESTIONS_CSV)
    docs = load_arxiv(ARXIV_CSV, limit=settings.n_papers)
    questions, skipped = split_answerable(all_questions, docs)

    explain_evaluation(all_questions)
    warn_about_skipped(skipped, settings.n_papers)

    with st.form("eval_form"):
        col1, col2 = st.columns(2)
        chunkers = col1.multiselect("Chunkers", CHUNKER_CHOICES, default=CHUNKER_CHOICES)
        k_values = col2.multiselect("k values", K_CHOICES, default=[3, 5, 10])
        st.caption(f"Uses the first {settings.n_papers:,} arXiv papers (change it in the sidebar).")
        run = st.form_submit_button("Run evaluation", type="primary")

    if run:
        if questions.empty:
            st.error("None of the labelled papers are indexed. Increase the number of arXiv papers.")
        elif not (chunkers and k_values):
            st.warning("Pick at least one chunker and one k value.")
        else:
            configs = [RAGConfig(chunker=c, k=k) for c in chunkers for k in sorted(k_values)]
            with st.spinner(f"Indexing {len(docs):,} papers {len(configs)} times and asking every question..."):
                st.session_state.eval_results = Evaluator(questions).compare(docs, configs)

    if "eval_results" in st.session_state:  # the latest run, kept between reruns
        show_results(st.session_state.eval_results)


def readable_ids(questions: pd.DataFrame) -> pd.DataFrame:
    """The question table with each set of paper ids shown as text."""
    return questions.assign(relevant_ids=questions["relevant_ids"].apply(", ".join))


def explain_evaluation(questions: pd.DataFrame) -> None:
    st.write(f"We wrote **{len(questions)} questions** and labelled the paper that answers each one. "
             "For every setting the app retrieves the top k chunks and checks whether the right paper is among them.")
    st.markdown(
        "- **Hit rate**: the share of questions where the right paper was retrieved at all.\n"
        "- **MRR** (mean reciprocal rank): 1 if the right paper is ranked first, 1/2 if second, 0 if missing."
    )
    with st.expander("The labelled questions"):
        st.dataframe(readable_ids(questions), hide_index=True)


def warn_about_skipped(skipped: pd.DataFrame, n_papers: int) -> None:
    """Explain which questions cannot be scored because their paper is not indexed."""
    if skipped.empty:
        return
    st.warning(
        f"**{len(skipped)} question(s) will be skipped**: their answer paper is not in the first "
        f"{n_papers:,} arXiv papers, so retrieval could never find it. Increase **Number of arXiv papers** "
        "in the sidebar to include them."
    )
    with st.expander("Skipped questions"):
        st.dataframe(readable_ids(skipped), hide_index=True)


def show_results(results: pd.DataFrame) -> None:
    summary = summarize(results)
    best = summary.iloc[0]
    st.success(f"Best setting: **{best['chunker']} chunker, k={best['k']}** "
               f"(hit rate {best['hit_rate']:.0%}, MRR {best['mrr']:.2f}, "
               f"scored on {results['question'].nunique()} questions)")
    st.plotly_chart(charts.evaluation_scores(summary), width="stretch")
    st.dataframe(summary, hide_index=True)
    st.plotly_chart(charts.question_heatmap(results), width="stretch")
    st.caption("Red rows are questions that most settings miss: usually the question uses different words "
               "from the paper, which TF-IDF cannot match, because it only compares exact words.")
