"""Tab 4: score how often retrieval finds the right paper for the labelled questions, and see why it fails."""
import pandas as pd
import streamlit as st

from rag_explorer import charts
from rag_explorer.chunking import shared_words
from rag_explorer.config import CHUNKER_CHOICES, RAGConfig
from rag_explorer.data import load_arxiv
from rag_explorer.evaluation import (
    SETTING_COLUMNS,
    Evaluator,
    document_ranking,
    load_questions,
    split_answerable,
    summarize,
    unique_documents,
)
from rag_explorer.pipeline import RAGPipeline
from shared import ARXIV_CSV, QUESTIONS_CSV, Settings, highlight

K_CHOICES = [1, 3, 5, 10]
CHUNK_SIZE_CHOICES = [100, 200, 400]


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
        col1, col2, col3 = st.columns(3)
        chunkers = col1.multiselect("Chunkers", CHUNKER_CHOICES, default=CHUNKER_CHOICES)
        chunk_sizes = col2.multiselect("Chunk sizes (words)", CHUNK_SIZE_CHOICES, default=[200],
                                       help="Pick several to test whether cutting abstracts smaller helps")
        k_values = col3.multiselect("k values", K_CHOICES, default=[3, 5, 10])
        st.caption(f"Uses the first {settings.n_papers:,} arXiv papers (change it in the sidebar). "
                   "The fixed chunker keeps its 40-word overlap.")
        run = st.form_submit_button("Run evaluation", type="primary")

    if run:
        if questions.empty:
            st.error("None of the labelled papers are indexed. Increase the number of arXiv papers.")
        elif not (chunkers and chunk_sizes and k_values):
            st.warning("Pick at least one chunker, one chunk size and one k value.")
        else:
            configs = [RAGConfig(chunker=c, chunk_size=size, k=k)
                       for c in chunkers for size in sorted(chunk_sizes) for k in sorted(k_values)]
            with st.spinner(f"Indexing {len(docs):,} papers and asking every question for {len(configs)} settings..."):
                st.session_state.eval_results = Evaluator(questions).compare(docs, configs)
            st.session_state.eval_n_papers = settings.n_papers  # the failure view rebuilds the same index

    if "eval_results" in st.session_state:  # the latest run, kept between reruns
        results = st.session_state.eval_results
        show_results(results)
        show_failure_view(results, all_questions, st.session_state.eval_n_papers)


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


# ---------- the scores ----------

def show_results(results: pd.DataFrame) -> None:
    summary = summarize(results)
    best = summary.iloc[0]
    st.success(f"Best setting: **{charts.setting_labels(summary).iloc[0]}** "
               f"(hit rate {best['hit_rate']:.0%}, MRR {best['mrr']:.2f}, "
               f"scored on {results['question'].nunique()} questions)")

    st.plotly_chart(charts.evaluation_scores(summary), width="stretch")
    show_finding("Which setting finds the right paper best?", scores_finding(results, summary))
    if results["chunk_size"].nunique() > 1:
        show_finding("Does the chunk size matter?", chunk_size_finding(results))
    st.dataframe(summary, hide_index=True)

    st.plotly_chart(charts.question_heatmap(results), width="stretch")
    show_finding("Which questions are easy, and which are hard?", heatmap_finding(results))


def show_finding(question: str, finding: str) -> None:
    """Show the question a chart answers and what the data says, right under the chart."""
    st.markdown(f"**Question:** {question}  \n**Finding:** {finding}")


def scores_finding(results: pd.DataFrame, summary: pd.DataFrame) -> str:
    n = results["question"].nunique()
    found = (summary["hit_rate"] * n).round().astype(int)  # questions found per setting
    best = summary.iloc[0]
    finding = (f"**{charts.setting_labels(summary).iloc[0]}** ranks the right paper highest on average "
               f"(MRR {best['mrr']:.2f}) and finds it for {found.iloc[0]} of {n} questions.")
    if len(summary) > 1:
        finding += (f" Across the settings, {found.min()} to {found.max()} questions are found: a difference of "
                    f"{found.max() - found.min()} question(s).")
    finding += (f" With only {n} questions, one question moves the hit rate by {100 / n:.0f} points, "
                "so small differences between settings can be luck.")
    return finding


def chunk_size_finding(results: pd.DataFrame) -> str:
    mrr = results.groupby("chunk_size")["reciprocal_rank"].mean()
    listed = ", ".join(f"{size} words {score:.2f}" for size, score in mrr.items())
    if mrr.max() - mrr.min() < 0.01:
        verdict = ("The chunk size makes almost no difference: most abstracts are short, so the pieces of a paper "
                   "still contain the same words a question matches.")
    else:
        verdict = (f"{mrr.idxmax()} words works best. Smaller chunks cut more abstracts into pieces, so a question "
                   "can match one piece of a paper instead of the whole abstract.")
    return f"Average MRR by chunk size: {listed}. {verdict}"


def heatmap_finding(results: pd.DataFrame) -> str:
    per_question = results.groupby("question")["reciprocal_rank"].agg(["min", "max", "nunique"])
    always_first = (per_question["min"] == 1).sum()
    never_found = per_question.index[per_question["max"] == 0]
    changes = (per_question["nunique"] > 1).sum()
    finding = f"{always_first} questions are ranked first under every setting."
    if len(never_found):
        names = "; ".join(f"*{question[:60]}{'...' if len(question) > 60 else ''}*" for question in never_found)
        finding += f" {len(never_found)} are never found: {names}."
    finding += (f" The setting changes the result for {changes} questions. Pick a question below to see "
                "why it was missed.")
    return finding


# ---------- why did a question fail? ----------

@st.cache_resource(max_entries=4)
def indexed_pipeline(n_papers: int, chunker: str, chunk_size: int) -> RAGPipeline:
    """The index for one setting (k does not change the index). Cached: built once per setting."""
    pipeline = RAGPipeline(RAGConfig(chunker=chunker, chunk_size=chunk_size))
    pipeline.build_index(load_arxiv(ARXIV_CSV, limit=n_papers))
    return pipeline


def show_failure_view(results: pd.DataFrame, all_questions: pd.DataFrame, n_papers: int) -> None:
    st.markdown("#### Why did a question fail?")
    st.write("Pick a setting and a question (the hardest are listed first) to compare what the search returned "
             "with the paper it should have found. Highlighted words are the ones shared with the question: "
             "TF-IDF can only match a question to a paper through words like these.")

    settings = results[SETTING_COLUMNS].drop_duplicates().sort_values(SETTING_COLUMNS)
    labels = dict(zip(charts.setting_labels(settings), settings.itertuples(index=False), strict=True))
    best = charts.setting_labels(summarize(results)).iloc[0]  # start on the best setting
    col_setting, col_question = st.columns([1, 2])
    chosen = labels[col_setting.selectbox("Setting", list(labels), index=list(labels).index(best))]

    scored = results[(results[SETTING_COLUMNS] == list(chosen)).all(axis=1)].sort_values("reciprocal_rank")
    status = dict(zip(scored["question"], scored["reciprocal_rank"], strict=True))
    question = col_question.selectbox("Question", list(status), format_func=lambda q: f"{rank_label(status[q])} · {q}")

    pipeline = indexed_pipeline(n_papers, chosen.chunker, chosen.chunk_size)
    relevant = all_questions.set_index("question").loc[question, "relevant_ids"]
    ranking = document_ranking(pipeline, question)

    left, right = st.columns(2)
    with left:
        show_what_was_returned(pipeline, question, chosen.k, relevant)
    with right:
        show_right_paper(question, ranking, relevant, n_papers)


def rank_label(reciprocal_rank: float) -> str:
    """1.0 -> "found 1st", 0.5 -> "found 2nd", 0 -> "missed"."""
    if reciprocal_rank == 0:
        return "❌ missed"
    rank = round(1 / reciprocal_rank)
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(rank, "th")  # k is at most 10, so no 11th-13th
    return f"✅ found {rank}{suffix}"


def show_what_was_returned(pipeline: RAGPipeline, question: str, k: int, relevant: set[str]) -> None:
    st.markdown(f"**What the search returned (top {k} chunks)**")
    sources = pipeline.retrieve(pipeline.embed_question(question), k=k)
    if sources.empty:
        st.write("Nothing: no chunk shares a word with the question.")
        return
    returned = pd.DataFrame({"doc_id": unique_documents(sources)})
    best_scores = sources.groupby("doc_id")["score"].max()
    returned = returned.assign(
        title=returned["doc_id"].map(sources.groupby("doc_id")["title"].first()),
        similarity=returned["doc_id"].map(best_scores),
        right_paper=returned["doc_id"].isin(relevant).map({True: "✅", False: ""}),
    )
    st.dataframe(returned[["right_paper", "title", "similarity"]], hide_index=True)

    top = sources.iloc[0]
    words = shared_words(question, f"{top['title']} {top['text']}")
    st.caption(f"The top result shares these words with the question: {', '.join(sorted(words)) or 'none'}.")


def show_right_paper(question: str, ranking: pd.DataFrame, relevant: set[str], n_papers: int) -> None:
    docs = load_arxiv(ARXIV_CSV, limit=n_papers).set_index("id")
    for doc_id in sorted(relevant & set(docs.index)):
        paper = docs.loc[doc_id]
        st.markdown(f"**The paper it should have found:** [{paper['title']}](https://arxiv.org/abs/{doc_id})")
        place = ranking.set_index("doc_id").loc[doc_id]
        words = shared_words(question, f"{paper['title']} {paper['text']}")
        if not words:
            st.write("It shares **no words** with the question, so TF-IDF gives it similarity 0 and can never find it. "
                     "The question and the paper describe the same idea in different words.")
        else:
            st.write(f"Among all {len(ranking):,} papers it ranks **#{int(place['rank'])}** "
                     f"(similarity {place['score']:.3f}). Shared words: {', '.join(sorted(words))}.")
        st.markdown(highlight(f"{paper['title']}. {paper['text']}", words))
