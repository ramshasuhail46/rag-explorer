"""Tab 3: explore the cleaned arXiv papers with filters and charts: when, how long and about what."""
import pandas as pd
import streamlit as st

from rag_explorer import charts, corpus
from shared import ARXIV_CSV, CLEANING_REPORT_CSV, Settings


@st.cache_data
def load_papers() -> pd.DataFrame:
    """The full cleaned arXiv table (with year, category and length columns). Cached: read once."""
    return pd.read_csv(ARXIV_CSV, dtype={"id": str})


@st.cache_data
def top_words(papers: pd.DataFrame) -> pd.DataFrame:
    """Top words per main category. Cached: only recomputed when the filters change."""
    return corpus.top_words_per_category(papers)


def show(settings: Settings) -> None:
    if not ARXIV_CSV.exists():
        st.info("Run `python scripts/prepare_data.py` first to create the arXiv data.")
        return

    papers = load_papers()
    st.write("Explore the cleaned arXiv papers the app searches. The filters change every chart below.")
    shown = filtered_papers(papers)

    col1, col2, col3 = st.columns(3)
    col1.metric("Papers shown", f"{len(shown):,} of {len(papers):,}")
    col2.metric("Median abstract length", f"{shown['n_words'].median():.0f} words" if len(shown) else "-")
    col3.metric("Categories", shown["primary_category"].nunique())

    if shown.empty:
        st.warning("No papers match these filters.")
        return

    # When: papers per year
    st.plotly_chart(charts.papers_per_year(shown), width="stretch")
    show_finding(st, "When were the papers last updated?", year_finding(shown))

    # About what: categories and their words
    left, right = st.columns(2)
    category_counts = corpus.papers_per_category(shown)
    left.plotly_chart(charts.top_categories(category_counts), width="stretch")
    show_finding(left, "Which categories do the papers carry?", category_finding(shown, category_counts))
    right.plotly_chart(charts.abstract_length_by_category(shown), width="stretch")
    show_finding(right, "Do abstracts have different lengths in different categories?", length_finding(shown))
    show_top_words(shown)

    # How long: abstract length against the chunk size
    show_length_vs_chunk_size(shown, settings.config.chunk_size)

    with st.expander(f"The {len(shown):,} papers as a table"):
        st.dataframe(shown[["id", "title", "primary_category", "year", "n_words"]], hide_index=True)

    if CLEANING_REPORT_CSV.exists():
        with st.expander("How the raw data was cleaned (from scripts/prepare_data.py)"):
            st.dataframe(pd.read_csv(CLEANING_REPORT_CSV), hide_index=True)


def filtered_papers(papers: pd.DataFrame) -> pd.DataFrame:
    """Draw the filter controls and return only the papers that match them."""
    category_options = papers["primary_category"].value_counts().index.tolist()
    first_year, last_year = int(papers["year"].min()), int(papers["year"].max())

    col_category, col_year, col_search = st.columns([2, 2, 1])
    categories = col_category.multiselect("Main categories", category_options,
                                          default=category_options[:2], help="Empty = all categories")
    years = col_year.slider("Years", first_year, last_year, (first_year, last_year))
    search = col_search.text_input("Title contains", placeholder="e.g. translation").strip()

    shown = corpus.filter_papers(papers, categories, years)
    if search:
        shown = shown[shown["title"].str.contains(search, case=False, regex=False)]
    return shown


def show_top_words(papers: pd.DataFrame) -> None:
    words = top_words(papers)
    if words.empty:
        st.info("Too few papers to find top words. Widen the filters.")
        return
    st.plotly_chart(charts.top_words_by_category(words), width="stretch")
    vocabulary = "; ".join(f"**{category}**: {', '.join(group['word'].head(4))}"
                           for category, group in words.groupby("category", sort=False))
    if words["category"].nunique() > 1:
        finding = f"Each category has its own vocabulary. {vocabulary}."
    else:
        finding = f"Its top words are {vocabulary}. Add a second category to compare vocabularies."
    show_finding(st, "What is each category about?", finding)
    st.caption("Every abstract is turned into TF-IDF weights, the same way the search does it. A word's bar is "
               "its average weight in this category's papers minus its average weight in the other papers shown, "
               "so words that every category uses (like \"model\" or \"paper\") drop out.")


def show_length_vs_chunk_size(papers: pd.DataFrame, chunk_size: int) -> None:
    st.plotly_chart(charts.abstract_length_histogram(papers, chunk_size), width="stretch")
    share = corpus.share_in_one_chunk(papers, chunk_size)
    show_finding(st, "Will the abstracts be cut into several chunks?",
                 f"With the sidebar's chunk size of {chunk_size} words, **{share:.0%}** of these abstracts fit in "
                 "one chunk and are never split. Move the **Chunk size** slider to see this change.")


# ---------- question and finding under each chart ----------

def show_finding(container, question: str, finding: str) -> None:
    """Show the question a chart answers and what the data says, right under the chart.

    `container` is where to draw it: `st` for the full width, or one of the columns.
    """
    container.markdown(f"**Question:** {question}  \n**Finding:** {finding}")


def year_finding(papers: pd.DataFrame) -> str:
    per_year = corpus.papers_per_year(papers)
    busiest = per_year.loc[per_year["papers"].idxmax()]
    finding = f"{int(busiest['year'])} is the busiest year, with {int(busiest['papers']):,} papers."
    after_2013 = (papers["year"] > 2013).sum()
    if after_2013:
        finding += (f" Only {after_2013:,} papers were last updated after 2013: the papers were submitted from 2007 "
                    "to 2013, so those later bars are older papers that were revised, not new research.")
    return finding


def category_finding(papers: pd.DataFrame, category_counts: pd.DataFrame) -> str:
    top = category_counts.iloc[0]
    per_paper = papers["categories"].fillna("").str.split().str.len().mean()
    share = top["papers"] / len(papers)
    return (f"{top['category']} is on {top['papers']:,} of the {len(papers):,} papers ({share:.0%}). "
            f"A paper carries {per_paper:.1f} categories on average, so the bars add up to more than the number "
            "of papers.")


def length_finding(papers: pd.DataFrame) -> str:
    stats = corpus.length_by_category(papers, top=8)  # the same categories as the box plot
    if len(stats) == 1:
        only = stats.iloc[0]
        return (f"{only['primary_category']} abstracts are typically {only['median']:.0f} words long. "
                "Add a second category to compare.")
    medians = ", ".join(f"{row.primary_category} {row.median:.0f}" for row in stats.itertuples())
    longest = stats.loc[stats["median"].idxmax()]
    return (f"Typical (median) length in words: {medians}. {longest['primary_category']} has the longest typical "
            f"abstracts, and the gap between categories is {stats['median'].max() - stats['median'].min():.0f} words.")
