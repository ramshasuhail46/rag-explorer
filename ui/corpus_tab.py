"""Tab 3: explore the cleaned arXiv papers with filters and charts."""
import pandas as pd
import streamlit as st

from rag_explorer import charts, corpus
from shared import ARXIV_CSV, CLEANING_REPORT_CSV


@st.cache_data
def load_papers() -> pd.DataFrame:
    """The full cleaned arXiv table (with year, category and length columns). Cached: read once."""
    return pd.read_csv(ARXIV_CSV, dtype={"id": str})


def show() -> None:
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

    st.plotly_chart(charts.papers_per_year(shown), width="stretch")
    left, right = st.columns(2)
    left.plotly_chart(charts.top_categories(corpus.papers_per_category(shown)), width="stretch")
    right.plotly_chart(charts.abstract_length_by_category(shown), width="stretch")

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
