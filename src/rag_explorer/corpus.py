"""Clean the raw arXiv table and summarise it with pandas.

DataCleaner runs a list of small cleaning steps, one after another.
After each step it writes down how many rows were removed, so at the end
we get a cleaning report (a DataFrame) that shows exactly what happened:

    step                      rows_before  rows_after  removed
    drop missing text               5000        5000        0
    drop duplicate abstracts        5000        4996        4
    ...

The summary functions (papers per year, per category, ...) take the cleaned
table and return a small DataFrame, ready to print, save or draw as a chart.
"""
import pandas as pd

from rag_explorer.data import DataValidationError

# ======================================================================
# Cleaning
# ======================================================================

REQUIRED_COLUMNS = ["id", "title", "abstract", "categories", "update_date"]
MIN_WORDS = 20  # abstracts shorter than this are too small to be useful


class DataCleaner:
    """Validates the raw paper table, cleans it and records a report."""

    def __init__(self, min_words: int = MIN_WORDS):
        self.min_words = min_words
        self.report_rows: list[dict] = []

    # ---------- validation ----------

    def validate(self, papers: pd.DataFrame) -> None:
        """Stop early with a clear message if the table is not usable."""
        missing = [column for column in REQUIRED_COLUMNS if column not in papers.columns]
        if missing:
            raise DataValidationError(f"Missing columns: {', '.join(missing)}")
        if papers.empty:
            raise DataValidationError("The paper table has no rows")

    # ---------- cleaning ----------

    def clean(self, papers: pd.DataFrame) -> pd.DataFrame:
        """Run every cleaning step and return the cleaned table."""
        self.validate(papers)
        self.report_rows = []

        steps = [
            ("drop missing text", self.drop_missing),
            ("tidy whitespace", self.tidy_whitespace),
            ("drop duplicate ids", self.drop_duplicate_ids),
            ("drop duplicate abstracts", self.drop_duplicate_abstracts),
            (f"drop abstracts under {self.min_words} words", self.drop_short),
            ("add year, category and length columns", self.add_columns),
        ]
        for name, step in steps:
            before = len(papers)
            papers = step(papers)
            self.report_rows.append(
                {"step": name, "rows_before": before, "rows_after": len(papers), "removed": before - len(papers)}
            )
        return papers.reset_index(drop=True)

    def report(self) -> pd.DataFrame:
        """The cleaning report: one row per step (empty until clean() runs)."""
        return pd.DataFrame(self.report_rows, columns=["step", "rows_before", "rows_after", "removed"])

    # ---------- the individual steps ----------

    def drop_missing(self, papers: pd.DataFrame) -> pd.DataFrame:
        """Remove papers without a title or abstract."""
        papers = papers.dropna(subset=["title", "abstract"])
        return papers[papers["abstract"].str.strip() != ""]

    def tidy_whitespace(self, papers: pd.DataFrame) -> pd.DataFrame:
        """Replace line breaks and repeated spaces with a single space."""
        return papers.assign(
            title=papers["title"].str.replace(r"\s+", " ", regex=True).str.strip(),
            abstract=papers["abstract"].str.replace(r"\s+", " ", regex=True).str.strip(),
        )

    def drop_duplicate_ids(self, papers: pd.DataFrame) -> pd.DataFrame:
        """Keep only the first paper with each arXiv id."""
        return papers.drop_duplicates(subset="id")

    def drop_duplicate_abstracts(self, papers: pd.DataFrame) -> pd.DataFrame:
        """Remove papers whose abstract is an exact copy of an earlier one."""
        return papers.drop_duplicates(subset="abstract")

    def drop_short(self, papers: pd.DataFrame) -> pd.DataFrame:
        """Remove papers whose abstract is too short to answer questions from."""
        n_words = papers["abstract"].str.split().str.len()
        return papers[n_words >= self.min_words]

    def add_columns(self, papers: pd.DataFrame) -> pd.DataFrame:
        """Add columns used by the corpus charts: year, main category and word count."""
        return papers.assign(
            year=pd.to_datetime(papers["update_date"], errors="coerce").dt.year.astype("Int64"),
            primary_category=papers["categories"].fillna("").str.split().str[0],
            n_words=papers["abstract"].str.split().str.len(),
        )


# ======================================================================
# Summaries
# ======================================================================

def papers_per_year(papers: pd.DataFrame) -> pd.DataFrame:
    """How many papers were updated in each year."""
    return (
        papers.groupby("year").size()
        .reset_index(name="papers")
        .sort_values("year")
        .reset_index(drop=True)
    )


def papers_per_category(papers: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """The most common categories. A paper with several categories counts once for each."""
    categories = papers["categories"].fillna("").str.split().explode()
    counts = categories[categories != ""].value_counts().head(top)
    return counts.rename_axis("category").reset_index(name="papers")


def length_by_category(papers: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Abstract length statistics (in words) for the `top` most common main categories."""
    stats = papers.groupby("primary_category")["n_words"].agg(["count", "mean", "median", "min", "max"])
    return stats.round(1).sort_values("count", ascending=False).head(top).reset_index()


def category_by_year(papers: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """A pivot table: rows are years, columns are the `top` main categories (plus "other"), values are paper counts."""
    biggest = papers["primary_category"].value_counts().head(top).index
    category = papers["primary_category"].where(papers["primary_category"].isin(biggest), "other")
    return papers.assign(category=category).pivot_table(index="year", columns="category", values="id",
                                                        aggfunc="count", fill_value=0)


def filter_papers(papers: pd.DataFrame, categories: list[str] | None = None,
                  years: tuple[int, int] | None = None) -> pd.DataFrame:
    """Keep only papers in the chosen main categories and year range (used by the app's filters)."""
    mask = pd.Series(True, index=papers.index)
    if categories:
        mask &= papers["primary_category"].isin(categories)
    if years:
        mask &= papers["year"].between(years[0], years[1])
    return papers[mask]
