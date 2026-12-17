"""Tests for corpus.py: DataCleaner and the summary tables.
"""
import pandas as pd
import pytest

from rag_explorer import corpus
from rag_explorer.corpus import DataCleaner
from rag_explorer.data import DataValidationError

LONG = "word " * 25  # an abstract long enough to keep


@pytest.fixture
def messy() -> pd.DataFrame:
    """Six papers: one good, one duplicate id, one copied abstract, one short, one empty, one with extra spaces."""
    return pd.DataFrame(
        {
            "id": ["p1", "p1", "p2", "p3", "p4", "p5"],
            "title": ["A", "A again", "B", "C", "D", "E\n  title"],
            "abstract": [LONG + "one", LONG + "two", LONG + "one", "too short", None, LONG + "five\n\n end"],
            "categories": ["cs.CL cs.AI", "cs.CL", "cs.AI", "cs.CL", "cs.CL", "cs.AI cs.LG"],
            "update_date": ["2009-05-01", "2009-05-01", "2010-01-01", "2011-01-01", "2012-01-01", "2013-02-03"],
        }
    )


def test_validate_rejects_missing_columns(messy):
    with pytest.raises(DataValidationError, match="categories"):
        DataCleaner().validate(messy.drop(columns="categories"))


def test_validate_rejects_empty_table(messy):
    with pytest.raises(DataValidationError, match="no rows"):
        DataCleaner().validate(messy.head(0))


def test_clean_keeps_only_good_papers(messy):
    clean = DataCleaner().clean(messy)
    assert clean["id"].tolist() == ["p1", "p5"]


def test_clean_tidies_whitespace(messy):
    clean = DataCleaner().clean(messy)
    row = clean.set_index("id").loc["p5"]
    assert row["title"] == "E title"
    assert "\n" not in row["abstract"]


def test_clean_adds_columns(messy):
    clean = DataCleaner().clean(messy).set_index("id")
    assert clean.loc["p5", "year"] == 2013
    assert clean.loc["p5", "primary_category"] == "cs.AI"
    assert clean.loc["p1", "n_words"] == 26


def test_report_counts_removed_rows(messy):
    cleaner = DataCleaner()
    cleaner.clean(messy)
    report = cleaner.report().set_index("step")
    assert report["removed"].tolist() == [1, 0, 1, 1, 1, 0]
    assert report["rows_after"].iloc[-1] == 2


def test_report_is_empty_before_cleaning():
    assert DataCleaner().report().empty


@pytest.fixture
def papers() -> pd.DataFrame:
    """A cleaned paper table (the columns DataCleaner adds are included)."""
    return pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "categories": ["cs.CL cs.AI", "cs.CL", "cs.AI", "cs.CL cs.LG"],
            "primary_category": ["cs.CL", "cs.CL", "cs.AI", "cs.CL"],
            "year": [2009, 2009, 2010, 2011],
            "n_words": [100, 200, 50, 150],
        }
    )


def test_papers_per_year(papers):
    table = corpus.papers_per_year(papers)
    assert table.to_dict("list") == {"year": [2009, 2010, 2011], "papers": [2, 1, 1]}


def test_papers_per_category_counts_every_category(papers):
    table = corpus.papers_per_category(papers).set_index("category")["papers"]
    assert table.to_dict() == {"cs.CL": 3, "cs.AI": 2, "cs.LG": 1}


def test_papers_per_category_top(papers):
    assert len(corpus.papers_per_category(papers, top=1)) == 1


def test_length_by_category(papers):
    table = corpus.length_by_category(papers).set_index("primary_category")
    assert table.loc["cs.CL", "count"] == 3
    assert table.loc["cs.CL", "mean"] == 150
    assert table.index[0] == "cs.CL"  # most papers first


def test_category_by_year_pivot(papers):
    pivot = corpus.category_by_year(papers)
    assert pivot.loc[2009, "cs.CL"] == 2
    assert pivot.loc[2010, "cs.CL"] == 0  # missing combinations become 0


@pytest.mark.parametrize(
    "categories, years, expected",
    [
        (None, None, ["a", "b", "c", "d"]),
        (["cs.AI"], None, ["c"]),
        (None, (2010, 2011), ["c", "d"]),
        (["cs.CL"], (2011, 2011), ["d"]),
    ],
)
def test_filter_papers(papers, categories, years, expected):
    assert corpus.filter_papers(papers, categories, years)["id"].tolist() == expected


def test_share_in_one_chunk(papers):  # n_words: 100, 200, 50, 150
    assert corpus.share_in_one_chunk(papers, chunk_size=150) == 0.75
    assert corpus.share_in_one_chunk(papers.head(0), chunk_size=150) == 0.0


def test_top_words_per_category_finds_each_categorys_own_words():
    papers = pd.DataFrame({
        "primary_category": ["cs.CL", "cs.CL", "cs.AI", "cs.AI", "cs.AI"],
        "abstract": ["translation of language", "language parsing and translation",
                     "planning agents", "agents search plans", "planning under uncertainty"],
    })
    table = corpus.top_words_per_category(papers, n_words=2, min_papers=1)
    best = table.groupby("category")["word"].first()
    assert best["cs.AI"] in {"planning", "agents"}
    assert best["cs.CL"] in {"translation", "language"}
    assert list(table["category"].unique()) == ["cs.AI", "cs.CL"]  # biggest category first


def test_top_words_per_category_drops_words_every_category_uses():
    papers = pd.DataFrame({
        "primary_category": ["cs.CL", "cs.CL", "cs.AI", "cs.AI"],
        "abstract": ["model model translation", "model model translation",
                     "model model planning", "model model planning"],
    })
    table = corpus.top_words_per_category(papers, n_words=1, min_papers=1)
    assert table.set_index("category")["word"].to_dict() == {"cs.AI": "planning", "cs.CL": "translation"}


def test_top_words_per_category_with_too_few_papers_is_empty():
    papers = pd.DataFrame({"primary_category": ["cs.CL"], "abstract": ["just one abstract"]})
    assert corpus.top_words_per_category(papers, min_papers=5).empty
    assert corpus.top_words_per_category(papers.head(0)).empty


def test_category_by_year_groups_small_categories(papers):
    pivot = corpus.category_by_year(papers, top=1)
    assert list(pivot.columns) == ["cs.CL", "other"]
