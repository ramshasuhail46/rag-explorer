"""Tests for viz/charts.py: each chart returns a figure, or None when there is no data."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from rag_explorer import charts
from rag_explorer.chunking import FixedSizeChunker
from rag_explorer.evaluation import summarize


def test_chunk_length_histogram(docs):
    chunks = FixedSizeChunker(chunk_size=3, overlap=0).chunk(docs)
    assert isinstance(charts.chunk_length_histogram(chunks), go.Figure)
    assert charts.chunk_length_histogram(chunks.iloc[0:0]) is None


def test_embedding_map_with_query_star(docs):
    vectors = np.random.default_rng(1).random((5, 4))
    fig = charts.embedding_map(vectors, docs, query_vector=vectors[0])
    assert fig.data[-1].name == "your question"


def test_embedding_map_needs_three_points(docs):
    assert charts.embedding_map(np.ones((2, 4)), docs.head(2)) is None


def test_retrieval_scores():
    sources = pd.DataFrame({"rank": [1], "score": [0.5], "title": ["A"]})
    assert isinstance(charts.retrieval_scores(sources), go.Figure)
    assert charts.retrieval_scores(pd.DataFrame()) is None


# ---------- corpus and evaluation charts ----------

@pytest.fixture
def papers():
    return pd.DataFrame({
        "id": ["a", "b", "c"], "year": [2009, 2009, 2010],
        "primary_category": ["cs.CL", "cs.AI", "cs.CL"], "n_words": [100, 120, 90],
    })


@pytest.fixture
def eval_results():
    return pd.DataFrame({
        "question": ["q1", "q2", "q1", "q2"], "chunker": ["fixed", "fixed", "sentence", "sentence"],
        "chunk_size": [200] * 4, "k": [5] * 4,
        "hit": [1.0, 0.0, 1.0, 1.0], "reciprocal_rank": [1.0, 0.0, 0.5, 1.0], "precision": [0.2, 0, 0.2, 0.2],
    })


def test_papers_per_year_groups_small_categories(papers):
    fig = charts.papers_per_year(papers, top_categories=1)
    assert {trace.name for trace in fig.data} == {"cs.CL", "other"}


def test_top_categories():
    table = pd.DataFrame({"category": ["cs.CL", "cs.AI"], "papers": [3, 2]})
    assert charts.top_categories(table) is not None


def test_abstract_length_by_category(papers):
    assert charts.abstract_length_by_category(papers) is not None


def test_evaluation_scores_has_both_metrics(eval_results):
    summary = summarize(eval_results)
    fig = charts.evaluation_scores(summary)
    assert {trace.name for trace in fig.data} == {"hit_rate", "mrr"}


def test_question_heatmap_shape(eval_results):
    fig = charts.question_heatmap(eval_results)
    assert fig.data[0].z.shape == (2, 2)  # 2 questions x 2 settings


def test_question_heatmap_orders_columns_by_k_and_rows_easiest_first():
    results = pd.DataFrame({
        "question": ["hard", "easy"] * 3, "chunker": ["fixed"] * 6, "chunk_size": [200] * 6,
        "k": [10, 10, 3, 3, 5, 5], "reciprocal_rank": [0.0, 1.0, 0.0, 1.0, 0.5, 1.0],
    })
    fig = charts.question_heatmap(results)
    assert list(fig.data[0].x) == ["fixed / 200w / k=3", "fixed / 200w / k=5", "fixed / 200w / k=10"]
    assert list(fig.data[0].y) == ["easy", "hard"]


def test_setting_labels(eval_results):
    assert charts.setting_labels(eval_results).iloc[0] == "fixed / 200w / k=5"


def test_abstract_length_histogram_marks_the_chunk_size(papers):
    fig = charts.abstract_length_histogram(papers, chunk_size=110)
    assert fig.layout.shapes[0].x0 == 110
    assert charts.abstract_length_histogram(pd.DataFrame(), chunk_size=110) is None


def test_top_words_by_category_has_one_panel_per_category():
    table = pd.DataFrame({"category": ["cs.AI", "cs.AI", "cs.CL"], "word": ["agents", "planning", "language"],
                          "score": [0.3, 0.2, 0.4]})
    fig = charts.top_words_by_category(table)
    assert {label.text for label in fig.layout.annotations} == {"cs.AI", "cs.CL"}


@pytest.mark.parametrize("chart", [charts.papers_per_year, charts.abstract_length_by_category,
                                   charts.top_categories, charts.evaluation_scores, charts.question_heatmap,
                                   charts.top_words_by_category])
def test_new_charts_return_none_when_empty(chart):
    assert chart(pd.DataFrame()) is None
