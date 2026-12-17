"""Tests for the retrieval metrics and the Evaluator."""
import pandas as pd
import pytest

from rag_explorer.config import RAGConfig
from rag_explorer.data import DataValidationError
from rag_explorer.evaluation import (
    Evaluator,
    document_ranking,
    hit_at_k,
    load_questions,
    precision_at_k,
    reciprocal_rank,
    split_answerable,
    summarize,
    unique_documents,
)
from rag_explorer.pipeline import RAGPipeline

# ---------- metrics ----------

@pytest.mark.parametrize(
    "retrieved, hit, rr, precision",
    [
        (["a", "b", "c"], 1.0, 0.5, 1 / 3),  # relevant doc at rank 2
        (["b", "x"], 1.0, 1.0, 0.5),         # relevant doc at rank 1
        (["x", "y"], 0.0, 0.0, 0.0),         # not found
        ([], 0.0, 0.0, 0.0),                 # nothing retrieved
    ],
)
def test_metrics(retrieved, hit, rr, precision):
    relevant = {"b"}
    assert hit_at_k(retrieved, relevant) == hit
    assert reciprocal_rank(retrieved, relevant) == rr
    assert precision_at_k(retrieved, relevant) == pytest.approx(precision)


def test_unique_documents_keeps_first_appearance():
    sources = pd.DataFrame({"doc_id": ["d2", "d2", "d1", "d2"]})
    assert unique_documents(sources) == ["d2", "d1"]


# ---------- question file ----------

def test_load_questions_splits_ids(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("question,relevant_ids\nWhat?,d1; d2\n")
    assert load_questions(path)["relevant_ids"][0] == {"d1", "d2"}


def test_load_questions_checks_columns(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("question\nWhat?\n")
    with pytest.raises(DataValidationError):
        load_questions(path)


# ---------- evaluator ----------

@pytest.fixture
def questions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "question": ["How does self-attention model sequences?", "How do agents maximize reward?"],
            "relevant_ids": [{"d1"}, {"d4"}],
        }
    )


def test_compare_scores_every_config(docs, questions):
    configs = [RAGConfig(chunker="fixed", k=2), RAGConfig(chunker="sentence", chunk_size=100, k=2)]
    results = Evaluator(questions).compare(docs, configs)

    assert len(results) == 4  # 2 questions x 2 configs
    assert set(results["chunker"]) == {"fixed", "sentence"}
    assert set(results["chunk_size"]) == {200, 100}
    assert results["hit"].tolist() == [1.0, 1.0, 1.0, 1.0]  # the topics are easy to tell apart


def test_summarize_averages_per_config():
    results = pd.DataFrame(
        {
            "chunker": ["fixed", "fixed", "sentence", "sentence"],
            "chunk_size": [200] * 4,
            "k": [5] * 4,
            "hit": [1.0, 0.0, 1.0, 1.0],
            "reciprocal_rank": [1.0, 0.0, 0.5, 1.0],
            "precision": [0.2, 0.0, 0.2, 0.2],
        }
    )
    summary = summarize(results)
    assert summary["chunker"].tolist() == ["sentence", "fixed"]  # best MRR first
    assert summary.loc[0, "hit_rate"] == 1.0
    assert summary.loc[1, "mrr"] == 0.5


def test_split_answerable_skips_questions_whose_paper_is_not_indexed(docs):
    questions = pd.DataFrame(
        {"question": ["in index", "not in index", "one of two in index"],
         "relevant_ids": [{"d1"}, {"zzz"}, {"zzz", "d3"}]}
    )
    answerable, skipped = split_answerable(questions, docs)
    assert answerable["question"].tolist() == ["in index", "one of two in index"]
    assert skipped["question"].tolist() == ["not in index"]


def test_summarize_keeps_chunk_sizes_apart():
    results = pd.DataFrame({"chunker": ["fixed"] * 2, "chunk_size": [100, 200], "k": [5] * 2,
                            "hit": [1.0, 0.0], "reciprocal_rank": [1.0, 0.0], "precision": [0.2, 0.0]})
    assert summarize(results)["chunk_size"].tolist() == [100, 200]


# ---------- why did a question fail? ----------

def test_document_ranking_puts_the_matching_paper_first(docs):
    pipeline = RAGPipeline(RAGConfig(chunk_size=50, overlap=10))
    pipeline.build_index(docs)
    ranking = document_ranking(pipeline, "agents maximizing reward")
    assert ranking.iloc[0]["doc_id"] == "d4"
    assert ranking["rank"].tolist() == list(range(1, len(docs) + 1))  # every paper once
    assert ranking["score"].is_monotonic_decreasing
