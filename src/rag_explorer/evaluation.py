"""Measure how well retrieval finds the right papers.

The question file (data/eval/questions.csv) has two columns:
    question      a question a student might ask
    relevant_ids  the arXiv ids of the paper(s) that answer it, separated by ";"

For every question we ask the pipeline for its top chunks, turn them into
a list of documents and score it:

    hit_at_k         1.0 if a relevant document is anywhere in the list
    reciprocal_rank  1 / rank of the first relevant document (0 if none)
    precision_at_k   the share of retrieved documents that are relevant

Example: retrieved = ["a", "b", "c"], relevant = {"b"}  ->  hit 1.0, reciprocal rank 0.5, precision 0.33
"""
from pathlib import Path

import pandas as pd

from rag_explorer.config import RAGConfig
from rag_explorer.data import DataValidationError
from rag_explorer.pipeline import RAGPipeline

# ======================================================================
# Metrics for one question
# ======================================================================

def hit_at_k(retrieved: list[str], relevant: set[str]) -> float:
    """1.0 if any relevant document was retrieved, otherwise 0.0."""
    return float(any(doc_id in relevant for doc_id in retrieved))


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / (rank of the first relevant document), or 0.0 if none was retrieved."""
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


def precision_at_k(retrieved: list[str], relevant: set[str]) -> float:
    """The share of retrieved documents that are relevant."""
    if not retrieved:
        return 0.0
    return sum(doc_id in relevant for doc_id in retrieved) / len(retrieved)


# ======================================================================
# Scoring the question set
# ======================================================================

QUESTION_COLUMNS = ["question", "relevant_ids"]


def load_questions(path: str | Path) -> pd.DataFrame:
    """Read the question file and split relevant_ids into a set per question."""
    questions = pd.read_csv(path, dtype=str)
    missing = [column for column in QUESTION_COLUMNS if column not in questions.columns]
    if missing:
        raise DataValidationError(f"Question file is missing columns: {', '.join(missing)}")
    questions["relevant_ids"] = questions["relevant_ids"].str.split(";").apply(
        lambda ids: {doc_id.strip() for doc_id in ids}
    )
    return questions


def split_answerable(questions: pd.DataFrame, docs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the questions into (answerable, skipped).

    A question is answerable only if at least one of its labelled papers is
    in the documents being indexed. If the answer paper is not indexed,
    retrieval cannot find it, so counting it as a miss would be unfair.
    """
    indexed = set(docs["id"])
    has_answer = questions["relevant_ids"].apply(lambda ids: not ids.isdisjoint(indexed))
    return questions[has_answer].reset_index(drop=True), questions[~has_answer].reset_index(drop=True)


def unique_documents(sources: pd.DataFrame) -> list[str]:
    """The document ids of the retrieved chunks, best first, each id only once.

    One paper can be split into several chunks, so the same id can appear
    more than once in the results.
    """
    return list(dict.fromkeys(sources["doc_id"]))


class Evaluator:
    """Runs the question set through a pipeline and scores the results."""

    def __init__(self, questions: pd.DataFrame):
        self.questions = questions

    def evaluate(self, pipeline: RAGPipeline) -> pd.DataFrame:
        """One row per question with its scores. The pipeline must already be indexed."""
        rows = []
        for question in self.questions.itertuples():
            sources = pipeline.retrieve(pipeline.embed_question(question.question))
            retrieved = unique_documents(sources)
            rows.append({
                "question": question.question,
                "hit": hit_at_k(retrieved, question.relevant_ids),
                "reciprocal_rank": reciprocal_rank(retrieved, question.relevant_ids),
                "precision": precision_at_k(retrieved, question.relevant_ids),
            })
        return pd.DataFrame(rows)

    def compare(self, docs: pd.DataFrame, configs: list[RAGConfig]) -> pd.DataFrame:
        """Index the documents once per config and score each one.

        Returns every question's scores with the config's settings added,
        so the results can be grouped and pivoted with pandas.
        """
        results = []
        for config in configs:
            pipeline = RAGPipeline(config)  # only retrieval is scored, no answers are generated
            pipeline.build_index(docs)
            scores = self.evaluate(pipeline)
            results.append(scores.assign(chunker=config.chunker, chunk_size=config.chunk_size, k=config.k))
        return pd.concat(results, ignore_index=True)


SETTING_COLUMNS = ["chunker", "chunk_size", "k"]


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Average scores per setting: hit rate, MRR and precision, best first."""
    summary = results.groupby(SETTING_COLUMNS)[["hit", "reciprocal_rank", "precision"]].mean()
    summary = summary.rename(columns={"hit": "hit_rate", "reciprocal_rank": "mrr"})
    return summary.round(3).sort_values("mrr", ascending=False).reset_index()


# ======================================================================
# Looking inside one question (why did it fail?)
# ======================================================================

def document_ranking(pipeline: RAGPipeline, question: str) -> pd.DataFrame:
    """Every indexed paper ranked by how similar its best chunk is to the question.

    Columns: rank, doc_id, title, score. This is the same order the search uses, but over
    all papers, so it shows where a paper ended up even when it was not in the top k.
    """
    query = pipeline.embed_question(question)
    chunks = pipeline.store.chunks.assign(score=pipeline.store.vectors @ query)  # cosine similarity of every chunk
    ranking = (
        chunks.groupby("doc_id", sort=False)
        .agg(title=("title", "first"), score=("score", "max"))
        .sort_values("score", ascending=False, kind="stable")
        .reset_index()
    )
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    ranking["score"] = ranking["score"].round(4)
    return ranking
