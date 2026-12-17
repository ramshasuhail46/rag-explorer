"""Chart functions: each takes data and returns a Plotly figure.

No app code lives here, so the same charts can be reused and tested
on their own. Each function returns None when there is nothing to draw.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

MAX_MAP_POINTS = 1500  # keep the embedding map fast and readable


def chunk_length_histogram(chunks: pd.DataFrame):
    """Histogram: how many words each chunk has."""
    if chunks.empty:
        return None
    return px.histogram(chunks, x="n_words", nbins=30,
                        title="Chunk length distribution",
                        labels={"n_words": "Words per chunk", "count": "Number of chunks"})


def embedding_map(vectors: np.ndarray, chunks: pd.DataFrame, query_vector: np.ndarray | None = None):
    """Scatter plot of the chunk vectors squeezed into 2D with PCA.

    Chunks that are close together on the map have similar content.
    If a query vector is given it is drawn as a star.
    """
    if len(vectors) < 3:
        return None

    # Use a random sample when there are many chunks (fixed seed = same map every time).
    rng = np.random.default_rng(seed=0)
    sample = rng.choice(len(vectors), size=min(MAX_MAP_POINTS, len(vectors)), replace=False)

    pca = PCA(n_components=2, random_state=0)
    points = pca.fit_transform(vectors[sample])
    plot_data = chunks.iloc[sample].assign(x=points[:, 0], y=points[:, 1])
    plot_data["preview"] = plot_data["text"].str.slice(0, 80) + "..."

    fig = px.scatter(plot_data, x="x", y="y", hover_data=["title", "preview"],
                     title="Embedding map (each dot is a chunk)",
                     labels={"x": "PCA component 1", "y": "PCA component 2"})

    if query_vector is not None:
        qx, qy = pca.transform(query_vector.reshape(1, -1))[0]
        fig.add_trace(go.Scatter(x=[qx], y=[qy], mode="markers", name="your question",
                                 marker={"symbol": "star", "size": 20, "color": "red",
                                         "line": {"width": 1.5, "color": "white"}}))
    return fig


def retrieval_scores(sources: pd.DataFrame):
    """Horizontal bar chart: similarity of each retrieved chunk to the question."""
    if sources.empty:
        return None
    chart_data = sources.assign(label=sources["rank"].astype(str) + ". " + sources["title"].str.slice(0, 50))
    fig = px.bar(chart_data, x="score", y="label", orientation="h",
                 title="Similarity of each retrieved chunk to your question",
                 labels={"score": "Cosine similarity", "label": "Chunk"})
    fig.update_yaxes(autorange="reversed")  # rank 1 at the top
    return fig


# ---------- corpus explorer charts ----------

def papers_per_year(papers: pd.DataFrame, top_categories: int = 5):
    """Stacked bar chart: papers per year, split by main category (small categories grouped as "other")."""
    if papers.empty:
        return None
    biggest = papers["primary_category"].value_counts().head(top_categories).index
    category = papers["primary_category"].where(papers["primary_category"].isin(biggest), "other")
    counts = papers.assign(category=category).groupby(["year", "category"]).size().reset_index(name="papers")
    return px.bar(counts, x="year", y="papers", color="category", title="Papers per year",
                  labels={"year": "Year", "papers": "Number of papers", "category": "Main category"})


def abstract_length_histogram(papers: pd.DataFrame, chunk_size: int):
    """Histogram of abstract lengths, with a line at the chunk size: abstracts left of it are never split."""
    if papers.empty:
        return None
    fig = px.histogram(papers, x="n_words", nbins=40, title="Abstract length compared with the chunk size",
                       labels={"n_words": "Words in abstract"})
    fig.update_yaxes(title_text="Number of papers")
    fig.add_vline(x=chunk_size, line_dash="dash", line_color="red",
                  annotation_text=f"chunk size = {chunk_size} words", annotation_position="top right")
    return fig


def top_words_by_category(top_words: pd.DataFrame):
    """One small bar chart per main category with its top words (the table from corpus.top_words_per_category)."""
    if top_words.empty:
        return None
    fig = px.bar(top_words, x="score", y="word", facet_col="category", orientation="h",
                 facet_col_spacing=0.1, title="What each main category is about: its most distinctive words",
                 labels={"score": "Extra TF-IDF weight", "word": ""})
    fig.update_yaxes(matches=None, showticklabels=True, autorange="reversed")  # each category its own words
    fig.update_xaxes(matches=None)
    fig.for_each_annotation(lambda label: label.update(text=label.text.split("=")[-1]))  # "category=cs.AI" -> "cs.AI"
    return fig


def top_categories(category_counts: pd.DataFrame):
    """Horizontal bar chart of the table from analysis.papers_per_category."""
    if category_counts.empty:
        return None
    fig = px.bar(category_counts, x="papers", y="category", orientation="h",
                 title="Most common categories (a paper can have several)",
                 labels={"papers": "Number of papers", "category": "Category"})
    fig.update_yaxes(autorange="reversed")  # biggest at the top
    return fig


def abstract_length_by_category(papers: pd.DataFrame, top_categories: int = 8):
    """Box plot: how long abstracts are in the biggest main categories."""
    if papers.empty:
        return None
    biggest = papers["primary_category"].value_counts().head(top_categories).index
    data = papers[papers["primary_category"].isin(biggest)]
    return px.box(data, x="primary_category", y="n_words", title="Abstract length by main category",
                  category_orders={"primary_category": list(biggest)},
                  labels={"primary_category": "Main category", "n_words": "Words in abstract"})


# ---------- evaluation charts ----------

def setting_labels(table: pd.DataFrame) -> pd.Series:
    """A short name for each setting, e.g. "fixed / 200w / k=5" (chunker / chunk size in words / k)."""
    return table["chunker"] + " / " + table["chunk_size"].astype(str) + "w / k=" + table["k"].astype(str)


def evaluation_scores(summary: pd.DataFrame):
    """Grouped bar chart: hit rate and MRR for every setting (from evaluator.summarize)."""
    if summary.empty:
        return None
    data = summary.assign(setting=setting_labels(summary))
    long = data.melt(id_vars="setting", value_vars=["hit_rate", "mrr"], var_name="metric", value_name="score")
    fig = px.bar(long, x="setting", y="score", color="metric", barmode="group",
                 title="Retrieval quality per setting (higher is better)",
                 labels={"setting": "Chunker / k", "score": "Score", "metric": "Metric"})
    fig.update_yaxes(range=[0, 1])
    return fig


def question_heatmap(results: pd.DataFrame):
    """Heatmap: reciprocal rank of every question (rows) under every setting (columns).

    Green = the right paper was ranked first, red = it was not found. Columns go in
    setting order (k = 3, 5, 10, not 10, 3, 5), rows from the easiest question to the hardest.
    """
    if results.empty:
        return None
    data = results.assign(setting=setting_labels(results))
    data["question"] = data["question"].where(data["question"].str.len() <= 45,
                                              data["question"].str.slice(0, 42) + "...")  # keep labels short
    grid = data.pivot_table(index="question", columns="setting", values="reciprocal_rank", aggfunc="mean")
    column_order = data.sort_values(["chunker", "chunk_size", "k"])["setting"].unique()
    row_order = grid.mean(axis=1).sort_values(ascending=False, kind="stable").index
    grid = grid.loc[row_order, column_order]
    fig = px.imshow(grid, color_continuous_scale="RdYlGn", zmin=0, zmax=1, aspect="auto",
                    title="Where the right paper was ranked (1 = first, 0.5 = second, 0 = not found)",
                    labels={"x": "Setting", "y": "Question", "color": "1 / rank"})
    fig.update_layout(height=max(400, 28 * len(grid)))
    fig.update_xaxes(tickangle=-30)
    return fig
