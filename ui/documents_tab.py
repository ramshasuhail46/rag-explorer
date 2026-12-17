"""Tab 1: build the search index from the arXiv papers and show what happened at every step."""
import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import streamlit as st

from rag_explorer import charts
from rag_explorer.chunking import count_words
from rag_explorer.config import RAGConfig
from rag_explorer.data import load_arxiv
from rag_explorer.pipeline import RAGPipeline
from shared import ARXIV_CSV, CHUNKER_LABELS, BuiltIndex, Settings


def show(settings: Settings) -> None:
    if not ARXIV_CSV.exists():
        st.info("Run `python scripts/prepare_data.py` first to create the arXiv data.")
        return

    st.subheader("Process documents")
    st.write(f"Builds the search index from the first **{settings.n_papers:,} arXiv papers**: "
             "**load → chunk → embed → store**. Run it again after changing the settings.")
    if st.button("Process documents", type="primary"):
        process_documents(settings)

    index: BuiltIndex | None = st.session_state.get("index")
    if index is None:
        return
    if index.fingerprint != settings.index_fingerprint():
        st.warning("The settings changed since the last run. Click **Process documents** to update.")

    st.markdown("#### What happened behind the scenes")
    show_loading_step(index)
    show_chunking_step(index)
    show_embedding_step(index)
    show_storing_step(index)


# ---------- building the index ----------

@contextmanager
def timer(timings: dict[str, float], step: str) -> Iterator[None]:
    """Measure how long the code inside a `with timer(...)` block takes."""
    start = time.perf_counter()
    yield
    timings[step] = time.perf_counter() - start


def process_documents(settings: Settings) -> None:
    """Run the indexing steps one by one, showing progress, and keep the result."""
    config, timings = settings.config, {}
    with st.status("Processing documents...", expanded=True) as status:
        pipeline = RAGPipeline(config)

        st.markdown("**Step 1 · Loading documents**")
        with timer(timings, "load"):
            docs = load_arxiv(ARXIV_CSV, limit=settings.n_papers)
        st.write(f"Loaded {len(docs):,} papers from `data/processed/docs.csv`.")

        st.markdown(f"**Step 2 · Chunking** {len(docs):,} documents ({CHUNKER_LABELS[config.chunker]})")
        with timer(timings, "chunk"):
            chunks = pipeline.chunk(docs)
        st.write(f"Created {len(chunks):,} chunks.")

        st.markdown(f"**Step 3 · Embedding** {len(chunks):,} chunks with {pipeline.embedder.name}")
        with timer(timings, "embed"):
            vectors = pipeline.embed(chunks)
        st.write(f"Created {vectors.shape[0]:,} vectors with {vectors.shape[1]:,} numbers each.")

        st.markdown("**Step 4 · Storing** the vectors in the vector store")
        with timer(timings, "store"):
            pipeline.store_vectors(chunks, vectors)

        status.update(label=f"Done: {len(chunks):,} chunks are ready to search", state="complete", expanded=False)

    # Keep everything so the steps can be shown again after Streamlit reruns the script.
    st.session_state.index = BuiltIndex(pipeline, docs, chunks, vectors, settings.index_fingerprint(), timings)
    st.session_state.pop("last_answer", None)


# ---------- showing each step ----------

def show_loading_step(index: BuiltIndex) -> None:
    docs = index.docs
    with st.expander(f"Step 1 · Loading: {len(docs):,} documents ({index.timings['load']:.2f}s)"):
        st.write("Every paper becomes one row with the columns `id`, `title` and `text` "
                 "(the text is the paper's abstract).")
        words = docs["text"].str.split().str.len()

        col1, col2, col3 = st.columns(3)
        col1.metric("Papers", f"{len(docs):,}")
        col2.metric("Total words", f"{words.sum():,}")
        col3.metric("Average words per paper", f"{words.mean():.0f}")

        st.write("**The first 50 papers**")
        preview = docs.assign(text=docs["text"].str.slice(0, 120) + "...")
        st.dataframe(preview.head(50), hide_index=True)


CHUNKER_EXPLANATIONS = {
    "fixed": "Each document is cut every **{chunk_size} words**. Neighbouring chunks share **{overlap} words**, "
             "so a sentence cut at a border still appears whole in the next chunk.",
    "sentence": "Whole sentences are added to a chunk until it would pass **{chunk_size} words**, "
                "so no sentence is cut in half.",
}


def show_chunking_step(index: BuiltIndex) -> None:
    docs, chunks, config = index.docs, index.chunks, index.pipeline.config
    with st.expander(f"Step 2 · Chunking: {len(chunks):,} chunks ({index.timings['chunk']:.2f}s)"):
        st.write(CHUNKER_EXPLANATIONS[config.chunker].format(chunk_size=config.chunk_size, overlap=config.overlap))

        a, b, c = st.columns(3)
        a.metric("Chunks", f"{len(chunks):,}")
        b.metric("Average words per chunk", f"{chunks['n_words'].mean():.0f}")
        c.metric("Chunks per document", f"{len(chunks) / len(docs):.1f}")
        st.plotly_chart(charts.chunk_length_histogram(chunks), width="stretch")

        st.markdown("**Before and after: one paper**")
        show_one_paper_split(docs, chunks, config)


def show_one_paper_split(docs: pd.DataFrame, chunks: pd.DataFrame, config: RAGConfig) -> None:
    """Show one paper's whole abstract next to the chunks it was cut into."""
    # Papers that were cut into several chunks come first, so the default choice shows a real split.
    n_chunks = chunks["doc_id"].value_counts()
    papers = docs.assign(n_chunks=docs["id"].map(n_chunks).fillna(0).astype(int))
    papers = papers.sort_values("n_chunks", ascending=False, kind="stable").set_index("id")

    chosen = st.selectbox("Paper", papers.index,
                          format_func=lambda i: f"{papers.loc[i, 'title']}  ({papers.loc[i, 'n_chunks']} chunks)",
                          key="chunk_doc")
    paper = papers.loc[chosen]
    pieces = chunks[chunks["doc_id"] == chosen]

    before, after = st.columns(2)
    with before:
        st.markdown(f"**Before: the whole paper** ({count_words(paper['text'])} words)")
        st.caption(f"{chosen} · {paper['title']}")
        st.code(paper["text"], language=None, wrap_lines=True)
    with after:
        st.markdown(f"**After: {len(pieces)} chunk{'s' if len(pieces) != 1 else ''}**")
        if config.chunker == "fixed" and len(pieces) > 1:
            st.caption(f"The last {config.overlap} words of each chunk are repeated at the start of the next "
                       "(the overlap).")
        for row in pieces.itertuples():
            st.caption(f"{row.chunk_id} · {row.n_words} words")
            st.code(row.text, language=None, wrap_lines=True)


def show_embedding_step(index: BuiltIndex) -> None:
    chunks, vectors, embedder = index.chunks, index.vectors, index.pipeline.embedder
    with st.expander(f"Step 3 · Embedding: {vectors.shape[0]:,} vectors × {vectors.shape[1]:,} numbers "
                     f"({index.timings['embed']:.2f}s)"):
        st.write(embedder.describe(vectors.shape[1]))

        pieces = chosen_paper_chunks(index)
        st.markdown(f"**The same paper as vectors:** {pieces['title'].iloc[0]}")
        st.caption("Pick a different paper in Step 2.")
        position = st.selectbox("Chunk", pieces.index, format_func=lambda i: chunks.loc[i, "chunk_id"],
                                key=f"embed_chunk_{pieces['doc_id'].iloc[0]}")
        vector = vectors[position]
        st.code(chunks.loc[position, "text"], language=None, wrap_lines=True)

        nonzero = np.flatnonzero(vector)
        names = embedder.feature_names(len(vector))
        st.write(f"This chunk became a vector of **{len(vector):,} numbers**, one per word in the vocabulary. "
                 f"Only **{len(nonzero):,}** of them are not zero.")
        show_vector_slice(vector, names)
        st.write("Every number that is not zero, highest first (each one belongs to a word in the chunk):")
        st.dataframe(
            pd.DataFrame({"position": nonzero, "word": [names[i] for i in nonzero], "weight": vector[nonzero].round(3)})
            .sort_values("weight", ascending=False),
            hide_index=True,
        )

        st.plotly_chart(charts.embedding_map(vectors, chunks), width="stretch")
        st.caption("The vectors are squeezed into 2D with PCA. Chunks that are close together have similar content.")


def show_vector_slice(vector: np.ndarray, names: list[str], width: int = 3) -> None:
    """Show a few numbers of the vector around its biggest one, with the word behind each position.

    The first numbers of a vector are almost always 0, which hides what a vector is like.
    A slice around the biggest number shows both: one word that matters, surrounded by zeros.
    """
    if not vector.any():
        st.write("All its numbers are 0: none of the chunk's words are in the vocabulary.")
        return
    biggest = int(vector.argmax())
    positions = range(max(0, biggest - width), min(len(vector), biggest + width + 1))
    window = pd.DataFrame({"word": [names[i] for i in positions],
                           "value": [f"{vector[i]:.3f}" for i in positions]},  # text, so the table has one type
                          index=[f"position {i}" for i in positions]).T
    st.write(f"A slice of the vector around its biggest number, at position {biggest} (the word "
             f"**{names[biggest]}**). The positions follow the vocabulary in alphabetical order. The chunk does not "
             "use most of the neighbouring words, so their numbers are 0:")
    st.dataframe(window)


def show_storing_step(index: BuiltIndex) -> None:
    store = index.pipeline.store
    with st.expander(f"Step 4 · Storing: {store.size:,} vectors ({index.timings['store']:.3f}s)"):
        a, b, c = st.columns(3)
        a.metric("Vector store", "FAISS")
        b.metric("Chunks stored", f"{store.size:,}")
        c.metric("Memory used", f"{store.vectors.nbytes / 1_000_000:.1f} MB")
        st.write("The vector store keeps the chunk table and the vectors side by side (row i = chunk i). "
                 "The vectors are added to a FAISS IndexFlatIP index. To search, FAISS computes the inner "
                 "product of the question's vector with every stored vector (equal to cosine similarity, "
                 "because all vectors have length 1) and returns the closest chunks.")

        pieces = chosen_paper_chunks(index)
        st.markdown(f"**The same paper inside the store:** {pieces['title'].iloc[0]}")
        st.write(f"The store is one big table of numbers: **{store.size:,} rows** (one per chunk) × "
                 f"**{store.vectors.shape[1]:,} columns** (one per word). This paper's chunks are row(s) "
                 f"**{', '.join(str(row) for row in pieces.index)}**. Below are those rows, showing only the "
                 "8 columns (words) with the most weight in them. Their other columns are mostly 0.")
        weights = store.vectors[pieces.index]
        names = index.pipeline.embedder.feature_names(store.vectors.shape[1])
        best_columns = np.argsort(weights.sum(axis=0))[::-1][:8]
        matrix = pd.DataFrame(weights[:, best_columns].round(3), columns=[names[i] for i in best_columns])
        matrix.insert(0, "row", pieces.index)
        matrix.insert(1, "chunk_id", pieces["chunk_id"].to_numpy())
        st.dataframe(matrix, hide_index=True)
        st.caption(f"The FAISS index holds ntotal = {store.index.ntotal:,} vectors of d = {store.index.d:,} numbers. "
                   "FAISS only sees the numbers. The row number is how a search result is linked back to its "
                   "chunk text.")


def chosen_paper_chunks(index: BuiltIndex) -> pd.DataFrame:
    """The chunks of the paper picked in Step 2. Their row labels are their row numbers in the vector store."""
    chunks = index.chunks
    doc_id = st.session_state.get("chunk_doc", chunks["doc_id"].iloc[0])
    return chunks[chunks["doc_id"] == doc_id]
