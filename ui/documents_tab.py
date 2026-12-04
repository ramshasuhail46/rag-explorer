"""Tab 1: build the search index from the arXiv papers and show what happened at every step."""
import time
from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st

from rag_explorer import charts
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

        st.markdown("**See how one document was split**")
        titles = dict(zip(docs["id"], docs["title"], strict=True))
        chosen = st.selectbox("Paper", list(titles), format_func=titles.get, key="chunk_doc")
        for row in chunks[chunks["doc_id"] == chosen].itertuples():
            st.caption(f"{row.chunk_id} · {row.n_words} words")
            st.code(row.text, language=None, wrap_lines=True)


def show_embedding_step(index: BuiltIndex) -> None:
    chunks, vectors, embedder = index.chunks, index.vectors, index.pipeline.embedder
    with st.expander(f"Step 3 · Embedding: {vectors.shape[0]:,} vectors × {vectors.shape[1]:,} numbers "
                     f"({index.timings['embed']:.2f}s)"):
        st.write(embedder.describe(vectors.shape[1]))

        st.markdown("**Look inside one vector**")
        position = st.selectbox("Chunk", range(len(chunks)), format_func=lambda i: chunks.loc[i, "chunk_id"],
                                key="embed_chunk")
        vector = vectors[position]
        st.code(chunks.loc[position, "text"], language=None, wrap_lines=True)
        st.write(f"{(vector != 0).sum():,} of {len(vector):,} numbers are non-zero. A look inside:")
        st.dataframe(embedder.explain_vector(vector), hide_index=True)

        st.plotly_chart(charts.embedding_map(vectors, chunks), width="stretch")
        st.caption("The vectors are squeezed into 2D with PCA. Chunks that are close together have similar content.")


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
