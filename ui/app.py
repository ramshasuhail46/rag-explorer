"""RAG Explorer: a Streamlit app that shows every step of the RAG pipeline.

    Tab 1 (Documents): load -> chunk -> embed -> store
    Tab 2 (Ask):       question -> vector -> retrieve -> prompt -> answer
    Tab 3 (Corpus):    explore the cleaned arXiv data with filters
    Tab 4 (Evaluate):  measure how often retrieval finds the right paper

This file builds the sidebar and the page. Each tab lives in its own
*_tab.py file, and shared.py holds the file paths and data types they share.

Run from the project root:
    streamlit run ui/app.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # find rag_explorer without pip install

import streamlit as st
from dotenv import load_dotenv

import ask_tab
import corpus_tab
import documents_tab
import evaluation_tab
from rag_explorer.config import CHUNKER_CHOICES, RAGConfig
from shared import ANSWER_CHOICES, CHUNKER_LABELS, PROJECT_ROOT, Settings


def read_settings() -> Settings:
    """Draw the sidebar and return what the user chose."""
    st.sidebar.header("Settings")

    st.sidebar.subheader("Documents")
    n_papers = st.sidebar.slider("Number of arXiv papers", 100, 5000, 1000, step=100)

    st.sidebar.subheader("Indexing")
    chunker = st.sidebar.selectbox("Chunker", CHUNKER_CHOICES, format_func=CHUNKER_LABELS.get)
    chunk_size = st.sidebar.slider("Chunk size (words)", 50, 400, 200, step=10)
    max_overlap = chunk_size // 2
    overlap = st.sidebar.slider("Overlap (words)", 0, max_overlap, min(40, max_overlap), step=5,
                                disabled=chunker != "fixed", help="Only used by the fixed-size chunker")

    st.sidebar.subheader("Answering")
    k = st.sidebar.slider("Chunks to retrieve (k)", 1, 10, 5)
    answer_with = st.sidebar.radio("Write the answer with", ANSWER_CHOICES)

    config = RAGConfig(chunker=chunker, chunk_size=chunk_size, overlap=overlap, k=k,
                       llm_model=os.getenv("OPENAI_MODEL", RAGConfig.llm_model))
    return Settings(config, n_papers, answer_with)


# =====================================================================
# Page
# =====================================================================

load_dotenv(PROJECT_ROOT / ".env")  # puts OPENAI_API_KEY from .env into the environment

# When a file changes, Streamlit only reloads modules from ui/ and from the folders on PYTHONPATH.
# Adding src means an edit to rag_explorer shows up after a browser refresh, without a restart.
SRC = str(PROJECT_ROOT / "src")
if SRC not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")]))
st.set_page_config(page_title="RAG Explorer", layout="wide")

settings = read_settings()

st.title("RAG Explorer")
st.caption("Ask questions about arXiv research papers and see every step the system takes.")

tab_documents, tab_ask, tab_corpus, tab_evaluate = st.tabs(
    ["1 · Documents & indexing", "2 · Ask a question", "3 · Explore the corpus", "4 · Evaluate retrieval"]
)
with tab_documents:
    documents_tab.show(settings)
with tab_ask:
    ask_tab.show(settings)
with tab_corpus:
    corpus_tab.show(settings)
with tab_evaluate:
    evaluation_tab.show(settings)
