# RAG Explorer

Ask questions about arXiv research papers.
The app finds the most relevant passages with TF-IDF and a FAISS vector index, and asks an OpenAI model to answer
using only those passages, citing each one. Every step (chunking, embedding, retrieval,
prompt) is shown in the app, and a labelled question set measures how well retrieval works.

## Features

- **Documents tab**: build the search index and see each step (loading, chunking, TF-IDF
  embedding, storing), with charts of chunk lengths and a 2-D map of the embeddings.
- **Ask tab**: ask a question and get an answer that cites its sources, plus the retrieved
  passages, their similarity scores and the exact prompt sent to the model.
- **Corpus tab**: explore the papers with category, year and title filters
  (papers per year, top categories, abstract lengths) and the data-cleaning report.
- **Evaluation tab**: score retrieval (hit rate, MRR, precision@k) on hand-labelled
  questions and compare chunkers and k values.
- **Offline mode**: answers by picking sentences from the passages when there is no OpenAI key.

## Screenshots

**Ask a question**: the answer cites its sources, and every retrieved passage is listed below it.

![Ask tab](docs/screenshots/ask.png)

**Evaluate retrieval**: compare chunkers and k values on the labelled questions.

![Evaluation tab](docs/screenshots/evaluation.png)

**Explore the corpus**: filter the papers by category, year and title.

![Corpus tab](docs/screenshots/corpus.png)

## Requirements

- Python 3.10 or newer (developed on 3.13)
- An OpenAI API key (optional; the offline mode works without one)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env    # then put your OpenAI key in .env
```

## Data

The papers come from the [arXiv dataset on Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv)
(Cornell University, CC0 licence).

**The cleaned dataset is already included** in `data/processed/docs.csv`
(4,976 cs.CL / cs.AI papers after cleaning, about 5 MB), so you can skip straight to **Run**.

To rebuild it from scratch:

1. Download `arxiv-metadata-oai-snapshot.json` (about 5 GB) from the Kaggle page above.
2. Put it in `data/raw/` (this folder is gitignored).
3. Run `python scripts/prepare_data.py`. It streams the file in pieces, keeps cs.CL and
   cs.AI papers, cleans them and writes `data/processed/docs.csv` and `cleaning_report.csv`.

## Run

```bash
streamlit run ui/app.py          # then open http://localhost:8501
```

## Test and lint

```bash
python -m pytest                                  # 123 tests
python -m pytest --cov=rag_explorer               # with coverage (about 99%)
ruff check .                                      # style, import order, likely bugs
```

The tests cover every file in `src/rag_explorer/`, including invalid inputs and edge cases.
The Streamlit screens in `ui/` are checked by hand in the browser.

## Project layout

One file per step of the pipeline, so each file matches one box in the architecture diagram.

```
ui/                        the user interface: Streamlit screens only, no RAG logic
  app.py                   the sidebar and the page with its 4 tabs
  shared.py                file paths, labels and the app's data types
  documents_tab.py         1 · build the index, show every step
  ask_tab.py               2 · ask a question, see the answer, sources and steps
  corpus_tab.py            3 · explore the arXiv papers with filters
  evaluation_tab.py        4 · score retrieval on the labelled questions

src/rag_explorer/          the RAG library (no Streamlit code)
  config.py                RAGConfig: all pipeline settings, checked on creation
  data.py                  read the raw arXiv file, load the cleaned papers
  corpus.py                DataCleaner (validate + clean, with a report) and pandas summaries
  chunking.py              Chunker base class, fixed-size and sentence chunkers
  embedding.py             Embedder base class and the TF-IDF embedder
  vector_store.py          VectorStore: a FAISS index that finds the closest vectors
  generation.py            Generator base class, the prompt, OpenAI and offline generators
  pipeline.py              RAGPipeline: chunk -> embed -> store -> retrieve -> generate
  evaluation.py            retrieval metrics (hit rate, MRR, precision) and the Evaluator
  charts.py                every Plotly chart

scripts/prepare_data.py    builds the cleaned dataset from the raw arXiv download
data/eval/questions.csv    hand-labelled questions with the paper that answers each one
tests/                     pytest tests, one file per library file
docs/screenshots/          the screenshots in this README
```

## Notes

- `ui/app.py` and the scripts add `src/` to Python's path themselves, so the app runs
  without `pip install -e .`. (On macOS, Python 3.13 sometimes ignores the editable install.)
- Without an OpenAI key the app still works: choose **Offline (extractive)** in the sidebar.
