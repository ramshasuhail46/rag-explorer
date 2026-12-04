"""Take a subset of arXiv papers, clean it and save it as data/processed/docs.csv.

Run once from the project root:
    python scripts/prepare_data.py

It also saves the cleaning report (shown in the app) and prints summary
tables (papers per year, per category, ...) to copy into the report.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # find rag_explorer without pip install

import pandas as pd

from rag_explorer import corpus
from rag_explorer.corpus import DataCleaner
from rag_explorer.data import JsonLinesReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "arxiv-metadata-oai-snapshot.json"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
CATEGORIES = {"cs.CL", "cs.AI"}
MAX_DOCS = 5000


def read_matching_papers() -> pd.DataFrame:
    """Read the big raw file piece by piece and keep papers in our categories."""
    kept, total = [], 0
    for chunk in JsonLinesReader().read_chunks(RAW_PATH):
        paper_categories = chunk["categories"].fillna("").str.split()
        chunk = chunk[paper_categories.apply(lambda cats: not CATEGORIES.isdisjoint(cats))]
        kept.append(chunk)
        total += len(chunk)
        if total >= MAX_DOCS:
            break
    return pd.concat(kept, ignore_index=True).head(MAX_DOCS)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cleaner = DataCleaner()
    papers = cleaner.clean(read_matching_papers())
    papers.to_csv(OUT_DIR / "docs.csv", index=False)
    cleaner.report().to_csv(OUT_DIR / "cleaning_report.csv", index=False)  # shown in the app's corpus tab

    # Print summary tables for the report (the app draws its charts from docs.csv itself).
    tables = {
        "Cleaning report": cleaner.report(),
        "Papers per year": corpus.papers_per_year(papers),
        "Most common categories": corpus.papers_per_category(papers),
        "Abstract length by category": corpus.length_by_category(papers),
        "Papers per year and category": corpus.category_by_year(papers).reset_index(),
    }
    for name, table in tables.items():
        print(f"\n{name}\n{table.to_string(index=False)}")

    print(f"\nSaved {len(papers)} cleaned papers to {OUT_DIR / 'docs.csv'}")


if __name__ == "__main__":
    main()
