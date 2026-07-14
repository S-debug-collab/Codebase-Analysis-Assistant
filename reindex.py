#!/usr/bin/env python
"""CLI entrypoint to (re)build the FAISS index for a repo.

Run manually:
    python reindex.py --repo /path/to/repo --out ./storage

Also called by .github/workflows/reindex.yml on every push to main, so the
index auto-updates whenever a new commit lands.
"""

import argparse

from dotenv import load_dotenv

from src.config import REPO_PATH, INDEX_DIR
from src.ingest import build_index

if __name__ == "__main__":
    load_dotenv()
    parser = argparse.ArgumentParser(description="(Re)build the codebase RAG index.")
    parser.add_argument("--repo", default=REPO_PATH, help="Path to the repo to index")
    parser.add_argument("--out", default=INDEX_DIR, help="Where to persist the index")
    parser.add_argument(
        "--force", action="store_true",
        help="Rebuild even if the content-hash manifest shows no changes",
    )
    args = parser.parse_args()

    build_index(repo_path=args.repo, index_dir=args.out, force=args.force)
