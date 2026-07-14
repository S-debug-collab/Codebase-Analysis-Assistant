"""Central configuration. Everything here can be overridden with environment
variables (see .env.example) so the same code works against any repo."""

import os

# Path to the repository you want to make chattable. Point this at a real
# checkout of the repo you want to index (e.g. ./data/target_repo, or an
# absolute path to any project on disk).
REPO_PATH = os.environ.get("REPO_PATH", "./data/target_repo")

# Where the FAISS index + LlamaIndex docstore get persisted.
INDEX_DIR = os.environ.get("INDEX_DIR", "./storage")

# Local, free embedding model (via sentence-transformers/HuggingFace) so you
# don't need an embeddings API key just to index code. Swap for an API-based
# embedding model (OpenAI, Gemini, Voyage) if you prefer -- see README.
EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "384"))  # bge-small-en-v1.5 output dim

# --- LLM provider (pluggable) -----------------------------------------
# Which backend answers questions once context is retrieved. Anthropic is
# the default; switch with LLM_PROVIDER=openai|gemini|ollama in .env. See
# src/llm_providers.py for the abstraction and requirements-llm-extra.txt
# for the extra SDKs each non-default provider needs.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic")

ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# Number of chunks retrieved per question.
TOP_K = int(os.environ.get("TOP_K", "7"))

# How many files' full repo-intelligence records (imports/classes/functions)
# to attach as extra context per query -- see query_engine.py. Keeps prompts
# bounded even if a question's retrieved chunks span many files.
MAX_INTEL_FILES_PER_QUERY = int(os.environ.get("MAX_INTEL_FILES_PER_QUERY", "20"))

EXCLUDE_DIRS = {
    "node_modules", ".git", "venv", ".venv", "env", "__pycache__",
    "dist", "build", ".next", "target", ".idea", ".vscode", "storage",
    "site-packages", "vendor",
}

# Extension -> tree-sitter language name (used by LlamaIndex's CodeSplitter).
LANGUAGE_BY_EXT = {
    "py": "python",
    "js": "javascript", "jsx": "javascript", "mjs": "javascript",
    "ts": "typescript", "tsx": "typescript",
    "java": "java",
    "go": "go",
    "rb": "ruby",
    "php": "php",
    "rs": "rust",
    "c": "c", "h": "c",
    "cpp": "cpp", "hpp": "cpp", "cc": "cpp",
    "cs": "c_sharp",
}

# Non-code files worth indexing too (docs, config) -- chunked with a plain
# text splitter instead of the code splitter.
TEXT_EXT = {"md", "rst", "txt", "yml", "yaml", "json", "toml"}

# --- Hybrid retrieval (BM25 + vector) -----------------------------------
# When enabled, query-time retrieval combines the existing FAISS vector
# search with a BM25 keyword search over the same indexed chunks, then
# fuses the two ranked lists with a weighted score (see
# src/hybrid_retriever.py). Off by default, so existing deployments keep
# their current vector-only retrieval behavior exactly as-is unless they
# opt in -- flip with HYBRID_RETRIEVAL=true in .env.
HYBRID_RETRIEVAL = os.environ.get("HYBRID_RETRIEVAL", "false").strip().lower() == "true"

# Relative weight given to the (normalized) vector-similarity score and the
# (normalized) BM25 score when fusing the two ranked lists. These are
# relative weights, not required to sum to 1.
HYBRID_VECTOR_WEIGHT = float(os.environ.get("HYBRID_VECTOR_WEIGHT", "0.5"))
HYBRID_BM25_WEIGHT = float(os.environ.get("HYBRID_BM25_WEIGHT", "0.5"))

# How many candidates BM25 contributes before fusion (kept >= TOP_K so a
# strong keyword/identifier match that FAISS ranks outside its own top-k
# still gets a chance to surface after the scores are combined).
HYBRID_BM25_TOP_K = int(os.environ.get("HYBRID_BM25_TOP_K", "10"))

# --- AI Change Impact Analysis -----------------------------------------
# How many extra hops beyond direct callers the dependency-graph traversal
# follows when answering "what could break" / "what depends on X"
# questions (see src/dependency_graph.py, src/impact_analysis.py).
IMPACT_MAX_DEPTH = int(os.environ.get("IMPACT_MAX_DEPTH", "3"))
