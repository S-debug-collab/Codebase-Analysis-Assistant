"""Walks a repo, chunks every source file with tree-sitter-aware code
splitting, embeds the chunks, and persists a FAISS-backed LlamaIndex.

Also builds "repository intelligence" (imports/classes/functions per file --
see code_intel.py) and tags every chunk with the class/function it lives in,
so citations and query-time context can reference real symbols, not just
raw line ranges.
"""

import json
import os
from pathlib import Path

import faiss
from llama_index.core import Document, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

from .code_intel import build_repo_intelligence, find_enclosing_symbol
from .dependency_graph import build_dependency_graph, save_dependency_graph
from .manifest import diff_documents, load_manifest, save_manifest
from .config import (
    REPO_PATH, INDEX_DIR, EMBED_MODEL, EMBED_DIM,
    EXCLUDE_DIRS, LANGUAGE_BY_EXT, TEXT_EXT,
)

REPO_INTEL_FILENAME = "repo_intel.json"


def load_documents(repo_path: str):
    """Walk the repo and turn every source/text file into a Document."""
    documents = []
    repo_path = Path(repo_path)
    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS and not d.startswith(".")]
        for fname in files:
            path = Path(root) / fname
            ext = path.suffix.lstrip(".").lower()
            if ext not in LANGUAGE_BY_EXT and ext not in TEXT_EXT:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if not text.strip():
                continue
            rel = str(path.relative_to(repo_path))
            documents.append(
                Document(
                    text=text,
                    metadata={
                        "file_path": rel,
                        "language": LANGUAGE_BY_EXT.get(ext),
                        "is_code": ext in LANGUAGE_BY_EXT,
                    },
                )
            )
    return documents


def _line_range_for_chunk(full_text: str, chunk_text: str, cursor: int):
    """Locate a chunk inside its source file so we can attach real line
    numbers as metadata -- this is what lets the app cite 'file.py L40-78'."""
    idx = full_text.find(chunk_text, cursor)
    if idx == -1:
        idx = full_text.find(chunk_text)
    if idx == -1:
        return None, None, cursor
    start_line = full_text.count("\n", 0, idx) + 1
    end_line = start_line + chunk_text.count("\n")
    return start_line, end_line, idx + len(chunk_text)


def split_documents(documents, repo_intel: dict):
    """Code-aware chunking: use tree-sitter boundaries (functions/classes)
    for source files via CodeSplitter, and a plain sentence splitter for
    docs/config files. Falls back gracefully if a language isn't supported
    by the installed tree-sitter grammars.

    Every resulting chunk is tagged with rich metadata: file path, language,
    start/end line, and the enclosing class/function (from repo_intel) --
    everything needed for an accurate source citation later.
    """
    text_splitter = SentenceSplitter(chunk_size=800, chunk_overlap=100)
    nodes = []

    for doc in documents:
        fp = doc.metadata.get("file_path")
        lang = doc.metadata.get("language")
        intel = repo_intel.get(fp, {})

        if lang:
            try:
                splitter = CodeSplitter(
                    language=lang, chunk_lines=60, chunk_lines_overlap=8, max_chars=3000
                )
                doc_nodes = splitter.get_nodes_from_documents([doc])
            except Exception:
                doc_nodes = text_splitter.get_nodes_from_documents([doc])
        else:
            doc_nodes = text_splitter.get_nodes_from_documents([doc])

        full_text = doc.text
        cursor = 0
        for node in doc_nodes:
            chunk_text = node.get_content()
            start, end, cursor = _line_range_for_chunk(full_text, chunk_text, cursor)

            symbol_type, symbol_name = (
                find_enclosing_symbol(intel, start, end) if start else ("module", None)
            )

            node.metadata["file_path"] = fp
            node.metadata["language"] = lang
            node.metadata["start_line"] = start
            node.metadata["end_line"] = end
            node.metadata["symbol_type"] = symbol_type   # module | class | function | method
            node.metadata["symbol"] = symbol_name         # e.g. "AuthService.login"
            nodes.append(node)

    return nodes


def build_index(repo_path: str = REPO_PATH, index_dir: str = INDEX_DIR, force: bool = False):
    """(Re)build the FAISS index + repo_intel.json for `repo_path`.

    Change detection: a content-hash manifest is kept in `index_dir`. If
    nothing has changed since the last build and an index already exists,
    the rebuild is skipped (unless force=True) -- this is what lets CI and
    the file watcher call this on every commit/save without doing needless
    work. When changes ARE detected we do a full, correct rebuild (FAISS's
    flat index doesn't support cheap in-place vector deletion), but only
    after confirming a rebuild is actually necessary.
    """
    documents = load_documents(repo_path)
    if not documents:
        raise SystemExit(
            f"No source files found under '{repo_path}'. "
            f"Point REPO_PATH at a real checkout of the repo you want to index."
        )

    old_manifest = load_manifest(index_dir)
    diff = diff_documents(old_manifest, documents)
    index_exists = os.path.exists(os.path.join(index_dir, "docstore.json"))

    if index_exists and not diff["has_changes"] and not force:
        print(f"No changes detected under '{repo_path}' -- index is already up to date.")
        return None

    if diff["added"] or diff["modified"] or diff["removed"]:
        print(
            f"Changes detected -- added: {len(diff['added'])}, "
            f"modified: {len(diff['modified'])}, removed: {len(diff['removed'])}"
        )

    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

    repo_intel = build_repo_intelligence(documents)
    nodes = split_documents(documents, repo_intel)

    # Best-effort call/import/inherit graph, used at query time for change
    # impact analysis (see dependency_graph.py, impact_analysis.py). This is
    # purely additive to the pipeline -- it doesn't affect the FAISS index,
    # chunking, or embeddings below, and never raises on its own; a repo
    # with unusual syntax just yields a sparser graph, not a failed index.
    dependency_graph = build_dependency_graph(documents, repo_intel)

    faiss_index = faiss.IndexFlatL2(EMBED_DIM)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(nodes, storage_context=storage_context)

    os.makedirs(index_dir, exist_ok=True)
    index.storage_context.persist(persist_dir=index_dir)

    with open(os.path.join(index_dir, REPO_INTEL_FILENAME), "w") as f:
        json.dump(repo_intel, f, indent=2)

    save_dependency_graph(index_dir, dependency_graph)
    save_manifest(index_dir, diff["new_manifest"])

    print(
        f"Indexed {len(documents)} files -> {len(nodes)} chunks, "
        f"{len(dependency_graph.nodes)} graph nodes / {len(dependency_graph.edges)} edges. "
        f"Saved to '{index_dir}'."
    )
    return index


if __name__ == "__main__":
    build_index()
