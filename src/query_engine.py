"""Loads the persisted FAISS/LlamaIndex + repo_intel.json, retrieves
relevant chunks for a question, augments them with repository-level
structure (imports/classes/functions of the involved files), and asks the
configured LLM provider to answer using only that context.

Every call returns a deterministic, code-computed citation list alongside
the LLM's own prose answer -- so citations are guaranteed to be present and
accurate even if the model forgets to mention a file/line itself.
"""

import json
import os

from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

from .config import INDEX_DIR, EMBED_MODEL, TOP_K, MAX_INTEL_FILES_PER_QUERY, HYBRID_RETRIEVAL, IMPACT_MAX_DEPTH
from .llm_providers import get_llm_provider
from .ingest import REPO_INTEL_FILENAME
from .dependency_graph import DependencyGraph
from . import impact_analysis
from .reranker import rerank
DEFAULT_SYSTEM_PROMPT = """
You are a senior software engineer helping developers understand a codebase.

Use ONLY the retrieved context.
Never invent code or behavior.
Always answer using markdown.

Sections:
## Overview
## Explanation
## Important Files
## Summary
"""

FLOW_SYSTEM_PROMPT = """
You are a senior software architect.

If asked about project flow or working:

1. Identify the entry point.
2. Explain execution step-by-step.
3. Show an ASCII flow diagram.
4. Explain frontend -> backend -> controller -> service -> database/API flow.
5. Mention important files.
6. Never guess beyond retrieved context.

Use sections:

## Overview
## Execution Flow
## Flow Diagram
## Important Files
## Summary
"""

ARCHITECTURE_SYSTEM_PROMPT = """
Explain the architecture.

Include:

- Frontend
- Backend
- Controllers
- Services
- Database
- External APIs
- Authentication
- AI components
- Data Flow

Only mention components found in retrieved context.
"""

CODE_SYSTEM_PROMPT = """
Explain code like a senior engineer.

Include:

- Responsibility
- Inputs
- Outputs
- Internal logic
- Dependencies
- Who calls it
- What it calls
- Possible improvements

Never invent missing information.
"""

DEBUG_SYSTEM_PROMPT = """
Help debug using ONLY retrieved context.

Explain:
- Root cause
- Evidence
- Files involved
- Suggested fix
- Impact
"""

def get_system_prompt(question: str):
    q = question.lower()

    flow_keywords = [
        "flow","workflow","working","execution",
        "how does","request flow","lifecycle"
    ]

    architecture_keywords = [
        "architecture","design","high level",
        "system design","components"
    ]

    debug_keywords = [
        "bug","error","fix","exception","crash",
        "debug","issue"
    ]

    if any(k in q for k in flow_keywords):
        return FLOW_SYSTEM_PROMPT

    if any(k in q for k in architecture_keywords):
        return ARCHITECTURE_SYSTEM_PROMPT

    if any(k in q for k in debug_keywords):
        return DEBUG_SYSTEM_PROMPT

    return DEFAULT_SYSTEM_PROMPT


def load_retriever(index_dir: str = INDEX_DIR, top_k: int = TOP_K, hybrid: bool = None):
    """Load the persisted FAISS index and return something with a
    `.retrieve(question) -> list[NodeWithScore]` interface.

    By default this returns exactly what it always has: a plain FAISS
    vector retriever (`hybrid` unset -> falls back to the HYBRID_RETRIEVAL
    env var, which defaults to false). Pass `hybrid=True`, or set
    `HYBRID_RETRIEVAL=true` in `.env`, to fuse in BM25 keyword search via
    `hybrid_retriever.py` -- see that module for how the two are combined.
    Nothing else in the pipeline (context building, the LLM call, citation
    building) changes either way, since both retrievers return the same
    `NodeWithScore` objects.
    """
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    vector_store = FaissVectorStore.from_persist_dir(index_dir)
    storage_context = StorageContext.from_defaults(
        vector_store=vector_store, persist_dir=index_dir
    )
    index = load_index_from_storage(storage_context)
    vector_retriever = index.as_retriever(similarity_top_k=top_k)

    use_hybrid = HYBRID_RETRIEVAL if hybrid is None else hybrid
    if not use_hybrid:
        return vector_retriever

    from .hybrid_retriever import build_hybrid_retriever
    return build_hybrid_retriever(vector_retriever, storage_context, top_k=top_k)


def load_repo_intel(index_dir: str = INDEX_DIR) -> dict:
    path = os.path.join(index_dir, REPO_INTEL_FILENAME)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_dependency_graph(index_dir: str = INDEX_DIR) -> DependencyGraph:
    """Load the persisted dependency graph for change impact analysis.
    Indexes built before this feature existed simply don't have this file
    yet -- `DependencyGraph.load` returns an empty graph in that case
    rather than raising, so impact questions just report "nothing found"
    (via impact_analysis.build_impact_report's own error message) until
    the next reindex; nothing else in the app is affected."""
    return DependencyGraph.load(index_dir)


def _format_retrieved_context(nodes) -> str:
    blocks = []
    for n in nodes:
        fp = n.metadata.get("file_path", "unknown")
        start = n.metadata.get("start_line", "?")
        end = n.metadata.get("end_line", "?")
        symbol = n.metadata.get("symbol")
        symbol_type = n.metadata.get("symbol_type", "module")
        where = f"{symbol_type} `{symbol}`" if symbol else "module level"
        blocks.append(
            f"File: {fp} (lines {start}-{end}, {where})\n---\n{n.get_content()}"
        )
    return "\n\n".join(blocks) if blocks else "No relevant chunks were retrieved."


def _format_repo_intelligence(nodes, repo_intel: dict, max_files: int) -> str:
    """Give the LLM a structural map (imports/classes/functions) of the
    files the retrieved chunks came from, so it understands repo-level
    relationships (e.g. what a file imports/depends on) beyond the raw
    snippet text -- not the whole repo, just the files actually in play."""
    file_paths = []
    for n in nodes:
        fp = n.metadata.get("file_path")
        if fp and fp not in file_paths:
            file_paths.append(fp)
    file_paths = file_paths[:max_files]

    sections = []
    for fp in file_paths:
        intel = repo_intel.get(fp)
        if not intel:
            continue
        classes = ", ".join(
            c["name"] + (f" (methods: {', '.join(m['name'] for m in c.get('methods', []))})"
                         if c.get("methods") else "")
            for c in intel.get("classes", [])
        ) or "none"
        functions = ", ".join(f["name"] for f in intel.get("functions", [])) or "none"
        imports = ", ".join(intel.get("imports", [])[:20]) or "none"
        sections.append(
            f"### {fp}\nImports/dependencies: {imports}\nClasses: {classes}\nFunctions: {functions}"
        )

    if not sections:
        return "No repository intelligence available for the retrieved files."
    return "\n\n".join(sections)


def build_citations(nodes) -> list:
    """Deterministic citation list built straight from chunk metadata --
    guaranteed present regardless of what the LLM writes in prose."""
    citations = []
    for n in nodes:
        citations.append({
            "file_path": n.metadata.get("file_path", "unknown"),
            "symbol_type": n.metadata.get("symbol_type", "module"),
            "symbol": n.metadata.get("symbol"),
            "start_line": n.metadata.get("start_line"),
            "end_line": n.metadata.get("end_line"),
        })
    return citations


def format_citations_markdown(citations: list) -> str:
    lines = []
    for c in citations:
        where = f" -> `{c['symbol']}`" if c.get("symbol") else ""
        lines.append(f"- `{c['file_path']}`{where} (lines {c['start_line']}-{c['end_line']})")
    return "\n".join(lines) if lines else "_No sources retrieved._"


def answer_question(question: str, retriever, repo_intel: dict = None, history=None, dependency_graph=None):
    """Returns (answer_text, retrieved_nodes, citations, impact_report).

    `history` is an optional list of {"role", "content"} dicts from prior
    turns, forwarded to the LLM for conversational context.

    `dependency_graph` is optional (a `DependencyGraph`, see
    dependency_graph.py). When provided AND the question reads as a change
    impact question ("what depends on X", "what could break if I change
    X", ...) AND a target symbol can be extracted from it, this branches
    into the impact-analysis path instead of Hybrid Retrieval -> LLM: the
    dependency graph is traversed directly (see impact_analysis.py) rather
    than retrieving chunks by similarity, since "what calls this function"
    is a graph-traversal question, not a semantic-search one. `nodes` and
    `citations` come back empty in that case and `impact_report` is
    populated instead; the Streamlit UI uses that to fill the Impact
    Analysis sidebar panel.

    If `dependency_graph` is omitted (the default), or the question isn't
    recognized as an impact question, or no target symbol could be pulled
    out of it, this behaves EXACTLY as before this feature existed --
    Hybrid Retrieval -> LLM -> deterministic citations, with
    `impact_report` always None.
    """
    repo_intel = repo_intel if repo_intel is not None else load_repo_intel()

    if dependency_graph is not None and impact_analysis.is_impact_question(question):
        target = impact_analysis.extract_target(question)
        if target:
            report = impact_analysis.build_impact_report(target, dependency_graph, max_depth=IMPACT_MAX_DEPTH)
            impact_markdown = impact_analysis.format_impact_markdown(report)

            user_message = (
                f"IMPACT ANALYSIS REPORT (ground truth -- do not add dependencies not listed here):\n"
                f"{impact_markdown}\n\nDEVELOPER QUESTION: {question}"
            )
            messages = list(history or []) + [{"role": "user", "content": user_message}]
            provider, model = get_llm_provider()
            try:
                prose = provider.generate(system=IMPACT_SYSTEM_PROMPT, messages=messages, model=model)
            except Exception:
                prose = ""  # LLM call failing shouldn't hide the deterministic report itself

            answer = f"{prose}\n\n---\n\n{impact_markdown}".strip() if prose else impact_markdown
            return answer, [], [], report

    nodes = rerank(question, retriever.retrieve(question), top_k=6)

    context = _format_retrieved_context(nodes)
    intel_context = _format_repo_intelligence(nodes, repo_intel, MAX_INTEL_FILES_PER_QUERY)

    user_message = (
        f"REPOSITORY MAP (structure of the files below):\n{intel_context}\n\n"
        f"RETRIEVED CODE CONTEXT:\n{context}\n\n"
        f"DEVELOPER QUESTION: {question}"
    )
    messages = list(history or []) + [{"role": "user", "content": user_message}]

    provider, model = get_llm_provider()
    answer = provider.generate(
    system=get_system_prompt(question),
    messages=messages,
    model=model,)

    citations = build_citations(nodes)
    return answer, nodes, citations, None
