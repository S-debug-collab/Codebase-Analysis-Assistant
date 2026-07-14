"""Streamlit front-end: developer-friendly chat interface over the indexed
codebase, with a persistent Source Explorer panel showing exactly which
chunks (file, class/function, line range) grounded the latest answer.

Also includes an in-UI setup flow (point at a local path or a Git URL,
build the index, then chat) so the whole thing runs from the browser --
`reindex.py` still exists and works from the CLI for automation/CI, but
it's no longer a required first step.

Run with: streamlit run app.py"""

import os
import shutil
import subprocess

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.config import INDEX_DIR, TOP_K, LLM_PROVIDER, HYBRID_RETRIEVAL, REPO_PATH
from src.ingest import build_index
from src.query_engine import (
    load_retriever, load_repo_intel, load_dependency_graph,
    answer_question, format_citations_markdown,
)

st.set_page_config(page_title="Chat with Your Codebase", page_icon="🧑‍💻", layout="wide")
st.title("🧑‍💻 Chat with Your Codebase")
_retrieval_desc = "FAISS vector + BM25 keyword (hybrid)" if HYBRID_RETRIEVAL else "FAISS vector"
st.caption(
    "RAG over a real repo: tree-sitter-aware chunking + repo intelligence → "
    f"**{_retrieval_desc} search** → **{LLM_PROVIDER}** answers grounded in the retrieved code."
)


def _index_exists(index_dir: str) -> bool:
    return os.path.exists(os.path.join(index_dir, "docstore.json"))


def _dir_is_effectively_empty(path: str) -> bool:
    """True if the dir doesn't exist, or only contains the placeholder
    .gitkeep -- i.e. safe to git-clone into without losing anything."""
    if not os.path.isdir(path):
        return True
    return all(name == ".gitkeep" for name in os.listdir(path))


@st.cache_resource
def get_retriever():
    return load_retriever(INDEX_DIR, top_k=TOP_K)


@st.cache_resource
def get_repo_intel():
    return load_repo_intel(INDEX_DIR)


@st.cache_resource
def get_dependency_graph():
    # DependencyGraph.load() returns an empty (but valid) graph if
    # dependency_graph.json doesn't exist yet (older index, not reindexed
    # since this feature was added) -- never raises, so this can't break
    # loading an existing index that predates Impact Analysis.
    return load_dependency_graph(INDEX_DIR)


def _run_indexing(repo_path: str):
    """Build the index and refresh every cached resource that depends on
    it. Raises on failure so the caller can show the error inline."""
    build_index(repo_path=repo_path, index_dir=INDEX_DIR, force=True)
    st.session_state.repo_path = repo_path
    st.cache_resource.clear()


def render_setup_ui(allow_cancel: bool):
    st.subheader("📂 Point this at a codebase")
    st.write(
        "Tell it which repo to index, then build the index. This only needs "
        "to happen once per repo -- re-run it any time after pulling new commits."
    )

    mode = st.radio(
        "Repo source", ["A local path already on disk", "Clone from a Git URL"],
        horizontal=True,
    )

    repo_path = None
    git_url = None
    clone_dest = None

    if mode == "A local path already on disk":
        repo_path = st.text_input(
            "Path to the repo", value=st.session_state.get("repo_path", REPO_PATH),
            help="Absolute path, or relative to where you launched `streamlit run app.py`.",
        )
    else:
        git_url = st.text_input("Git URL", placeholder="https://github.com/your-org/your-repo")
        clone_dest = st.text_input("Clone into", value=REPO_PATH)

    col_build, col_cancel = st.columns([1, 1])
    build_clicked = col_build.button("🚀 Build Index", type="primary")
    cancel_clicked = allow_cancel and col_cancel.button("Cancel")

    if cancel_clicked:
        st.session_state.show_setup = False
        st.rerun()

    if build_clicked:
        if mode == "Clone from a Git URL":
            if not git_url:
                st.error("Enter a Git URL first.")
                st.stop()
            if os.path.exists(clone_dest) and not _dir_is_effectively_empty(clone_dest):
                st.error(
                    f"'{clone_dest}' already exists and isn't empty -- choose a "
                    "different destination, or clear it out first."
                )
                st.stop()
            if os.path.exists(clone_dest):
                shutil.rmtree(clone_dest)  # only removes the empty/.gitkeep placeholder
            with st.spinner(f"Cloning {git_url} → {clone_dest} …"):
                result = subprocess.run(
                    ["git", "clone", "--depth", "1", git_url, clone_dest],
                    capture_output=True, text=True,
                )
            if result.returncode != 0:
                st.error(f"`git clone` failed:\n\n```\n{result.stderr}\n```")
                st.stop()
            repo_path = clone_dest

        if not repo_path or not os.path.isdir(repo_path):
            st.error(f"'{repo_path}' is not a directory on disk.")
            st.stop()

        with st.spinner(f"Indexing `{repo_path}` — this can take a bit for large repos…"):
            try:
                _run_indexing(repo_path)
            except SystemExit as e:
                st.error(str(e))
                st.stop()
            except Exception as e:
                st.error(f"Indexing failed: {e}")
                st.stop()

        st.session_state.show_setup = False
        st.success(f"Indexed `{repo_path}`. Loading chat…")
        st.rerun()


if "show_setup" not in st.session_state:
    st.session_state.show_setup = not _index_exists(INDEX_DIR)

if st.session_state.show_setup:
    render_setup_ui(allow_cancel=_index_exists(INDEX_DIR))
    st.stop()

try:
    retriever = get_retriever()
    repo_intel = get_repo_intel()
    dependency_graph = get_dependency_graph()
except Exception as e:
    st.error(f"Couldn't load the index. Details: {e}")
    if st.button("⚙️ Back to setup"):
        st.session_state.show_setup = True
        st.rerun()
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []          # display history: (role, text, nodes, citations, impact)
    st.session_state.api_history = []      # raw messages sent back to the LLM
    st.session_state.last_sources = []     # nodes for the Source Explorer panel
    st.session_state.last_impact = None    # impact report dict for the Impact Analysis panel


def symbol_label(node):
    stype = node.metadata.get("symbol_type", "module")
    sym = node.metadata.get("symbol")
    return f"{stype} `{sym}`" if sym else "module level"


def render_inline_sources(nodes):
    with st.expander(f"{len(nodes)} retrieved chunk(s) used as context"):
        for n in nodes:
            fp = n.metadata.get("file_path", "unknown")
            s, e = n.metadata.get("start_line"), n.metadata.get("end_line")
            st.markdown(f"**{fp}**  ·  {symbol_label(n)}  ·  lines {s}-{e}")
            st.code(n.get_content(), language=n.metadata.get("language") or "text")


chat_col, explorer_col = st.columns([2, 1])

with chat_col:
    for role, content, nodes, citations, impact in st.session_state.history:
        with st.chat_message(role):
            st.markdown(content)
            if citations:
                st.markdown("**Sources:**\n" + format_citations_markdown(citations))
            if nodes:
                render_inline_sources(nodes)

    question = st.chat_input("Ask about your codebase… e.g. 'Where is auth handled?'")
    if question:
        st.session_state.history.append(("user", question, None, None, None))
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner(f"Retrieving context + asking {LLM_PROVIDER}…"):
                answer, nodes, citations, impact = answer_question(
                    question, retriever, repo_intel=repo_intel,
                    history=st.session_state.api_history,
                    dependency_graph=dependency_graph,
                )
            st.markdown(answer)
            if citations:
                st.markdown("**Sources:**\n" + format_citations_markdown(citations))
            if nodes:
                render_inline_sources(nodes)
            if impact:
                st.caption("🧭 Answered via Change Impact Analysis — see the sidebar panel for the full breakdown.")

        st.session_state.api_history.append({"role": "user", "content": question})
        st.session_state.api_history.append({"role": "assistant", "content": answer})
        st.session_state.history.append(("assistant", answer, nodes, citations, impact))
        st.session_state.last_sources = nodes
        st.session_state.last_impact = impact

with explorer_col:
    st.subheader("🔎 Source Explorer")
    st.caption("Retrieved chunks + citations behind the latest answer.")

    if not st.session_state.last_sources:
        st.info("Ask a question to populate the Source Explorer.")
    else:
        by_file = {}
        for n in st.session_state.last_sources:
            by_file.setdefault(n.metadata.get("file_path", "unknown"), []).append(n)

        for fp, chunks in by_file.items():
            with st.expander(f"📄 {fp}  ({len(chunks)} chunk{'s' if len(chunks) > 1 else ''})", expanded=False):
                intel = repo_intel.get(fp)
                if intel:
                    st.caption(
                        f"Imports: {', '.join(intel.get('imports', [])[:8]) or 'none'}"
                    )
                for n in chunks:
                    s, e = n.metadata.get("start_line"), n.metadata.get("end_line")
                    st.markdown(f"**{symbol_label(n)}** · lines {s}-{e}")
                    st.code(n.get_content(), language=n.metadata.get("language") or "text")

    st.divider()
    st.subheader("🧭 Impact Analysis")
    st.caption("Dependency-graph traversal for \"what depends on X\" / \"what could break\" questions.")

    if not st.session_state.last_impact:
        st.info("Ask a change-impact question (e.g. \"What depends on EventService.createEvent?\") to populate this panel.")
    else:
        impact = st.session_state.last_impact
        if impact.get("error"):
            st.warning(impact["error"])
        else:
            def _impact_list(title, items):
                st.markdown(f"**{title}**")
                if items:
                    for i in items:
                        st.markdown(f"- {i}")
                else:
                    st.caption("None found")

            target_label = f"`{impact['target']}`"
            if impact.get("target_file"):
                target_label += f"  ·  `{impact['target_file']}`"
            st.markdown(f"**Target Component**\n\n{target_label}")
            st.markdown("⬇")
            _impact_list("Direct Dependencies", impact["direct_callers"])
            st.markdown("⬇")
            _impact_list("Indirect Dependencies", impact["indirect_callers"])
            st.markdown("⬇")
            _impact_list("Affected APIs", impact["affected_apis"])
            st.markdown("⬇")
            _impact_list("Affected Services", impact["affected_services"])
            st.markdown("⬇")
            _impact_list("Affected Repositories", impact["affected_repositories"])
            st.markdown("⬇")
            _impact_list("Affected Tests", impact["affected_tests"])
            st.markdown("⬇")
            risk_color = {"Low": "green", "Medium": "orange", "High": "red"}.get(impact["risk_level"], "gray")
            st.markdown(f"**Risk Score:** :{risk_color}[{impact['risk_level']}]")
            st.caption(impact["risk_reason"])
            if impact.get("candidates"):
                st.caption(f"Other possible matches: {', '.join(impact['candidates'])}")

    st.divider()
    st.markdown("**Index status**")
    st.code(
        f"REPO_PATH={st.session_state.get('repo_path', REPO_PATH)}\n"
        f"LLM_PROVIDER={LLM_PROVIDER}\n"
        f"HYBRID_RETRIEVAL={str(HYBRID_RETRIEVAL).lower()}\n"
        f"IMPACT_ANALYSIS_READY={not dependency_graph.is_empty()}",
        language="bash",
    )
    if st.button("🔁 Point at a different repo / Reindex"):
        st.session_state.show_setup = True
        st.rerun()
    st.caption(
        "In dev, `python watch_reindex.py` auto-reindexes on file changes. "
        "In CI, `.github/workflows/reindex.yml` runs on push, on a schedule, "
        "and on manual dispatch."
    )
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.session_state.api_history = []
        st.session_state.last_sources = []
        st.session_state.last_impact = None
        st.rerun()
