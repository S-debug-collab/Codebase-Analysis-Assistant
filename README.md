# Chat with Your Codebase (RAG)

A real, runnable implementation of the "chat with your codebase" project:
ingest a repo → chunk it code-aware → embed + store in a vector DB → retrieve
relevant chunks per question, combined with lightweight repo intelligence →
answer with a configurable LLM, citing file, class/function, and line ranges.

## Architecture

```
repo on disk
     │  os.walk, filter by extension, hash each file (manifest.py)
     ▼
src/ingest.py
     │  ├─ code_intel.py   -> per-file repo intelligence (imports, classes,
     │  │                     functions, line ranges) -- ast for Python,
     │  │                     regex for JS/TS/Java/Go/Ruby/Rust/PHP/C/C#
     │  ├─ dependency_graph.py -> best-effort call/import/inherit/route/
     │  │                     test graph built on top of repo intelligence
     │  │                     (see "AI Change Impact Analysis" below)
     │  ├─ CodeSplitter (tree-sitter, function/class-aware chunks)
     │  └─ tags every chunk with file_path, language, start/end line, and
     │       enclosing class/function (symbol_type + symbol)
     ▼
FAISS index + repo_intel.json + dependency_graph.json  ←── embeddings via
     │                              BAAI/bge-small-en-v1.5 (local, no API
     │                              key needed), all persisted to ./storage
     ▼
src/query_engine.py
     │  ├─ load_retriever(): FAISS vector retriever, OR -- if
     │  │    HYBRID_RETRIEVAL=true -- that same retriever wrapped by
     │  │    src/hybrid_retriever.py, which fuses it with a BM25 keyword
     │  │    search over the same persisted chunks (see "Hybrid Retrieval"
     │  │    below)
     │  ├─ answer_question() branches in two directions:
     │  │    ├─ change-impact questions ("what depends on X", "what could
     │  │    │    break") -> src/impact_analysis.py traverses
     │  │    │    dependency_graph.json directly -- no retrieval involved
     │  │    ├─ everything else -> retrieves top-k chunks for the question,
     │  │    │    pulls repo_intel for the involved files, and combines it
     │  │    │    with the raw retrieved code
     │  ├─ builds a deterministic citation list (normal path) or impact
     │  │    report (impact path) straight from indexed data -- independent
     │  │    of whatever the LLM writes in prose
     │  └─ calls the configured LLM provider (llm_providers.py)
     ▼
Claude / OpenAI / Gemini / Ollama ── answers using only the combined context
     ▼
app.py (Streamlit) ── chat + a Source Explorer panel (retrieved chunks,
                       citations, repo intelligence) + an Impact Analysis
                       panel (dependency graph traversal, risk score)
```

## What's new in this revision

1. **Configurable LLM** (`src/llm_providers.py`) — `LLM_PROVIDER=anthropic|openai|gemini|ollama`
   in `.env`. Each provider is a small class exposing the same
   `generate(system, messages, model)` call, imported lazily so you only
   need the SDK for the provider you actually use (see
   `requirements-llm-extra.txt`). Anthropic remains the default.
2. **Repo intelligence at index time** (`src/code_intel.py`) — for every
   file, extracts imports/dependencies, classes (with methods), and
   functions, each with line ranges. Python uses the stdlib `ast` module
   (exact); other languages use fast top-level-line regexes (lightweight,
   best-effort on unusually formatted code).
3. **Richer chunk metadata** (`src/ingest.py`) — every chunk now carries
   `file_path`, `language`, `start_line`, `end_line`, `symbol_type`
   (module/class/function/method), and `symbol` (e.g. `AuthService.login`),
   computed via `find_enclosing_symbol`.
4. **Combined context at query time** (`src/query_engine.py`) — each
   question's prompt includes both the raw retrieved code AND a "repository
   map" section (imports/classes/functions) for the files involved, capped
   at `MAX_INTEL_FILES_PER_QUERY` files so prompts stay bounded even for
   broad questions.
5. **Guaranteed citations** — `build_citations()` produces a citation list
   (file, class/function, lines) directly from metadata, rendered under
   every answer regardless of what the LLM itself writes. The system prompt
   also asks the LLM to cite in the same format, so citations show up twice,
   redundantly, by design.
6. **Source Explorer panel** (`app.py`) — a persistent right-hand column in
   the Streamlit UI showing the chunks and citations behind the latest
   answer, grouped by file, with each file's imports and the exact
   class/function + line range for every chunk.
7. **Change-driven reindexing**:
   - `src/manifest.py` hashes every file's content; `build_index()` skips
     the (expensive) rebuild entirely if nothing changed since the last run
     — safe to call on every CI trigger or file save without wasted work.
   - `watch_reindex.py` — local dev watcher (via `watchdog`) that
     automatically reindexes whenever files change on disk.
   - `.github/workflows/reindex.yml` — now triggers on push, on a periodic
     schedule (safety net for changes that land outside a normal push), and
     via manual dispatch; it relies on the same change-detection so it never
     produces empty/no-op commits.

   Note on scope: this detects *when* the repo changed and *whether* a
   rebuild is needed, and then does a full, correct rebuild of the FAISS
   index (FAISS's flat index doesn't support cheap in-place vector
   deletion). It is not surgical per-vector patching — for very large repos
   where full rebuilds get slow, the natural next step is switching to a
   vector store that supports upsert/delete by id (e.g. Pinecone/Weaviate).

## Hybrid Retrieval (BM25 + vector)

### Why

Pure vector search is great at *semantic* matches ("where do we handle
login" finds `authenticate_user()` even though the words don't overlap) but
it's often mediocre at exact *lexical* matches — a specific function name,
error string, env var, or config key. Embeddings blur precise tokens
together, so a query like `HYBRID_RETRIEVAL` or `find_enclosing_symbol` can
rank lower than you'd expect against chunks that are merely topically
related. BM25 is the opposite: it's a term-frequency keyword search, so
exact identifiers and rare tokens score very highly, but it has no notion
of meaning or paraphrase.

Combining both is a standard RAG improvement (used by e.g. Elasticsearch's
"hybrid search", Weaviate, Azure AI Search): each retrieval mode covers the
other's blind spot, so "chat with your codebase" gets *both* "where's auth
handled conceptually" and "where's `AuthService.login` defined" right,
without picking one search paradigm over the other.

### Architecture changes

Hybrid retrieval is implemented as one new, self-contained module,
**`src/hybrid_retriever.py`**, and does not modify `ingest.py`, the FAISS
index, `code_intel.py`, or anything downstream of retrieval:

- **No second index to build or persist.** `HybridRetriever` builds its
  BM25 index in memory, at retriever-load time, directly from the nodes
  already sitting in the persisted LlamaIndex docstore (`storage/docstore.json`)
  — the exact same chunks FAISS was built from. `reindex.py` and
  `ingest.py` are completely untouched; there's nothing new to keep in
  sync when the repo changes.
- **Drop-in retriever interface.** `HybridRetriever.retrieve(question)`
  returns the same `NodeWithScore` objects a plain FAISS retriever returns
  (same `.metadata`, `.get_content()`). `query_engine.answer_question()`,
  `_format_retrieved_context()`, `_format_repo_intelligence()`, and
  `build_citations()` are all **unmodified** — they only ever call
  `retriever.retrieve(question)` and don't know or care whether the object
  behind it is FAISS-only or hybrid.
- **`query_engine.load_retriever()`** gained one optional `hybrid`
  parameter (defaults to reading `HYBRID_RETRIEVAL` from config). When
  hybrid is off (the default), it returns the plain FAISS retriever exactly
  as before — this is the only change to that function, and it's fully
  backward compatible.

How a query is served when hybrid is on:

```
question
   ├─► FAISS vector retriever.retrieve(question)  → top-k by embedding similarity
   ├─► BM25Okapi.get_scores(tokenize(question))    → top-k by keyword/term overlap
   ▼
merge by node id (dedupe chunks retrieved by both)
   ▼
min-max normalize each list's raw scores to [0, 1] independently
(vector similarity and BM25 scores live on different scales, so they can't
 be combined before normalizing)
   ▼
hybrid_score = HYBRID_VECTOR_WEIGHT * norm_vector_score
             + HYBRID_BM25_WEIGHT   * norm_bm25_score
(0 contributed by whichever side didn't retrieve that node)
   ▼
sort by hybrid_score, truncate to top_k
   ▼
same downstream pipeline as before: repo-intelligence context, LLM call,
deterministic citations
```

The BM25 side uses a small code-aware tokenizer (`hybrid_retriever.tokenize`):
it splits on non-alphanumerics (which already breaks `snake_case` apart)
and additionally splits `camelCase` boundaries, keeping both the subtokens
and the original identifier lowercased — so a query for "enclosing symbol"
and a query for "findEnclosingSymbol" both match the same chunk.

### Configuration

All controlled via `.env` / environment variables, all optional:

| Variable | Default | Meaning |
|---|---|---|
| `HYBRID_RETRIEVAL` | `false` | Set `true` to enable BM25 + FAISS fusion. `false` preserves the exact original vector-only behavior. |
| `HYBRID_VECTOR_WEIGHT` | `0.5` | Relative weight of the normalized vector-similarity score in the fused score. |
| `HYBRID_BM25_WEIGHT` | `0.5` | Relative weight of the normalized BM25 score in the fused score. |
| `HYBRID_BM25_TOP_K` | `10` | How many BM25 candidates are considered before fusion (kept ≥ `TOP_K` so a strong keyword-only match that FAISS's top-k missed still has a chance to surface). |

```bash
# .env
HYBRID_RETRIEVAL=true
HYBRID_VECTOR_WEIGHT=0.5
HYBRID_BM25_WEIGHT=0.5
HYBRID_BM25_TOP_K=10
```

Weights are relative, not required to sum to 1 — `0.7`/`0.3` biases toward
semantic matches, `0.3`/`0.7` biases toward exact keyword/identifier
matches. Tune per repo: codebases with very consistent, descriptive naming
conventions tend to benefit from a higher BM25 weight; repos where the
question phrasing rarely matches the code's vocabulary benefit from a
higher vector weight.

No reindex is required to turn this on or off — it only changes how
`storage/` is *queried*, not what's stored in it. Just set the env var and
restart `streamlit run app.py`.

### Performance considerations

- **Startup cost, not per-query cost.** The BM25 index is built once, when
  `load_retriever()` runs (`app.py` wraps it in `@st.cache_resource`, so
  it's built once per app process, not once per question). Building it is
  a single pass tokenizing every persisted chunk — for a mid-size repo
  (thousands of chunks) this adds well under a second to startup; for very
  large repos (tens of thousands of chunks) expect a few seconds.
- **Per-query cost.** `BM25Okapi.get_scores()` is O(n) over the number of
  indexed chunks. FAISS's flat index is already O(n) per query too (see
  `ingest.py`'s note on why it doesn't support incremental upsert), so
  hybrid retrieval roughly doubles the retrieval-time work per question —
  still fast (milliseconds to low tens of milliseconds) for repos in the
  thousands-of-chunks range, since neither side does anything expensive
  beyond scoring. If a repo grows large enough that FAISS's flat index
  becomes the bottleneck (see the "Swapping components" note on hosted
  vector stores below), BM25 scoring will typically remain the cheaper of
  the two.
- **Memory.** The BM25 corpus is the tokenized text of every chunk, held in
  memory alongside the already-loaded FAISS index and docstore — roughly
  proportional to total indexed code size, not a significant addition on
  top of what's already loaded for vector search.
- **Retrieval quality vs. cost tradeoff.** `HYBRID_BM25_TOP_K` controls how
  many keyword candidates get pulled in before fusion; raising it slightly
  improves recall for rare-identifier queries at negligible extra cost
  (normalizing/sorting a few extra scores), since the expensive part is
  scoring the full corpus once, not the size of the candidate list.

## AI Change Impact Analysis

### Why

The rest of this app answers "what does this code do" questions well, but
that's a different question from the one you actually need answered right
before you touch something: **"what happens if I change this?"** Vector
and keyword search both retrieve code that's *similar to* your question —
neither one tells you who *calls* the function you're about to edit, which
API routes go through it, or what tests would catch a regression. That's a
graph-traversal problem (find every path leading into this node), not a
search problem, so it needs its own mechanism rather than a bigger `top_k`.

### Architecture changes

Two new, self-contained modules; nothing else in the retrieval or Q&A path
is rewritten:

- **`src/dependency_graph.py`** (index time) — builds a best-effort graph
  of `calls`, `imports`, `inherits`, `handled_by` (API route → controller),
  and `tested_by` (symbol → test file) relationships, on top of the same
  per-file structure `code_intel.py` already extracts (imports/classes/
  methods/functions). Python gets an extra precise pass via the `ast`
  module (real inheritance, real `self.method()` resolution); every
  language gets a supplementary text-scan pass against the repo's known
  symbol names, which is what catches cross-file/-language calls. Routes
  are detected via common Flask/FastAPI/Express-style decorator patterns;
  database access via common ORM/SQL call patterns; "related tests" via
  files with `test`/`spec` in the path that mention a given symbol. All of
  this is heuristic — it flags "likely", not "certain", the same spirit as
  `code_intel.py`'s own regex-based extraction for non-Python languages.
  Persisted to `storage/dependency_graph.json` alongside `repo_intel.json`.
- **`src/impact_analysis.py`** (query time) — detects change-impact
  questions ("what depends on X", "what could break if I change X", "who
  calls X") via keyword patterns, extracts the target symbol from the
  question text, traverses the graph (direct callers, indirect callers up
  to `IMPACT_MAX_DEPTH` hops, affected API routes, affected services/
  repositories/controllers by naming convention, related tests), and
  computes a Low/Medium/High risk score from caller count + API exposure +
  database access. The report is built **deterministically from the
  graph**, not from LLM prose — the same "guaranteed accurate regardless
  of model quality" philosophy as `build_citations()`.

**Wiring, and why it's backward compatible:**
`query_engine.answer_question()` gained one new optional parameter,
`dependency_graph`. It only branches into the impact-analysis path when
*all three* are true: a graph was passed in, the question matches an
impact pattern, AND a target symbol could actually be extracted from the
question text. If any of those isn't true — including simply not passing
`dependency_graph` at all — the function behaves exactly as it did before
this feature existed: Hybrid Retrieval → LLM → citations. An index built
before this feature existed has no `dependency_graph.json` yet;
`DependencyGraph.load()` returns an empty (not missing/broken) graph in
that case, so impact questions just report "nothing found" until the next
reindex, rather than the app failing to load.

The one deliberate, visible change is in `app.py`: `answer_question()` now
returns a 4-tuple (`answer, nodes, citations, impact_report`) instead of 3
— required so the UI has something to render for impact questions. Every
existing call site (there's only the one, in `app.py`) was updated
alongside it; normal Q&A questions still get `impact_report=None` and
otherwise identical behavior.

### Example

> **Q: If I modify `EventService.createEvent()`, what could break?**
>
> ## Impact Analysis: `EventService.createEvent`
> _Defined in `services/event_service.py`_
>
> **Direct Callers**
> - EventController.createEvent
>
> **Affected APIs**
> - POST /events
>
> **Affected Services**
> - NotificationService.notify
>
> **Affected Repositories**
> - EventRepository.save
>
> **Related Tests**
> - tests/event.test.js
>
> **Risk Level:** High
> **Reason:** Found 1 direct caller(s), exposed via 1 API route(s), touches the database.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `IMPACT_MAX_DEPTH` | `3` | How many extra hops beyond direct callers the indirect-caller traversal follows. |

```bash
# .env
IMPACT_MAX_DEPTH=3
```

No separate on/off switch is needed: the feature only activates for
questions that both match an impact pattern *and* contain an extractable
target symbol, and the Streamlit UI simply shows "no impact question
asked yet" in its sidebar panel otherwise — normal Q&A is completely
unaffected either way.

**One reindex is required** to start using this on an existing repo — run
`python reindex.py --force` (or the UI's Reindex button) once after
upgrading, so `dependency_graph.json` gets built. After that, no further
action is needed; it stays current the same way `repo_intel.json` does.

### Streamlit UI

A new **🧭 Impact Analysis** sidebar panel (separate from, and not
replacing, the existing Source Explorer) shows, for the most recent impact
question: Target Component → Direct Dependencies → Indirect Dependencies →
Affected APIs → Affected Services → Affected Repositories → Affected Tests
→ Risk Score. If the target couldn't be resolved (typo, or a symbol that
genuinely isn't in the indexed repo), the panel shows that message instead
of guessing.

### Performance considerations

- **Build cost, at index time only.** The cross-file call-detection pass
  is, per file, a scan against every known symbol name in the repo — so
  roughly O(files × distinct\_symbol\_names). For small-to-medium repos
  this adds a modest amount to `reindex.py`'s run time; for very large
  repos (many thousands of symbols) this is the step most likely to make a
  full rebuild noticeably slower. It only runs on a full (re)index, never
  per query.
- **Query cost is graph traversal, not search.** `direct_callers` is an
  O(1) dict lookup; `indirect_callers` is a bounded BFS (`IMPACT_MAX_DEPTH`
  hops) over that lookup — both are effectively instant even for large
  graphs, and notably don't touch FAISS or BM25 at all for impact
  questions.
- **Precision vs. recall tradeoff, by design.** The cross-file call
  detection matches on short symbol names (not fully qualified ones), so
  two unrelated methods named e.g. `save()` in different classes can each
  show up as a "caller" of the other via a purely coincidental name match.
  This is a deliberate recall-over-precision choice, consistent with
  `code_intel.py`'s own regex extraction for non-Python languages — it
  means occasional noise in the caller list rather than silently missing
  real cross-file calls a lighter-weight tool like this can't fully
  disambiguate without real type inference.
- **Risk scoring is a heuristic, not a guarantee.** It's meant to prioritize
  attention (a function with ten callers and a public API route deserves
  more caution than one with none), not to certify that a "Low" change is
  actually safe to skip testing on.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                # set LLM_PROVIDER + the matching API key
```

If you set `LLM_PROVIDER` to something other than `anthropic`, install the
matching line from `requirements-llm-extra.txt`.

## Point it at a repo, build the index, and chat — all from the UI

```bash
streamlit run app.py
```

The first time you launch it (or any time `./storage` has no index yet),
the app itself shows a setup screen instead of the chat:

- **A local path already on disk** — type the path to a repo you already
  have checked out, or
- **Clone from a Git URL** — paste a repo URL and where to clone it (defaults
  to `data/target_repo`); the app runs `git clone` for you.

Click **🚀 Build Index** and it indexes that repo in place (same
`build_index()` used by the CLI below) — no terminal step required. Once
it finishes, the screen switches straight to the chat UI.

There's also a **🔁 Point at a different repo / Reindex** button in the
sidebar at any time afterward, e.g. after pulling new commits, or to swap
to a different codebase entirely.

Ask things like "Where is the user authentication handled?" — the answer
comes with a **Sources** list (file, class/function, lines) plus a **Source
Explorer** panel on the right showing the actual retrieved snippets grouped
by file, each file's imports, and every chunk's enclosing symbol.

### Doing the same from the CLI instead

Everything above also works without the browser — useful for scripting,
CI, or just personal preference:

```bash
# point at a repo
git clone https://github.com/your-org/your-repo data/target_repo
# or: export REPO_PATH=/absolute/path/to/any/repo

# build the index
python reindex.py --repo data/target_repo --out ./storage
# force a full rebuild even if the manifest shows no changes:
python reindex.py --repo data/target_repo --force
```

This also writes `storage/repo_intel.json` (the repo intelligence map) and
`storage/manifest.json` (the content-hash manifest used for change detection).
The Streamlit app will pick up an index built this way automatically (it
skips straight to the chat screen if `./storage` already has one).

## Keep it updated automatically

- **Locally, while developing**: `python watch_reindex.py` watches
  `REPO_PATH` and reindexes on every save (debounced).
- **In CI**: `.github/workflows/reindex.yml` reindexes on push to `main`, on
  a 6-hourly schedule, and on manual dispatch — and only commits `storage/`
  back when the index actually changed.
- **In the UI**: click **🔁 Point at a different repo / Reindex** in the
  sidebar any time.

## Swapping components

- **LLM**: change `LLM_PROVIDER` in `.env`; no other code changes needed.
  Add a new provider by subclassing `LLMProvider` in `src/llm_providers.py`.
- **Embeddings**: `BAAI/bge-small-en-v1.5` runs locally. Swap
  `HuggingFaceEmbedding` for `OpenAIEmbedding`/`VoyageEmbedding` in
  `src/ingest.py` / `src/query_engine.py` / `src/config.py` for higher
  quality on large repos.
- **Frontend**: `app.py` is Streamlit; `src/query_engine.answer_question()`
  is framework-agnostic, so a React/Next.js front-end can call the same
  function through a small FastAPI wrapper.
- **Vector store**: swap `FaissVectorStore` for a hosted store
  (Pinecone/Weaviate/etc.) if you need true incremental upsert/delete
  instead of full rebuilds.
- **Retrieval strategy**: `HYBRID_RETRIEVAL=true` adds BM25 keyword search
  on top of vector search — see "Hybrid Retrieval" above. It's off by
  default and requires no reindex to toggle.

## Testing Hybrid Retrieval locally

1. Install the one new dependency (already in `requirements.txt`):
   ```bash
   pip install -r requirements.txt   # pulls in rank-bm25
   ```
2. Build (or reuse) an index as usual — no changes needed here since
   hybrid retrieval reuses the existing FAISS index and docstore:
   ```bash
   python reindex.py --repo data/target_repo --out ./storage
   ```
3. Compare vector-only vs. hybrid retrieval for the same question directly
   from a Python shell, without going through the LLM call, to see the
   retrieved chunks and scores change:
   ```python
   from dotenv import load_dotenv; load_dotenv()
   from src.query_engine import load_retriever

   question = "where is find_enclosing_symbol used"

   vector_only = load_retriever(hybrid=False)
   for n in vector_only.retrieve(question):
       print(round(n.score, 3), n.metadata["file_path"], n.metadata.get("symbol"))

   print("---")

   hybrid = load_retriever(hybrid=True)
   for n in hybrid.retrieve(question):
       print(round(n.score, 3), n.metadata["file_path"], n.metadata.get("symbol"))
   ```
   Try a question with a specific identifier or config key (BM25 should
   pull it up even if it's semantically unremarkable) and a paraphrased,
   conceptual question (vector search should dominate) to see each side's
   strength show up in the fused ranking.
4. Or just set `HYBRID_RETRIEVAL=true` in `.env` and run
   `streamlit run app.py` — the caption at the top of the page and the
   "Index status" panel in the sidebar both show whether hybrid retrieval
   is active for the current run, and the Source Explorer panel lets you
   inspect exactly which chunks were retrieved per question either way.
5. Sanity-check the fusion math directly (no index needed) by exercising
   `src/hybrid_retriever.tokenize()` and `HybridRetriever` against a small
   in-memory list of fake nodes — useful for unit-testing weight changes
   without needing an embedding model or LLM API key at all.

## Testing AI Change Impact Analysis locally

1. Reindex once so `storage/dependency_graph.json` gets built (existing
   indexes from before this feature don't have it yet):
   ```bash
   python reindex.py --repo data/target_repo --force
   ```
2. Ask an impact question in the chat UI, e.g.:
   - "If I modify `AuthService.login()`, what could break?"
   - "What depends on `UserRepository`?"
   - "Which controllers call `PaymentService`?"

   The 🧭 Impact Analysis panel in the sidebar should populate with direct/
   indirect callers, affected APIs/services/repositories, related tests,
   and a risk score.
3. Or exercise the graph directly in a Python shell, no LLM call needed,
   to inspect exactly what was extracted:
   ```python
   from src.dependency_graph import DependencyGraph
   from src import impact_analysis

   graph = DependencyGraph.load("./storage")
   print(len(graph.nodes), "nodes /", len(graph.edges), "edges")

   report = impact_analysis.build_impact_report("AuthService.login", graph)
   print(impact_analysis.format_impact_markdown(report))
   ```
4. Try a symbol that doesn't exist in the repo (e.g. a typo) to confirm it
   reports "no match found" rather than guessing or crashing.
5. Try a normal, non-impact question ("what does the login flow do") right
   after an impact question, in the same session, to confirm Hybrid
   Retrieval → LLM still runs exactly as before — the impact path should
   never be triggered unless the question actually reads as one.

## Repo layout

```
chat-with-your-codebase/
├── app.py                        # Streamlit chat UI + Source Explorer
├── reindex.py                    # CLI: (re)build the index (--force to skip change-detection)
├── watch_reindex.py              # local dev: auto-reindex on file changes
├── requirements.txt
├── requirements-llm-extra.txt    # optional SDKs per LLM_PROVIDER
├── .env.example
├── src/
│   ├── config.py                 # paths, LLM provider/model config, retrieval knobs
│   ├── code_intel.py              # repo intelligence: imports/classes/functions extraction
│   ├── manifest.py                # content-hash change detection
│   ├── llm_providers.py           # pluggable LLM abstraction (Claude/OpenAI/Gemini/Ollama)
│   ├── ingest.py                   # walk repo, code-aware chunking + symbol tagging, build FAISS index
│   ├── hybrid_retriever.py        # BM25 + FAISS fusion (HYBRID_RETRIEVAL=true), reuses persisted docstore
│   ├── dependency_graph.py        # call/import/inherit/route/test graph, built at index time
│   ├── impact_analysis.py         # change-impact question detection, graph traversal, risk scoring
│   └── query_engine.py            # retrieve or traverse graph, ask the LLM, build citations/impact report
├── data/target_repo/             # put (or clone) the repo you want to index here
└── .github/workflows/reindex.yml # CI: change-driven reindexing (push/schedule/dispatch)
```
