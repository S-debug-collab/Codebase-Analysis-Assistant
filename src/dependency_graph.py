"""Builds a lightweight, best-effort dependency graph for the repo, used at
query time to answer "what depends on X" / "what could break if I change
X" questions (see impact_analysis.py) without relying on vector/BM25
retrieval for those.

This is the same *kind* of extraction as code_intel.py -- lightweight,
language-aware, best-effort, NOT a full compiler-grade call graph:
  - Python gets an additional precise pass via the stdlib `ast` module
    (class inheritance, `self.method()` calls resolved within a class).
  - Every language (including Python, as a supplementary pass) gets a
    simple text-scan of each function/method body against the repo's
    known symbol names -- this is what catches cross-file calls, since a
    single-file AST walk alone can't resolve where an imported name
    actually lives.
  - API routes, database access, and "related tests" are detected via
    common naming/decorator conventions (Flask/FastAPI/Express-style
    routes, ORM/SQL call patterns, files with "test"/"spec" in the path).
    All of this is heuristic -- it flags "likely", not "certain".

Node ids:
  - a file itself:      "path/to/file.py"
  - a top-level class:   "path/to/file.py::ClassName"
  - a method:            "path/to/file.py::ClassName.method_name"
  - a top-level function:"path/to/file.py::function_name"
  - an API route:        "route::METHOD::/path"

Persisted to storage/dependency_graph.json (DEPENDENCY_GRAPH_FILENAME),
alongside repo_intel.json -- built once at index time in ingest.py, loaded
at query time in query_engine.py. Indexes built before this feature existed
simply don't have this file yet; `DependencyGraph.load()` handles that by
returning an empty (but valid) graph rather than raising, so impact
questions just report "nothing found" until the next reindex -- everything
else keeps working exactly as before.
"""

import ast
import json
import os
import re
from collections import defaultdict

DEPENDENCY_GRAPH_FILENAME = "dependency_graph.json"

# Best-effort naming conventions used to classify a class/function into an
# architectural role for the impact report. Purely heuristic -- based on
# common naming conventions, not real types or annotations.
_ROLE_SUFFIXES = {
    "service": ("service",),
    "repository": ("repository", "repo", "dao"),
    "controller": ("controller", "handler", "router", "resource"),
}

# Substrings that, if found in a function/method body, suggest it talks to
# a database or ORM. Best-effort only -- flags "likely touches storage",
# not a guaranteed fact.
_DB_HINTS = (
    ".query(", ".execute(", "cursor.execute", ".save(", ".find(", ".find_one(",
    ".findOne(", ".insert(", ".update(", ".delete(", ".objects.", ".session.",
    "select ", "insert into", "update ", "delete from", ".collection(",
)

# Best-effort route/decorator patterns across common web-framework styles.
# Each captures an HTTP method (if present) and a path; matched against a
# small window of lines immediately above a function definition.
_ROUTE_PATTERNS = [
    re.compile(r'@\w*\.(get|post|put|patch|delete)\(\s*[\'"]([^\'"]+)[\'"]', re.I),   # Flask/FastAPI decorators
    re.compile(r'@app\.route\(\s*[\'"]([^\'"]+)[\'"](?:[^)]*methods=\[[\'"](\w+)[\'"])?', re.I),  # Flask @app.route
    re.compile(r'\.(get|post|put|patch|delete)\(\s*[\'"]([^\'"]+)[\'"]', re.I),        # Express router.get('/x', ...)
]

_HTTP_METHODS = {"get", "post", "put", "patch", "delete"}


def _role_for(name: str):
    lname = name.lower()
    for role, suffixes in _ROLE_SUFFIXES.items():
        if any(lname.endswith(suf) for suf in suffixes):
            return role
    return None


def _looks_like_test_file(file_path: str) -> bool:
    lower = file_path.lower().replace("\\", "/")
    return "test" in lower or "spec" in lower


def _slice_lines(lines: list, start, end) -> str:
    if not start:
        return ""
    end = end or min(len(lines), start + 60)  # unknown end (regex-derived) -> generous fallback window
    return "\n".join(lines[max(0, start - 1):end])


def _match_route(preceding_lines: str):
    for pat in _ROUTE_PATTERNS:
        m = pat.search(preceding_lines)
        if not m:
            continue
        method, path = None, None
        for g in m.groups():
            if g and g.lower() in _HTTP_METHODS:
                method = g.upper()
            elif g:
                path = g
        if path:
            return method, path
    return None


def _resolve_import_to_file(from_fp: str, import_str: str, repo_intel: dict):
    """Best-effort: only resolves imports that look like they point at a
    file actually in this repo's index. External package imports (numpy,
    express, requests, ...) are intentionally left unresolved -- there's
    nothing in-repo for the edge to point at."""
    base_dir = os.path.dirname(from_fp)
    dotted_as_path = import_str.replace(".", "/").lstrip("/")
    candidates_bases = {dotted_as_path, os.path.normpath(os.path.join(base_dir, import_str)).replace("\\", "/")}
    for base in candidates_bases:
        for suffix in ("", ".py", ".js", ".ts", ".jsx", ".tsx", "/index.js", "/index.ts"):
            path = (base + suffix).replace("\\", "/")
            if path in repo_intel:
                return path
    return None


def _augment_python_ast_edges(fp: str, text: str, nodes: dict, add_edge):
    """Precise, Python-only pass: class inheritance, and self.method() calls
    resolved to the exact method within the same class."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return

    class_names_in_file = {
        n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
    }

    for cls_node in class_names_in_file.values():
        cls_id = f"{fp}::{cls_node.name}"
        if cls_id not in nodes:
            continue
        for base in cls_node.bases:
            base_name = getattr(base, "id", None) or getattr(base, "attr", None)
            if not base_name:
                continue
            for nid, rec in nodes.items():
                if rec.get("type") == "class" and rec.get("name") == base_name:
                    add_edge(cls_id, nid, "inherits")
                    break

        method_names = {
            n.name for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for m in cls_node.body:
            if not isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            caller_id = f"{fp}::{cls_node.name}.{m.name}"
            if caller_id not in nodes:
                continue
            for call in ast.walk(m):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "self"
                    and func.attr in method_names
                ):
                    add_edge(caller_id, f"{fp}::{cls_node.name}.{func.attr}", "calls")


class DependencyGraph:
    """In-memory view of the persisted graph, with the traversal helpers
    `impact_analysis.py` needs. Built fresh at index time
    (`build_dependency_graph`) or restored from the persisted JSON at
    query time (`DependencyGraph.load`)."""

    def __init__(self, nodes: dict, edges: list):
        self.nodes = nodes   # node_id -> node record (dict)
        self.edges = edges   # list of {"from", "to", "type"}
        self._callers = defaultdict(set)    # callee_id -> {caller_id, ...}  (reverse "calls" edges)
        self._callees = defaultdict(set)    # caller_id -> {callee_id, ...}
        self._by_type = defaultdict(list)   # edge type -> [(from, to), ...]
        for e in edges:
            self._by_type[e["type"]].append((e["from"], e["to"]))
            if e["type"] == "calls":
                self._callers[e["to"]].add(e["from"])
                self._callees[e["from"]].add(e["to"])

    def to_dict(self) -> dict:
        return {"nodes": self.nodes, "edges": self.edges}

    @classmethod
    def load(cls, index_dir: str) -> "DependencyGraph":
        path = os.path.join(index_dir, DEPENDENCY_GRAPH_FILENAME)
        if not os.path.exists(path):
            return cls({}, [])  # no graph yet (older index, or never built) -- fail open, not closed
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception:
            return cls({}, [])
        return cls(data.get("nodes", {}), data.get("edges", []))

    def is_empty(self) -> bool:
        return not self.nodes

    def find_symbol(self, query: str, limit: int = 5) -> list:
        """Fuzzy-match a free-text mention (e.g. "EventService.createEvent"
        or just "createEvent") against known node names. Exact / short-name
        matches rank first, then substring matches; ties broken by which
        node has the most edges (usually the "real" one when names collide)."""
        q = query.strip().strip("`").rstrip("()").strip()
        if not q:
            return []
        q_lower = q.lower()
        q_last = q_lower.split(".")[-1]

        scored = []
        for node_id, node in self.nodes.items():
            name_lower = node.get("name", "").lower()
            name_last = name_lower.split(".")[-1]
            if name_lower == q_lower or name_last == q_last:
                score = 100
            elif q_lower in name_lower or name_lower in q_lower:
                score = 50
            elif q_last and len(q_last) >= 3 and q_last in name_lower:
                score = 30
            else:
                continue
            connectivity = len(self._callers[node_id]) + len(self._callees[node_id])
            scored.append((score, connectivity, node_id))

        scored.sort(key=lambda t: (-t[0], -t[1]))
        return [node_id for _, _, node_id in scored[:limit]]

    def direct_callers(self, node_id: str) -> list:
        return sorted(self._callers.get(node_id, []))

    def indirect_callers(self, node_id: str, max_depth: int = 3) -> list:
        """BFS over the reverse call graph, excluding the node itself and
        its direct callers. Returns ids reachable within `max_depth` extra
        hops beyond the direct layer, in breadth-first order."""
        seen = {node_id} | set(self._callers.get(node_id, []))
        frontier = set(self._callers.get(node_id, []))
        indirect = []
        for _ in range(max_depth):
            next_frontier = set()
            for n in frontier:
                for caller in self._callers.get(n, []):
                    if caller not in seen:
                        seen.add(caller)
                        next_frontier.add(caller)
                        indirect.append(caller)
            frontier = next_frontier
            if not frontier:
                break
        return indirect

    def routes_handled_by(self, node_ids: set) -> list:
        """API route node ids whose 'handled_by' edge points at one of node_ids."""
        return sorted({frm for frm, to in self._by_type.get("handled_by", []) if to in node_ids})

    def tests_for(self, node_ids: set) -> list:
        """Test file node ids reached via a 'tested_by' edge from node_ids."""
        return sorted({to for frm, to in self._by_type.get("tested_by", []) if frm in node_ids})


def build_dependency_graph(documents, repo_intel: dict) -> DependencyGraph:
    """Build the full graph for a repo. `documents` are the same
    llama_index Documents `ingest.py` already loaded (for source text);
    `repo_intel` is the structural map `code_intel.build_repo_intelligence`
    already built (for symbol names/line ranges) -- nothing here re-parses
    what those two already extracted, it only adds relationships on top.
    """
    nodes: dict = {}
    edges: list = []
    edge_set = set()

    def add_edge(frm, to, etype):
        if not frm or not to or frm == to:
            return
        key = (frm, to, etype)
        if key in edge_set:
            return
        edge_set.add(key)
        edges.append({"from": frm, "to": to, "type": etype})

    doc_by_path = {d.metadata.get("file_path"): d for d in documents}
    global_name_index = defaultdict(list)  # short_name.lower() -> [node_id, ...]

    # ---- pass 1: create a node for every file / class / method / function ----
    for fp, intel in repo_intel.items():
        nodes[fp] = {"type": "file", "file_path": fp, "name": fp, "language": intel.get("language")}

        for cls in intel.get("classes", []):
            cls_name = cls["name"]
            cls_id = f"{fp}::{cls_name}"
            role = _role_for(cls_name)
            nodes[cls_id] = {
                "type": "class", "file_path": fp, "name": cls_name,
                "start_line": cls.get("start_line"), "end_line": cls.get("end_line"),
                "role": role,
            }
            global_name_index[cls_name.lower()].append(cls_id)

            for m in cls.get("methods", []):
                qname = f'{cls_name}.{m["name"]}'
                m_id = f"{fp}::{qname}"
                nodes[m_id] = {
                    "type": "method", "file_path": fp, "name": qname, "class_name": cls_name,
                    "start_line": m.get("start_line"), "end_line": m.get("end_line"),
                    "role": role,
                    "accesses_db": False, "db_hints": [],
                    "is_api_route": False, "route": None, "http_method": None,
                }
                global_name_index[m["name"].lower()].append(m_id)

        for fn in intel.get("functions", []):
            fn_name = fn["name"]
            fn_id = f"{fp}::{fn_name}"
            nodes[fn_id] = {
                "type": "function", "file_path": fp, "name": fn_name,
                "start_line": fn.get("start_line"), "end_line": fn.get("end_line"),
                "role": _role_for(fn_name),
                "accesses_db": False, "db_hints": [],
                "is_api_route": False, "route": None, "http_method": None,
            }
            global_name_index[fn_name.lower()].append(fn_id)

    # precompile one "wholeword(" pattern per distinct short name for the
    # cross-file call-detection pass below (compiled once, reused per file).
    # Case-insensitive: index keys are lowercased, but real identifiers are
    # usually camelCase/PascalCase in the source text.
    call_patterns = {
        name: re.compile(r'\b' + re.escape(name) + r'\s*\(', re.I)
        for name in global_name_index if len(name) >= 3
    }

    # ---- pass 2: per-file body analysis (imports, tests, db/route hints, calls) ----
    for fp, intel in repo_intel.items():
        doc = doc_by_path.get(fp)
        if doc is None:
            continue
        text = doc.text
        lines = text.split("\n")
        lang = intel.get("language")

        for imp in intel.get("imports", []):
            target_fp = _resolve_import_to_file(fp, imp, repo_intel)
            if target_fp:
                add_edge(fp, target_fp, "imports")

        if _looks_like_test_file(fp):
            text_lower = text.lower()
            for name, pat in call_patterns.items():
                if name in text_lower and pat.search(text):
                    for sym_id in global_name_index[name]:
                        add_edge(sym_id, fp, "tested_by")

        symbol_records = []
        for cls in intel.get("classes", []):
            for m in cls.get("methods", []):
                symbol_records.append((f'{fp}::{cls["name"]}.{m["name"]}', m.get("start_line"), m.get("end_line")))
        for fn in intel.get("functions", []):
            symbol_records.append((f'{fp}::{fn["name"]}', fn.get("start_line"), fn.get("end_line")))

        for node_id, start, end in symbol_records:
            node = nodes.get(node_id)
            body = _slice_lines(lines, start, end)
            if node is None or not body:
                continue

            hints = sorted({h.strip(". ") for h in _DB_HINTS if h in body.lower()})
            if hints:
                node["accesses_db"] = True
                node["db_hints"] = hints

            if start:
                preceding = "\n".join(lines[max(0, start - 6):start - 1])
                route = _match_route(preceding)
                if route:
                    http_method, path = route
                    node["is_api_route"] = True
                    node["route"] = path
                    node["http_method"] = http_method
                    route_id = f"route::{http_method or 'ANY'}::{path}"
                    nodes.setdefault(route_id, {
                        "type": "api_route", "name": f"{http_method or ''} {path}".strip(),
                        "route": path, "http_method": http_method,
                    })
                    add_edge(route_id, node_id, "handled_by")

            # Exclude the def/signature line itself from call-scanning: it
            # names the function being defined, so e.g. "def createEvent(...)"
            # would otherwise self-match against every OTHER symbol that
            # happens to share the same short name in a different class
            # (a real risk in this line-oriented heuristic, since the
            # global name index is keyed by short name, not qualified name).
            call_scan_body = _slice_lines(lines, (start + 1) if start else start, end)
            for name, pat in call_patterns.items():
                if pat.search(call_scan_body):
                    for callee_id in global_name_index[name]:
                        add_edge(node_id, callee_id, "calls")

        if lang == "python":
            _augment_python_ast_edges(fp, text, nodes, add_edge)

    return DependencyGraph(nodes, edges)


def save_dependency_graph(index_dir: str, graph: DependencyGraph) -> None:
    os.makedirs(index_dir, exist_ok=True)
    with open(os.path.join(index_dir, DEPENDENCY_GRAPH_FILENAME), "w") as f:
        json.dump(graph.to_dict(), f, indent=2)
