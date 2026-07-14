"""Lightweight, language-aware "repository intelligence" extraction.

For every source file we extract a small structural map: imports/deps,
top-level classes (with their methods), and top-level functions, each with
line ranges. This is intentionally NOT a full compiler-grade parse -- for
Python we use the stdlib `ast` module (fully accurate); for everything else
we use fast regexes over top-level-looking lines (accurate for the common
case, best-effort for deeply nested/unusual formatting).

Two things are built from this:
  1. Per-chunk symbol tagging (ingest.py uses `find_enclosing_symbol` to
     label each chunk with the class/function it lives in).
  2. A per-repo `repo_intel.json` used at query time to give the LLM a map
     of the files it's looking at (imports/classes/functions), not just the
     raw retrieved text -- see query_engine.py.
"""

import ast
import re
from typing import Optional

# --- regex-based extraction for non-Python languages -----------------------
# Each entry maps a tree-sitter language name (see config.LANGUAGE_BY_EXT) to
# patterns for detecting top-level function defs, class/type defs, and
# imports. These match on individual lines, which is enough for
# well-formatted top-level declarations.

SYMBOL_PATTERNS = {
    "javascript": {
        "function": re.compile(r'^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+(\w+)'),
        "class": re.compile(r'^\s*(?:export\s+)?(?:default\s+)?class\s+(\w+)'),
        "import": re.compile(r'^\s*import\s+.*?[\'"]([^\'"]+)[\'"]|require\([\'"]([^\'"]+)[\'"]\)'),
    },
    "java": {
        "function": re.compile(r'^\s*(?:public|private|protected|static|final|\s)+[\w<>\[\],\s]+\s(\w+)\s*\([^;]*\)\s*\{'),
        "class": re.compile(r'^\s*(?:public\s+)?(?:abstract\s+|final\s+)?class\s+(\w+)'),
        "import": re.compile(r'^\s*import\s+([\w.]+);'),
    },
    "go": {
        "function": re.compile(r'^\s*func\s+(?:\([^)]*\)\s*)?(\w+)'),
        "class": re.compile(r'^\s*type\s+(\w+)\s+struct'),
        "import": re.compile(r'^\s*"([^"]+)"'),
    },
    "ruby": {
        "function": re.compile(r'^\s*def\s+(\w+)'),
        "class": re.compile(r'^\s*class\s+(\w+)'),
        "import": re.compile(r'^\s*require(?:_relative)?\s+[\'"]([^\'"]+)[\'"]'),
    },
    "rust": {
        "function": re.compile(r'^\s*(?:pub\s+)?fn\s+(\w+)'),
        "class": re.compile(r'^\s*(?:pub\s+)?struct\s+(\w+)'),
        "import": re.compile(r'^\s*use\s+([\w:]+)'),
    },
    "php": {
        "function": re.compile(r'^\s*(?:public|private|protected)?\s*function\s+(\w+)'),
        "class": re.compile(r'^\s*class\s+(\w+)'),
        "import": re.compile(r'^\s*(?:use|require|include)(?:_once)?\s*\(?\s*[\'"]?([\w\\/.]+)'),
    },
    "c": {
        "function": re.compile(r'^[\w<>\[\]*&\s]+\s(\w+)\s*\([^;{]*\)\s*\{?\s*$'),
        "class": None,
        "import": re.compile(r'^\s*#include\s*[<"]([^">]+)[>"]'),
    },
    "c_sharp": {
        "function": re.compile(r'^\s*(?:public|private|protected|internal|static|\s)+[\w<>\[\]]+\s(\w+)\s*\([^;]*\)\s*\{?'),
        "class": re.compile(r'^\s*(?:public|internal)?\s*(?:abstract\s+|sealed\s+)?class\s+(\w+)'),
        "import": re.compile(r'^\s*using\s+([\w.]+);'),
    },
}
SYMBOL_PATTERNS["typescript"] = SYMBOL_PATTERNS["javascript"]
SYMBOL_PATTERNS["cpp"] = SYMBOL_PATTERNS["c"]


def extract_python_symbols(text: str):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {"imports": [], "classes": [], "functions": []}

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.extend(f"{mod}.{a.name}" if mod else a.name for a in node.names)

    classes, functions = [], []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            methods = [
                {
                    "name": n.name,
                    "start_line": n.lineno,
                    "end_line": getattr(n, "end_lineno", n.lineno),
                }
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            classes.append({
                "name": node.name,
                "start_line": node.lineno,
                "end_line": getattr(node, "end_lineno", node.lineno),
                "methods": methods,
            })
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({
                "name": node.name,
                "start_line": node.lineno,
                "end_line": getattr(node, "end_lineno", node.lineno),
            })

    return {"imports": sorted(set(imports)), "classes": classes, "functions": functions}


def extract_generic_symbols(text: str, language: str):
    patterns = SYMBOL_PATTERNS.get(language)
    if not patterns:
        return {"imports": [], "classes": [], "functions": []}

    imports, classes, functions = [], [], []
    for i, line in enumerate(text.split("\n"), start=1):
        imp_re = patterns.get("import")
        if imp_re:
            m = imp_re.search(line)
            if m:
                val = next((g for g in m.groups() if g), None)
                if val:
                    imports.append(val)
        class_re = patterns.get("class")
        if class_re:
            m = class_re.match(line)
            if m:
                # end_line is unknown from regex alone; find_enclosing_symbol
                # falls back to "nearest preceding symbol" for these.
                classes.append({"name": m.group(1), "start_line": i, "end_line": None, "methods": []})
        func_re = patterns.get("function")
        if func_re:
            m = func_re.match(line)
            if m:
                functions.append({"name": m.group(1), "start_line": i, "end_line": None})

    return {"imports": sorted(set(imports)), "classes": classes, "functions": functions}


def extract_file_intel(file_path: str, text: str, language: Optional[str]):
    """Return the structural map for a single file."""
    if language == "python":
        symbols = extract_python_symbols(text)
    elif language:
        symbols = extract_generic_symbols(text, language)
    else:
        symbols = {"imports": [], "classes": [], "functions": []}

    return {
        "file_path": file_path,
        "language": language,
        "imports": symbols["imports"],
        "classes": symbols["classes"],
        "functions": symbols["functions"],
    }


def find_enclosing_symbol(intel: dict, start_line: int, end_line: int):
    """Given a chunk's line range, return (symbol_type, symbol_name) for the
    class/method/function it belongs to, e.g. ("method", "AuthService.login")
    or ("function", "process_request") or ("module", None).

    Handles both AST-derived ranges (exact) and regex-derived ranges (no
    known end line) via a "nearest preceding top-level symbol" fallback.
    Containment is only trusted when the end line is actually known --
    otherwise an early class with an unbounded (None) end would wrongly
    "swallow" every later top-level symbol in the file.
    """
    for cls in intel.get("classes", []):
        c_start, c_end = cls["start_line"], cls.get("end_line")
        if c_end is not None and c_start <= start_line <= c_end:
            for m in cls.get("methods", []):
                m_end = m.get("end_line")
                if m_end is not None and m["start_line"] <= start_line <= m_end:
                    return "method", f'{cls["name"]}.{m["name"]}'
            return "class", cls["name"]

    for fn in intel.get("functions", []):
        f_start, f_end = fn["start_line"], fn.get("end_line")
        if f_end is not None and f_start <= start_line <= f_end:
            return "function", fn["name"]

    candidates = [(c["start_line"], "class", c["name"]) for c in intel.get("classes", [])]
    candidates += [(f["start_line"], "function", f["name"]) for f in intel.get("functions", [])]
    candidates = [c for c in candidates if c[0] <= start_line]
    if candidates:
        candidates.sort(key=lambda c: c[0])
        return candidates[-1][1], candidates[-1][2]

    return "module", None


def build_repo_intelligence(documents) -> dict:
    """Build the {file_path: intel_record} map for the whole repo."""
    repo_intel = {}
    for doc in documents:
        fp = doc.metadata.get("file_path")
        lang = doc.metadata.get("language")
        repo_intel[fp] = extract_file_intel(fp, doc.text, lang)
    return repo_intel
