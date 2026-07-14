"""Query-time "AI Change Impact Analysis": answers questions like "If I
modify X, what could break?" by traversing the dependency graph built at
index time (src/dependency_graph.py), instead of relying on vector/BM25
retrieval for those questions.

This is a separate, additive code path. `query_engine.answer_question()`
only routes into this module when `is_impact_question()` matches AND a
target symbol can be extracted from the question -- every other question
keeps using Hybrid Retrieval -> LLM exactly as it did before this feature
existed. See query_engine.py for where the two paths split.

Like `query_engine.build_citations()`, the report returned here is built
deterministically straight from the graph -- not from whatever the LLM
writes in prose -- so it's guaranteed accurate regardless of model quality.
"""

import re

from .config import IMPACT_MAX_DEPTH

# Keyword/pattern triggers for "this is an impact-analysis question".
# Deliberately broad (recall over precision) -- a false positive just means
# extract_target() below is given a chance to find a target; if it can't,
# query_engine.py falls through to the normal retrieval path anyway.
_IMPACT_PATTERNS = [
    re.compile(r'\bwhat\s+(?:could|might|would)\s+break\b', re.I),
    re.compile(r'\bwhat\s+breaks\b', re.I),
    re.compile(r'\bdepends?\s+on\b', re.I),
    re.compile(r'\bimpact\b', re.I),
    re.compile(r'\bif\s+i\s+(?:remove|delete|modify|change|refactor|rename)\b', re.I),
    re.compile(r'\bwhat\s+(?:uses|calls)\b', re.I),
    re.compile(r'\bwho\s+(?:uses|calls)\b', re.I),
    re.compile(r'\baffected\s+by\b', re.I),
    re.compile(r'\bwhich\s+\w+\s+(?:use|uses|call|calls)\b', re.I),
    re.compile(r'\bcomponents?\s+that\s+depends?\s+on\b', re.I),
]

# Tried in order of confidence: backtick-quoted identifier, dotted
# Class.method, bare identifier immediately followed by "()", then a bare
# identifier that itself looks like a Service/Repository/Controller name.
_TARGET_PATTERNS = [
    re.compile(r'`([\w.]+)`'),
    re.compile(r'\b([A-Za-z_]\w*\.[A-Za-z_]\w*)\s*(?:\(\))?'),
    re.compile(r'\b([A-Za-z_]\w*)\s*\(\)'),
    re.compile(r'\b([A-Z][A-Za-z0-9]*(?:Service|Repository|Repo|Controller|Middleware|Handler)[A-Za-z0-9]*)\b'),
]


def is_impact_question(question: str) -> bool:
    return any(p.search(question) for p in _IMPACT_PATTERNS)


def extract_target(question: str):
    """Best-effort pull of the symbol the question is asking about. Returns
    None if nothing identifier-shaped was found (query_engine.py treats
    that as "not actually an impact question after all" and falls back to
    normal retrieval)."""
    for pat in _TARGET_PATTERNS:
        m = pat.search(question)
        if m:
            return m.group(1)
    return None


def _classify_dependents(graph, node_ids):
    services, repositories, controllers = [], [], []
    for nid in node_ids:
        node = graph.nodes.get(nid, {})
        role = node.get("role")
        label = node.get("name", nid)
        if role == "service":
            services.append(label)
        elif role == "repository":
            repositories.append(label)
        elif role == "controller":
            controllers.append(label)
    return services, repositories, controllers


def _risk_score(direct_count: int, indirect_count: int, route_count: int, db_touch: bool):
    score = direct_count * 2 + indirect_count * 1 + (5 if route_count else 0) + (3 if db_touch else 0)
    if score >= 10:
        level = "High"
    elif score >= 4:
        level = "Medium"
    else:
        level = "Low"

    reasons = []
    if direct_count:
        reasons.append(f"{direct_count} direct caller(s)")
    if indirect_count:
        reasons.append(f"{indirect_count} indirect caller(s)")
    if route_count:
        reasons.append(f"exposed via {route_count} API route(s)")
    if db_touch:
        reasons.append("touches the database")
    reason = ("Found " + ", ".join(reasons) + ".") if reasons else "No known callers or external exposure found."
    return level, reason, score


def build_impact_report(target_query: str, graph, max_depth: int = None) -> dict:
    """Returns a structured impact report dict. If the target couldn't be
    matched against anything in the graph, returns {"error": "..."}
    instead -- callers should still surface that to the user rather than
    silently falling back, since they explicitly asked a dependency
    question."""
    if graph is None or graph.is_empty():
        return {"error": (
            "No dependency graph is available yet. Reindex the repo "
            "(python reindex.py --force, or the UI's Reindex button) to "
            "enable impact analysis."
        )}

    max_depth = max_depth if max_depth is not None else IMPACT_MAX_DEPTH
    matches = graph.find_symbol(target_query)
    if not matches:
        return {"error": f"No function, method, or class matching '{target_query}' was found in the indexed repo."}

    target_id = matches[0]
    target_node = graph.nodes.get(target_id, {})

    direct = graph.direct_callers(target_id)
    indirect = graph.indirect_callers(target_id, max_depth=max_depth)
    all_related = set(direct) | set(indirect) | {target_id}

    services, repositories, controllers = _classify_dependents(graph, direct + indirect)
    route_ids = graph.routes_handled_by(all_related)
    test_ids = graph.tests_for(all_related)

    db_touch = bool(target_node.get("accesses_db")) or any(
        graph.nodes.get(nid, {}).get("accesses_db") for nid in direct
    )

    level, reason, score = _risk_score(len(direct), len(indirect), len(route_ids), db_touch)

    route_labels = [
        f'{graph.nodes[r].get("http_method") or ""} {graph.nodes[r].get("route", r)}'.strip()
        for r in route_ids
    ]

    return {
        "target": target_node.get("name", target_query),
        "target_file": target_node.get("file_path"),
        "direct_callers": [graph.nodes.get(n, {}).get("name", n) for n in direct],
        "indirect_callers": [graph.nodes.get(n, {}).get("name", n) for n in indirect],
        "affected_apis": route_labels,
        "affected_services": services,
        "affected_repositories": repositories,
        "affected_controllers": controllers,
        "affected_tests": [graph.nodes.get(n, {}).get("file_path", n) for n in test_ids],
        "risk_level": level,
        "risk_reason": reason,
        "risk_score": score,
        "candidates": [graph.nodes.get(n, {}).get("name", n) for n in matches[1:]] if len(matches) > 1 else [],
    }


def format_impact_markdown(report: dict) -> str:
    """Deterministic markdown rendering of the report -- always accurate
    regardless of what the LLM says, same philosophy as
    query_engine.format_citations_markdown()."""
    if report.get("error"):
        return f"_{report['error']}_"

    def _section(title, items):
        if not items:
            return f"**{title}**\n- _none found_"
        return f"**{title}**\n" + "\n".join(f"- {i}" for i in items)

    lines = [f"## Impact Analysis: `{report['target']}`"]
    if report.get("target_file"):
        lines.append(f"_Defined in `{report['target_file']}`_")
    lines.append(_section("Direct Callers", report["direct_callers"]))
    lines.append(_section("Indirect Callers", report["indirect_callers"]))
    lines.append(_section("Affected APIs", report["affected_apis"]))
    lines.append(_section("Affected Services", report["affected_services"]))
    lines.append(_section("Affected Repositories", report["affected_repositories"]))
    lines.append(_section("Affected Controllers", report["affected_controllers"]))
    lines.append(_section("Related Tests", report["affected_tests"]))
    lines.append(f"**Risk Level:** {report['risk_level']}\n\n**Reason:** {report['risk_reason']}")
    if report.get("candidates"):
        lines.append(f"_Other possible matches for '{report['target']}': {', '.join(report['candidates'])}_")
    return "\n\n".join(lines)
