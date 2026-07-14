"""Hybrid retrieval: BM25 keyword search + the existing FAISS vector search.

This module is purely additive. It does not touch `ingest.py`, the FAISS
index/vector store, or anything downstream of retrieval (repo-intelligence
context, the LLM call, or citation building in `query_engine.py`) -- it
just gives `query_engine.load_retriever()` a different object to retrieve
nodes from.

`HybridRetriever.retrieve(query_str)` returns the same `NodeWithScore`
objects a plain LlamaIndex retriever returns (same `.metadata`,
`.get_content()`), so it's a drop-in replacement for
`index.as_retriever()` -- nothing else in the pipeline needs to know or
care whether hybrid retrieval is on.

How it works:
1. Vector search: delegate to the existing FAISS-backed retriever, unchanged.
2. Keyword search: BM25 (rank_bm25) over the exact same nodes already sitting
   in the persisted LlamaIndex docstore -- no second index to build/maintain,
   no separate corpus to keep in sync with the FAISS store.
3. Merge + dedupe: results from both lists are combined by node id (a chunk
   retrieved by both counts once).
4. Score: each list's raw scores are min-max normalized to [0, 1] independently
   (vector similarity and BM25 scores live on different, incomparable scales),
   then combined as
       hybrid_score = HYBRID_VECTOR_WEIGHT * norm_vector + HYBRID_BM25_WEIGHT * norm_bm25
   A node missing from one list contributes 0 for that side. The fused list is
   sorted by hybrid_score and truncated to top_k.
"""

import re

from llama_index.core.schema import NodeWithScore

from .config import (
    TOP_K,
    HYBRID_VECTOR_WEIGHT,
    HYBRID_BM25_WEIGHT,
    HYBRID_BM25_TOP_K,
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def tokenize(text: str) -> list:
    """Lightweight, code-aware tokenizer for BM25.

    Plain word-splitting misses most code search intent: identifiers are
    usually snake_case or camelCase compounds ("find_enclosing_symbol",
    "findEnclosingSymbol"). This splits on non-alphanumerics (which already
    breaks snake_case apart) *and* on camelCase boundaries, then keeps both
    the subtokens and the original identifier (lowercased) -- so a query for
    either "enclosing symbol" or "findEnclosingSymbol" matches the same chunk.
    """
    tokens = []
    for raw in _WORD_RE.findall(text):
        tokens.append(raw.lower())
        subtokens = _CAMEL_BOUNDARY_RE.sub(" ", raw).split()
        if len(subtokens) > 1:
            tokens.extend(t.lower() for t in subtokens)
    return tokens


def _minmax_normalize(scores: dict) -> dict:
    """Scale a {id: score} dict to [0, 1]. Empty/constant inputs are handled
    so a single-candidate or all-tied list doesn't divide by zero."""
    if not scores:
        return {}
    values = scores.values()
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRetriever:
    """Fuses an existing vector retriever with a BM25 keyword retriever
    built over the same node set. Exposes the same `.retrieve(str)` -> list
    of `NodeWithScore` interface as a standard LlamaIndex retriever.
    """

    def __init__(
        self,
        vector_retriever,
        docstore_nodes,
        top_k: int = TOP_K,
        vector_weight: float = HYBRID_VECTOR_WEIGHT,
        bm25_weight: float = HYBRID_BM25_WEIGHT,
        bm25_top_k: int = None,
    ):
        from rank_bm25 import BM25Okapi  # imported lazily: only needed when hybrid is on

        self.vector_retriever = vector_retriever
        self.top_k = top_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.bm25_top_k = bm25_top_k or max(top_k, HYBRID_BM25_TOP_K)

        self._nodes_by_id = {n.node_id: n for n in docstore_nodes}
        self._node_ids = list(self._nodes_by_id.keys())
        corpus = [tokenize(n.get_content()) for n in docstore_nodes]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def _bm25_candidates(self, query_str: str) -> dict:
        """Top BM25 candidates as {node_id: raw_score}. Zero-score matches
        (i.e. no query term appears at all) are dropped -- they'd otherwise
        get artificially boosted to 1.0 by min-max normalization below."""
        if not self._bm25 or not self._node_ids:
            return {}
        scores = self._bm25.get_scores(tokenize(query_str))
        ranked = sorted(zip(self._node_ids, scores), key=lambda pair: pair[1], reverse=True)
        return {nid: score for nid, score in ranked[: self.bm25_top_k] if score > 0}

    def retrieve(self, query_str: str) -> list:
        # 1. Vector search (unchanged FAISS retriever).
        vector_results = self.vector_retriever.retrieve(query_str)
        vector_scores = {
            nws.node.node_id: (nws.score if nws.score is not None else 0.0)
            for nws in vector_results
        }
        node_lookup = {nws.node.node_id: nws.node for nws in vector_results}

        # 2. BM25 keyword search over the same corpus.
        bm25_scores = self._bm25_candidates(query_str)
        for nid in bm25_scores:
            if nid not in node_lookup:
                node = self._nodes_by_id.get(nid)
                if node is not None:
                    node_lookup[nid] = node

        # 3. Merge + dedupe (union of node ids from both lists).
        norm_vector = _minmax_normalize(vector_scores)
        norm_bm25 = _minmax_normalize(bm25_scores)
        all_ids = set(norm_vector) | set(norm_bm25)

        # 4. Weighted hybrid scoring.
        fused = []
        for nid in all_ids:
            node = node_lookup.get(nid)
            if node is None:
                continue
            v = norm_vector.get(nid, 0.0)
            b = norm_bm25.get(nid, 0.0)
            hybrid_score = self.vector_weight * v + self.bm25_weight * b
            fused.append(NodeWithScore(node=node, score=hybrid_score))

        fused.sort(key=lambda nws: nws.score, reverse=True)
        return fused[: self.top_k]


def build_hybrid_retriever(vector_retriever, storage_context, top_k: int = TOP_K) -> HybridRetriever:
    """Wrap an existing FAISS vector retriever with BM25 fusion, reusing the
    nodes already persisted in the LlamaIndex docstore -- no separate BM25
    corpus/index to build, persist, or keep in sync with `reindex.py`."""
    docstore_nodes = list(storage_context.docstore.docs.values())
    return HybridRetriever(vector_retriever, docstore_nodes, top_k=top_k)
