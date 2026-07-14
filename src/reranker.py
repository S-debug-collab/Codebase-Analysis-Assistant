from sentence_transformers import CrossEncoder

# Load once
_model = CrossEncoder("BAAI/bge-reranker-base")


def rerank(question, nodes, top_k=6):
    """
    Rerank retrieved nodes using a cross-encoder.
    Returns the best top_k nodes.
    """

    if not nodes:
        return []

    pairs = [
        (question, node.get_content())
        for node in nodes
    ]

    scores = _model.predict(pairs)

    ranked = sorted(
        zip(scores, nodes),
        key=lambda x: x[0],
        reverse=True
    )

    return [node for _, node in ranked[:top_k]]