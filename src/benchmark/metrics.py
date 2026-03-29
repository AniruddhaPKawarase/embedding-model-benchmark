"""Information-retrieval metric calculations.

All functions are pure, stateless, and return new values without mutation.
"""

from __future__ import annotations

import math


def ndcg_at_k(
    ranked_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int = 10,
) -> float:
    """Compute Normalised Discounted Cumulative Gain at rank *k*.

    Args:
        ranked_doc_ids: Document IDs ordered by descending similarity score.
        relevant_doc_ids: Set of ground-truth relevant document IDs.
        k: Cutoff rank (default 10).

    Returns:
        float: nDCG@k in [0.0, 1.0].  Returns 0.0 when there are no relevant
        documents.

    Raises:
        ValueError: If *k* < 1.

    Complexity:
        O(k + |relevant_doc_ids| * log(|relevant_doc_ids|)) -- dominated by
        the ideal DCG sort when |relevant_doc_ids| > k.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if not relevant_doc_ids:
        return 0.0

    dcg = _dcg(ranked_doc_ids, relevant_doc_ids, k)
    ideal_dcg = _ideal_dcg(relevant_doc_ids, k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg / ideal_dcg


def mrr(
    ranked_doc_ids: list[str],
    relevant_doc_ids: set[str],
) -> float:
    """Compute Mean Reciprocal Rank for a single query.

    Args:
        ranked_doc_ids: Document IDs ordered by descending similarity score.
        relevant_doc_ids: Set of ground-truth relevant document IDs.

    Returns:
        float: 1 / rank_of_first_relevant_doc, or 0.0 if none found.

    Complexity:
        O(n) where n = len(ranked_doc_ids).
    """
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(
    ranked_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int = 10,
) -> float:
    """Compute Recall at rank *k*.

    Args:
        ranked_doc_ids: Document IDs ordered by descending similarity score.
        relevant_doc_ids: Set of ground-truth relevant document IDs.
        k: Cutoff rank (default 10).

    Returns:
        float: Fraction of relevant documents found in the top-k results,
        in [0.0, 1.0].  Returns 0.0 when there are no relevant documents.

    Raises:
        ValueError: If *k* < 1.

    Complexity:
        O(k) assuming set lookups are O(1).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if not relevant_doc_ids:
        return 0.0

    top_k = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Args:
        vec_a: First embedding vector.
        vec_b: Second embedding vector (same length as *vec_a*).

    Returns:
        float: Cosine similarity in [-1.0, 1.0].

    Raises:
        ValueError: If vectors have different lengths or are zero-length.

    Complexity:
        O(d) where d = len(vec_a).
    """
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector length mismatch: {len(vec_a)} vs {len(vec_b)}"
        )
    if len(vec_a) == 0:
        raise ValueError("Vectors must be non-empty")

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _dcg(
    ranked_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Compute Discounted Cumulative Gain up to rank *k*.

    Args:
        ranked_doc_ids: Ordered document IDs.
        relevant_doc_ids: Ground-truth relevant set.
        k: Cutoff rank.

    Returns:
        float: DCG value.

    Complexity:
        O(k).
    """
    score = 0.0
    for i, doc_id in enumerate(ranked_doc_ids[:k]):
        if doc_id in relevant_doc_ids:
            score += 1.0 / math.log2(i + 2)  # i+2 because rank is 1-indexed
    return score


def _ideal_dcg(relevant_doc_ids: set[str], k: int) -> float:
    """Compute the ideal (maximum possible) DCG at rank *k*.

    Args:
        relevant_doc_ids: Ground-truth relevant set.
        k: Cutoff rank.

    Returns:
        float: Ideal DCG assuming all relevant docs appear first.

    Complexity:
        O(min(k, |relevant_doc_ids|)).
    """
    n_relevant = min(k, len(relevant_doc_ids))
    return sum(1.0 / math.log2(i + 2) for i in range(n_relevant))
