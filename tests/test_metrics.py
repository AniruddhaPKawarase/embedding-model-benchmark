"""Tests for benchmark metric calculations."""

from __future__ import annotations

import math

import pytest

from src.benchmark.metrics import cosine_similarity, mrr, ndcg_at_k, recall_at_k


# ---------------------------------------------------------------------------
# nDCG@k
# ---------------------------------------------------------------------------


class TestNdcgAtK:
    """Tests for the ``ndcg_at_k`` function."""

    def test_perfect_ranking(self) -> None:
        """nDCG should be 1.0 when all relevant docs are ranked first."""
        ranked = ["d1", "d2", "d3", "d4"]
        relevant = {"d1", "d2"}
        assert ndcg_at_k(ranked, relevant, k=4) == pytest.approx(1.0)

    def test_worst_ranking(self) -> None:
        """nDCG should be < 1.0 when relevant docs appear later."""
        ranked = ["d3", "d4", "d1", "d2"]
        relevant = {"d1", "d2"}
        score = ndcg_at_k(ranked, relevant, k=4)
        assert 0.0 < score < 1.0

    def test_no_relevant_docs(self) -> None:
        """nDCG should be 0.0 when there are no relevant documents."""
        ranked = ["d1", "d2", "d3"]
        relevant: set[str] = set()
        assert ndcg_at_k(ranked, relevant, k=3) == 0.0

    def test_none_found(self) -> None:
        """nDCG should be 0.0 when no relevant docs are in the ranked list."""
        ranked = ["d3", "d4", "d5"]
        relevant = {"d1", "d2"}
        assert ndcg_at_k(ranked, relevant, k=3) == 0.0

    def test_k_less_than_one_raises(self) -> None:
        """Should raise ValueError when k < 1."""
        with pytest.raises(ValueError, match="k must be >= 1"):
            ndcg_at_k(["d1"], {"d1"}, k=0)

    def test_single_relevant_at_top(self) -> None:
        """nDCG should be 1.0 when the only relevant doc is first."""
        ranked = ["d1", "d2", "d3"]
        relevant = {"d1"}
        assert ndcg_at_k(ranked, relevant, k=3) == pytest.approx(1.0)

    def test_k_larger_than_list(self) -> None:
        """Should handle k > len(ranked_doc_ids) gracefully."""
        ranked = ["d1", "d2"]
        relevant = {"d1"}
        score = ndcg_at_k(ranked, relevant, k=100)
        assert score == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# MRR
# ---------------------------------------------------------------------------


class TestMrr:
    """Tests for the ``mrr`` function."""

    def test_first_position(self) -> None:
        """MRR should be 1.0 when the relevant doc is ranked first."""
        assert mrr(["d1", "d2", "d3"], {"d1"}) == pytest.approx(1.0)

    def test_second_position(self) -> None:
        """MRR should be 0.5 when the relevant doc is ranked second."""
        assert mrr(["d2", "d1", "d3"], {"d1"}) == pytest.approx(0.5)

    def test_third_position(self) -> None:
        """MRR should be ~0.333 when the relevant doc is ranked third."""
        assert mrr(["d2", "d3", "d1"], {"d1"}) == pytest.approx(1.0 / 3.0)

    def test_no_relevant(self) -> None:
        """MRR should be 0.0 when no relevant doc is found."""
        assert mrr(["d2", "d3"], {"d1"}) == 0.0

    def test_empty_ranked(self) -> None:
        """MRR should be 0.0 for an empty ranking."""
        assert mrr([], {"d1"}) == 0.0

    def test_multiple_relevant_returns_first(self) -> None:
        """MRR should return reciprocal rank of the *first* relevant doc."""
        assert mrr(["d3", "d1", "d2"], {"d1", "d2"}) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Recall@K
# ---------------------------------------------------------------------------


class TestRecallAtK:
    """Tests for the ``recall_at_k`` function."""

    def test_all_found(self) -> None:
        """Recall should be 1.0 when all relevant docs are in top-k."""
        assert recall_at_k(["d1", "d2", "d3"], {"d1", "d2"}, k=3) == pytest.approx(1.0)

    def test_partial(self) -> None:
        """Recall should be 0.5 when half the relevant docs are in top-k."""
        assert recall_at_k(["d1", "d3", "d4"], {"d1", "d2"}, k=3) == pytest.approx(0.5)

    def test_none_found(self) -> None:
        """Recall should be 0.0 when no relevant docs appear."""
        assert recall_at_k(["d3", "d4"], {"d1", "d2"}, k=2) == 0.0

    def test_empty_relevant(self) -> None:
        """Recall should be 0.0 when there are no relevant docs."""
        assert recall_at_k(["d1", "d2"], set(), k=2) == 0.0

    def test_k_less_than_one_raises(self) -> None:
        """Should raise ValueError when k < 1."""
        with pytest.raises(ValueError, match="k must be >= 1"):
            recall_at_k(["d1"], {"d1"}, k=0)


# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    """Tests for the ``cosine_similarity`` function."""

    def test_identical_vectors(self) -> None:
        """Cosine similarity of a vector with itself should be 1.0."""
        vec = [1.0, 2.0, 3.0]
        assert cosine_similarity(vec, vec) == pytest.approx(1.0)

    def test_orthogonal_vectors(self) -> None:
        """Cosine similarity of orthogonal vectors should be 0.0."""
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_opposite_vectors(self) -> None:
        """Cosine similarity of opposite vectors should be -1.0."""
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)

    def test_length_mismatch_raises(self) -> None:
        """Should raise ValueError for vectors of different lengths."""
        with pytest.raises(ValueError, match="length mismatch"):
            cosine_similarity([1.0], [1.0, 2.0])

    def test_empty_vectors_raises(self) -> None:
        """Should raise ValueError for empty vectors."""
        with pytest.raises(ValueError, match="non-empty"):
            cosine_similarity([], [])

    def test_zero_vector_returns_zero(self) -> None:
        """Cosine similarity with a zero vector should return 0.0."""
        assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    def test_scaled_vectors_same_similarity(self) -> None:
        """Cosine similarity should be magnitude-invariant."""
        a = [1.0, 2.0, 3.0]
        b = [4.0, 5.0, 6.0]
        a_scaled = [x * 100.0 for x in a]
        assert cosine_similarity(a, b) == pytest.approx(cosine_similarity(a_scaled, b))
