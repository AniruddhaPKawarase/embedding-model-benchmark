"""Benchmark orchestrator -- measures latency, throughput, cost, and retrieval quality.

The runner is intentionally stateless: it accepts models and a dataset, performs
measurements, and returns an immutable results object.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from src.benchmark.dataset import BenchmarkDataset
from src.benchmark.metrics import cosine_similarity, mrr, ndcg_at_k, recall_at_k
from src.models.base import EmbeddingModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result containers (all frozen / immutable)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatencyStats:
    """Latency percentile statistics in milliseconds.

    Attributes:
        p50: Median latency.
        p95: 95th-percentile latency.
        mean: Arithmetic mean latency.
    """

    p50: float
    p95: float
    mean: float


@dataclass(frozen=True)
class RetrievalScores:
    """Retrieval quality scores averaged across all queries.

    Attributes:
        ndcg_at_10: Mean nDCG@10.
        mrr: Mean reciprocal rank.
        recall_at_10: Mean recall@10.
    """

    ndcg_at_10: float
    mrr: float
    recall_at_10: float


@dataclass(frozen=True)
class ModelBenchmarkResult:
    """Complete benchmark result for a single model.

    Attributes:
        model_name: Identifier of the benchmarked model.
        dimension: Embedding dimensionality.
        latency: Latency percentile statistics.
        throughput_docs_per_sec: Documents embedded per second.
        total_tokens: Total tokens consumed across all batches.
        retrieval: Retrieval quality scores.
    """

    model_name: str
    dimension: int
    latency: LatencyStats
    throughput_docs_per_sec: float
    total_tokens: int
    retrieval: RetrievalScores


@dataclass(frozen=True)
class BenchmarkResults:
    """Aggregated results across all benchmarked models.

    Attributes:
        dataset_name: Name of the evaluation dataset.
        num_queries: Number of queries evaluated.
        model_results: Per-model benchmark results (tuple for immutability).
    """

    dataset_name: str
    num_queries: int
    model_results: tuple[ModelBenchmarkResult, ...]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


async def run_benchmark(
    models: list[EmbeddingModel],
    dataset: BenchmarkDataset,
    metrics: list[str] | None = None,
) -> BenchmarkResults:
    """Execute the full benchmark suite for all provided models.

    For each model the runner:
    1. Embeds all document texts and queries, measuring per-batch latency.
    2. Computes retrieval scores by ranking documents against each query.
    3. Aggregates latency percentiles, throughput, and token usage.

    Args:
        models: List of embedding model instances to evaluate.
        dataset: Validated benchmark dataset.
        metrics: Optional list of metric names to compute.  Defaults to
                 ``['ndcg', 'mrr', 'recall']`` when None.

    Returns:
        BenchmarkResults: Immutable container with per-model results.

    Raises:
        ValueError: If *models* or *dataset* is empty.
        RuntimeError: If a model fails during embedding.

    Complexity:
        O(M * Q * D * d) where M = models, Q = queries, D = documents per
        query, d = embedding dimension (for similarity computation).
    """
    if not models:
        raise ValueError("At least one model is required")
    if dataset.num_queries == 0:
        raise ValueError("Dataset must contain at least one query")

    requested_metrics = set(metrics or ["ndcg", "mrr", "recall"])
    results: list[ModelBenchmarkResult] = []

    for model in models:
        logger.info("Benchmarking %s ...", model.name())
        result = await _benchmark_single_model(model, dataset, requested_metrics)
        results.append(result)
        logger.info(
            "  nDCG@10=%.4f  MRR=%.4f  Recall@10=%.4f  p50=%.1fms  throughput=%.0f docs/s",
            result.retrieval.ndcg_at_10,
            result.retrieval.mrr,
            result.retrieval.recall_at_10,
            result.latency.p50,
            result.throughput_docs_per_sec,
        )

    return BenchmarkResults(
        dataset_name=dataset.name,
        num_queries=dataset.num_queries,
        model_results=tuple(results),
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


async def _benchmark_single_model(
    model: EmbeddingModel,
    dataset: BenchmarkDataset,
    requested_metrics: set[str],
) -> ModelBenchmarkResult:
    """Run the full benchmark for one model against the dataset.

    Args:
        model: Embedding model to evaluate.
        dataset: Benchmark dataset.
        requested_metrics: Set of metric names to compute.

    Returns:
        ModelBenchmarkResult: Immutable result for this model.

    Complexity:
        O(Q * D * d) -- see ``run_benchmark``.
    """
    latencies_ms: list[float] = []
    total_tokens = 0
    total_docs = 0

    ndcg_scores: list[float] = []
    mrr_scores: list[float] = []
    recall_scores: list[float] = []

    for sample in dataset.samples:
        doc_texts = [doc.text for doc in sample.documents]
        doc_ids = [doc.id for doc in sample.documents]

        # -- embed documents --------------------------------------------------
        t0 = time.perf_counter()
        doc_result = await model.embed(doc_texts)
        doc_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(doc_elapsed_ms)
        total_tokens += doc_result.token_count
        total_docs += len(doc_texts)

        # -- embed query ------------------------------------------------------
        t0 = time.perf_counter()
        query_result = await model.embed([sample.query])
        query_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(query_elapsed_ms)
        total_tokens += query_result.token_count

        # -- rank documents by cosine similarity ------------------------------
        query_vec = query_result.embeddings[0]
        scored_docs = [
            (doc_id, cosine_similarity(query_vec, doc_vec))
            for doc_id, doc_vec in zip(doc_ids, doc_result.embeddings)
        ]
        scored_docs.sort(key=lambda pair: pair[1], reverse=True)
        ranked_ids = [doc_id for doc_id, _ in scored_docs]

        relevant = set(sample.relevant_doc_ids)

        # -- compute requested metrics ----------------------------------------
        if "ndcg" in requested_metrics:
            ndcg_scores.append(ndcg_at_k(ranked_ids, relevant, k=10))
        if "mrr" in requested_metrics:
            mrr_scores.append(mrr(ranked_ids, relevant))
        if "recall" in requested_metrics:
            recall_scores.append(recall_at_k(ranked_ids, relevant, k=10))

    # -- aggregate latency ----------------------------------------------------
    sorted_latencies = sorted(latencies_ms)
    latency = LatencyStats(
        p50=_percentile(sorted_latencies, 50),
        p95=_percentile(sorted_latencies, 95),
        mean=sum(sorted_latencies) / max(len(sorted_latencies), 1),
    )

    total_time_s = sum(latencies_ms) / 1000.0
    throughput = total_docs / total_time_s if total_time_s > 0 else 0.0

    retrieval = RetrievalScores(
        ndcg_at_10=_safe_mean(ndcg_scores),
        mrr=_safe_mean(mrr_scores),
        recall_at_10=_safe_mean(recall_scores),
    )

    return ModelBenchmarkResult(
        model_name=model.name(),
        dimension=model.dimension(),
        latency=latency,
        throughput_docs_per_sec=throughput,
        total_tokens=total_tokens,
        retrieval=retrieval,
    )


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute the *pct*-th percentile from pre-sorted values.

    Uses linear interpolation between adjacent ranks.

    Args:
        sorted_values: Ascending-sorted list of floats.
        pct: Percentile in [0, 100].

    Returns:
        float: Interpolated percentile value, or 0.0 for empty input.

    Complexity:
        O(1) -- values must already be sorted.
    """
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (n - 1)
    lower = int(rank)
    upper = min(lower + 1, n - 1)
    fraction = rank - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])


def _safe_mean(values: list[float]) -> float:
    """Return the arithmetic mean, or 0.0 for an empty list.

    Args:
        values: List of numeric values.

    Returns:
        float: Mean value.

    Complexity:
        O(n).
    """
    if not values:
        return 0.0
    return sum(values) / len(values)
