"""CLI entry point for the Embedding Model Benchmark.

Usage::

    python -m src.main --models all --dataset data/sample_queries.json
    python -m src.main --models gemini openai --output results.json
    python -m src.main --models bge-m3 --metrics ndcg mrr recall
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from src.benchmark.dataset import load_dataset
from src.benchmark.runner import BenchmarkResults, run_benchmark
from src.config import get_settings
from src.models.base import EmbeddingModel

logger = logging.getLogger(__name__)

_MODEL_REGISTRY: dict[str, str] = {
    "gemini": "src.models.gemini.GeminiEmbeddingModel",
    "openai": "src.models.openai_emb.OpenAIEmbeddingModel",
    "cohere": "src.models.cohere_emb.CohereEmbeddingModel",
    "bge-m3": "src.models.bge_m3.BGEM3EmbeddingModel",
    "e5-mistral": "src.models.e5_mistral.E5MistralEmbeddingModel",
}

_VALID_METRICS = {"ndcg", "mrr", "recall"}


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Returns:
        argparse.ArgumentParser: Configured parser.

    Complexity:
        O(1).
    """
    parser = argparse.ArgumentParser(
        prog="embedding-benchmark",
        description="Benchmark embedding models for RAG retrieval quality and performance.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=[*_MODEL_REGISTRY.keys(), "all"],
        help="Model(s) to benchmark.  Use 'all' to run every model.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/sample_queries.json",
        help="Path to the JSON dataset file (default: data/sample_queries.json).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=sorted(_VALID_METRICS),
        default=None,
        help="Metrics to compute (default: all).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write JSON results.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return parser


def resolve_models(model_names: list[str]) -> list[EmbeddingModel]:
    """Instantiate the requested embedding models.

    Args:
        model_names: List of model keys or ``['all']``.

    Returns:
        List of initialised ``EmbeddingModel`` instances.  Models whose
        API keys are missing are skipped with a warning.

    Complexity:
        O(m) where m = number of requested models.
    """
    settings = get_settings()
    names = list(_MODEL_REGISTRY.keys()) if "all" in model_names else model_names

    models: list[EmbeddingModel] = []
    for name in names:
        qualified = _MODEL_REGISTRY[name]
        module_path, class_name = qualified.rsplit(".", 1)

        # Dynamic import so we only load what we need
        import importlib

        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)

        try:
            instance = cls(settings)
            models.append(instance)
        except ValueError as exc:
            logger.warning("Skipping %s: %s", name, exc)

    if not models:
        logger.error("No models could be initialised.  Check your .env file.")
        sys.exit(1)

    return models


def results_to_dict(results: BenchmarkResults) -> dict:
    """Serialise benchmark results to a plain dictionary.

    Args:
        results: Immutable benchmark results.

    Returns:
        dict: JSON-serialisable dictionary.

    Complexity:
        O(m) where m = number of model results.
    """
    return {
        "dataset": results.dataset_name,
        "num_queries": results.num_queries,
        "models": [
            {
                "name": r.model_name,
                "dimension": r.dimension,
                "latency_ms": {
                    "p50": round(r.latency.p50, 2),
                    "p95": round(r.latency.p95, 2),
                    "mean": round(r.latency.mean, 2),
                },
                "throughput_docs_per_sec": round(r.throughput_docs_per_sec, 1),
                "total_tokens": r.total_tokens,
                "retrieval": {
                    "ndcg_at_10": round(r.retrieval.ndcg_at_10, 4),
                    "mrr": round(r.retrieval.mrr, 4),
                    "recall_at_10": round(r.retrieval.recall_at_10, 4),
                },
            }
            for r in results.model_results
        ],
    }


def print_results_table(results: BenchmarkResults) -> None:
    """Print a formatted results table to stdout.

    Args:
        results: Immutable benchmark results.

    Complexity:
        O(m) where m = number of model results.
    """
    header = (
        f"{'Model':<30} {'Dim':>5} {'nDCG@10':>8} {'MRR':>6} "
        f"{'Recall@10':>10} {'p50ms':>7} {'p95ms':>7} {'docs/s':>8} {'tokens':>8}"
    )
    print("\n" + "=" * len(header))
    print(f"Benchmark Results -- dataset: {results.dataset_name} ({results.num_queries} queries)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for r in results.model_results:
        print(
            f"{r.model_name:<30} {r.dimension:>5} "
            f"{r.retrieval.ndcg_at_10:>8.4f} {r.retrieval.mrr:>6.4f} "
            f"{r.retrieval.recall_at_10:>10.4f} "
            f"{r.latency.p50:>7.1f} {r.latency.p95:>7.1f} "
            f"{r.throughput_docs_per_sec:>8.0f} {r.total_tokens:>8}"
        )

    print("=" * len(header) + "\n")


async def main_async(args: argparse.Namespace) -> None:
    """Async main -- load data, run benchmarks, report results.

    Args:
        args: Parsed CLI arguments.

    Complexity:
        Dominated by ``run_benchmark`` -- see its docstring.
    """
    dataset = load_dataset(args.dataset)
    models = resolve_models(args.models)
    results = await run_benchmark(models, dataset, args.metrics)

    print_results_table(results)

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(
            json.dumps(results_to_dict(results), indent=2),
            encoding="utf-8",
        )
        logger.info("Results written to %s", output_path)


def main() -> None:
    """Synchronous entry point -- parse args and launch the async runner.

    Complexity:
        O(1) for setup; delegates to ``main_async``.
    """
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )

    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
