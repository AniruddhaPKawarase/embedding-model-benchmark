"""Tests for embedding model wrappers.

These tests validate the wrapper contracts (input validation, return types,
dimension correctness) without calling real APIs.  API-level integration tests
would require live credentials and are run separately.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import Settings
from src.models.base import EmbeddingModel, EmbeddingResult


# ---------------------------------------------------------------------------
# Base class contract tests (via FakeEmbeddingModel from conftest)
# ---------------------------------------------------------------------------


class TestEmbeddingModelContract:
    """Verify that any ``EmbeddingModel`` implementation satisfies the contract."""

    @pytest.mark.asyncio
    async def test_embed_returns_embedding_result(
        self, fake_model: EmbeddingModel
    ) -> None:
        """embed() must return an EmbeddingResult."""
        result = await fake_model.embed(["hello world"])
        assert isinstance(result, EmbeddingResult)

    @pytest.mark.asyncio
    async def test_embed_correct_count(self, fake_model: EmbeddingModel) -> None:
        """embed() must return one vector per input text."""
        texts = ["alpha", "beta", "gamma"]
        result = await fake_model.embed(texts)
        assert len(result.embeddings) == len(texts)

    @pytest.mark.asyncio
    async def test_embed_correct_dimension(self, fake_model: EmbeddingModel) -> None:
        """Each vector must have length == model.dimension()."""
        result = await fake_model.embed(["test"])
        for vec in result.embeddings:
            assert len(vec) == fake_model.dimension()

    @pytest.mark.asyncio
    async def test_embed_empty_raises(self, fake_model: EmbeddingModel) -> None:
        """embed([]) must raise ValueError."""
        with pytest.raises(ValueError, match="non-empty"):
            await fake_model.embed([])

    def test_dimension_positive(self, fake_model: EmbeddingModel) -> None:
        """dimension() must return a positive integer."""
        assert fake_model.dimension() > 0

    def test_name_non_empty(self, fake_model: EmbeddingModel) -> None:
        """name() must return a non-empty string."""
        assert isinstance(fake_model.name(), str)
        assert len(fake_model.name()) > 0

    @pytest.mark.asyncio
    async def test_embed_result_model_name_matches(
        self, fake_model: EmbeddingModel
    ) -> None:
        """EmbeddingResult.model_name must match model.name()."""
        result = await fake_model.embed(["test"])
        assert result.model_name == fake_model.name()


# ---------------------------------------------------------------------------
# Gemini wrapper tests
# ---------------------------------------------------------------------------


class TestGeminiEmbeddingModel:
    """Unit tests for GeminiEmbeddingModel."""

    def test_missing_key_raises(self) -> None:
        """Should raise ValueError when google_api_key is empty."""
        from src.models.gemini import GeminiEmbeddingModel

        settings = Settings(google_api_key="")
        with pytest.raises(ValueError, match="google_api_key"):
            GeminiEmbeddingModel(settings)

    def test_dimension(self, test_settings: Settings) -> None:
        """Should return 768."""
        from src.models.gemini import GeminiEmbeddingModel

        model = GeminiEmbeddingModel(test_settings)
        assert model.dimension() == 768

    def test_name(self, test_settings: Settings) -> None:
        """Should return 'gemini-embedding-002'."""
        from src.models.gemini import GeminiEmbeddingModel

        model = GeminiEmbeddingModel(test_settings)
        assert model.name() == "gemini-embedding-002"

    @pytest.mark.asyncio
    async def test_embed_empty_raises(self, test_settings: Settings) -> None:
        """embed([]) must raise ValueError."""
        from src.models.gemini import GeminiEmbeddingModel

        model = GeminiEmbeddingModel(test_settings)
        with pytest.raises(ValueError, match="non-empty"):
            await model.embed([])


# ---------------------------------------------------------------------------
# OpenAI wrapper tests
# ---------------------------------------------------------------------------


class TestOpenAIEmbeddingModel:
    """Unit tests for OpenAIEmbeddingModel."""

    def test_missing_key_raises(self) -> None:
        """Should raise ValueError when openai_api_key is empty."""
        from src.models.openai_emb import OpenAIEmbeddingModel

        settings = Settings(openai_api_key="")
        with pytest.raises(ValueError, match="openai_api_key"):
            OpenAIEmbeddingModel(settings)

    def test_dimension(self, test_settings: Settings) -> None:
        """Should return 3072."""
        from src.models.openai_emb import OpenAIEmbeddingModel

        model = OpenAIEmbeddingModel(test_settings)
        assert model.dimension() == 3072

    def test_name(self, test_settings: Settings) -> None:
        """Should return 'openai-text-embedding-3-large'."""
        from src.models.openai_emb import OpenAIEmbeddingModel

        model = OpenAIEmbeddingModel(test_settings)
        assert model.name() == "openai-text-embedding-3-large"


# ---------------------------------------------------------------------------
# Cohere wrapper tests
# ---------------------------------------------------------------------------


class TestCohereEmbeddingModel:
    """Unit tests for CohereEmbeddingModel."""

    def test_missing_key_raises(self) -> None:
        """Should raise ValueError when cohere_api_key is empty."""
        from src.models.cohere_emb import CohereEmbeddingModel

        settings = Settings(cohere_api_key="")
        with pytest.raises(ValueError, match="cohere_api_key"):
            CohereEmbeddingModel(settings)

    def test_dimension(self, test_settings: Settings) -> None:
        """Should return 1024."""
        from src.models.cohere_emb import CohereEmbeddingModel

        model = CohereEmbeddingModel(test_settings)
        assert model.dimension() == 1024

    def test_name(self, test_settings: Settings) -> None:
        """Should return 'cohere-embed-v3'."""
        from src.models.cohere_emb import CohereEmbeddingModel

        model = CohereEmbeddingModel(test_settings)
        assert model.name() == "cohere-embed-v3"


# ---------------------------------------------------------------------------
# BGE-M3 wrapper tests (no GPU required)
# ---------------------------------------------------------------------------


class TestBGEM3EmbeddingModel:
    """Unit tests for BGEM3EmbeddingModel."""

    def test_dimension(self, test_settings: Settings) -> None:
        """Should return 1024."""
        from src.models.bge_m3 import BGEM3EmbeddingModel

        model = BGEM3EmbeddingModel(test_settings)
        assert model.dimension() == 1024

    def test_name(self, test_settings: Settings) -> None:
        """Should return 'bge-m3'."""
        from src.models.bge_m3 import BGEM3EmbeddingModel

        model = BGEM3EmbeddingModel(test_settings)
        assert model.name() == "bge-m3"

    @pytest.mark.asyncio
    async def test_embed_empty_raises(self, test_settings: Settings) -> None:
        """embed([]) must raise ValueError."""
        from src.models.bge_m3 import BGEM3EmbeddingModel

        model = BGEM3EmbeddingModel(test_settings)
        with pytest.raises(ValueError, match="non-empty"):
            await model.embed([])


# ---------------------------------------------------------------------------
# E5-mistral wrapper tests (no GPU required)
# ---------------------------------------------------------------------------


class TestE5MistralEmbeddingModel:
    """Unit tests for E5MistralEmbeddingModel."""

    def test_dimension(self, test_settings: Settings) -> None:
        """Should return 4096."""
        from src.models.e5_mistral import E5MistralEmbeddingModel

        model = E5MistralEmbeddingModel(test_settings)
        assert model.dimension() == 4096

    def test_name(self, test_settings: Settings) -> None:
        """Should return 'e5-mistral-7b-instruct'."""
        from src.models.e5_mistral import E5MistralEmbeddingModel

        model = E5MistralEmbeddingModel(test_settings)
        assert model.name() == "e5-mistral-7b-instruct"

    @pytest.mark.asyncio
    async def test_embed_empty_raises(self, test_settings: Settings) -> None:
        """embed([]) must raise ValueError."""
        from src.models.e5_mistral import E5MistralEmbeddingModel

        model = E5MistralEmbeddingModel(test_settings)
        with pytest.raises(ValueError, match="non-empty"):
            await model.embed([])

    def test_query_prefix_applied(self, test_settings: Settings) -> None:
        """When is_query=True, _prepare_texts should prepend the prefix."""
        from src.models.e5_mistral import E5MistralEmbeddingModel

        model = E5MistralEmbeddingModel(test_settings, is_query=True)
        prepared = model._prepare_texts(["hello"])
        assert prepared[0].startswith("Instruct:")

    def test_no_prefix_for_documents(self, test_settings: Settings) -> None:
        """When is_query=False, _prepare_texts should not alter the text."""
        from src.models.e5_mistral import E5MistralEmbeddingModel

        model = E5MistralEmbeddingModel(test_settings, is_query=False)
        prepared = model._prepare_texts(["hello"])
        assert prepared == ["hello"]


# ---------------------------------------------------------------------------
# Benchmark runner integration test (with fake model)
# ---------------------------------------------------------------------------


class TestBenchmarkRunnerIntegration:
    """Integration tests for the benchmark runner using FakeEmbeddingModel."""

    @pytest.mark.asyncio
    async def test_run_benchmark_returns_results(
        self, fake_model: EmbeddingModel, tiny_dataset
    ) -> None:
        """run_benchmark should return BenchmarkResults with correct shape."""
        from src.benchmark.runner import BenchmarkResults, run_benchmark

        results = await run_benchmark([fake_model], tiny_dataset)
        assert isinstance(results, BenchmarkResults)
        assert len(results.model_results) == 1
        assert results.model_results[0].model_name == "fake-model"

    @pytest.mark.asyncio
    async def test_metrics_in_valid_range(
        self, fake_model: EmbeddingModel, tiny_dataset
    ) -> None:
        """All retrieval metrics should be in [0.0, 1.0]."""
        from src.benchmark.runner import run_benchmark

        results = await run_benchmark([fake_model], tiny_dataset)
        r = results.model_results[0].retrieval
        assert 0.0 <= r.ndcg_at_10 <= 1.0
        assert 0.0 <= r.mrr <= 1.0
        assert 0.0 <= r.recall_at_10 <= 1.0

    @pytest.mark.asyncio
    async def test_latency_positive(
        self, fake_model: EmbeddingModel, tiny_dataset
    ) -> None:
        """Latency values should be positive."""
        from src.benchmark.runner import run_benchmark

        results = await run_benchmark([fake_model], tiny_dataset)
        lat = results.model_results[0].latency
        assert lat.p50 > 0
        assert lat.p95 > 0
        assert lat.mean > 0

    @pytest.mark.asyncio
    async def test_empty_models_raises(self, tiny_dataset) -> None:
        """run_benchmark with empty models list should raise ValueError."""
        from src.benchmark.runner import run_benchmark

        with pytest.raises(ValueError, match="At least one model"):
            await run_benchmark([], tiny_dataset)


# ---------------------------------------------------------------------------
# Dataset loader tests
# ---------------------------------------------------------------------------


class TestDatasetLoader:
    """Tests for the dataset loading module."""

    def test_load_valid_file(self, sample_dataset_path: Path) -> None:
        """Should load a valid JSON dataset without errors."""
        from src.benchmark.dataset import load_dataset

        dataset = load_dataset(sample_dataset_path)
        assert dataset.num_queries == 1
        assert dataset.num_documents == 2

    def test_load_missing_file_raises(self) -> None:
        """Should raise FileNotFoundError for a non-existent path."""
        from src.benchmark.dataset import load_dataset

        with pytest.raises(FileNotFoundError):
            load_dataset("/nonexistent/path.json")

    def test_load_invalid_json_raises(self, tmp_path: Path) -> None:
        """Should raise ValueError for invalid JSON structure."""
        from src.benchmark.dataset import load_dataset

        bad_file = tmp_path / "bad.json"
        bad_file.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="non-empty JSON array"):
            load_dataset(bad_file)

    def test_missing_relevant_doc_raises(self, tmp_path: Path) -> None:
        """Should raise ValueError when relevant_doc_ids reference missing docs."""
        import json

        from src.benchmark.dataset import load_dataset

        data = [
            {
                "query": "test",
                "relevant_doc_ids": ["missing_id"],
                "documents": [{"id": "d1", "text": "text"}],
            }
        ]
        bad_file = tmp_path / "bad_refs.json"
        bad_file.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="not found in documents"):
            load_dataset(bad_file)
