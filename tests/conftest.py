"""Shared fixtures for the test suite."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from src.benchmark.dataset import BenchmarkDataset, Document, QuerySample
from src.config import Settings
from src.models.base import EmbeddingModel, EmbeddingResult


# ---------------------------------------------------------------------------
# Settings fixture (no real API keys)
# ---------------------------------------------------------------------------


@pytest.fixture()
def test_settings() -> Settings:
    """Return a Settings instance with dummy API keys.

    Returns:
        Settings: Configuration suitable for unit tests.
    """
    return Settings(
        openai_api_key="sk-test-dummy-key",
        google_api_key="test-google-key",
        cohere_api_key="test-cohere-key",
        batch_size=8,
        max_retries=0,
        retry_base_delay=0.1,
        request_timeout=5.0,
    )


# ---------------------------------------------------------------------------
# Fake embedding model for runner / metric tests
# ---------------------------------------------------------------------------


class FakeEmbeddingModel(EmbeddingModel):
    """Deterministic model that returns normalised vectors for testing.

    Each text is mapped to a unique unit vector based on its hash so that
    results are reproducible across runs.
    """

    _DIM = 8

    async def embed(self, texts: list[str]) -> EmbeddingResult:
        """Produce deterministic 8-d vectors.

        Args:
            texts: Input texts.

        Returns:
            EmbeddingResult with 8-d normalised vectors.

        Complexity:
            O(n * d) where d = 8.
        """
        if not texts:
            raise ValueError("texts must be a non-empty list")

        vectors: list[list[float]] = []
        for text in texts:
            raw = [(hash(text + str(i)) % 1000) / 1000.0 for i in range(self._DIM)]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vectors.append([x / norm for x in raw])

        return EmbeddingResult(
            embeddings=vectors,
            token_count=len(texts) * 10,
            model_name=self.name(),
        )

    def dimension(self) -> int:
        """Return 8.

        Returns:
            int: 8.

        Complexity:
            O(1).
        """
        return self._DIM

    def name(self) -> str:
        """Return ``'fake-model'``.

        Returns:
            str: ``'fake-model'``.

        Complexity:
            O(1).
        """
        return "fake-model"


@pytest.fixture()
def fake_model() -> FakeEmbeddingModel:
    """Return a FakeEmbeddingModel instance.

    Returns:
        FakeEmbeddingModel: Deterministic test model.
    """
    return FakeEmbeddingModel()


# ---------------------------------------------------------------------------
# Minimal dataset fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def tiny_dataset() -> BenchmarkDataset:
    """Return a 2-query dataset for fast runner tests.

    Returns:
        BenchmarkDataset: Small dataset with known relevance judgements.
    """
    return BenchmarkDataset(
        name="tiny-test",
        samples=(
            QuerySample(
                query="What is RAG?",
                relevant_doc_ids=frozenset({"d1"}),
                documents=(
                    Document(id="d1", text="RAG combines retrieval with generation."),
                    Document(id="d2", text="Unrelated content about cooking."),
                    Document(id="d3", text="More unrelated content about sports."),
                ),
            ),
            QuerySample(
                query="How do embeddings work?",
                relevant_doc_ids=frozenset({"d4", "d5"}),
                documents=(
                    Document(id="d4", text="Embeddings map text to vectors."),
                    Document(id="d5", text="Dense vectors enable similarity search."),
                    Document(id="d6", text="Cooking recipes for pasta dishes."),
                ),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Sample dataset file fixture
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_dataset_path(tmp_path: Path) -> Path:
    """Write a minimal valid dataset JSON and return its path.

    Args:
        tmp_path: Pytest-provided temporary directory.

    Returns:
        Path: Path to the written JSON file.
    """
    data: list[dict[str, Any]] = [
        {
            "query": "test query",
            "relevant_doc_ids": ["d1"],
            "documents": [
                {"id": "d1", "text": "relevant document"},
                {"id": "d2", "text": "irrelevant document"},
            ],
        }
    ]
    path = tmp_path / "test_dataset.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
