"""Dataset loading and validation for benchmark runs.

Reads query-document pairs from JSON files and returns immutable dataclass
instances ready for consumption by the benchmark runner.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Document:
    """A single document in the retrieval corpus.

    Attributes:
        id: Unique document identifier.
        text: Document content.
    """

    id: str
    text: str


@dataclass(frozen=True)
class QuerySample:
    """A single benchmark query with its ground-truth relevant documents.

    Attributes:
        query: The search query text.
        relevant_doc_ids: Frozenset of IDs that are relevant to this query.
        documents: Tuple of candidate documents to search through.
    """

    query: str
    relevant_doc_ids: frozenset[str]
    documents: tuple[Document, ...]


@dataclass(frozen=True)
class BenchmarkDataset:
    """Complete benchmark dataset -- immutable after construction.

    Attributes:
        samples: Tuple of query samples.
        name: Human-readable dataset name derived from the source file.
    """

    samples: tuple[QuerySample, ...]
    name: str

    @property
    def num_queries(self) -> int:
        """Return the total number of queries.

        Returns:
            int: Query count.

        Complexity:
            O(1).
        """
        return len(self.samples)

    @property
    def num_documents(self) -> int:
        """Return the total number of unique documents across all queries.

        Returns:
            int: Unique document count.

        Complexity:
            O(Q * D) where Q = queries, D = docs per query.
        """
        seen: set[str] = set()
        for sample in self.samples:
            for doc in sample.documents:
                seen.add(doc.id)
        return len(seen)


def load_dataset(path: str | Path) -> BenchmarkDataset:
    """Load a benchmark dataset from a JSON file.

    The JSON file must be a list of objects, each with keys ``query``,
    ``relevant_doc_ids`` (list of strings), and ``documents`` (list of
    ``{id, text}`` objects).

    Args:
        path: Filesystem path to the JSON dataset file.

    Returns:
        BenchmarkDataset: Validated, immutable dataset.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the JSON structure is invalid or contains duplicates.

    Complexity:
        O(n * d) where n = number of queries, d = documents per query.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError("Dataset must be a non-empty JSON array")

    samples: list[QuerySample] = []
    for idx, entry in enumerate(raw):
        sample = _parse_sample(entry, idx)
        samples.append(sample)

    dataset = BenchmarkDataset(
        samples=tuple(samples),
        name=file_path.stem,
    )
    logger.info(
        "Loaded dataset '%s': %d queries, %d unique documents",
        dataset.name,
        dataset.num_queries,
        dataset.num_documents,
    )
    return dataset


def _parse_sample(entry: dict, idx: int) -> QuerySample:
    """Parse and validate a single query sample from raw JSON.

    Args:
        entry: Dictionary with ``query``, ``relevant_doc_ids``, ``documents``.
        idx: Zero-based index for error messages.

    Returns:
        QuerySample: Validated, frozen query sample.

    Raises:
        ValueError: On missing or malformed fields.

    Complexity:
        O(d) where d = number of documents in this sample.
    """
    if "query" not in entry:
        raise ValueError(f"Sample {idx}: missing 'query' field")
    if "relevant_doc_ids" not in entry:
        raise ValueError(f"Sample {idx}: missing 'relevant_doc_ids' field")
    if "documents" not in entry:
        raise ValueError(f"Sample {idx}: missing 'documents' field")

    documents = tuple(
        Document(id=doc["id"], text=doc["text"])
        for doc in entry["documents"]
    )

    doc_ids_in_corpus = {doc.id for doc in documents}
    relevant_ids = frozenset(entry["relevant_doc_ids"])
    missing = relevant_ids - doc_ids_in_corpus
    if missing:
        raise ValueError(
            f"Sample {idx}: relevant_doc_ids {missing} not found in documents"
        )

    return QuerySample(
        query=entry["query"],
        relevant_doc_ids=relevant_ids,
        documents=documents,
    )
