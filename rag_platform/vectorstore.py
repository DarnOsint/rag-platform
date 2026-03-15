"""In-memory vector store with cosine similarity search and JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """A single search result from the vector store."""

    id: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorRecord(BaseModel):
    """Internal record stored in the vector store."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = Field(default_factory=dict)


class SimpleVectorStore:
    """A lightweight in-memory vector store with cosine similarity search.

    Supports persistence to and from JSON files.
    """

    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}

    @property
    def size(self) -> int:
        """Return the number of records in the store."""
        return len(self._records)

    def add(
        self,
        id: str,
        text: str,
        embedding: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Add a vector record to the store.

        Args:
            id: Unique identifier for the record.
            text: The original text.
            embedding: The embedding vector.
            metadata: Optional metadata.
        """
        self._records[id] = VectorRecord(
            id=id,
            text=text,
            embedding=embedding,
            metadata=metadata or {},
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Search for the most similar vectors using cosine similarity.

        Args:
            query_embedding: The query vector.
            top_k: Maximum number of results to return.
            min_score: Minimum similarity score threshold.

        Returns:
            List of SearchResult objects sorted by descending score.
        """
        if not self._records:
            return []

        query_vec = np.array(query_embedding, dtype=np.float64)
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return []

        scored: list[tuple[str, float]] = []
        for record in self._records.values():
            rec_vec = np.array(record.embedding, dtype=np.float64)
            rec_norm = np.linalg.norm(rec_vec)
            if rec_norm == 0:
                continue
            similarity = float(np.dot(query_vec, rec_vec) / (query_norm * rec_norm))
            if similarity >= min_score:
                scored.append((record.id, similarity))

        scored.sort(key=lambda x: x[1], reverse=True)

        results: list[SearchResult] = []
        for record_id, score in scored[:top_k]:
            record = self._records[record_id]
            results.append(
                SearchResult(
                    id=record.id,
                    text=record.text,
                    score=score,
                    metadata=record.metadata,
                )
            )

        return results

    def delete(self, id: str) -> bool:
        """Delete a record by ID.

        Args:
            id: The record ID to delete.

        Returns:
            True if the record was deleted, False if it was not found.
        """
        if id in self._records:
            del self._records[id]
            return True
        return False

    def get(self, id: str) -> VectorRecord | None:
        """Retrieve a record by ID.

        Args:
            id: The record ID.

        Returns:
            The VectorRecord or None if not found.
        """
        return self._records.get(id)

    def persist(self, file_path: str | Path) -> None:
        """Save the vector store to a JSON file.

        Args:
            file_path: Path to the output JSON file.
        """
        path = Path(file_path)
        data = {
            rid: record.model_dump() for rid, record in self._records.items()
        }
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    def load(self, file_path: str | Path) -> None:
        """Load records from a JSON file.

        Args:
            file_path: Path to the JSON file.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Vector store file not found: {path}")

        data = json.loads(path.read_text())
        self._records.clear()
        for rid, record_data in data.items():
            self._records[rid] = VectorRecord(**record_data)

    def clear(self) -> None:
        """Remove all records from the store."""
        self._records.clear()
