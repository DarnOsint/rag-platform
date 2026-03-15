"""Document ingestion module for loading and extracting text from various sources."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """Represents an ingested document with metadata."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class DocumentIngester:
    """Ingests text and files into Document objects for downstream processing."""

    SUPPORTED_EXTENSIONS = {".txt", ".md", ".json", ".csv", ".log", ".rst"}

    def __init__(self) -> None:
        self._documents: list[Document] = []

    @property
    def documents(self) -> list[Document]:
        """Return all ingested documents."""
        return list(self._documents)

    def ingest_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        doc_id: str | None = None,
    ) -> Document:
        """Ingest raw text into a Document.

        Args:
            text: The text content to ingest.
            metadata: Optional metadata dictionary.
            doc_id: Optional custom document ID.

        Returns:
            The created Document.
        """
        if not text or not text.strip():
            raise ValueError("Cannot ingest empty text.")

        doc = Document(
            id=doc_id or uuid.uuid4().hex,
            text=text.strip(),
            metadata=metadata or {},
        )
        self._documents.append(doc)
        return doc

    def ingest_file(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
        encoding: str = "utf-8",
    ) -> Document:
        """Ingest a file by extracting its text content.

        Args:
            file_path: Path to the file to ingest.
            metadata: Optional metadata dictionary.
            encoding: File encoding (default utf-8).

        Returns:
            The created Document.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file extension is not supported.
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension '{path.suffix}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        text = self._extract_text(path, encoding)
        file_metadata = {
            "source": str(path.resolve()),
            "filename": path.name,
            "extension": path.suffix.lower(),
        }
        if metadata:
            file_metadata.update(metadata)

        return self.ingest_text(text, metadata=file_metadata)

    def _extract_text(self, path: Path, encoding: str = "utf-8") -> str:
        """Extract text content from a file based on its type.

        Args:
            path: Path to the file.
            encoding: File encoding.

        Returns:
            Extracted text content.
        """
        raw = path.read_text(encoding=encoding)

        if path.suffix.lower() == ".json":
            try:
                data = json.loads(raw)
                return json.dumps(data, indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                return raw

        return raw

    def clear(self) -> None:
        """Remove all ingested documents."""
        self._documents.clear()
