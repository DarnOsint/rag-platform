"""Text chunking strategies for splitting documents into smaller pieces."""

from __future__ import annotations

import re
import uuid
from typing import Any

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """A chunk of text derived from a document."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    text: str
    index: int = 0
    doc_id: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunker:
    """Splits text into chunks using various strategies."""

    def fixed_size(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 0,
        doc_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """Split text into fixed-size character chunks with optional overlap.

        Args:
            text: The text to chunk.
            chunk_size: Maximum characters per chunk.
            overlap: Number of overlapping characters between consecutive chunks.
            doc_id: Parent document ID.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and < chunk_size.")

        chunks: list[Chunk] = []
        step = chunk_size - overlap
        idx = 0

        for start in range(0, len(text), step):
            segment = text[start : start + chunk_size].strip()
            if segment:
                chunks.append(
                    Chunk(
                        text=segment,
                        index=idx,
                        doc_id=doc_id,
                        metadata=metadata or {},
                    )
                )
                idx += 1

        return chunks

    def by_sentence(
        self,
        text: str,
        doc_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """Split text into chunks by sentence boundaries.

        Uses regex to detect sentence-ending punctuation followed by whitespace.

        Args:
            text: The text to chunk.
            doc_id: Parent document ID.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects, one per sentence.
        """
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        chunks: list[Chunk] = []

        for idx, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if sentence:
                chunks.append(
                    Chunk(
                        text=sentence,
                        index=idx,
                        doc_id=doc_id,
                        metadata=metadata or {},
                    )
                )

        return chunks

    def by_paragraph(
        self,
        text: str,
        doc_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """Split text into chunks by paragraph (double newline).

        Args:
            text: The text to chunk.
            doc_id: Parent document ID.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects, one per paragraph.
        """
        paragraphs = re.split(r"\n\s*\n", text.strip())
        chunks: list[Chunk] = []

        for idx, para in enumerate(paragraphs):
            para = para.strip()
            if para:
                chunks.append(
                    Chunk(
                        text=para,
                        index=idx,
                        doc_id=doc_id,
                        metadata=metadata or {},
                    )
                )

        return chunks

    def with_overlap(
        self,
        text: str,
        chunk_size: int = 500,
        overlap: int = 100,
        doc_id: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """Convenience method for fixed-size chunking with overlap.

        Args:
            text: The text to chunk.
            chunk_size: Maximum characters per chunk.
            overlap: Number of overlapping characters.
            doc_id: Parent document ID.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects.
        """
        return self.fixed_size(
            text,
            chunk_size=chunk_size,
            overlap=overlap,
            doc_id=doc_id,
            metadata=metadata,
        )
