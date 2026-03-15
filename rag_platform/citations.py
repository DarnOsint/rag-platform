"""Citation tracking and generation for retrieved passages."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from rag_platform.vectorstore import SearchResult


class Citation(BaseModel):
    """A citation linking a retrieved passage back to its source."""

    citation_id: int
    text: str
    source: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)

    def format(self) -> str:
        """Return a formatted citation string."""
        return f"[{self.citation_id}] (score={self.score:.3f}) {self.source}"


class CitationManager:
    """Tracks sources and generates citations for retrieved passages."""

    def __init__(self) -> None:
        self._citations: list[Citation] = []
        self._counter: int = 0

    @property
    def citations(self) -> list[Citation]:
        """Return all tracked citations."""
        return list(self._citations)

    def track(self, result: SearchResult) -> Citation:
        """Track a search result and create a citation.

        Args:
            result: A SearchResult from the vector store.

        Returns:
            The created Citation.
        """
        self._counter += 1
        source = result.metadata.get("source", result.metadata.get("filename", "unknown"))

        citation = Citation(
            citation_id=self._counter,
            text=result.text,
            source=str(source),
            score=result.score,
            metadata=result.metadata,
        )
        self._citations.append(citation)
        return citation

    def track_results(self, results: list[SearchResult]) -> list[Citation]:
        """Track multiple search results.

        Args:
            results: List of SearchResult objects.

        Returns:
            List of created Citation objects.
        """
        return [self.track(r) for r in results]

    def generate_citations(self, results: list[SearchResult]) -> str:
        """Generate a formatted citations block for a list of results.

        Args:
            results: List of SearchResult objects.

        Returns:
            A multi-line string with formatted citations.
        """
        citations = self.track_results(results)
        lines = ["Sources:"]
        for c in citations:
            lines.append(f"  {c.format()}")
        return "\n".join(lines)

    def get_citation(self, citation_id: int) -> Citation | None:
        """Look up a citation by its ID.

        Args:
            citation_id: The citation number.

        Returns:
            The Citation or None if not found.
        """
        for c in self._citations:
            if c.citation_id == citation_id:
                return c
        return None

    def clear(self) -> None:
        """Remove all tracked citations."""
        self._citations.clear()
        self._counter = 0
