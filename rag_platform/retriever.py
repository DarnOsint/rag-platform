"""Retrieval module with hybrid search and reranking capabilities."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from rag_platform.embeddings import EmbeddingProvider
from rag_platform.vectorstore import SearchResult, SimpleVectorStore


class Retriever:
    """Retrieves relevant documents from a vector store.

    Supports pure vector search, keyword-boosted hybrid search, and reranking.
    """

    def __init__(
        self,
        vectorstore: SimpleVectorStore,
        embedding_provider: EmbeddingProvider,
    ) -> None:
        """Initialize the retriever.

        Args:
            vectorstore: The vector store to search.
            embedding_provider: The provider used to embed queries.
        """
        self.vectorstore = vectorstore
        self.embedding_provider = embedding_provider

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Retrieve the most relevant results for a query using vector similarity.

        Args:
            query: The search query.
            top_k: Maximum number of results.
            min_score: Minimum similarity score threshold.

        Returns:
            List of SearchResult objects sorted by score.
        """
        query_embedding = self.embedding_provider.embed_text(query)
        return self.vectorstore.search(
            query_embedding=query_embedding,
            top_k=top_k,
            min_score=min_score,
        )

    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        keyword_weight: float = 0.3,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """Combine vector similarity with keyword matching for improved retrieval.

        The final score is a weighted combination:
            score = (1 - keyword_weight) * vector_score + keyword_weight * keyword_score

        Args:
            query: The search query.
            top_k: Maximum number of results.
            keyword_weight: Weight for the keyword component (0.0 to 1.0).
            min_score: Minimum final score threshold.

        Returns:
            List of SearchResult objects sorted by combined score.
        """
        # Vector search — retrieve more candidates for reranking
        candidates = self.retrieve(query, top_k=top_k * 3, min_score=0.0)

        if not candidates:
            return []

        query_tokens = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))

        scored: list[SearchResult] = []
        for result in candidates:
            doc_tokens = re.findall(r"[a-zA-Z0-9]+", result.text.lower())
            if not doc_tokens:
                keyword_score = 0.0
            else:
                doc_counter = Counter(doc_tokens)
                matches = sum(doc_counter[t] for t in query_tokens)
                keyword_score = min(matches / len(doc_tokens), 1.0)

            combined = (1 - keyword_weight) * result.score + keyword_weight * keyword_score

            if combined >= min_score:
                scored.append(
                    SearchResult(
                        id=result.id,
                        text=result.text,
                        score=round(combined, 6),
                        metadata=result.metadata,
                    )
                )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Rerank results by computing a simple relevance boost.

        Boosts results where query terms appear in the text, favoring exact
        phrase matches and term density.

        Args:
            query: The original query.
            results: Candidate results to rerank.
            top_k: Optional limit on returned results.

        Returns:
            Reranked list of SearchResult objects.
        """
        query_lower = query.lower()
        query_tokens = set(re.findall(r"[a-zA-Z0-9]+", query_lower))

        reranked: list[SearchResult] = []
        for result in results:
            text_lower = result.text.lower()
            boost = 0.0

            # Exact phrase match bonus
            if query_lower in text_lower:
                boost += 0.15

            # Term coverage bonus
            doc_tokens = set(re.findall(r"[a-zA-Z0-9]+", text_lower))
            if query_tokens:
                coverage = len(query_tokens & doc_tokens) / len(query_tokens)
                boost += 0.1 * coverage

            new_score = min(result.score + boost, 1.0)
            reranked.append(
                SearchResult(
                    id=result.id,
                    text=result.text,
                    score=round(new_score, 6),
                    metadata=result.metadata,
                )
            )

        reranked.sort(key=lambda r: r.score, reverse=True)
        if top_k is not None:
            reranked = reranked[:top_k]
        return reranked
