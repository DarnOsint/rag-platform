"""End-to-end RAG pipeline: ingest -> chunk -> embed -> store -> retrieve."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_platform.chunker import Chunker
from rag_platform.citations import CitationManager
from rag_platform.embeddings import EmbeddingProvider
from rag_platform.ingest import DocumentIngester
from rag_platform.retriever import Retriever
from rag_platform.vectorstore import SearchResult, SimpleVectorStore


class RAGPipeline:
    """A complete Retrieval Augmented Generation pipeline.

    Wires together ingestion, chunking, embedding, storage, and retrieval
    into a single easy-to-use interface.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        embedding_dimension: int = 256,
        chunk_strategy: str = "fixed",
    ) -> None:
        """Initialize the RAG pipeline.

        Args:
            chunk_size: Characters per chunk for fixed-size chunking.
            chunk_overlap: Overlap between consecutive chunks.
            embedding_dimension: Dimension of embedding vectors.
            chunk_strategy: Chunking strategy — 'fixed', 'sentence', or 'paragraph'.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunk_strategy = chunk_strategy

        self.ingester = DocumentIngester()
        self.chunker = Chunker()
        self.embedding_provider = EmbeddingProvider(dimension=embedding_dimension)
        self.vectorstore = SimpleVectorStore()
        self.retriever = Retriever(
            vectorstore=self.vectorstore,
            embedding_provider=self.embedding_provider,
        )
        self.citation_manager = CitationManager()

    def ingest_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Ingest text, chunk it, embed chunks, and store vectors.

        Args:
            text: The text to ingest.
            metadata: Optional metadata to associate with the document.

        Returns:
            Number of chunks stored.
        """
        doc = self.ingester.ingest_text(text, metadata=metadata)
        return self._process_document(doc.text, doc.id, doc.metadata)

    def ingest_file(
        self,
        file_path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Ingest a file, chunk it, embed chunks, and store vectors.

        Args:
            file_path: Path to the file to ingest.
            metadata: Optional metadata.

        Returns:
            Number of chunks stored.
        """
        doc = self.ingester.ingest_file(file_path, metadata=metadata)
        return self._process_document(doc.text, doc.id, doc.metadata)

    def _process_document(
        self,
        text: str,
        doc_id: str,
        metadata: dict[str, Any],
    ) -> int:
        """Chunk, embed, and store a document's text.

        Args:
            text: Document text.
            doc_id: Document ID.
            metadata: Document metadata.

        Returns:
            Number of chunks stored.
        """
        # Chunk
        if self.chunk_strategy == "sentence":
            chunks = self.chunker.by_sentence(text, doc_id=doc_id, metadata=metadata)
        elif self.chunk_strategy == "paragraph":
            chunks = self.chunker.by_paragraph(text, doc_id=doc_id, metadata=metadata)
        else:
            chunks = self.chunker.fixed_size(
                text,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
                doc_id=doc_id,
                metadata=metadata,
            )

        if not chunks:
            return 0

        # Embed
        texts = [c.text for c in chunks]
        embeddings = self.embedding_provider.embed_batch(texts)

        # Store
        for chunk, embedding in zip(chunks, embeddings):
            chunk_meta = {**metadata, "doc_id": doc_id, "chunk_index": chunk.index}
            self.vectorstore.add(
                id=chunk.id,
                text=chunk.text,
                embedding=embedding,
                metadata=chunk_meta,
            )

        return len(chunks)

    def query(
        self,
        query: str,
        top_k: int = 5,
        hybrid: bool = False,
        keyword_weight: float = 0.3,
        rerank: bool = False,
    ) -> list[SearchResult]:
        """Query the pipeline and retrieve relevant chunks.

        Args:
            query: The search query.
            top_k: Number of results to return.
            hybrid: Whether to use hybrid search.
            keyword_weight: Weight for keyword matching in hybrid mode.
            rerank: Whether to rerank results.

        Returns:
            List of SearchResult objects.
        """
        if hybrid:
            results = self.retriever.hybrid_search(
                query, top_k=top_k, keyword_weight=keyword_weight
            )
        else:
            results = self.retriever.retrieve(query, top_k=top_k)

        if rerank:
            results = self.retriever.rerank(query, results, top_k=top_k)

        return results

    def query_with_citations(
        self,
        query: str,
        top_k: int = 5,
        hybrid: bool = False,
    ) -> tuple[list[SearchResult], str]:
        """Query and return results with formatted citations.

        Args:
            query: The search query.
            top_k: Number of results to return.
            hybrid: Whether to use hybrid search.

        Returns:
            Tuple of (results, citations_string).
        """
        results = self.query(query, top_k=top_k, hybrid=hybrid)
        citations = self.citation_manager.generate_citations(results)
        return results, citations

    def persist(self, file_path: str | Path) -> None:
        """Save the vector store to disk.

        Args:
            file_path: Path to the JSON file.
        """
        self.vectorstore.persist(file_path)

    def load(self, file_path: str | Path) -> None:
        """Load a vector store from disk.

        Args:
            file_path: Path to the JSON file.
        """
        self.vectorstore.load(file_path)
