"""RAG Platform — A production-ready Retrieval Augmented Generation platform for AI agents."""

__version__ = "0.1.0"

from rag_platform.pipeline import RAGPipeline
from rag_platform.ingest import DocumentIngester
from rag_platform.chunker import Chunker
from rag_platform.embeddings import EmbeddingProvider
from rag_platform.vectorstore import SimpleVectorStore
from rag_platform.retriever import Retriever
from rag_platform.citations import CitationManager

__all__ = [
    "RAGPipeline",
    "DocumentIngester",
    "Chunker",
    "EmbeddingProvider",
    "SimpleVectorStore",
    "Retriever",
    "CitationManager",
]
