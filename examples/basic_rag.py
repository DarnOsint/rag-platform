"""Basic RAG example — ingest text, search, and retrieve with citations."""

from rag_platform.chunker import Chunker
from rag_platform.citations import CitationManager
from rag_platform.embeddings import EmbeddingProvider
from rag_platform.ingest import DocumentIngester
from rag_platform.retriever import Retriever
from rag_platform.vectorstore import SimpleVectorStore


def main() -> None:
    # 1. Ingest documents
    ingester = DocumentIngester()
    docs = [
        ingester.ingest_text(
            "Retrieval Augmented Generation (RAG) is a technique that combines "
            "information retrieval with text generation. It retrieves relevant "
            "documents from a knowledge base and uses them as context for an LLM.",
            metadata={"source": "rag_overview.md"},
        ),
        ingester.ingest_text(
            "Vector databases store high-dimensional vectors and support efficient "
            "nearest-neighbor search. They are a core component of RAG systems, "
            "enabling fast similarity lookups over large document collections.",
            metadata={"source": "vector_db.md"},
        ),
        ingester.ingest_text(
            "Text chunking splits long documents into smaller, overlapping segments. "
            "This improves retrieval quality because each chunk can be independently "
            "matched against a user query.",
            metadata={"source": "chunking_guide.md"},
        ),
    ]

    # 2. Chunk documents
    chunker = Chunker()
    all_chunks = []
    for doc in docs:
        chunks = chunker.by_sentence(doc.text, doc_id=doc.id, metadata=doc.metadata)
        all_chunks.extend(chunks)

    # 3. Generate embeddings
    provider = EmbeddingProvider(dimension=128)
    texts = [c.text for c in all_chunks]
    embeddings = provider.embed_batch(texts)

    # 4. Store in vector store
    store = SimpleVectorStore()
    for chunk, embedding in zip(all_chunks, embeddings):
        store.add(id=chunk.id, text=chunk.text, embedding=embedding, metadata=chunk.metadata)

    print(f"Stored {store.size} chunks in vector store.\n")

    # 5. Retrieve
    retriever = Retriever(vectorstore=store, embedding_provider=provider)
    query = "How does RAG use retrieval?"
    results = retriever.retrieve(query, top_k=3)

    print(f"Query: {query}")
    print("-" * 50)
    for r in results:
        print(f"  [{r.score:.3f}] {r.text[:100]}...")

    # 6. Generate citations
    cm = CitationManager()
    print("\n" + cm.generate_citations(results))


if __name__ == "__main__":
    main()
