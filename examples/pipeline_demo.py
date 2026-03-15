"""Pipeline demo — use RAGPipeline for end-to-end ingestion and querying."""

from rag_platform.pipeline import RAGPipeline


def main() -> None:
    # Initialize pipeline with sentence-based chunking
    pipeline = RAGPipeline(chunk_strategy="sentence", embedding_dimension=128)

    # Ingest several documents
    documents = [
        (
            "Machine learning models learn patterns from data. Supervised learning "
            "uses labeled examples. Unsupervised learning finds hidden structure "
            "without labels.",
            {"source": "ml_basics.md"},
        ),
        (
            "Neural networks are composed of layers of interconnected nodes. "
            "Deep learning uses many layers to learn hierarchical representations. "
            "Transformers use self-attention mechanisms for sequence processing.",
            {"source": "deep_learning.md"},
        ),
        (
            "Retrieval Augmented Generation grounds LLM responses in factual data. "
            "It reduces hallucination by providing relevant context from a knowledge base. "
            "RAG pipelines typically involve document ingestion, chunking, embedding, "
            "and vector search.",
            {"source": "rag_explained.md"},
        ),
        (
            "Prompt engineering is the practice of designing effective prompts for LLMs. "
            "Techniques include few-shot examples, chain-of-thought reasoning, and "
            "system prompts that set the model's behavior.",
            {"source": "prompt_engineering.md"},
        ),
    ]

    total_chunks = 0
    for text, meta in documents:
        n = pipeline.ingest_text(text, metadata=meta)
        total_chunks += n
        print(f"Ingested '{meta['source']}' -> {n} chunks")

    print(f"\nTotal chunks in store: {total_chunks}")
    print(f"Vector store size: {pipeline.vectorstore.size}\n")

    # Run queries
    queries = [
        "What is retrieval augmented generation?",
        "How do neural networks work?",
        "What is prompt engineering?",
    ]

    for query in queries:
        print(f"Query: {query}")
        print("-" * 60)

        # Standard retrieval
        results = pipeline.query(query, top_k=3)
        for r in results:
            print(f"  [{r.score:.3f}] {r.text[:80]}...")

        # With citations
        _, citations = pipeline.query_with_citations(query, top_k=2)
        print(f"\n{citations}\n")

    # Persist the store
    store_path = "/tmp/rag_demo_store.json"
    pipeline.persist(store_path)
    print(f"Vector store saved to {store_path}")


if __name__ == "__main__":
    main()
