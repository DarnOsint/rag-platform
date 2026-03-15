## 💖 Support This Project — Donations Keep It Free!

Built for the developer and AI agent community. If this saved you hours of work, please consider donating:

- **Bitcoin (BTC):** `bc1pzwa89e05x3ym25729tdduc0t77ktpe2xf24mwlw6ryamx3dz6v9q478eul`
- **Solana (SOL):** `DScse4Skd1JpW3sc7RrdMeJdZVkUpXw6X98B28Uv9Gmp`

Every contribution keeps this project free and actively maintained. Thank you! 🙏

---

# RAG Platform

A production-ready **Retrieval Augmented Generation (RAG)** platform for AI agents. Ingest documents, chunk text intelligently, generate embeddings, store vectors, and retrieve the most relevant context for your LLM — all in a single, lightweight Python library.

Built for developers who need reliable **document ingestion**, **vector search**, **chunking**, **embeddings**, and **retrieval augmented generation** pipelines without heavy infrastructure dependencies.

## Features

- **Document Ingestion** — Load text from strings, files (.txt, .md, .json), with metadata tracking
- **Flexible Chunking** — Fixed-size, sentence-based, paragraph-based, and overlapping chunk strategies
- **Embedding Generation** — Pluggable embedding providers with a built-in TF-IDF fallback (no API keys required)
- **Vector Store** — In-memory vector store with cosine similarity search and JSON persistence
- **Hybrid Retrieval** — Combine vector similarity with keyword matching; optional reranking
- **Citation Tracking** — Automatically track document sources and generate citations for retrieved passages
- **End-to-End Pipeline** — Single `RAGPipeline` class that wires ingest → chunk → embed → store → retrieve
- **Zero External Services** — Runs entirely locally with no databases or APIs required
- **Pydantic Models** — Strongly typed data models for documents, chunks, and search results

## Installation

```bash
pip install -r requirements.txt
```

Or install the package in development mode:

```bash
pip install -e .
```

See [INSTALL.md](INSTALL.md) for detailed installation instructions.

## Quick Start

```python
from rag_platform.pipeline import RAGPipeline

pipeline = RAGPipeline()

# Ingest a document
pipeline.ingest_text(
    "Retrieval Augmented Generation combines search with LLM generation. "
    "It retrieves relevant documents and uses them as context for answers.",
    metadata={"source": "intro.md"}
)

# Query
results = pipeline.query("What is RAG?", top_k=3)
for result in results:
    print(f"[{result.score:.3f}] {result.text}")
```

See the [examples/](examples/) directory for more usage patterns.

## Usage

### Ingesting Documents

```python
from rag_platform.ingest import DocumentIngester

ingester = DocumentIngester()
doc = ingester.ingest_text("Your document content here", metadata={"source": "manual"})
doc = ingester.ingest_file("path/to/document.txt")
```

### Chunking Text

```python
from rag_platform.chunker import Chunker

chunker = Chunker()
chunks = chunker.fixed_size("Long text content...", chunk_size=500, overlap=50)
chunks = chunker.by_sentence("Multiple sentences. Split here. And here.")
chunks = chunker.by_paragraph("Paragraph one.\n\nParagraph two.")
```

### Searching

```python
from rag_platform.retriever import Retriever

retriever = Retriever(vectorstore=store, embedding_provider=provider)
results = retriever.retrieve("search query", top_k=5)
results = retriever.hybrid_search("search query", top_k=5, keyword_weight=0.3)
```

## Project Structure

```
rag-platform/
├── rag_platform/
│   ├── __init__.py
│   ├── ingest.py          # Document ingestion
│   ├── chunker.py         # Text chunking strategies
│   ├── embeddings.py      # Embedding generation
│   ├── vectorstore.py     # Vector storage and search
│   ├── retriever.py       # Retrieval and reranking
│   ├── pipeline.py        # End-to-end RAG pipeline
│   └── citations.py       # Citation tracking
├── examples/
│   ├── basic_rag.py
│   └── pipeline_demo.py
├── requirements.txt
├── README.md
├── INSTALL.md
└── LICENSE
```

## License

MIT License. See [LICENSE](LICENSE) for details.
