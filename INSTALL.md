# Installation Guide

## Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

## Quick Install

```bash
git clone https://github.com/DarnOsint/rag-platform.git
cd rag-platform
pip install -r requirements.txt
```

## Development Install

For development, install in editable mode:

```bash
pip install -e .
```

## Virtual Environment (Recommended)

```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

## Verify Installation

```python
from rag_platform.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.ingest_text("Hello, RAG world!")
results = pipeline.query("hello")
print(results)
```

If no errors are raised, the installation was successful.

## Dependencies

| Package | Purpose |
|---------|---------|
| `pydantic>=2.0` | Data validation and typed models |
| `numpy` | Vector math and cosine similarity |
| `httpx` | HTTP client for external embedding APIs |
