"""Embedding generation with a built-in TF-IDF fallback."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np


class EmbeddingProvider:
    """Generates vector embeddings for text.

    Ships with a TF-IDF fallback that requires no external APIs or models.
    The fallback builds a vocabulary from all texts seen so far and produces
    sparse-ish vectors based on term frequency–inverse document frequency.
    """

    def __init__(self, dimension: int = 256) -> None:
        """Initialize the embedding provider.

        Args:
            dimension: The dimension of the output embedding vectors.
        """
        self.dimension = dimension
        self._corpus_docs: list[list[str]] = []
        self._vocab: dict[str, int] = {}
        self._idf_dirty = True
        self._idf: dict[str, float] = {}

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + punctuation tokenizer."""
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def _update_vocab(self, tokens: list[str]) -> None:
        """Expand vocabulary with new tokens."""
        for token in tokens:
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)

    def _compute_idf(self) -> None:
        """Recompute inverse document frequency from the corpus."""
        n_docs = len(self._corpus_docs)
        if n_docs == 0:
            self._idf = {}
            return

        doc_freq: Counter[str] = Counter()
        for doc_tokens in self._corpus_docs:
            unique = set(doc_tokens)
            for token in unique:
                doc_freq[token] += 1

        self._idf = {
            token: math.log((n_docs + 1) / (freq + 1)) + 1
            for token, freq in doc_freq.items()
        }
        self._idf_dirty = False

    def _tfidf_vector(self, tokens: list[str]) -> np.ndarray:
        """Build a TF-IDF vector for the given tokens, projected to self.dimension."""
        if self._idf_dirty:
            self._compute_idf()

        tf = Counter(tokens)
        total = len(tokens) if tokens else 1

        # Build a raw vector in vocab-space
        raw = np.zeros(len(self._vocab), dtype=np.float64)
        for token, count in tf.items():
            if token in self._vocab:
                idx = self._vocab[token]
                idf = self._idf.get(token, 1.0)
                raw[idx] = (count / total) * idf

        # Project down (or up) to the target dimension via deterministic hashing
        vec = np.zeros(self.dimension, dtype=np.float64)
        for i, val in enumerate(raw):
            if val != 0:
                vec[i % self.dimension] += val

        # L2 normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        return vec

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a single text.

        Args:
            text: The input text.

        Returns:
            A list of floats representing the embedding.
        """
        tokens = self._tokenize(text)
        self._update_vocab(tokens)
        self._corpus_docs.append(tokens)
        self._idf_dirty = True
        return self._tfidf_vector(tokens).tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts.

        Args:
            texts: List of input texts.

        Returns:
            List of embedding vectors.
        """
        # First pass: tokenize and update vocab/corpus
        all_tokens: list[list[str]] = []
        for text in texts:
            tokens = self._tokenize(text)
            self._update_vocab(tokens)
            self._corpus_docs.append(tokens)
            all_tokens.append(tokens)

        self._idf_dirty = True

        # Second pass: compute vectors
        return [self._tfidf_vector(tokens).tolist() for tokens in all_tokens]

    def reset(self) -> None:
        """Clear the internal corpus and vocabulary."""
        self._corpus_docs.clear()
        self._vocab.clear()
        self._idf.clear()
        self._idf_dirty = True
