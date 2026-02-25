"""Simple local RAG engine using TF-IDF for text retrieval.

No external API calls needed for indexing — everything runs locally.
Only the LLM is called during chat/generation (single API calls).
"""

import os
import re
import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

import config


class RAGEngine:
    """
    Local RAG engine using TF-IDF for retrieval.

    Workflow:
      1. index_document(text) — splits text into chunks, builds TF-IDF index (instant, local)
      2. query(question) — finds most relevant chunks via cosine similarity
      3. query_for_section(topic) — retrieves context for handbook section writing
    """

    def __init__(self, doc_id: str | None = None):
        self.doc_id = doc_id or "default"
        self.working_dir = os.path.join(config.LIGHTRAG_DATA_DIR, self.doc_id)
        os.makedirs(self.working_dir, exist_ok=True)

        self.chunks: list[str] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None

    async def initialize(self) -> "RAGEngine":
        """Load existing index from disk if available."""
        index_path = os.path.join(self.working_dir, "index.pkl")
        if os.path.exists(index_path):
            try:
                with open(index_path, "rb") as f:
                    data = pickle.load(f)
                self.chunks = data["chunks"]
                self.vectorizer = data["vectorizer"]
                self.tfidf_matrix = data["tfidf_matrix"]
                print(f"  [RAG] Loaded existing index: {len(self.chunks)} chunks")
            except Exception as e:
                print(f"  [RAG] Could not load index: {e}")
        return self

    async def close(self):
        """No resources to release for local RAG."""
        pass

    # ── Text Chunking ─────────────────────────────────────────

    @staticmethod
    def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
        """
        Split text into overlapping word-based chunks.

        Args:
            text: Full document text.
            chunk_size: Target words per chunk.
            overlap: Words of overlap between consecutive chunks.
        """
        # First split by paragraphs to preserve natural boundaries
        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        # Build chunks from paragraphs, respecting size limits
        chunks: list[str] = []
        current_chunk_words: list[str] = []

        for para in paragraphs:
            para_words = para.split()

            # If adding this paragraph exceeds chunk_size, save current and start new
            if len(current_chunk_words) + len(para_words) > chunk_size and current_chunk_words:
                chunks.append(" ".join(current_chunk_words))
                # Keep overlap words from end of current chunk
                current_chunk_words = current_chunk_words[-overlap:] if overlap > 0 else []

            current_chunk_words.extend(para_words)

            # If a single paragraph is very long, split it
            while len(current_chunk_words) > chunk_size:
                chunks.append(" ".join(current_chunk_words[:chunk_size]))
                current_chunk_words = current_chunk_words[chunk_size - overlap:]

        # Add remaining words
        if current_chunk_words:
            chunks.append(" ".join(current_chunk_words))

        return chunks

    # ── Document Indexing ─────────────────────────────────────

    async def index_document(self, text: str) -> None:
        """
        Index document text locally using TF-IDF.
        This is instant — no API calls needed.
        """
        print(f"  [RAG] Chunking text ({len(text.split())} words)...")
        self.chunks = self._chunk_text(text)
        print(f"  [RAG] Created {len(self.chunks)} chunks")

        if not self.chunks:
            print("  [RAG] Warning: No chunks created from text")
            return

        # Build TF-IDF index
        print("  [RAG] Building TF-IDF index...")
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words="english",
            ngram_range=(1, 2),  # unigrams + bigrams for better matching
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.chunks)

        # Save index to disk for persistence
        self._save_index()
        print(f"  [RAG] Index built and saved. Ready for queries.")

    def _save_index(self):
        """Persist the index to disk."""
        index_path = os.path.join(self.working_dir, "index.pkl")
        with open(index_path, "wb") as f:
            pickle.dump({
                "chunks": self.chunks,
                "vectorizer": self.vectorizer,
                "tfidf_matrix": self.tfidf_matrix,
            }, f)

    # ── Querying ──────────────────────────────────────────────

    async def query(self, question: str, mode: str = "hybrid", top_k: int = 5) -> str:
        """
        Retrieve the most relevant chunks for a question.

        Args:
            question: The user's question.
            mode: Ignored (kept for API compatibility).
            top_k: Number of top chunks to return.

        Returns:
            Concatenated relevant text chunks.
        """
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return "No document has been indexed yet. Please upload a PDF first."

        # Transform query using the same vectorizer
        query_vec = self.vectorizer.transform([question])

        # Compute cosine similarity
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Get top-k most similar chunks
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        # Filter out very low similarity results
        relevant_chunks = []
        for idx in top_indices:
            if similarities[idx] > 0.01:  # minimum similarity threshold
                relevant_chunks.append(self.chunks[idx])

        if not relevant_chunks:
            return "No relevant content found for this query."

        return "\n\n---\n\n".join(relevant_chunks)

    async def query_for_section(self, section_topic: str) -> str:
        """
        Retrieve context specifically for writing a handbook section.
        Returns more chunks for broader coverage.
        """
        return await self.query(section_topic, top_k=8)

    # ── Utility ───────────────────────────────────────────────

    async def test_connection(self) -> bool:
        """Quick health-check."""
        try:
            # Test local indexing
            test_text = "This is a test document. It contains sample content for testing."
            test_chunks = self._chunk_text(test_text)
            vectorizer = TfidfVectorizer()
            vectorizer.fit_transform(test_chunks)
            print("  TF-IDF engine : OK")
            print(f"  Test chunks   : {len(test_chunks)}")
            return True
        except Exception as e:
            print(f"  Connection test failed: {e}")
            return False

    def delete_index(self):
        """Remove the working directory for this document."""
        import shutil
        if os.path.exists(self.working_dir):
            shutil.rmtree(self.working_dir)
