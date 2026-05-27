"""
retriever.py — Retrieve relevant document chunks from ChromaDB.

Given a user question, the retriever:
    1. Embeds the question with the same model used at ingest time.
    2. Queries ChromaDB for the top-k most similar chunks.
    3. Returns the plain-text chunks for the prompt builder.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    VECTOR_DB_DIR,
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
    RAG_TOP_K,
)


class EPFRetriever:
    """
    Semantic retriever over the EPF knowledge base stored in ChromaDB.

    The model and collection are loaded lazily on the first call to
    retrieve() to avoid slowing down the startup of commands that
    don't need retrieval, for example system-check.
    """

    def __init__(
        self,
        vector_db_dir: Path = VECTOR_DB_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        top_k: int = RAG_TOP_K,
    ) -> None:
        self._vector_db_path = str(vector_db_dir)
        self._collection_name = collection_name
        self._embedding_model_name = embedding_model
        self.top_k = top_k

        self._embed_model: Optional[SentenceTransformer] = None
        self._collection: Optional[chromadb.Collection] = None

    def retrieve(self, query: str) -> List[str]:
        """
        Return up to top_k text chunks most relevant to query.

        Raises RuntimeError if the vector database is empty or not yet ingested.
        """
        self._ensure_loaded()

        query_embedding = self._embed_model.encode(
            query,
            convert_to_numpy=True,
        ).tolist()

        n_results = min(self.top_k, self._collection.count())
        if n_results == 0:
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [])
        return documents[0] if documents else []

    def is_ready(self) -> bool:
        """Return True if the vector database exists and contains at least one chunk."""
        try:
            self._ensure_loaded()
            return self._collection.count() > 0
        except Exception:
            return False

    def _ensure_loaded(self) -> None:
        """Load the embedding model and ChromaDB collection if not yet done."""
        if self._embed_model is None:
            self._embed_model = SentenceTransformer(self._embedding_model_name)

        if self._collection is None:
            client = chromadb.PersistentClient(path=self._vector_db_path)
            try:
                self._collection = client.get_collection(self._collection_name)
            except Exception as exc:
                raise RuntimeError(
                    "❌ The knowledge base is empty or does not exist yet.\n"
                    "Add documents to data/documents/ then run:\n"
                    "    python -m src.main ingest"
                ) from exc