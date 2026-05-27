"""
ingest.py — Ingest documents into the ChromaDB vector database.

Run via CLI:
    python -m src.main ingest

What it does:
    1. Scans data/documents/ for .pdf, .txt, .md files.
    2. Loads and chunks each document.
    3. Embeds chunks with sentence-transformers.
    4. Stores embeddings + text in ChromaDB, persistent on disk.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    DOCUMENTS_DIR,
    VECTOR_DB_DIR,
    EMBEDDING_MODEL,
    CHROMA_COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

from src.rag.chunking import load_document, chunk_text


def ingest_documents(
    documents_dir: Path = DOCUMENTS_DIR,
    vector_db_dir: Path = VECTOR_DB_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> int:
    """
    Ingest all supported documents in documents_dir into ChromaDB.

    Returns the total number of chunks indexed.
    Re-running this command rebuilds the collection from scratch.
    """

    # ── 1. Find documents ────────────────────────────────────────────────────
    supported_extensions = {".pdf", ".txt", ".md"}

    doc_files = sorted(
        file_path
        for file_path in documents_dir.iterdir()
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions
    )

    if not doc_files:
        print(f"\n⚠️  No documents found in: {documents_dir}")
        print("    Add .pdf, .txt, or .md files there and re-run:")
        print("        python -m src.main ingest")
        return 0

    print(f"\n📄  Found {len(doc_files)} document(s):\n")

    # ── 2. Load and chunk documents ──────────────────────────────────────────
    all_chunks: List[dict] = []

    for doc_path in doc_files:
        print(f"    ▶  {doc_path.name}", end="  …  ", flush=True)

        try:
            text = load_document(doc_path)

            chunks = chunk_text(
                text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                source=doc_path.name,
            )

            all_chunks.extend(chunks)
            print(f"{len(chunks)} chunks")

        except Exception as exc:
            print(f"❌ Error: {exc}")

    if not all_chunks:
        print("\n❌ No chunks were produced.")
        print("   Check whether your documents contain readable text.")
        return 0

    print(f"\n    Total chunks to index: {len(all_chunks)}")

    # ── 3. Embed chunks ──────────────────────────────────────────────────────
    print(f"\n🔢  Loading embedding model: {EMBEDDING_MODEL}")
    print("    First run may download the model. This can take a minute.\n")

    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    texts: List[str] = [chunk["text"] for chunk in all_chunks]

    embeddings = embed_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=64,
    )

    embeddings = embeddings.tolist()

    # ── 4. Store in ChromaDB ─────────────────────────────────────────────────
    vector_db_dir.mkdir(parents=True, exist_ok=True)

    chroma_client = chromadb.PersistentClient(path=str(vector_db_dir))

    # Delete previous collection so ingestion is clean and repeatable.
    try:
        chroma_client.delete_collection(collection_name)
        print(f"\n🗑️  Deleted previous '{collection_name}' collection.")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    ids: List[str] = [f"chunk_{index}" for index in range(len(all_chunks))]
    metadatas: List[dict] = [chunk["metadata"] for chunk in all_chunks]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"\n✅ Indexed {len(all_chunks)} chunks into ChromaDB.")
    print(f"   Vector DB path: {vector_db_dir}\n")

    return len(all_chunks)