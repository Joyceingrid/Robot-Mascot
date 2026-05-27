"""
chunking.py — Load documents and split them into overlapping text chunks.

Supported formats: .pdf, .txt, .md

Each chunk is returned as a dict:
    {
        "text":     str,   # the chunk content
        "metadata": dict,  # source filename, chunk index, character offset
    }
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List

# ── Optional PDF dependency ───────────────────────────────────────────────────
try:
    import pypdf
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_text_file(path: Path) -> str:
    """Read a plain-text or Markdown file."""
    return path.read_text(encoding="utf-8", errors="ignore")


def load_pdf_file(path: Path) -> str:
    """Extract text from a PDF file using pypdf."""
    if not PDF_SUPPORT:
        raise ImportError(
            "pypdf is required to read PDF files.\n"
            "Install it with:  pip install pypdf"
        )
    text_parts: List[str] = []
    with open(path, "rb") as fh:
        reader = pypdf.PdfReader(fh)
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(f"[Page {page_num}]\n{page_text}")
    return "\n\n".join(text_parts)


def load_document(path: Path) -> str:
    """
    Load a document and return its full text.
    Raises ValueError for unsupported extensions.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf_file(path)
    elif suffix in (".txt", ".md"):
        return load_text_file(path)
    else:
        raise ValueError(
            f"Unsupported file type '{suffix}' for file: {path.name}\n"
            "Supported types: .pdf  .txt  .md"
        )


# ── Chunker ───────────────────────────────────────────────────────────────────

def chunk_text(
    text:         str,
    chunk_size:   int = 500,
    chunk_overlap:int = 50,
    source:       str = "",
) -> List[dict]:
    """
    Split text into overlapping character-level chunks.

    The splitter tries to break at paragraph or sentence boundaries so chunks
    don't start or end mid-sentence.

    Args:
        text:          Full document text.
        chunk_size:    Target chunk size in characters.
        chunk_overlap: Characters of overlap between consecutive chunks.
        source:        Source filename stored in metadata.

    Returns:
        List of {"text": str, "metadata": dict} dicts.
    """
    # Normalise excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text:
        return []

    chunks:      List[dict] = []
    chunk_index: int  = 0
    start:       int  = 0

    while start < len(text):
        end   = start + chunk_size
        chunk = text[start:end]

        # Try to end the chunk at a natural boundary (paragraph > sentence)
        if end < len(text):
            last_para     = chunk.rfind("\n\n")
            last_newline  = chunk.rfind("\n")
            last_sentence = chunk.rfind(". ")

            # Prefer paragraph break, then newline, then sentence end
            break_at = -1
            for candidate in (last_para, last_newline, last_sentence):
                if candidate > chunk_size // 2:
                    break_at = candidate
                    break

            if break_at != -1:
                chunk = text[start : start + break_at + 1]
                end   = start + break_at + 1

        stripped = chunk.strip()
        if stripped:
            chunks.append(
                {
                    "text": stripped,
                    "metadata": {
                        "source":      source,
                        "chunk_index": chunk_index,
                        "char_offset": start,
                    },
                }
            )
            chunk_index += 1

        # Move forward (with overlap)
        start = end - chunk_overlap
        # Safety guard against infinite loop on very short texts
        if start >= end:
            break

    return chunks
