"""
chunker.py
----------
Source-file text extraction + sliding-window token chunking.

Public functions:
    extract_text(path, *, pdf_backend, pdf_converter) -> str
        Extension-aware. .pdf goes through either pdfplumber (default, fast,
        word-spacing problems on tight-kerned PDFs) or marker (opt-in,
        ML-based, much cleaner output but ~5-10x slower and requires a
        ~3-5GB model download on first use). .txt / .md is a plain UTF-8
        read — the TeX-source engine writes already-converted plain text
        into `resources/text/<paper_id>.txt`.
    chunk_text(text, tokenizer, chunk_size, overlap) -> list[str]
        Sliding-window tokeniser-driven chunking.
    load_marker_converter() -> Callable[[str], str]
        Lazy loader for the marker pipeline. Heavy: instantiates several
        models and downloads weights on first run. Hold the returned
        callable for the life of your process (Argos already does this).

The tokenizer is supplied by the caller (loaded once by embedder.load_embedder())
so that the chunk boundary corresponds to exactly `chunk_size` tokens *of the
embedding model*, not some unrelated tokenizer's idea of what a token is.

Dependencies:
    Always:  pip install pdfplumber transformers
    Opt-in:  pip install marker-pdf       # for pdf_backend="marker"
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import pdfplumber


PdfBackend = Literal["pdfplumber", "marker"]


# ---------------------------------------------------------------------------
# Step 1 — Source-file text extraction
# ---------------------------------------------------------------------------

_PLAIN_TEXT_EXTS = {".txt", ".md"}


def extract_text(
    path: str,
    *,
    pdf_backend:   PdfBackend = "pdfplumber",
    pdf_converter: Callable[[str], str] | None = None,
) -> str:
    """Read full text from a source file. Strategy depends on extension.

    For PDFs, *pdf_backend* picks the engine. `"pdfplumber"` is fast and
    needs no setup; `"marker"` produces much cleaner text on multi-column
    academic PDFs but requires a pre-loaded converter callable (see
    load_marker_converter() — instantiating it is expensive, so the caller
    holds it once per process and passes it here).

    Args:
        path:          Absolute or relative path to the source file.
        pdf_backend:   Which engine to use for .pdf files (ignored for .txt/.md).
        pdf_converter: Pre-loaded marker converter; required when
                       pdf_backend == "marker", ignored otherwise.

    Returns:
        The full document text as a single string.

    Raises:
        ValueError:   If the source yields no extractable text (scanned PDF
                      with no text layer, empty .txt, or marker output empty).
        ValueError:   If the extension is not one of the supported ones, or
                      pdf_backend=="marker" but no converter was provided.
    """
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        if pdf_backend == "marker":
            if pdf_converter is None:
                raise ValueError(
                    "pdf_backend='marker' requires a pre-loaded converter. "
                    "Call load_marker_converter() once and pass the result as "
                    "pdf_converter=..."
                )
            return _extract_pdf_text_marker(path, pdf_converter)
        return _extract_pdf_text_pdfplumber(path)
    if ext in _PLAIN_TEXT_EXTS:
        return _extract_plain_text(path)
    raise ValueError(f"Unsupported source-file extension {ext!r}: {path}")


def _extract_pdf_text_pdfplumber(pdf_path: str) -> str:
    """Concatenate all text from *pdf_path* using pdfplumber.

    Fast and dependency-free, but multi-column or tight-kerned academic
    PDFs can produce text with lost word boundaries (e.g. "resultsshowthat").
    Switch to the marker backend if downstream consumers (manuscript-writing
    LLMs) are struggling with the output.
    """
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)

    if not pages:
        raise ValueError(f"No extractable text found in: {pdf_path}")

    return "\n\n".join(pages)


def _extract_pdf_text_marker(
    pdf_path:  str,
    converter: Callable[[str], str],
) -> str:
    """Run the marker pipeline on *pdf_path*. Converter must be pre-loaded."""
    text = converter(pdf_path)
    if not text or not text.strip():
        raise ValueError(f"No extractable text found in: {pdf_path}")
    return text


def _extract_plain_text(path: str) -> str:
    """Read a UTF-8 text file. Empty/whitespace files raise like a scanned PDF."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if not text.strip():
        raise ValueError(f"No extractable text found in: {path}")
    return text


# ---------------------------------------------------------------------------
# Marker backend loader
# ---------------------------------------------------------------------------

def load_marker_converter() -> Callable[[str], str]:
    """Instantiate marker's PdfConverter and wrap it as a path -> text callable.

    Heavy: loads several model checkpoints (~3-5GB total) on first run, with
    significant CPU/RAM cost on every subsequent call. The HF cache is reused
    (marker is HuggingFace-based) so weights land in whatever `HF_HOME`
    Argos has already configured.

    Hold the returned callable for the life of the process. Argos does this
    in `_ensure_pdf_converter()`; pass `pdf_converter=...` to
    `extract_text()` whenever you call it directly.

    Raises:
        ImportError: If marker-pdf is not installed. Hint the user toward the
                     `pip install argos_rag[pdf-quality]` extra.
    """
    try:
        from marker.converters.pdf import PdfConverter
        from marker.models      import create_model_dict
        from marker.output      import text_from_rendered
    except ImportError as exc:
        raise ImportError(
            "marker-pdf is not installed. Run "
            "`pip install argos_rag[pdf-quality]` (or `pip install marker-pdf`) "
            "to enable the marker PDF backend."
        ) from exc

    print("[chunker] loading marker pipeline (downloads weights on first run)...")
    artifact_dict = create_model_dict()
    converter     = PdfConverter(artifact_dict=artifact_dict)
    print("[chunker] marker pipeline ready.")

    def _convert(pdf_path: str) -> str:
        rendered = converter(pdf_path)
        text, _metadata, _images = text_from_rendered(rendered)
        return text

    return _convert


# ---------------------------------------------------------------------------
# Step 2 — Tokenisation + sliding-window chunking
# ---------------------------------------------------------------------------

def chunk_text(
    text:       str,
    tokenizer,
    chunk_size: int,
    overlap:    int,
) -> list[str]:
    """Split *text* into overlapping token windows of up to *chunk_size* tokens.

    Algorithm:
        1. Encode the full text into a flat token-id sequence WITHOUT special
           tokens (those will be added by the model later when it sees a chunk).
        2. Slide a window of `chunk_size` ids across the sequence, advancing
           by `chunk_size - overlap` each step.
        3. Decode each window back to a string with special tokens stripped.

    Edge cases:
        - If the document has fewer than `chunk_size` tokens, it becomes one
          chunk. No padding.
        - The final window can be shorter than `chunk_size` (and shorter than
          `overlap`); we keep it because tail chunks often contain conclusions
          and references.

    Args:
        text:       Raw document text from extract_text().
        tokenizer:  A HuggingFace tokenizer (must match the embedding model).
        chunk_size: Target tokens per chunk (e.g. 512 for bge-m3 defaults).
        overlap:    Tokens of context carried between adjacent chunks.

    Returns:
        Ordered list of chunk strings, ready to embed.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size; "
            f"got overlap={overlap}, chunk_size={chunk_size}"
        )

    token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if not token_ids:
        return []

    step = chunk_size - overlap
    windows: list[list[int]] = []
    start = 0
    while start < len(token_ids):
        end = min(start + chunk_size, len(token_ids))
        windows.append(token_ids[start:end])
        if end == len(token_ids):
            break
        start += step

    chunks = [tokenizer.decode(w, skip_special_tokens=True).strip() for w in windows]
    # Drop windows that decoded to nothing meaningful (rare but possible at the
    # tail end if the tokens were all special / whitespace).
    return [c for c in chunks if c]
