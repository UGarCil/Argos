"""
rag subpackage — PDF → chunks → embeddings → ChromaDB index.

Submodules:
    chunker       — pdfplumber text extraction + token-window chunking
    chunk_filter  — per-chunk low-quality rejection
    config        — shared constants (embedding model, chunk sizes, defaults)
    embedder      — BAAI/bge-m3 loader + batched embedding with mean pooling
    ingestor      — top-level ingest() that walks resources/pdfs/ and indexes
    text_filter   — document-level reference / TOC stripping
    vector_store  — ChromaDB persistent client + upsert helpers

HuggingFace cache note
----------------------
The cache location is owned by `argos_rag.hf_cache.configure(...)`, called
from `argos_rag.Argos.__init__`. This package no longer touches the env
var on import — that timing belongs to the entry-point class so the user
can choose where weights land.
"""
