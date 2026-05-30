"""
vector_store.py
---------------
Thin wrapper around ChromaDB's persistent client.

Two responsibilities:
    get_collection()   — open (or create) the "papers" collection on disk
    index_chunks(...)  — upsert a batch of (id, embedding, document, metadata)

The collection is created with `hnsw:space=cosine` because bge-m3 is trained
with cosine similarity. Using the matching distance metric is the difference
between meaningful retrieval and noise.

Dependencies:
    pip install chromadb
"""

from __future__ import annotations

import os

import chromadb
from chromadb.api.models.Collection import Collection

from .config import CHROMA_COLLECTION_NAME, CHROMA_DB_PATH


# ---------------------------------------------------------------------------
# Collection access
# ---------------------------------------------------------------------------

def get_collection(
    path: str = CHROMA_DB_PATH,
    name: str = CHROMA_COLLECTION_NAME,
) -> Collection:
    """Return a handle to the persistent collection, creating it if absent.

    Safe to call on every run — chromadb opens the existing one in place.

    Args:
        path: Directory chromadb owns. Created if missing.
        name: Collection name inside that directory.

    Returns:
        A ready-to-use chromadb Collection handle.
    """
    os.makedirs(path, exist_ok=True)
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------

def index_chunks(
    ids:           list[str],
    embeddings:    list[list[float]],
    documents:     list[str],
    metadatas:     list[dict],
    collection:    Collection,
) -> None:
    """Upsert one PDF's worth of chunks into *collection*.

    We use `upsert` rather than `add` so that re-running the ingestor on the
    same PDF (with deterministic IDs) overwrites the prior chunks instead of
    raising or duplicating.

    Args:
        ids:        Stable per-chunk IDs, e.g. "arxiv_2301_07041__chunk_0007".
        embeddings: 1024-d L2-normalised vectors from embed_chunks().
        documents:  The raw chunk strings (stored so query results carry text).
        metadatas:  Per-chunk dicts of primitive-typed metadata.
        collection: Handle from get_collection().
    """
    if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
        raise ValueError(
            "ids / embeddings / documents / metadatas length mismatch: "
            f"{len(ids)} / {len(embeddings)} / {len(documents)} / {len(metadatas)}"
        )
    if not ids:
        return

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def make_chunk_id(paper_id: str, chunk_index: int) -> str:
    """Stable chunk ID = paper_id + '__chunk_' + zero-padded index.

    The ingestor currently uses each PDF's filename stem as the paper_id
    (e.g. `arxiv_2301_07041`). Those stems are produced upstream by
    `paper_store.derive_paper_id` in the downloader phase, which collapses
    cross-engine duplicates (the same paper found by arxiv and semantic-scholar
    becomes one file). Combined with upsert semantics, this means re-ingesting
    the same PDF rewrites the same Chroma rows instead of producing parallel
    chunk families.
    """
    return f"{paper_id}__chunk_{chunk_index:04d}"
