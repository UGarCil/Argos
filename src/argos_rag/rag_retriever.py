"""
rag_retriever.py
----------------
Entry point to the RAG ecosystem for any agent that needs grounded context.

Read-only by design — never writes to ChromaDB; that is owned by RAG.ingestor.

Single public surface:
    retriever = RAGRetriever()                       # one-time load of bge-m3
    chunks    = retriever.retrieve(query, n_results) # returns list[ChunkResult]

Each `ChunkResult` carries the chunk text, its bibliographic metadata, and the
cosine distance from the query vector — everything an agent needs to format
context for an LLM call without ever touching ChromaDB or bge-m3 directly.

Why a single class
------------------
Owning both the embedder and the collection handle in one place enforces the
single-source-of-truth invariant: query and chunk vectors come from the same
model, and queries hit the same collection that ingest wrote into. The
constants for both live in RAG.config — neither is re-declared here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .rag.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_PATH,
    EMBEDDING_MODEL_NAME,
)
from .rag.embedder import Embedder, embed_chunks, load_embedder
from .rag.vector_store import get_collection


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

# bge-m3 is an asymmetric retrieval model: the query side is meant to be
# wrapped in an instruction prefix that nudges the encoder toward the
# "search query" register. Chunks during ingestion are embedded plain.
# Source: BAAI bge model card / FlagEmbedding examples.
_QUERY_INSTRUCTION_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class ChunkResult:
    """One retrieved chunk + its bibliographic metadata + distance to query."""

    text:     str
    metadata: dict[str, Any] = field(default_factory=dict)
    distance: float | None   = None

    def __repr__(self) -> str:
        # Compact, multi-field repr so a list of these stays readable in logs.
        title   = self.metadata.get("title", "untitled")
        dist    = f"{self.distance:.4f}" if self.distance is not None else "n/a"
        snippet = (self.text or "")[:80].replace("\n", " ").replace("\r", " ")
        return f"ChunkResult(title={title!r}, distance={dist}, text={snippet!r}…)"


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class RAGRetriever:
    """Read-only query layer over the persistent Chroma index.

    Construct once per process — both the embedder load and the collection
    handle are stateful and expensive to set up. Reuse across queries.
    """

    def __init__(
        self,
        chroma_path:     str = CHROMA_DB_PATH,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedder:        Embedder | None = None,
    ) -> None:
        if embedder is None:
            print(f"[retriever] loading embedder ({EMBEDDING_MODEL_NAME})...")
            embedder = load_embedder()
        self._embedder = embedder
        print(f"[retriever] embedder ready on device: {self._embedder.device}")

        self._collection = get_collection(path=chroma_path, name=collection_name)
        print(f"[retriever] connected to ChromaDB collection "
              f"'{collection_name}' at {chroma_path}")

    # ── Public ────────────────────────────────────────────────────────────

    def retrieve(self, query: str, n_results: int = 5) -> list[ChunkResult]:
        """Return up to *n_results* chunks nearest to *query* in cosine space.

        Args:
            query:     Natural-language question or keyword phrase.
            n_results: How many chunks to return. 3-5 for focused Q&A, 10-20
                       for summarisation tasks needing broader coverage. A
                       non-positive value returns an empty list (no work done).

        Returns:
            Ordered list, nearest (most relevant) first. Empty if the
            collection is empty or `n_results <= 0`.

        Raises:
            ValueError: If `query` is empty or whitespace-only.
        """
        if not query or not query.strip():
            raise ValueError("query must not be empty or whitespace-only")
        if n_results <= 0:
            return []

        query_vector = self._embed_query(query)
        raw = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        return self._parse_results(raw)

    # ── Private ───────────────────────────────────────────────────────────

    def _embed_query(self, query: str) -> list[float]:
        """Produce the 1024-d unit-norm query vector.

        Reuses `embed_chunks` to guarantee that the query vector goes through
        the exact same tokenise → forward → mean-pool → L2-normalise pipeline
        as the ingested chunks. Any deviation would land the query in a
        subtly different embedding space and silently degrade recall.

        The bge-m3 instruction prefix is the only thing we add on top of the
        ingestion pipeline — it's the documented way to switch bge-m3 into
        its "query" mode for asymmetric retrieval.
        """
        prefixed = _QUERY_INSTRUCTION_PREFIX + query
        # Single-element batch: embed_chunks tokenises with padding=True so the
        # pad target is just the query length (no wasted compute).
        vectors = embed_chunks([prefixed], self._embedder, batch_size=1)
        return vectors[0]

    @staticmethod
    def _parse_results(raw: dict) -> list[ChunkResult]:
        """Unpack Chroma's parallel-list response into ChunkResult objects.

        Chroma's `collection.query()` wraps every field in an outer list to
        support batched queries; we always send one, so we strip with `[0]`.
        Order is preserved — Chroma returns by ascending distance (nearest
        first) and that order is what callers expect.
        """
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[ChunkResult] = []
        for doc, md, dist in zip(documents, metadatas, distances):
            results.append(ChunkResult(
                text=doc or "",
                metadata=md or {},
                distance=float(dist) if dist is not None else None,
            ))
        return results


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Minimal end-to-end check. Requires that ./chroma_db/ already contains
    # ingested chunks and that bge-m3 weights are cached (or are willing to
    # download). Edit the query string to suit your library.
    retriever = RAGRetriever()
    results = retriever.retrieve(
        "What approaches to multi-agent reinforcement learning are described?",
        n_results=3,
    )
    for r in results:
        print(r)
