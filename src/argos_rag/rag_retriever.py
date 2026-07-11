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

Rich citation binding
---------------------
When the retriever is constructed with `resources_dir`, it loads `catalog.json`
once and joins each retrieved chunk back to its catalog entry. The result is a
`citation_binding` dict tucked into `ChunkResult.metadata` carrying the paper's
full bibliography plus the engines that sighted it and the chunk's position in
the paper. This is what lets a downstream consumer trace a claim all the way
back to "paper X, chunk N, found via arxiv + semanticscholar". Without
`resources_dir` the retriever still works; chunks just carry the leaner
per-chunk metadata that ingest wrote into Chroma.

Why a single class
------------------
Owning both the embedder and the collection handle in one place enforces the
single-source-of-truth invariant: query and chunk vectors come from the same
model, and queries hit the same collection that ingest wrote into. The
constants for both live in RAG.config — neither is re-declared here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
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
class CitationBinding:
    """Rich link between a retrieved chunk and its source paper.

    Built by joining a chunk's per-chunk Chroma metadata (paper_id, chunk
    position) with the paper's catalog entry (bibliography + sightings). Stored
    as a plain dict on `ChunkResult.metadata["citation_binding"]` so it survives
    JSON round-trips; this dataclass documents and constructs that shape.
    """

    paper_id: str
    title: str
    authors: list[str]
    doi: str | None
    arxiv_id: str | None
    url: str | None
    year: int | str | None
    sighting_sources: list[str]      # engines that discovered the paper
    chunk_index: int
    total_chunks_in_paper: int
    distance: float | None = None
    citation_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the plain-dict form stored in chunk metadata."""
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "authors": self.authors,
            "doi": self.doi,
            "arxiv_id": self.arxiv_id,
            "url": self.url,
            "year": self.year,
            "sighting_sources": self.sighting_sources,
            "chunk_index": self.chunk_index,
            "total_chunks_in_paper": self.total_chunks_in_paper,
            "distance": self.distance,
            "citation_count": self.citation_count,
        }


@dataclass
class ChunkResult:
    """One retrieved chunk + its bibliographic metadata + distance to query.

    When the retriever was built with `resources_dir`, `metadata` also carries a
    `citation_binding` dict (see CitationBinding) for full traceability.
    """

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

    Pass `resources_dir` to enable rich citation binding: the retriever loads
    `catalog.json` from there once and joins it onto every retrieved chunk.
    """

    def __init__(
        self,
        chroma_path:     str = CHROMA_DB_PATH,
        collection_name: str = CHROMA_COLLECTION_NAME,
        embedder:        Embedder | None = None,
        resources_dir:   str | None = None,
    ) -> None:
        if embedder is None:
            print(f"[retriever] loading embedder ({EMBEDDING_MODEL_NAME})...")
            embedder = load_embedder()
        self._embedder = embedder
        print(f"[retriever] embedder ready on device: {self._embedder.device}")

        self._collection = get_collection(path=chroma_path, name=collection_name)
        print(f"[retriever] connected to ChromaDB collection "
              f"'{collection_name}' at {chroma_path}")

        # Optional catalog for rich citation binding. Missing/corrupt → empty
        # dict, which simply disables binding (retrieval still works).
        self._catalog: dict[str, dict[str, Any]] = {}
        if resources_dir:
            self._load_catalog(resources_dir)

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

    def expand_with_neighbors(
        self,
        seeds: list[ChunkResult],
        window: int,
    ) -> list[ChunkResult]:
        """Add the ±*window* neighbouring chunks (same paper) around each seed.

        Deterministic context expansion: for every seed chunk at index *i* in
        paper *P*, also fetch chunks i-window .. i+window from *P*, so a single
        cosine hit grows into the contiguous passage around it. Neighbours carry
        ``distance=None`` (they were pulled for context, not query-matched).

        Returns the seeds plus the de-duplicated neighbours. Order is not
        guaranteed; callers wanting a contiguous passage sort by chunk_index.
        ``window <= 0`` returns the seeds unchanged (today's behaviour).
        """
        if window <= 0 or not seeds:
            return seeds

        # Indices already retrieved per paper — only the genuinely missing
        # neighbours need a fetch.
        present: dict[str, set[int]] = {}
        for chunk in seeds:
            pid = chunk.metadata.get("paper_id")
            idx = chunk.metadata.get("chunk_index")
            if pid is None or idx is None:
                continue
            present.setdefault(str(pid), set()).add(int(idx))

        extra: list[ChunkResult] = []
        for pid, indices in present.items():
            wanted = {
                idx + delta
                for idx in indices
                for delta in range(-window, window + 1)
                if idx + delta >= 0 and (idx + delta) not in indices
            }
            if wanted:
                extra.extend(self.retrieve_neighbors(pid, sorted(wanted)))
        return seeds + extra

    def retrieve_neighbors(self, paper_id: str, indices: list[int]) -> list[ChunkResult]:
        """Fetch specific chunks of one paper by index — a pure metadata lookup.

        No embedding or similarity is involved; this reads the requested chunks
        straight out of Chroma. Used for deterministic context expansion (see
        ``expand_with_neighbors``) and reusable later as a tool an agent can call
        to deepen its own retrieval. Returns enriched ChunkResults with
        ``distance=None``, ordered by chunk_index. Empty list on no match/error.
        """
        if not paper_id or not indices:
            return []
        try:
            got = self._collection.get(
                where={"$and": [
                    {"paper_id": {"$eq": str(paper_id)}},
                    {"chunk_index": {"$in": [int(i) for i in indices]}},
                ]},
                include=["documents", "metadatas"],
            )
        except Exception as exc:  # noqa: BLE001 — context expansion is best-effort
            print(f"[retriever] WARN: neighbor fetch failed for {paper_id}: {exc}")
            return []

        documents = got.get("documents") or []
        metadatas = got.get("metadatas") or []
        results: list[ChunkResult] = []
        for doc, md in zip(documents, metadatas):
            metadata = dict(md) if isinstance(md, dict) else {}
            if self._catalog:
                metadata = self._with_citation_binding(metadata, None)
            results.append(ChunkResult(text=doc or "", metadata=metadata, distance=None))
        results.sort(key=lambda chunk: chunk.metadata.get("chunk_index", 0))
        return results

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

    def _parse_results(self, raw: dict) -> list[ChunkResult]:
        """Unpack Chroma's parallel-list response into ChunkResult objects.

        Chroma's `collection.query()` wraps every field in an outer list to
        support batched queries; we always send one, so we strip with `[0]`.
        Order is preserved — Chroma returns by ascending distance (nearest
        first) and that order is what callers expect.

        When a catalog is loaded, each chunk's metadata is enriched with a
        `citation_binding` dict joining it to its source paper.
        """
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[ChunkResult] = []
        for doc, md, dist in zip(documents, metadatas, distances):
            metadata = dict(md) if isinstance(md, dict) else {}
            distance = float(dist) if dist is not None else None
            if self._catalog:
                metadata = self._with_citation_binding(metadata, distance)
            results.append(ChunkResult(
                text=doc or "",
                metadata=metadata,
                distance=distance,
            ))
        return results

    # ── Citation binding ──────────────────────────────────────────────────

    def _load_catalog(self, resources_dir: str) -> None:
        """Load catalog.json once. Missing/corrupt → leave catalog empty."""
        catalog_path = Path(resources_dir) / "catalog.json"
        if not catalog_path.exists():
            return
        try:
            with open(catalog_path, "r", encoding="utf-8") as f:
                self._catalog = json.load(f)
            print(f"[retriever] loaded catalog with {len(self._catalog)} papers "
                  f"for citation binding")
        except (json.JSONDecodeError, IOError) as exc:
            print(f"[retriever] WARN: could not load catalog from {catalog_path}: {exc}")

    def _with_citation_binding(
        self,
        chunk_metadata: dict[str, Any],
        distance: float | None,
    ) -> dict[str, Any]:
        """Return chunk metadata augmented with a citation_binding dict.

        Joins the chunk's per-chunk fields (paper_id, chunk_index, chunk_total)
        with the paper's catalog entry. No matching catalog entry → metadata is
        returned unchanged.
        """
        paper_id = chunk_metadata.get("paper_id")
        entry = self._catalog.get(paper_id) if paper_id else None
        if not entry:
            return chunk_metadata

        binding = CitationBinding(
            paper_id=str(paper_id),
            title=entry.get("title", "untitled"),
            authors=_as_author_list(entry.get("authors")),
            doi=entry.get("doi"),
            arxiv_id=entry.get("arxiv_id"),
            url=entry.get("url"),
            year=entry.get("year"),
            sighting_sources=_sighting_sources(entry),
            chunk_index=int(chunk_metadata.get("chunk_index", 0) or 0),
            total_chunks_in_paper=int(chunk_metadata.get("chunk_total", 0) or 0),
            distance=distance,
            citation_count=entry.get("citation_count"),
        )

        enriched = dict(chunk_metadata)
        # Fill any flat bib fields the chunk metadata lacks (don't clobber).
        for field_name in ("title", "year", "doi", "arxiv_id", "url", "citation_count"):
            value = entry.get(field_name)
            if value is not None and not enriched.get(field_name):
                enriched[field_name] = value
        enriched["citation_binding"] = binding.to_dict()
        return enriched


# ---------------------------------------------------------------------------
# Catalog helpers
# ---------------------------------------------------------------------------

def _as_author_list(value: Any) -> list[str]:
    """Coerce a catalog `authors` field (list or "a; b" string) to a list."""
    if isinstance(value, list):
        return [str(a).strip() for a in value if str(a).strip()]
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in value.split(";") if part.strip()]
    return []


def _sighting_sources(catalog_entry: dict[str, Any]) -> list[str]:
    """Unique, sorted list of engines that sighted this paper."""
    sources: set[str] = set()
    for sighting in catalog_entry.get("sightings", []) or []:
        if isinstance(sighting, dict):
            engine = sighting.get("engine")
            if engine:
                sources.add(str(engine))
    # Fall back to the first-seen engine if no sightings list survived.
    if not sources:
        fsv = catalog_entry.get("first_seen_via")
        if isinstance(fsv, dict) and fsv.get("engine"):
            sources.add(str(fsv["engine"]))
    return sorted(sources)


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
