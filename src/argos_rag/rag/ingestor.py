"""
ingestor.py
-----------
Top-level orchestration: walk resources/pdfs/, embed every PDF, index into Chroma.

Public entry point:
    ingest(resources_dir, chunk_size=512, ...) -> dict

Layout this assumes (single shared pool):
    resources/
      pdfs/<paper_id>.pdf       — every downloaded PDF
      catalog.json              — paper_id -> bib metadata + sightings

Idempotency
-----------
Three layers keep re-runs cheap and duplicate-free:
  1. Chunk IDs are deterministic (`<paper_id>__chunk_<NNNN>`), so the
     `collection.upsert(...)` call in vector_store.index_chunks() rewrites
     identical rows instead of inserting parallel ones — there will never be
     duplicates in Chroma even without the skip checks below.
  2. Presence skip (default): at the start of ingest() we read every existing
     (paper_id -> chunk_count) pair from Chroma. Any paper_id already present is
     skipped *before extraction*, so an incremental ingest only ever pays the
     extraction cost for genuinely new PDFs. This matters because for the marker
     backend extraction (layout + OCR) is the expensive step — not the embedding
     forward pass. Pass `force_reingest=True` to bypass this and re-process
     everything (see below).
  3. Count skip (only for papers being processed): after extract+chunk, a paper
     whose chunk count already matches Chroma skips the embed/index step. With
     the presence skip this now only fires for force_reingest runs.

When to use force_reingest
--------------------------
The presence skip intentionally does NOT re-ingest a paper already in the index.
If you change `chunk_size` between runs (different chunk count) or a paper gets
upgraded from PDF to cleaner TeX text, pass `force_reingest=True` so every
source is re-extracted and the count comparison can detect and fix the mismatch.

Failure handling: one bad PDF (scan-only, parser error, OOM) is logged and
skipped — it must not abort the entire run.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .chunk_filter import filter_chunks
from .chunker import extract_text, chunk_text
from .config import (
    BATCH_SIZE,
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_PATH,
    CHUNK_OVERLAP_TOKENS,
    CHUNK_SIZE_TOKENS,
)
from .embedder import Embedder, embed_chunks, load_embedder, load_tokenizer
from .text_filter import clean_extracted_text
from .vector_store import get_collection, index_chunks, make_chunk_id


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_catalog(resources_dir: Path) -> dict:
    """Read resources/catalog.json. Missing or corrupt → empty dict.

    A missing catalog is a usable-but-degraded state: we can still ingest
    the PDFs in pdfs/, we just lose the rich bib metadata for the chunk
    metadata dicts.
    """
    catalog_path = resources_dir / "catalog.json"
    if not catalog_path.exists():
        return {}
    try:
        with open(catalog_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"[rag] WARN: catalog.json at {catalog_path} is unreadable; "
              f"continuing without bib metadata.")
        return {}


# ChromaDB's SQLite backend binds one variable per returned row, so a single
# unbounded collection.get() raises "too many SQL variables" once the collection
# exceeds SQLITE_MAX_VARIABLE_NUMBER (~32k) rows. We read the index in bounded
# pages instead; the page size stays well under that ceiling.
_CHUNK_SCAN_PAGE_SIZE = 5000


def _existing_chunk_counts(collection) -> dict[str, int]:
    """Return {paper_id: number_of_chunks_indexed} for the whole collection.

    Used to short-circuit PDFs whose chunk count already matches what's on
    disk — re-ingesting them would just upsert identical rows. Chunks with no
    paper_id in their metadata (manual inserts, schema drift) are ignored — they
    won't block a re-ingest.

    The collection is read in bounded pages (limit/offset). A single unbounded
    ``get()`` fails once the collection outgrows ChromaDB's SQLite bind-variable
    ceiling; paging keeps this correct at any size.

    Raises:
        RuntimeError: if the index cannot be read. We deliberately do NOT treat a
            read failure as "empty" — doing so silently re-ingests the entire
            library (hours of redundant marker work). A genuinely fresh/empty
            collection returns {} without error via the first empty page.
    """
    counts: Counter[str] = Counter()
    offset = 0
    while True:
        try:
            page = collection.get(
                include=["metadatas"],
                limit=_CHUNK_SCAN_PAGE_SIZE,
                offset=offset,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Could not read the existing chunk index from ChromaDB at "
                f"offset={offset}. Refusing to continue, because treating the "
                f"collection as empty here would re-ingest the entire library. "
                f"Original error: {exc}"
            ) from exc

        metadatas = page.get("metadatas") or []
        for md in metadatas:
            if not md:
                continue
            pid = md.get("paper_id")
            if pid:
                counts[pid] += 1

        if len(metadatas) < _CHUNK_SCAN_PAGE_SIZE:
            break
        offset += _CHUNK_SCAN_PAGE_SIZE

    return dict(counts)


def _build_chunk_metadata(
    catalog_entry: dict | None,
    paper_id:      str,
    pdf_filename:  str,
    chunk_index:   int,
    chunk_total:   int,
) -> dict:
    """Per-chunk metadata dict accepted by ChromaDB.

    ChromaDB requires metadata values to be primitives (str/int/float/bool/None),
    not lists or dicts. Catalog fields that are lists (authors, sightings) are
    flattened to a string or dropped.
    """
    md: dict[str, str | int | float | bool | None] = {
        "paper_id":     paper_id,
        "source_pdf":   pdf_filename,
        "chunk_index":  chunk_index,
        "chunk_total":  chunk_total,
    }
    if not catalog_entry:
        return md

    for field in ("title", "year", "arxiv_id", "doi", "citation_count"):
        value = catalog_entry.get(field)
        if value is not None:
            md[field] = value

    authors = catalog_entry.get("authors")
    if isinstance(authors, list) and authors:
        md["authors"] = "; ".join(str(a) for a in authors if a)

    fsv = catalog_entry.get("first_seen_via")
    if isinstance(fsv, dict):
        if "engine" in fsv:
            md["first_engine"] = fsv["engine"]
        if "prompt_idx" in fsv:
            md["first_prompt_idx"] = fsv["prompt_idx"]
        if "query" in fsv:
            md["first_query"] = fsv["query"]

    return md


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def ingest(
    resources_dir:          str = "./resources",
    chunk_size:             int = CHUNK_SIZE_TOKENS,
    chunk_overlap:          int = CHUNK_OVERLAP_TOKENS,
    batch_size:             int = BATCH_SIZE,
    embedder:               Embedder | None = None,
    chroma_db_path:         str = CHROMA_DB_PATH,
    chroma_collection_name: str = CHROMA_COLLECTION_NAME,
    pdf_backend:            str = "pdfplumber",
    pdf_converter           = None,
    max_word_length:        int   | None = None,
    ref_marker_max_density: float | None = None,
    ack_marker_min_count:   int   | None = None,
    pipe_char_max_density:  float | None = None,
    force_reingest:         bool  = False,
) -> dict[str, int]:
    """Embed every PDF in *resources_dir*/pdfs/ and upsert into Chroma.

    Idempotent on two axes:
      - chunk IDs are deterministic → upsert never duplicates
      - PDFs whose current chunk count already matches what's in Chroma are
        skipped entirely (no embedding work done)

    Args:
        resources_dir: Root of the downloader output (must contain pdfs/).
        chunk_size:    Tokens per chunk. Defaults to config.CHUNK_SIZE_TOKENS.
        chunk_overlap: Tokens of context shared between neighbours.
        batch_size:    Chunks per embedding forward pass.
        embedder:      Optional pre-loaded Embedder. If None, load_embedder()
                       runs and pays the one-time download/warmup cost.

    Returns:
        Tally of outcomes:
            {"ingested", "skipped_unchanged", "skipped_no_text", "errors"}
    """
    resources_path = Path(resources_dir).resolve()
    pdfs_dir       = resources_path / "pdfs"
    text_dir       = resources_path / "text"

    # Build paper_id -> source path map, preferring text/ over pdfs/. This
    # is the "prefer TeX, fall back to PDF" rule from the engine design:
    # whatever the TeX-source engine wrote wins because pylatexenc produces
    # cleaner prose than pdfplumber.
    files_by_paper: dict[str, Path] = {}
    if text_dir.is_dir():
        for p in sorted(text_dir.iterdir()):
            if p.suffix.lower() in (".txt", ".md") and p.stem not in files_by_paper:
                files_by_paper[p.stem] = p
    text_count = len(files_by_paper)

    if pdfs_dir.is_dir():
        for p in sorted(pdfs_dir.iterdir()):
            if p.suffix.lower() == ".pdf" and p.stem not in files_by_paper:
                files_by_paper[p.stem] = p
    pdf_count = len(files_by_paper) - text_count

    if not files_by_paper:
        print(f"[rag] no source files in {resources_path}; nothing to ingest.")
        return {"ingested": 0, "skipped_unchanged": 0, "skipped_no_text": 0,
                "skipped_empty_after_filter": 0, "errors": 0}

    source_paths = list(files_by_paper.values())

    catalog = _load_catalog(resources_path)

    print(f"[rag] found {len(source_paths)} source file(s) to consider "
          f"({text_count} from text/, {pdf_count} from pdfs/)")
    print(f"[rag] chunk_size={chunk_size}, overlap={chunk_overlap}, batch={batch_size}")

    # Open Chroma first so we can read existing counts before paying the
    # bge-m3 load cost for files that may all already be indexed.
    collection      = get_collection(path=chroma_db_path, name=chroma_collection_name)
    existing_counts = _existing_chunk_counts(collection)
    print(f"[rag] chroma collection '{chroma_collection_name}' at {chroma_db_path} "
          f"(holds {sum(existing_counts.values())} chunks across "
          f"{len(existing_counts)} papers)")

    # Load the tokenizer up front — it's cheap and we need it for chunking
    # every PDF (the chunk-count comparison is what tells us whether to skip).
    # The full model is deferred: if every PDF ends up skipped, we never pay
    # the ~570MB / ~30s model load at all.
    if embedder is not None:
        tokenizer = embedder.tokenizer
    else:
        print(f"[rag] loading bge-m3 tokenizer (cache at ./hf_cache/)...")
        tokenizer = load_tokenizer()

    tally = {
        "ingested":          0,
        "skipped_unchanged": 0,
        "skipped_no_text":   0,
        "skipped_empty_after_filter": 0,
        "errors":            0,
    }

    for source_path in source_paths:
        paper_id = source_path.stem
        entry    = catalog.get(paper_id)

        # ── 0. Fast skip: already indexed → don't even extract ────────────
        # Extraction is the costly step for the marker backend (layout + OCR
        # models), so re-extracting papers already in Chroma would re-pay that
        # on every ingest as the library grows. Skipping by presence keeps an
        # incremental ingest proportional to the *new* PDFs only. Pass
        # force_reingest=True to re-process everything (e.g. after changing
        # chunk_size or upgrading a paper from PDF to cleaner TeX text).
        if not force_reingest and existing_counts.get(paper_id):
            print(f"[rag] skipped (already indexed): {source_path.name}")
            tally["skipped_unchanged"] += 1
            continue

        # ── 1. Extract ────────────────────────────────────────────────────
        # PDFs route through the configured backend (pdfplumber by default,
        # marker if enabled by the caller). Text files always go through
        # the plain-read path regardless of pdf_backend.
        try:
            text = extract_text(
                str(source_path),
                pdf_backend=pdf_backend,
                pdf_converter=pdf_converter,
            )
        except ValueError as exc:
            print(f"[rag] skipped (no extractable text): {source_path.name} — {exc}")
            tally["skipped_no_text"] += 1
            continue
        except Exception as exc:  # noqa: BLE001
            print(f"[rag] ERROR extracting {source_path.name}: {exc}")
            tally["errors"] += 1
            continue

        # ── 2. Document-level cleanup (strip references + TOC lines) ─────
        text = clean_extracted_text(text, verbose=True, name=source_path.name)

        # ── 3. Chunk ──────────────────────────────────────────────────────
        try:
            chunks = chunk_text(text, tokenizer, chunk_size, chunk_overlap)
        except Exception as exc:  # noqa: BLE001
            print(f"[rag] ERROR chunking {source_path.name}: {exc}")
            tally["errors"] += 1
            continue

        if not chunks:
            print(f"[rag] skipped (zero chunks after tokenisation): {source_path.name}")
            tally["skipped_no_text"] += 1
            continue

        # ── 4. Per-chunk quality filter ──────────────────────────────────
        chunks, dropped = filter_chunks(
            chunks,
            max_word_length=max_word_length,
            ref_marker_max_density=ref_marker_max_density,
            ack_marker_min_count=ack_marker_min_count,
            pipe_char_max_density=pipe_char_max_density,
        )
        if dropped:
            print(f"[chunk_filter] {source_path.name}: dropped {dropped} "
                  f"low-quality chunk(s); {len(chunks)} kept")
        if not chunks:
            print(f"[rag] skipped (every chunk filtered out): {source_path.name}")
            tally["skipped_empty_after_filter"] += 1
            continue

        # ── 5. Skip if Chroma already holds the same number of chunks ────
        if existing_counts.get(paper_id) == len(chunks):
            print(f"[rag] skipped (unchanged, {len(chunks)} chunks already indexed): "
                  f"{source_path.name}")
            tally["skipped_unchanged"] += 1
            continue

        # ── 6. Embed ──────────────────────────────────────────────────────
        # First PDF that needs embedding triggers the full model load. Reuse
        # the tokenizer we already have so it isn't loaded twice.
        if embedder is None:
            print(f"[rag] loading bge-m3 model weights...")
            embedder = load_embedder(tokenizer=tokenizer)
            print(f"[rag] embedder ready on device: {embedder.device}")

        try:
            vectors = embed_chunks(chunks, embedder, batch_size=batch_size)
        except Exception as exc:  # noqa: BLE001
            print(f"[rag] ERROR embedding {source_path.name}: {exc}")
            tally["errors"] += 1
            continue

        # ── 7. Index ──────────────────────────────────────────────────────
        total = len(chunks)
        ids       = [make_chunk_id(paper_id, i) for i in range(total)]
        metadatas = [
            _build_chunk_metadata(entry, paper_id, source_path.name, i, total)
            for i in range(total)
        ]

        # Clear any existing chunks for this paper before upserting. Upsert
        # alone would leave orphans when the new chunk count is *fewer* than
        # before — e.g. after tightening filter thresholds. Safe no-op when
        # there's nothing to delete.
        prior_count = existing_counts.get(paper_id, 0)
        if prior_count:
            try:
                collection.delete(where={"paper_id": paper_id})
            except Exception as exc:  # noqa: BLE001
                # Non-fatal: re-upsert will still overwrite the new range.
                # Worst case the tail orphans remain — we just log and proceed.
                print(f"[rag] WARN: could not clear prior chunks for "
                      f"{paper_id} ({exc}); orphan chunks may remain.")

        try:
            index_chunks(ids, vectors, chunks, metadatas, collection)
        except Exception as exc:  # noqa: BLE001
            print(f"[rag] ERROR indexing {source_path.name}: {exc}")
            tally["errors"] += 1
            continue

        # Keep the in-memory count map in sync so subsequent skip checks
        # against the same paper_id in this run reflect what we just wrote.
        existing_counts[paper_id] = total

        delta_msg = (f" (was {prior_count}, now {total})"
                     if prior_count and prior_count != total else "")
        print(f"[rag] embedded {source_path.name}  ({total} chunks){delta_msg}  → indexed")
        tally["ingested"] += 1

    print(f"\n[rag] done. {tally}")
    return tally


if __name__ == "__main__":
    ingest()
