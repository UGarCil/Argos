"""
argos.py
--------
`Argos` is the single user-facing entry point for the argos_rag package.

One instance owns:
    - the HuggingFace cache directory (configured before transformers loads)
    - the Chroma vector store path + collection
    - the resources directory (PDFs + catalog + manifest)
    - the LLM backend choice + model id (for the research planner)
    - the embedder bundle (lazy-loaded on first use, shared across both methods)

Two public methods:
    argos.rag_search(prompt, ...)      — plan queries, download papers, ingest
    argos.rag_retrieve(query, ...)     — query the existing Chroma index

Defaults
--------
Every path argument defaults to a cwd-relative location (`./resources`,
`./chroma_db`, `./hf_cache`). This means a script that does

    from argos_rag import Argos
    argos = Argos()

uses the caller's current working directory for all state. Pass explicit
paths to anchor state somewhere else.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from . import hf_cache

if TYPE_CHECKING:
    from .rag.embedder import Embedder
    from .rag_retriever import ChunkResult


# ---------------------------------------------------------------------------
# Defaults — mirrors of the legacy main.py constants. Override per-instance
# via the Argos constructor or per-call via method kwargs.
# ---------------------------------------------------------------------------

DEFAULT_RESOURCES_DIR = "./resources"
DEFAULT_CHROMA_DB_DIR = "./chroma_db"
DEFAULT_HF_CACHE_DIR  = "./hf_cache"

DEFAULT_LLM_BACKEND = "lmstudio"
DEFAULT_LLM_MODEL   = "google/gemma-4-e4b"

DEFAULT_SEARCH_ENGINES = ("arxiv_browser", "semanticscholar")

DEFAULT_NUM_PAPERS_PER_QUERY = 5
DEFAULT_TARGET_QUERY_COUNT   = 5
DEFAULT_PLANNER_MAX_ITERS    = 2

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_CHUNK_SIZE      = 512
DEFAULT_CHUNK_OVERLAP   = 64

# Default ±k chunks pulled around each retrieval hit (same paper) so one cosine
# match grows into the contiguous passage around it. 0 = no expansion (the
# nearest-neighbour-only behaviour). Override per-instance or per rag_retrieve call.
DEFAULT_NEIGHBOR_WINDOW = 0

# PDF extraction backend. "pdfplumber" is fast + dependency-free but loses
# word boundaries on tight-kerned multi-column PDFs. "marker" produces much
# cleaner output (real word boundaries, preserved structure) but is ~5-10x
# slower per page and requires `pip install argos_rag[pdf-quality]`.
DEFAULT_PDF_BACKEND = "pdfplumber"

# Longest unbroken alphabetic run a chunk may contain before chunk_filter
# drops it. Catches PDF-extraction pathologies where word boundaries are
# lost ("Incorporatinglightweight..."). 30 is conservative for English-only
# corpora; raise to ~50 if your corpus includes raw biosequence dumps.
# None = use chunk_filter's config default.
DEFAULT_MAX_WORD_LENGTH: int | None = None

# Reference-marker density threshold (matches per 100 chars) above which a
# chunk is treated as bibliography residue and dropped. Defense in depth
# behind text_filter.strip_references for cases where the heading wasn't
# detected. None = use chunk_filter's config default (1.5).
DEFAULT_REF_MARKER_MAX_DENSITY: float | None = None

# Acknowledgments-marker count above which a chunk is treated as back-matter
# (acknowledgments, review statement, funding declaration, author contribs)
# and dropped. Count-based (not density-based) because ack markers are
# sparse — see chunk_filter.is_low_quality for the rationale. None = use
# chunk_filter's config default (3).
DEFAULT_ACK_MARKER_MIN_COUNT: int | None = None

# Pipe-character density (`|` per 100 chars) above which a chunk is treated
# as markdown-table residue. Catches marker's output for table-heavy pages
# that the chunker split across cells. None = use chunk_filter's config
# default (2.0).
DEFAULT_PIPE_CHAR_MAX_DENSITY: float | None = None


# ---------------------------------------------------------------------------
# Argos
# ---------------------------------------------------------------------------

class Argos:
    """Stateful entry point for both halves of the argos_rag pipeline."""

    def __init__(
        self,
        *,
        # ── output paths (cwd-relative by default) ──────────────────────
        resources_dir: str | os.PathLike = DEFAULT_RESOURCES_DIR,
        chroma_db_dir: str | os.PathLike = DEFAULT_CHROMA_DB_DIR,
        hf_cache_dir:  str | os.PathLike = DEFAULT_HF_CACHE_DIR,

        # ── LLM (research planner) ──────────────────────────────────────
        llm_backend:  str        = DEFAULT_LLM_BACKEND,
        llm_model:    str        = DEFAULT_LLM_MODEL,
        llm_base_url: str | None = None,

        # ── search behavior ─────────────────────────────────────────────
        search_engines:           list[str] | tuple[str, ...] = DEFAULT_SEARCH_ENGINES,
        num_papers_per_query:     int = DEFAULT_NUM_PAPERS_PER_QUERY,
        target_query_count:       int = DEFAULT_TARGET_QUERY_COUNT,
        planner_max_iters:        int = DEFAULT_PLANNER_MAX_ITERS,
        semantic_scholar_api_key: str | None = None,

        # ── RAG / embedding behavior ────────────────────────────────────
        embedding_model:        str           = DEFAULT_EMBEDDING_MODEL,
        chunk_size:             int           = DEFAULT_CHUNK_SIZE,
        chunk_overlap:          int           = DEFAULT_CHUNK_OVERLAP,
        neighbor_window:        int           = DEFAULT_NEIGHBOR_WINDOW,
        pdf_backend:            str           = DEFAULT_PDF_BACKEND,
        max_word_length:        int   | None  = DEFAULT_MAX_WORD_LENGTH,
        ref_marker_max_density: float | None  = DEFAULT_REF_MARKER_MAX_DENSITY,
        ack_marker_min_count:   int   | None  = DEFAULT_ACK_MARKER_MIN_COUNT,
        pipe_char_max_density:  float | None  = DEFAULT_PIPE_CHAR_MAX_DENSITY,
        free_pdf_converter_after_ingest: bool = False,
    ) -> None:
        """Store config, configure the HF cache, and prepare lazy slots.

        The embedder is NOT loaded here — it's lazy-loaded on the first
        `rag_search` or `rag_retrieve` call so a quick instantiation
        doesn't pay the bge-m3 download/load cost.
        """
        # ── normalise paths (relative inputs stay relative to caller cwd) ─
        self.resources_dir = Path(resources_dir)
        self.chroma_db_dir = Path(chroma_db_dir)
        self.hf_cache_dir  = Path(hf_cache_dir)

        # Configure HF_HOME before anything in the process touches transformers.
        # The transformers/huggingface_hub libraries resolve the cache path on
        # their first call and pin that resolution, so this MUST happen before
        # any lazy import in load_tokenizer / load_embedder.
        self.hf_cache_dir = hf_cache.configure(self.hf_cache_dir)

        # ── LLM config ──────────────────────────────────────────────────
        self.llm_backend  = llm_backend
        self.llm_model    = llm_model
        self.llm_base_url = llm_base_url

        # ── search config ──────────────────────────────────────────────
        self.search_engines           = list(search_engines)
        self.num_papers_per_query     = num_papers_per_query
        self.target_query_count       = target_query_count
        self.planner_max_iters        = planner_max_iters
        self.semantic_scholar_api_key = semantic_scholar_api_key

        # ── RAG config ──────────────────────────────────────────────────
        self.embedding_model        = embedding_model
        self.chunk_size             = chunk_size
        self.chunk_overlap          = chunk_overlap
        self.neighbor_window        = neighbor_window
        self.pdf_backend            = pdf_backend
        self.max_word_length        = max_word_length
        self.ref_marker_max_density = ref_marker_max_density
        self.ack_marker_min_count   = ack_marker_min_count
        self.pipe_char_max_density  = pipe_char_max_density
        # When True, drop the marker converter (and free its VRAM) after each
        # ingestion. Useful when a co-located LLM server needs the GPU back;
        # costs a converter reload on the next ingest. Default False keeps the
        # converter resident across ingests (fast for back-to-back bulk runs).
        self._free_pdf_converter_after_ingest = free_pdf_converter_after_ingest

        # ── lazy state ──────────────────────────────────────────────────
        # The bge-m3 bundle, the marker converter, and the RAGRetriever are
        # created on demand so a configuration-only instantiation is cheap.
        self._embedder:      "Embedder | None" = None
        self._retriever      = None  # type: ignore[var-annotated]
        # Pre-loaded marker pdf converter, only populated when
        # pdf_backend == "marker" AND a rag_search actually needs to read PDFs.
        self._pdf_converter  = None

    # ── internal helpers ──────────────────────────────────────────────────

    def _ensure_embedder(self) -> "Embedder":
        """Load bge-m3 once per Argos instance; return the shared bundle."""
        if self._embedder is None:
            from .rag.embedder import load_embedder
            print(f"[argos] loading embedder ({self.embedding_model})...")
            self._embedder = load_embedder(model_name=self.embedding_model)
            print(f"[argos] embedder ready on device: {self._embedder.device}")
        return self._embedder

    def _ensure_pdf_converter(self):
        """Load marker's PDF converter once per Argos instance.

        Returns None when pdf_backend != "marker" so the ingestor falls
        back to pdfplumber without further branching.

        Marker is heavy (~3-5GB of model weights on first run, several
        seconds to instantiate on subsequent runs). We hold the loaded
        converter on the Argos instance so multiple rag_search() calls
        share the cost.
        """
        if self.pdf_backend != "marker":
            return None
        if self._pdf_converter is None:
            from .rag.chunker import load_marker_converter
            self._pdf_converter = load_marker_converter()
        return self._pdf_converter

    def _release_pdf_converter(self) -> None:
        """Drop the cached marker converter and return its VRAM to the GPU.

        Marker's surya models occupy several GB; held resident they starve a
        co-located LLM server (e.g. LM Studio on the same card). Dropping the
        reference and emptying the CUDA allocator's cache hands that memory back
        to the driver so other processes can use it. The converter reloads on
        the next ingest. No-op when nothing is loaded.
        """
        if self._pdf_converter is None:
            return
        self._pdf_converter = None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 — freeing is best-effort
            pass
        print("[argos] released marker converter (freed GPU memory)")

    # ── public: gather + ingest ───────────────────────────────────────────

    def rag_search(
        self,
        prompt: str,
        *,
        num_papers_per_query: int | None = None,
        target_query_count:   int | None = None,
        planner_max_iters:    int | None = None,
        search_engines:       list[str] | None = None,
        run_rag_ingestion:    bool = True,
        force_reingest:       bool = False,
    ) -> dict:
        """Plan queries → download papers → (optionally) embed + index.

        Per-call kwargs override the instance defaults but don't mutate them,
        so the same Argos object can drive different runs.

        Args:
            prompt:               High-level research question.
            num_papers_per_query: Max PDFs per (engine, query) pair.
            target_query_count:   Queries the planner should aim for.
            planner_max_iters:    Critique→refine rounds in the planner.
            search_engines:       Engines to traverse, in order.
            run_rag_ingestion:    Set False to download only (skip embed/index).
            force_reingest:       Re-extract + re-embed every PDF, including
                                  papers already indexed. Default False skips
                                  already-indexed papers before extraction (cheap
                                  incremental ingest — essential for the marker
                                  backend). Use True after a chunk_size change.

        Returns:
            Summary dict with `plan` (list of queries), `download_totals`
            (per-outcome counts across engines), and (if ingested) `ingest_tally`.
        """
        # Resolve effective per-call config.
        num_papers   = num_papers_per_query if num_papers_per_query is not None else self.num_papers_per_query
        target_count = target_query_count   if target_query_count   is not None else self.target_query_count
        max_iters    = planner_max_iters    if planner_max_iters    is not None else self.planner_max_iters
        engines      = list(search_engines) if search_engines       is not None else list(self.search_engines)

        # ── Step 1 — plan ─────────────────────────────────────────────────
        from .agents.research_planner import plan_queries
        plan_path = self.resources_dir / "research_plan.json"
        self.resources_dir.mkdir(parents=True, exist_ok=True)

        print(f"[argos] planning queries with {self.llm_backend} ({self.llm_model})...")
        plan = plan_queries(
            user_prompt=prompt,
            llm_name=self.llm_backend,
            llm_model=self.llm_model,
            llm_base_url=self.llm_base_url,
            engines=engines,
            target_count=target_count,
            max_iterations=max_iters,
            output_path=str(plan_path),
        )
        if not plan:
            print("[argos] planner returned no queries; aborting.")
            return {"plan": [], "download_totals": {}, "ingest_tally": None}

        # ── Step 2 — prompt-index for traceability ────────────────────────
        self._write_prompt_index(plan, self.resources_dir / "prompt_index.json")

        # ── Step 3 — download via each (engine, query) pair ───────────────
        from .paper_store import PaperStore
        store = PaperStore(str(self.resources_dir))
        totals = {"downloaded": 0, "already_in_store": 0, "failed": 0}

        for engine in engines:
            print(f"\n{'#' * 60}\n# Engine: {engine}\n{'#' * 60}")
            for idx, item in enumerate(plan):
                query = item["query"]
                hints = item.get("engine_hints") or engines
                if engine not in hints:
                    print(f"[{engine}] skip prompt_{idx} (not hinted): {query!r}")
                    continue
                print(f"\n--- [{engine}] prompt_{idx}: {query!r} ---")
                tally = self._dispatch_engine(engine, query, num_papers, store, idx)
                for k, v in tally.items():
                    totals[k] = totals.get(k, 0) + v

        print(f"\n[argos] download totals: {totals}")

        # ── Step 4 — RAG ingestion (optional) ─────────────────────────────
        ingest_tally = None
        if run_rag_ingestion:
            print(f"\n{'#' * 60}\n# RAG ingestion\n{'#' * 60}")
            from .rag.ingestor import ingest
            ingest_tally = ingest(
                resources_dir=str(self.resources_dir),
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                embedder=self._ensure_embedder(),
                chroma_db_path=str(self.chroma_db_dir),
                pdf_backend=self.pdf_backend,
                pdf_converter=self._ensure_pdf_converter(),
                max_word_length=self.max_word_length,
                ref_marker_max_density=self.ref_marker_max_density,
                ack_marker_min_count=self.ack_marker_min_count,
                pipe_char_max_density=self.pipe_char_max_density,
                force_reingest=force_reingest,
            )

        # New chunks were just written to Chroma and new rows to catalog.json.
        # Drop the cached retriever so the next rag_retrieve rebuilds against the
        # fresh index + catalog (cheap — the embedder is reused). Without this a
        # search-then-retrieve in one session would miss everything just ingested.
        if run_rag_ingestion:
            self._retriever = None
            # Optionally hand marker's GPU memory back (e.g. to a co-located LLM
            # server) now that ingestion is done. Reloads on the next ingest.
            if self._free_pdf_converter_after_ingest:
                self._release_pdf_converter()

        return {
            "plan":            plan,
            "download_totals": totals,
            "ingest_tally":    ingest_tally,
        }

    # ── public: retrieve ──────────────────────────────────────────────────

    def rag_retrieve(
        self,
        query: str,
        n_results: int = 5,
        neighbor_window: int | None = None,
    ) -> list["ChunkResult"]:
        """Return the *n_results* chunks nearest to *query*, plus their neighbours.

        Shares the embedder with `rag_search` so the bge-m3 model is loaded
        at most once per Argos instance.

        Args:
            query:           Natural-language question or keyword phrase.
            n_results:       Number of cosine *seed* hits to retrieve.
            neighbor_window: ±k same-paper chunks pulled around each seed so a
                             hit grows into its contiguous passage. None uses the
                             instance default (``self.neighbor_window``); 0 means
                             seeds only. The return list therefore holds the
                             seeds plus their neighbour chunks (distance=None).

        Raises ValueError if *query* is empty / whitespace.
        """
        if self._retriever is None:
            from .rag_retriever import RAGRetriever
            self._retriever = RAGRetriever(
                chroma_path=str(self.chroma_db_dir),
                embedder=self._ensure_embedder(),
                resources_dir=str(self.resources_dir),
            )
        window = self.neighbor_window if neighbor_window is None else neighbor_window
        seeds = self._retriever.retrieve(query, n_results=n_results)
        if window and window > 0:
            return self._retriever.expand_with_neighbors(seeds, window)
        return seeds

    # ── internals ─────────────────────────────────────────────────────────

    def _dispatch_engine(
        self,
        engine:     str,
        query:      str,
        num_papers: int,
        store,
        prompt_idx: int,
    ):
        """Route one (engine, query) call to its downloader.

        Kept inline rather than in a separate module so the engine→module
        mapping lives next to Argos and is easy to extend.
        """
        if engine == "arxiv":
            from .search_engines import arxiv_downloader
            return arxiv_downloader.run(query, num_papers, store, prompt_idx)
        if engine == "semanticscholar":
            from .search_engines import semantic_scholar_downloader
            return semantic_scholar_downloader.run(
                query, num_papers, store, prompt_idx,
                api_key=self.semantic_scholar_api_key,
            )
        if engine == "arxiv_browser":
            from .search_engines import arxiv_browser_downloader
            return arxiv_browser_downloader.run(query, num_papers, store, prompt_idx)
        if engine == "arxiv_browser_texsource":
            from .search_engines import arxiv_browser_texsource_downloader
            return arxiv_browser_texsource_downloader.run(query, num_papers, store, prompt_idx)
        raise ValueError(f"Unknown search engine: {engine}")

    def _write_prompt_index(self, plan: list[dict], path: Path) -> None:
        """Persist prompt_idx → query metadata for downstream traceability."""
        import json
        path.parent.mkdir(parents=True, exist_ok=True)
        index = {
            f"prompt_{idx}": {
                "query":        item["query"],
                "rationale":    item.get("rationale", ""),
                "engine_hints": item.get("engine_hints", []),
            }
            for idx, item in enumerate(plan)
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, ensure_ascii=False)
        print(f"[argos] wrote prompt index to {path}")
