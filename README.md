# Argos-RAG: an agent-based academic paper scraper with RAG retrieval

<div align="center">
  <img src="./logos/argos.gif" alt="Argos" width="80%">
</div>

Agent-based academic paper scraper with RAG retrieval over the gathered library.

`Argos` is a single class that owns the full pipeline:

1. **Plan** — an LLM-driven research planner turns a high-level prompt into a structured list of search queries.
2. **Search + download** — each query is run against arxiv (API), Semantic Scholar, and/or arxiv via a selenium-driven browser session. Duplicate papers across engines collapse to a single PDF.
3. **Ingest** — every PDF is chunked with bge-m3's tokenizer, embedded with `BAAI/bge-m3`, and upserted into a persistent ChromaDB collection.
4. **Retrieve** — natural-language queries are embedded with the same model and the nearest chunks are returned with their bibliographic metadata.

## Installation

```bash
git clone https://github.com/UGarCil/Argos.git
cd Argos
pip install -e .
```

### Optional extras

- **`[pdf-quality]`** — installs `marker-pdf` for ML-based PDF text extraction. Recommended for any corpus that includes PDF-only papers (no TeX source on arxiv). Produces much cleaner output than the default `pdfplumber` backend on tight-kerned, multi-column academic PDFs (preserved word boundaries, sectional structure, tables, equations), but downloads ~3-5 GB of model weights on first use and runs roughly 5–10× slower per page.

  ```bash
  pip install -e ".[pdf-quality]"
  ```

  Enable in [`main.py`](main.py) with `pdf_backend="marker"`:

  ```python
  argos = Argos(
      ...,
      pdf_backend="marker",   # default is "pdfplumber"
  )
  ```

  Both marker's surya-ocr weights and bge-m3 share the same `hf_cache/` directory you've already configured (`MODEL_CACHE_DIR` and `HF_HOME` are both set by `Argos.__init__`).

- **`[dev]`** — installs `pytest` and `ruff` for development.

  ```bash
  pip install -e ".[dev]"
  ```

Extras can be combined: `pip install -e ".[pdf-quality,dev]"`.

### Runtime prerequisites

- **LM Studio** running locally on `http://localhost:1234` with a chat model loaded (default: `google/gemma-4-e4b`). Used by the research planner.
- **Chrome** installed on the system (only when `arxiv_browser` or `arxiv_browser_texsource` is in the engine list — Selenium Manager fetches the matching chromedriver automatically).
- A few GB of disk space for the bge-m3 weights (~570 MB), downloaded PDFs, and — if you opt into `[pdf-quality]` — surya-ocr / marker weights (~3-5 GB).

## Quick start

The repo ships with [`main.py`](main.py) — a one-file driver that exercises the full lifecycle. Edit the configuration block at the top, then:

```bash
python main.py
```

You'll only ever touch the constants near the top of the file:

```python
LLM_MODEL = "google/gemma-4-e4b"
PROMPT    = "Multi-agent reinforcement learning for traffic signal control"
QUERY     = "How is coordination achieved between agents?"

DO_SEARCH   = True   # plan → download → ingest
DO_RETRIEVE = True   # query the index
```

Flip `DO_SEARCH = False` once your library is built so subsequent runs only iterate on retrieval.

## Programmatic usage

### Build / extend the RAG library

```python
from argos_rag import Argos

argos = Argos(
    resources_dir="./resources",
    chroma_db_dir="./chroma_db",
    hf_cache_dir="./hf_cache",
    llm_backend="lmstudio",
    llm_model="google/gemma-4-e4b",
    search_engines=["arxiv_browser", "semanticscholar"],
    num_papers_per_query=5,
)

argos.rag_search("Multi-agent reinforcement learning for traffic signal control")
```

`rag_search` plans queries, downloads matching PDFs, and ingests them into ChromaDB. Re-running on the same prompt is idempotent: papers already on disk are skipped, and chunks already indexed (with matching count) are skipped too.

### Query the library

```python
results = argos.rag_retrieve(
    "How is coordination achieved between agents?",
    n_results=5,
)
for r in results:
    print(r.distance, r.metadata.get("title"))
    print(r.text[:300])
    print()
```

`rag_retrieve` returns a list of `ChunkResult` objects (`.text`, `.metadata`, `.distance`), ordered by ascending cosine distance. The retriever and the ingestor share the same bge-m3 model instance so it's loaded at most once per `Argos` object.

You do **not** need to import `transformers`, `torch`, or `chromadb` in your own code — Argos owns the entire heavy stack internally.

## On-disk layout

Three directories, all configurable per-instance:

```
./resources/
  research_plan.json     — planner output for the most recent rag_search
  prompt_index.json      — prompt_idx → query metadata
  pdfs/<paper_id>.pdf    — single deduped pool of PDFs
  catalog.json           — paper_id → bibliographic metadata + sightings
  manifest.jsonl         — append-only: one line per (engine, prompt, paper) sighting

./chroma_db/             — persistent ChromaDB (chroma.sqlite3 + HNSW index)

./hf_cache/              — HuggingFace model weights cache (HF_HOME)
```

All three default to the **caller's current working directory**, so scripts can run in their own scratch directories without polluting `$HOME`.

## Configuration reference

| Parameter (kwarg)              | Default                                | Purpose                                                                  |
|--------------------------------|----------------------------------------|--------------------------------------------------------------------------|
| `resources_dir`                | `./resources`                          | Where PDFs, catalog, and manifest land                                   |
| `chroma_db_dir`                | `./chroma_db`                          | Persistent ChromaDB directory                                            |
| `hf_cache_dir`                 | `./hf_cache`                           | HuggingFace cache (`HF_HOME` redirect target)                            |
| `llm_backend`                  | `"lmstudio"`                           | One of: `"lmstudio"`, `"claude"`, `"gpt"` (only lmstudio is wired so far) |
| `llm_model`                    | `"google/gemma-4-e4b"`                 | Model id within the backend                                              |
| `search_engines`               | `("arxiv_browser", "semanticscholar")` | Engines to traverse, in order                                            |
| `num_papers_per_query`         | `5`                                    | Max PDFs per (engine, query) pair                                        |
| `target_query_count`           | `5`                                    | Queries the planner should aim for                                       |
| `planner_max_iters`            | `2`                                    | Critique→refine rounds in the planner                                    |
| `semantic_scholar_api_key`     | `None`                                 | Raises the S2 rate limit                                                 |
| `embedding_model`              | `"BAAI/bge-m3"`                        | Embedder + retriever model (must match between runs)                     |
| `chunk_size`                   | `512`                                  | Tokens per chunk                                                         |
| `chunk_overlap`                | `64`                                   | Tokens of context shared between adjacent chunks                         |
| `pdf_backend`                  | `"pdfplumber"`                         | `"pdfplumber"` (fast, built-in) or `"marker"` (ML-based, much cleaner output; requires `pip install -e ".[pdf-quality]"`) |
| `max_word_length`              | `None` (config default `30`)           | Drop chunks whose longest unbroken letter run exceeds this. Raise for biosequence-heavy corpora. |
| `ref_marker_max_density`       | `None` (config default `1.5`)          | Drop chunks whose reference-citation marker density exceeds this. Raise for citation-dense reviews. |
| `ack_marker_min_count`         | `None` (config default `3`)            | Drop chunks with at least this many acknowledgments / funding markers. Raise if body text discusses funders extensively. |
| `pipe_char_max_density`        | `None` (config default `2.0`)          | Drop chunks whose `\|` density exceeds this (markdown-table residue). |

## Project structure

```
Argos/
├── main.py                    # example driver (edit + run)
├── pyproject.toml             # setuptools, src/ layout
├── README.md
└── src/
    └── argos_rag/
        ├── __init__.py        # exports Argos, ChunkResult, RAGRetriever
        ├── argos.py           # the Argos class
        ├── hf_cache.py        # HF_HOME + MODEL_CACHE_DIR configuration
        ├── paper_store.py     # deduped PDF + text pool + manifest
        ├── rag_retriever.py   # query-time wrapper around bge-m3 + Chroma
        ├── agents/            # research_planner, paper_renamer
        ├── llm_entrypoints/   # lmstudio backend (+ factory for future backends)
        ├── search_engines/    # arxiv, arxiv_browser, arxiv_browser_texsource, semantic_scholar
        └── rag/               # config, chunker, chunk_filter, text_filter,
                               # embedder, vector_store, ingestor
```

## Notes

- The HuggingFace cache (`HF_HOME`) is set by `Argos.__init__` **before** any `transformers` import runs in the process. The same call also sets `MODEL_CACHE_DIR` so marker's surya-ocr weights land under `hf_cache/datalab_models/` rather than `%LOCALAPPDATA%/datalab/...`. Construct an `Argos` first if you want to pin either to a custom location.
- bge-m3's tokenizer/model is lazy-loaded on the first `rag_search` or `rag_retrieve` call, and shared between them. Marker is similarly lazy — its 3-5 GB of weights only load if `pdf_backend="marker"` and at least one PDF needs extracting.
- The `arxiv_browser` engine exists to dodge HTTP 429 rate-limits that hit the arxiv API + PDF endpoint. It opens a real Chrome session and downloads via the browser. Toggle `HEADLESS = True` in [`src/argos_rag/search_engines/arxiv_browser_downloader.py`](src/argos_rag/search_engines/arxiv_browser_downloader.py) to hide the window.
- The `arxiv_browser_texsource` engine downloads the LaTeX source from arxiv's `/e-print/` endpoint, converts it to plain text via `pylatexenc`, and stores the result under `resources/text/<paper_id>.txt`. The ingestor prefers `text/` over `pdfs/` when both exist for a paper, since LaTeX-derived text is generally cleaner than any PDF-extracted text.
- Re-ingesting an existing library is cheap: chunk IDs are deterministic, the ingestor skips PDFs whose chunk count matches what Chroma already holds, and a delete-then-upsert step on count mismatch keeps the index free of orphan chunks when filter thresholds change.
