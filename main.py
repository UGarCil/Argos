"""
main.py — example driver for the argos_rag package.

Demonstrates the full Argos lifecycle: configure → search → retrieve.

You do NOT need to import `transformers`, `torch`, or `chromadb` here.
Argos owns the entire heavy stack internally; this script only knows
about the public surface (`Argos`).

Prerequisites
-------------
    pip install -e .

For the planner step:
    LM Studio listening on http://localhost:1234 with `LLM_MODEL` loaded.

For the arxiv_browser engine:
    Chrome installed. Selenium Manager fetches a matching chromedriver
    automatically on first use.

Run
---
    python main.py
"""

from argos_rag import Argos


# ────────────────────────────────────────────────────────────────────────────
# Configuration — edit these for your run
# ────────────────────────────────────────────────────────────────────────────

# Output directories. All default to cwd-relative, so leaving these as-is
# anchors everything to wherever you run `python main.py` from.
RESOURCES_DIR = "./resources"   # PDFs + catalog + manifest
CHROMA_DB_DIR = "./chroma_db"   # persistent vector store
HF_CACHE_DIR  = "./hf_cache"    # bge-m3 weights (HF_HOME redirect)

# LM Studio model used by the research planner
LLM_BACKEND = "lmstudio"
LLM_MODEL   = "google/gemma-4-e4b"

# What the planner should research
PROMPT = "Multi-agent systems application examples in natural sciences, biology and chemistry"

# What to ask of the indexed library after the search
QUERY     = """How are reinforcement learning has been adapted to multi agent systems?"""
N_RESULTS = 10

# Search hyper-parameters
# SEARCH_ENGINES       = ["arxiv_browser_texsource","arxiv_browser", "semanticscholar"]
SEARCH_ENGINES       = ["arxiv_browser_texsource", "semanticscholar"]
NUM_PAPERS_PER_QUERY = 0
TARGET_QUERY_COUNT   = 5 # how many search queries should agent aim for
PLANNER_MAX_ITERS    = 2

# ±k neighbouring chunks pulled around each retrieval hit (same paper) so a
# single cosine match grows into the contiguous passage around it. 0 = off.
NEIGHBOR_WINDOW      = 1

# Phase toggles — flip either off to run only the other half
DO_SEARCH   = True    # gather + ingest new papers for PROMPT
DO_RETRIEVE = True    # query the index for QUERY


# ────────────────────────────────────────────────────────────────────────────
# Driver
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    argos = Argos(
        resources_dir=RESOURCES_DIR,
        chroma_db_dir=CHROMA_DB_DIR,
        hf_cache_dir=HF_CACHE_DIR,
        llm_backend=LLM_BACKEND,
        llm_model=LLM_MODEL,
        search_engines=SEARCH_ENGINES,
        num_papers_per_query=NUM_PAPERS_PER_QUERY,
        target_query_count=TARGET_QUERY_COUNT,
        planner_max_iters=PLANNER_MAX_ITERS,
        neighbor_window=NEIGHBOR_WINDOW,
        pdf_backend="marker",
        max_word_length=50
    )

    if DO_SEARCH:
        print("=" * 60)
        print("Phase 1 — argos.rag_search")
        print("=" * 60)
        summary = argos.rag_search(PROMPT)
        print()
        print(f"Planned queries: {len(summary['plan'])}")
        print(f"Download totals: {summary['download_totals']}")
        if summary.get("ingest_tally"):
            print(f"Ingest tally:    {summary['ingest_tally']}")

    if DO_RETRIEVE:
        print()
        print("=" * 60)
        print(f"Phase 2 — argos.rag_retrieve")
        print(f"Query: {QUERY!r}")
        print("=" * 60)
        results = argos.rag_retrieve(QUERY, n_results=N_RESULTS)

        if not results:
            print("(no chunks returned — is the index empty?)")
            return

        for i, r in enumerate(results, start=1):
            distance = f"{r.distance:.4f}" if r.distance is not None else "n/a"
            print()
            print("─" * 60)
            print(f"Chunk {i}")
            print(f"Title:    {r.metadata.get('title', 'unknown')}")
            print(f"Distance: {distance}")
            print("Text:")
            print(r.text)


if __name__ == "__main__":
    main()
