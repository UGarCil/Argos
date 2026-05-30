# RAGRetriever — Implementation Specification

**Project:** paperScrapper  
**Module:** `rag_retriever.py`  
**Depends on:** `rag/embedder.py`, `rag/vector_store.py`  
**Author:** *(your name)*  
**Status:** Ready for implementation

---

## Overview

`RAGRetriever` is the entry point to the RAG ecosystem. It is a single-responsibility
class that owns the connection to bge-m3 and ChromaDB, and exposes one public method
— `retrieve()` — to any agent that needs grounded context from the paper library.

Agents never interact with bge-m3 or ChromaDB directly. They instantiate
`RAGRetriever` once and call `retrieve()`. What comes back is plain Python —
an ordered list of `ChunkResult` objects — ready to be formatted into an LLM
context window.

```
                 ┌──────────────────────────────────┐
                 │           RAGRetriever            │
                 │                                   │
  agent ──────►  │  retrieve(query, n_results)       │
                 │      │                            │
                 │      ├─ _embed_query(query)        │
                 │      │       └─ bge-m3 forward pass│
                 │      │                            │
                 │      └─ collection.query(vector)  │
                 │              └─ HNSW cosine search │
                 │                                   │
  agent  ◄─────  │  list[ChunkResult]                │
                 └──────────────────────────────────┘
```

This module is intentionally **read-only**. It never writes to ChromaDB.
All writes happen in `rag/ingestor.py`.

---

## File Location

```
rag_retriever.py          ← this module (project root, alongside main.py)

rag/
├── embedder.py           ← load_embedder(), embed_chunks(), Embedder dataclass
├── vector_store.py       ← get_collection(), CHROMA_DB_PATH, CHROMA_COLLECTION_NAME
├── ingestor.py
└── chunker.py

resources/
└── chroma_db/            ← persistent ChromaDB written by ingestor
```

---

## Dependencies

No new packages are required beyond what the RAG ingestor already installs:

```bash
pip install transformers torch chromadb
```

---

## Configuration

`RAGRetriever` has no module-level constants of its own. It inherits two
constants from existing modules — import them, do not redefine them:

| Constant | Source module | Value | Description |
|---|---|---|---|
| `EMBEDDING_MODEL_NAME` | `rag.embedder` | `"BAAI/bge-m3"` | Model used for both ingestion and query embedding |
| `CHROMA_DB_PATH` | `rag.vector_store` | `"./chroma_db"` | Path to the persistent ChromaDB directory |
| `CHROMA_COLLECTION_NAME` | `rag.vector_store` | `"papers location"` | Collection name inside ChromaDB |

Importing these rather than duplicating them is the hard requirement discussed
in the design — a single source of truth guarantees ingestion and retrieval
always use the same model and the same collection.

---

## Return Type — `ChunkResult`

Define this as a `dataclass` above the `RAGRetriever` class.

Each `ChunkResult` represents one retrieved chunk of text from a paper, along
with its source metadata and its distance from the query vector.

### Fields

| Field | Type | Description |
|---|---|---|
| `text` | `str` | The raw chunk string stored during ingestion. This is what gets pasted into the LLM context window. |
| `metadata` | `dict[str, Any]` | Bibliographic fields from `catalog.json`: `title`, `authors`, `arxiv_id`, `doi`, `year`, `citation_count`, `chunk_index`, `chunk_total`. Always a dict; may be empty. |
| `distance` | `float \| None` | Cosine distance from the query vector. Range: `[0, 2]`. Lower = more relevant. `0` = identical vectors. `None` if ChromaDB did not return distances. |

### `__repr__`

Implement a concise repr for debugging:

```
ChunkResult(title='Attention Is All You Need', distance=0.1823, text='Multi-head attention allows...'…)
```

Fields: `title` from metadata (fallback `"untitled"`), formatted distance (4 decimal
places, or `"n/a"`), first 80 characters of text with newlines replaced by spaces.

---

## Class — `RAGRetriever`

### Constructor

```python
def __init__(
    self,
    chroma_path:     str = CHROMA_DB_PATH,
    collection_name: str = CHROMA_COLLECTION_NAME,
    embedder:        Embedder | None = None,
) -> None:
```

**Behaviour:**

1. If `embedder` is `None`, call `load_embedder()` from `rag.embedder`. This pays
   the one-time cost of downloading (~570 MB, first run only) and loading bge-m3
   into memory. Store the result as `self._embedder`.
2. If an `Embedder` is passed in, store it directly. This allows a caller that
   has already loaded bge-m3 for ingestion to reuse the same model object without
   loading it a second time.
3. Call `get_collection(path, name)` from `rag.vector_store` and store the handle
   as `self._collection`.
4. Print progress lines so the caller can see what is happening:
   ```
   [retriever] loading embedder (BAAI/bge-m3)...
   [retriever] embedder ready on device: cpu
   [retriever] connected to ChromaDB collection 'papers' at ./chroma_db
   ```

**Shared embedder pattern** — the constructor's `embedder` parameter exists
specifically for this use case in `main.py`:

```python
embedder  = load_embedder()           # loaded once
ingest(resources_dir, embedder=embedder)
retriever = RAGRetriever(embedder=embedder)   # reuses the same weights
```

---

### Public method — `retrieve`

```python
def retrieve(self, query: str, n_results: int = 5) -> list[ChunkResult]:
```

**This is the only method agents call.**

**Arguments:**

- `query` — natural language question or keyword string. Raises `ValueError` if
  empty or whitespace-only.
- `n_results` — number of chunks to return (default 5). Guidelines:
  - `3–5` for focused single-question answering
  - `10–20` for summarisation tasks needing broader coverage

**Behaviour:**

1. Validate that `query` is non-empty; raise `ValueError` if not.
2. Call `self._embed_query(query)` to produce a 1024-d query vector.
3. Call `self._collection.query(query_embeddings=[query_vector], n_results=n_results, include=["documents", "metadatas", "distances"])`.
4. Call `self._parse_results(raw)` and return the result.

**Returns:**

Ordered list of `ChunkResult`, nearest (most relevant) chunk first.
Returns an empty list if the collection is empty or `n_results` is 0.

---

### Private method — `_embed_query`

```python
def _embed_query(self, query: str) -> list[float]:
```

Produces the 1024-d unit-norm query vector. Uses the same mean-pool + L2-normalise
pipeline as `rag/embedder.py` — this is mandatory; any deviation would place the
query vector in a subtly different space from the stored chunk vectors.

**bge-m3 query prefix:**

bge-m3 is an *asymmetric* retrieval model. Chunks are embedded as plain text during
ingestion. Queries should be prefixed with:

```
"Represent this sentence for searching relevant passages: {query}"
```

This instruction prefix is a recommendation from the BAAI authors and measurably
improves recall on retrieval benchmarks. The ingestor does **not** need to change —
only queries receive the prefix.

**Steps:**

1. Prepend the instruction prefix to `query`.
2. Tokenise with `padding=True, truncation=True, max_length=512, return_tensors="pt"`.
   Move encoded inputs to `self._embedder.device`.
3. Run a forward pass under `torch.no_grad()`.
4. Apply attention-mask-weighted mean pooling to `output.last_hidden_state`:
   ```python
   mask_exp = mask.unsqueeze(-1).expand(hidden.size()).float()
   pooled   = torch.sum(hidden * mask_exp, dim=1) / torch.clamp(mask_exp.sum(1), min=1e-9)
   ```
5. L2-normalise: `F.normalize(pooled, p=2, dim=1)`.
6. Return as a plain Python list: `.cpu().squeeze(0).tolist()`.

**Note:** `squeeze(0)` removes the batch dimension (we embedded a single string,
so the shape is `[1, 1024]` before squeezing and `[1024]` after).

---

### Private static method — `_parse_results`

```python
@staticmethod
def _parse_results(raw: dict) -> list[ChunkResult]:
```

Converts ChromaDB's raw query response into `ChunkResult` objects.

**ChromaDB response shape:**

ChromaDB's `collection.query()` returns parallel lists wrapped in an outer list
because the API supports batched queries. Since we always send one query, unpack
the outer list with `[0]`:

```python
documents = (raw.get("documents") or [[]])[0]   # list[str]
metadatas = (raw.get("metadatas") or [[]])[0]   # list[dict]
distances = (raw.get("distances") or [[]])[0]   # list[float]
```

Zip the three lists together. For each triple, construct a `ChunkResult`:
- `text`     = the document string (fallback `""` if None)
- `metadata` = the metadata dict (fallback `{}` if None)
- `distance` = the float distance value

Return the resulting list. Order is preserved — ChromaDB returns results sorted
by ascending distance (nearest first) and that order must not be changed.

---

## Usage Example

```python
from rag_retriever import RAGRetriever

# Instantiate once — loads bge-m3 and opens ChromaDB
retriever = RAGRetriever()

# Query
results = retriever.retrieve(
    "How do multi-agent systems coordinate in traffic signal control?",
    n_results=5,
)

# Inspect
for r in results:
    print(r.distance, r.metadata.get("title"))
    print(r.text[:300])
    print()
```

Typical output:

```
0.1241  'Multi-Agent Reinforcement Learning for Traffic Signal Control'
Agents observe local queue lengths and communicate via a shared reward...

0.1587  'Cooperative MARL with Communication Constraints'
Coordination emerges from decentralised policies that share...
```

---

## Integration with `main.py`

The retriever is not called from `main.py` directly — `main.py` orchestrates
downloading and ingestion. The retriever is instantiated by whatever agent
needs grounded answers. A typical agent integration looks like:

```python
from rag_retriever import RAGRetriever

class ResearchAnswerAgent:
    def __init__(self, llm, retriever: RAGRetriever):
        self.llm       = llm
        self.retriever = retriever

    def answer(self, question: str) -> str:
        chunks   = self.retriever.retrieve(question, n_results=5)
        context  = "\n\n".join(
            f"[{r.metadata.get('title', 'unknown')}]\n{r.text}"
            for r in chunks
        )
        messages = [
            {"role": "system",
             "content": "Answer using only the sources below.\n\n" + context},
            {"role": "user", "content": question},
        ]
        return self.llm.chat(messages)
```

Note that `ResearchAnswerAgent` is **not** part of this specification — it is
shown only to illustrate how `RAGRetriever` plugs into the larger system.
Its implementation is a separate task.

---

## What This Module Does NOT Do

- **Write to ChromaDB** — all writes happen in `rag/ingestor.py`.
- **Format context for the LLM** — that is the consuming agent's responsibility.
- **Filter by metadata** — the current design retrieves purely by vector distance.
  Metadata filtering (e.g. "only papers from 2022 onwards") can be added to
  `retrieve()` as an optional `where` parameter later; ChromaDB supports it natively.
- **Cache query vectors** — each `retrieve()` call re-embeds the query. For
  high-volume use this could be memoised, but it is out of scope here.

---

## Summary Checklist for the Implementer

- [ ] `ChunkResult` dataclass with `text`, `metadata`, `distance` fields and a concise `__repr__`
- [ ] `RAGRetriever.__init__` — loads embedder (or accepts pre-loaded one), opens ChromaDB collection, prints progress
- [ ] `RAGRetriever.retrieve` — validates query, calls `_embed_query`, calls `collection.query`, calls `_parse_results`, returns `list[ChunkResult]`
- [ ] `RAGRetriever._embed_query` — prepends bge-m3 instruction prefix, tokenises, forward pass, mean pool with attention mask, L2 normalise, returns `list[float]`
- [ ] `RAGRetriever._parse_results` — unpacks ChromaDB parallel lists, zips into `ChunkResult` objects, preserves distance order
- [ ] Imports `EMBEDDING_MODEL_NAME`, `CHROMA_DB_PATH`, `CHROMA_COLLECTION_NAME` from existing modules — does not redefine them
