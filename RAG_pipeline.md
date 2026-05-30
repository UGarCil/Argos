# RAG Ingestion Pipeline — Implementation Specification

**Project:** paperScrapper  
**Module:** `agents/rag_ingestor.py`  
**Author:** *(your name)*  
**Status:** Ready for implementation

---

## Overview

This document specifies the ingestion pipeline that converts downloaded PDFs into
a searchable ChromaDB vector store. It is the third phase of the paperScrapper
pipeline, running after the ArXiv and Semantic Scholar downloaders have populated
the `resources/` directory.

```
resources/*.pdf
          │
          ▼
    Phase 3 — Ingestion (this document)
          │
          ├─ 1. PDF text extraction      (pdfplumber)
          ├─ 2. Tokenisation + chunking  (HuggingFace tokenizer)
          ├─ 3. Embedding                (BAAI/bge-m3 via HuggingFace)
          └─ 4. Indexing                 (ChromaDB)
          │
          ▼
    resources/chroma_db/          ← persistent vector store
```

Once the vector store is built, a separate query agent (not in scope here) will
embed a user question, retrieve the top-k most relevant chunks, and pass them as
context to the LLM backend.

---

## Dependencies

```bash
pip install pdfplumber transformers torch chromadb
```

| Package | Purpose |
|---|---|
| `pdfplumber` | Extract text from PDFs with good table/layout handling |
| `transformers` | Load BAAI/bge-m3 tokenizer and encoder model from HuggingFace |
| `torch` | Tensor operations for mean pooling |
| `chromadb` | Local persistent vector store and HNSW index |

> **Note:** `torch` is only used for the embedding forward pass and mean pooling.
> No GPU is required — the pipeline runs on CPU. If a CUDA GPU is available,
> the code should detect it automatically and use it.

---

## File Layout

```
agents/
└── rag_ingestor.py      ← new module (specified here)

resources/
├── arxiv/
└── chroma_db/           ← created by this module
```

---

## Configuration Constants

Define these at the top of `rag_ingestor.py`:

| Constant | Value | Description |
|---|---|---|
| `EMBEDDING_MODEL_NAME` | `"BAAI/bge-m3"` | HuggingFace model ID |
| `CHUNK_SIZE_TOKENS` | `512` | Tokens per chunk (see note on 1024 below) |
| `CHUNK_OVERLAP_TOKENS` | `64` | Token overlap between adjacent chunks |
| `CHROMA_COLLECTION_NAME` | `"papers"` | Collection name inside ChromaDB |
| `CHROMA_DB_PATH` | `"./resources/chroma_db"` | Persistent storage directory |
| `BATCH_SIZE` | `16` | Chunks to embed per forward pass |

> **On chunk size:** 512 tokens is the recommended default. bge-m3 supports up to
> 8192 tokens, but shorter chunks produce more precise retrieval. Use 1024 only for
> documents with long, tightly-coupled arguments (e.g. dense mathematical proofs)
> where splitting at 512 would break logical units. Expose `CHUNK_SIZE_TOKENS` as
> a parameter so the caller can override it.

---

## Step 1 — PDF Text Extraction

**Library:** `pdfplumber`  
**Function to implement:** `extract_text(pdf_path: str) -> str`

### What it does

Opens the PDF page by page and concatenates the extracted text into a single
string. `pdfplumber` is preferred over `pypdf` for academic papers because it
handles multi-column layouts and in-line tables more gracefully.

### Expected behaviour

- Join pages with `"\n\n"` so paragraph boundaries are preserved.
- If a page returns `None` or an empty string from `pdfplumber`, skip it silently.
- If the entire document yields no text (scanned PDF with no text layer), raise a
  clear `ValueError` naming the file, so the caller can log and skip it.
- Do **not** clean or normalise the text here — that is the tokeniser's job.

### Example skeleton

```python
def extract_text(pdf_path: str) -> str:
    """Extract all text from a PDF file using pdfplumber.

    Args:
        pdf_path: Absolute or relative path to the PDF file.

    Returns:
        Full document text as a single string, pages joined by double newlines.

    Raises:
        ValueError: If the PDF contains no extractable text (likely a scan).
    """
    import pdfplumber

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)

    if not pages:
        raise ValueError(f"No extractable text found in: {pdf_path}")

    return "\n\n".join(pages)
```

---

## Step 2 — Tokenisation and Chunking

**Library:** `transformers.AutoTokenizer`  
**Function to implement:** `chunk_text(text: str, tokenizer, chunk_size: int, overlap: int) -> list[str]`

### What it does

Converts the raw text string into a sequence of token IDs using the bge-m3
tokenizer, then slides a window of `chunk_size` tokens across the sequence with
`overlap` tokens of context carried over between windows. Each window is decoded
back into a string to produce the final chunk list.

### Why use the model's own tokenizer

Different models tokenise text differently (vocabulary, special tokens, subword
rules). Using the same tokenizer as the embedding model guarantees that "512
tokens" means exactly 512 tokens *to bge-m3*, not to some generic tokenizer.

### Important tokenizer flags

When calling `tokenizer(text, ...)`:

- `add_special_tokens=False` — do not add `[CLS]`/`[SEP]` during chunking; they
  will be added automatically when the chunk is passed to the model later.
- `truncation=False` — we want the full token sequence; truncation happens in the
  windowing step.
- `return_tensors=None` — return plain Python lists, not tensors, for slicing.

### Algorithm

```
token_ids = tokenizer.encode(full_text, add_special_tokens=False)

step = chunk_size - overlap          # how far to advance the window each step
windows = []
start = 0
while start < len(token_ids):
    end = min(start + chunk_size, len(token_ids))
    windows.append(token_ids[start:end])
    if end == len(token_ids):
        break
    start += step

chunks = [tokenizer.decode(window, skip_special_tokens=True) for window in windows]
```

### Edge cases

- If the total token count is less than `chunk_size`, the whole document becomes
  one chunk. This is correct — do not pad.
- If the last window is fewer than `overlap` tokens, include it as-is. Do not
  discard short tail chunks; they often contain conclusions and references.

---

## Step 3 — Embedding with BAAI/bge-m3

**Library:** `transformers.AutoTokenizer`, `transformers.AutoModel`  
**Function to implement:** `embed_chunks(chunks: list[str], model, tokenizer, batch_size: int) -> list[list[float]]`

### Model loading

Load once at module level (or pass in as an argument) — do not reload per PDF:

```python
from transformers import AutoTokenizer, AutoModel
import torch

tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
model     = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME)
model.eval()                              # disable dropout
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
```

> **First run:** HuggingFace will download ~570MB of model weights to
> `~/.cache/huggingface/`. Subsequent runs load from disk.

### Embedding one batch

For each batch of chunks:

1. Tokenise the batch with `padding=True, truncation=True, max_length=512,
   return_tensors="pt"` and move the result to `device`.
2. Run a forward pass under `torch.no_grad()` to get the model output.
3. Extract `output.last_hidden_state` — shape `[batch, seq_len, hidden_dim]`.
4. Apply **attention-mask-weighted mean pooling** to collapse the sequence
   dimension to `[batch, hidden_dim]`.
5. L2-normalise each vector (bge-m3 is trained with cosine similarity; unit
   vectors make dot product equivalent to cosine).
6. Convert to a plain Python `list[list[float]]` for ChromaDB.

### Mean pooling (with attention mask)

Padding tokens must not contribute to the mean. Weight each token's hidden state
by its attention mask value (1 for real tokens, 0 for padding), sum, then divide
by the sum of the mask:

```python
def mean_pool(last_hidden_state, attention_mask):
    # Expand mask to match hidden state dimensions
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask       = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask
```

### L2 normalisation

```python
import torch.nn.functional as F
embeddings = F.normalize(embeddings, p=2, dim=1)
```

### Return value

A Python list of lists: `[[float, ...], [float, ...], ...]`, one inner list per
chunk. bge-m3's hidden dimension is **1024**, so each vector has 1024 floats.

---

## Step 4 — Indexing with ChromaDB

**Library:** `chromadb`  
**Function to implement:** `index_chunks(chunks, embeddings, metadata_list, collection)`

### Collection setup

```python
import chromadb

client     = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = client.get_or_create_collection(
    name=CHROMA_COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},   # match the cosine-trained bge-m3
)
```

> `get_or_create_collection` is safe to call on every run — it creates the
> collection on first run and opens the existing one on subsequent runs.

### Document IDs

Each chunk needs a unique string ID. A stable, reproducible scheme:

```
{sanitized_pdf_filename}__chunk_{chunk_index:04d}
```

Example: `Attention_Is_All_You_Need__chunk_0003`

Using a deterministic ID means re-running the ingestion on the same PDF will
**upsert** (overwrite) existing chunks rather than creating duplicates.
Use `collection.upsert(...)` instead of `collection.add(...)` for this reason.

### Metadata per chunk

Store enough context so retrieved chunks can be traced back to their source:

```python
{
    "source_pdf":   "Attention_Is_All_You_Need.pdf",
    "engine":       "arxiv",
    "prompt_idx":   3,
    "chunk_index":  7,
    "chunk_total":  42,
    "title":        "Attention Is All You Need",   # from metadata.json if available
    "arxiv_id":     "1706.03762",                  # from metadata.json if available
    "doi":          "...",                          # from metadata.json if available
}
```

### Upsert call

```python
collection.upsert(
    ids=ids,                  # list[str]
    embeddings=embeddings,    # list[list[float]]
    documents=chunks,         # list[str]  — the raw chunk text
    metadatas=metadata_list,  # list[dict]
)
```

Storing `documents=chunks` lets ChromaDB return the chunk text directly in query
results without a separate lookup.

---

## Top-level Orchestration

**Function to implement:** `ingest(resources_dir: str, chunk_size: int = CHUNK_SIZE_TOKENS) -> None`

This is the public entry point called from `main.py`.

### Logic

```
for engine in [arxiv, semanticscholar]:
    for each prompt_<idx>/ subfolder:
        load metadata.json  (to enrich chunk metadata)
        for each *.pdf in the folder:
            try:
                text      = extract_text(pdf_path)
                chunks    = chunk_text(text, tokenizer, chunk_size, CHUNK_OVERLAP_TOKENS)
                vectors   = embed_chunks(chunks, model, tokenizer, BATCH_SIZE)
                metadata  = build_chunk_metadata(pdf_path, engine, prompt_idx, metadata_json)
                index_chunks(chunks, vectors, metadata, collection)
                print progress
            except ValueError as e:   # scanned PDF — skip
                log and continue
            except Exception as e:    # any other failure — skip, don't abort
                log and continue
```

### Progress reporting

Print one line per PDF:

```
[arxiv | prompt_3] Embedding: Some_Paper_Title.pdf  (42 chunks)  → indexed
[arxiv | prompt_3] Skipped (no text layer): Scanned_Paper.pdf
```

---

## What This Module Does NOT Do

- **Query the vector store** — that is the responsibility of a future
  `rag_agent.py`. This module only builds and populates the index.
- **Re-chunk on schema change** — if `CHUNK_SIZE_TOKENS` is changed after an
  initial run, manually delete `resources/chroma_db/` and re-run to avoid
  mixing chunk sizes in the same collection.
- **Embed queries** — query embedding uses the same model but is a single
  forward pass on one string; it belongs in the query agent.

---

## Integration with `main.py`

Add a Phase 4 block after the existing download loop:

```python
from agents.rag_ingestor import ingest

# Phase 4 — build the vector store from all downloaded PDFs
ingest(RESOURCES_DIR, chunk_size=512)
```

This keeps the orchestrator as the single top-level coordinator and the ingestor
as a stateless, callable module.

---

## Summary Checklist for the Implementer

- [ ] `extract_text(pdf_path)` — pdfplumber, raises on empty output
- [ ] `chunk_text(text, tokenizer, chunk_size, overlap)` — sliding window over token IDs
- [ ] Load `BAAI/bge-m3` once via `AutoModel.from_pretrained`; call `model.eval()`
- [ ] `embed_chunks(chunks, model, tokenizer, batch_size)` — batched forward pass, mean pool with attention mask, L2 normalise
- [ ] `index_chunks(chunks, embeddings, metadata_list, collection)` — ChromaDB `upsert` with deterministic IDs
- [ ] `ingest(resources_dir, chunk_size)` — walks `resources/`, calls the above in order, logs progress, skips failures gracefully
- [ ] Add `ingest(RESOURCES_DIR)` call to `main.py` Phase 4
