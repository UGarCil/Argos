"""
argos_rag — agent-based paper scraper with RAG retrieval over the gathered library.

Public surface:
    Argos           — orchestrator with `rag_search()` and `rag_retrieve()` methods
    ChunkResult     — dataclass returned by `rag_retrieve()`
    CitationBinding — rich chunk→paper trace carried in ChunkResult.metadata

Typical usage:

    from argos_rag import Argos

    argos = Argos(
        resources_dir="./resources",
        chroma_db_dir="./chroma_db",
        hf_cache_dir="./hf_cache",
        llm_backend="lmstudio",
        llm_model="google/gemma-4-e4b",
    )

    argos.rag_search("Multi-agent reinforcement learning for traffic signals")
    results = argos.rag_retrieve("How is coordination achieved?", n_results=5)
    for r in results:
        print(r)
"""

from .argos import Argos
from .rag_retriever import ChunkResult, CitationBinding, RAGRetriever

__all__ = ["Argos", "ChunkResult", "CitationBinding", "RAGRetriever"]
__version__ = "0.1.0"
