"""
core/retrieval.py — Hybrid retrieval: vector search + BM25 + RRF merge.
"""

import logging
from typing import List

from langchain_chroma import Chroma

from .vector_store import RetrievedChunk, bm25_search
from .reranking import rewrite_query, rerank

logger = logging.getLogger(__name__)

RETRIEVAL_K = 8
FINAL_K = 5

SKIP_SECTIONS = [
    "References",
    "Preamble",
    "Acknowledgements",
    "Acknowledgments",
    "Appendix",
]


def fetch_context_unranked(
    vector_store: Chroma,
    question: str,
    k: int = RETRIEVAL_K,
    include_references: bool = False,
) -> List[RetrievedChunk]:
    where = None
    if not include_references:
        where = {"section_title": {"$nin": SKIP_SECTIONS}}

    results = vector_store.similarity_search_with_score(question, k=k, filter=where)

    return [
        RetrievedChunk(
            page_content=doc.page_content,
            metadata=doc.metadata,
            score=score,
        )
        for doc, score in results
    ]


def merge_chunks(
    chunks_a: List[RetrievedChunk],
    chunks_b: List[RetrievedChunk],
    k: int = 60,
) -> List[RetrievedChunk]:
    """Reciprocal Rank Fusion merge."""
    scores = {}
    chunk_map = {}

    for rank, chunk in enumerate(chunks_a):
        key = (
            chunk.metadata.get("document_id", ""),
            chunk.metadata.get("chunk_index", ""),
        )
        scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
        chunk_map[key] = chunk

    for rank, chunk in enumerate(chunks_b):
        key = (
            chunk.metadata.get("document_id", ""),
            chunk.metadata.get("chunk_index", ""),
        )
        scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)
        if key not in chunk_map:
            chunk_map[key] = chunk

    ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return [chunk_map[key] for key in ranked_keys]


def fetch_context_fast(
    vector_store: Chroma,
    question: str,
    k: int = FINAL_K,
    bm25_index=None,
) -> List[RetrievedChunk]:
    include_references = "reference" in question.lower()

    vector_chunks = fetch_context_unranked(
        vector_store=vector_store,
        question=question,
        k=10,
        include_references=include_references,
    )

    bm25_chunks = []
    if bm25_index:
        bm25, documents, metadatas, ids = bm25_index
        bm25_chunks = bm25_search(bm25, documents, metadatas, ids, question, k=10)

    return merge_chunks(vector_chunks, bm25_chunks)[:k]


def fetch_context(
    vector_store: Chroma,
    question: str,
    history: List[dict] | None = None,
    bm25_index=None,
) -> List[RetrievedChunk]:
    history = history or []

    rewritten = rewrite_query(question, history)
    query_text = f"{question} {rewritten}".lower()
    include_references = "reference" in query_text or "citation" in query_text

    chunks_original = fetch_context_unranked(vector_store, question, include_references=include_references)
    chunks_rewritten = fetch_context_unranked(vector_store, rewritten, include_references=include_references)

    bm25_chunks = []
    if bm25_index:
        bm25, documents, metadatas, ids = bm25_index
        bm25_chunks = bm25_search(bm25, documents, metadatas, ids, question, k=10)

    merged = merge_chunks(chunks_original, chunks_rewritten)
    merged = merge_chunks(merged, bm25_chunks)

    reranked = rerank(question, merged)
    return reranked[:FINAL_K]