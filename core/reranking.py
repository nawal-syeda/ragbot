"""
core/reranking.py — Query rewriting and reranking for accurate retrieval mode.
"""

import logging
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential
from litellm import completion

from .vector_store import RetrievedChunk

logger = logging.getLogger(__name__)

RERANK_MODEL = "gemini/gemini-2.5-flash-lite"
REWRITE_MODEL = "groq/openai/gpt-oss-20b"

wait = wait_exponential(multiplier=1, min=10, max=240)


class RankOrder(BaseModel):
    order: List[int] = Field(
        description="Chunk ids ordered from most relevant to least relevant."
    )


@retry(wait=wait)
def rewrite_query(question: str, history: List[dict] | None = None) -> str:
    history = history or []

    prompt = f"""
You are helping search a research knowledge base containing academic papers, books, tables, equations, and figure captions.

Rewrite the user's question into a short retrieval query that is likely to surface the most relevant chunks.

Conversation history:
{history}

User question:
{question}

Rules:
- Return only the rewritten search query.
- Keep it short.
- Preserve technical terms.
- Do not answer the question.
"""
    response = completion(
        model=REWRITE_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


@retry(wait=wait)
def rerank(question: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    if not chunks:
        return []

    system_prompt = """
You are a research document re-ranker.

You are given:
- a user question
- retrieved chunks from academic papers/books

Rank chunks by relevance to the question.

Rules:
- Return all chunk ids, comma separated.
- put a comma after every chunk id.
- Most relevant first.
- Prefer chunks that directly answer the question.
- Prefer chunks with equations, tables, section titles, or figure captions if relevant.
- Return valid JSON only in this exact format:
{"order":[4,6,1,2,3]}
- The order array must contain separate integers with commas.
- Do not concatenate numbers.
- Do not return chunk ids larger than the number of chunks provided.
"""

    user_prompt = f"Question:\n{question}\n\nChunks:\n\n"

    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        source = Path(meta.get("source", "")).name
        section = meta.get("section_title", "")
        topic = meta.get("topic", "")
        summary = meta.get("summary", "")
        pages = f"{meta.get('page_start', '?')}-{meta.get('page_end', '?')}"

        user_prompt += (
            f"# CHUNK ID: {i}\n"
            f"Source: {source}\n"
            f"Section: {section}\n"
            f"Topic: {topic}\n"
            f"Summary: {summary}\n"
            f"Pages: {pages}\n"
            f"Text:\n{chunk.page_content[:1200]}\n\n"
        )

    response = completion(
        model=RERANK_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
    )

    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    print(f"Reranking {len(chunks)} chunks, order = {order}")
    return [
        chunks[i - 1]
        for i in order
        if 1 <= i <= len(chunks)
    ]