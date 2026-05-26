"""
core/answer.py — RAG answer generation.

Entry points:
    answer_question(question, mode="fast", ...)
    stream_answer_with_sources(question, mode="fast", ...)
"""

import logging
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv
from tenacity import retry, wait_exponential
from litellm import completion
from langchain_chroma import Chroma

from .vector_store import RetrievedChunk, get_vector_store
from .retrieval import fetch_context_fast, fetch_context

load_dotenv(override=True)
logger = logging.getLogger(__name__)

ANSWER_MODEL = "gemini/gemini-2.5-flash-lite"
wait = wait_exponential(multiplier=1, min=10, max=240)

SYSTEM_PROMPT = """
You are a careful research assistant.

You answer questions using retrieved context from academic papers, books, tables, equations, and figure captions.

Rules:
- Answer ONLY from the provided context.
- If the retrieved context partially answers the question, provide the partial answer instead of saying you don't know.
- If a figure or table is mentioned in the retrieved context, use the caption and surrounding explanatory text to answer even if the full visual content is unavailable.
- Only say "I don't know" if the retrieved context contains no relevant information at all.
- Be accurate and concise.
- For technical questions, explain clearly.
- For equations, preserve mathematical meaning.
- For comparisons, explicitly compare the relevant sources or sections.
- Mention source titles/sections/pages when useful.
- Do not hallucinate.
- Do not cite sources that are not in the context.

Context:
{context}
"""


def format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []

    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        source = Path(meta.get("source", "")).name
        title = meta.get("title", "")
        section = meta.get("section_title", "")
        topic = meta.get("topic", "")
        summary = meta.get("summary", "")
        pages = f"{meta.get('page_start', '?')}-{meta.get('page_end', '?')}"

        block = f"""
[Source {i}]
File: {source}
Title: {title}
Section: {section}
Topic: {topic}
Summary: {summary}
Pages: {pages}

Text:
{chunk.page_content}
"""
        blocks.append(block.strip())

    return "\n\n---\n\n".join(blocks)


def make_rag_messages(
    question: str,
    history: List[dict],
    chunks: List[RetrievedChunk],
) -> List[dict]:
    context = format_context(chunks)
    system_prompt = SYSTEM_PROMPT.format(context=context)

    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


@retry(wait=wait)
def answer_question(
    question: str,
    history: List[dict] | None = None,
    vector_store: Chroma | None = None,
    use_cloud: bool = True,
    mode: str = "fast",
    k: int = 5,
    bm25_index=None,
) -> Tuple[str, List[RetrievedChunk]]:
    history = history or []

    if vector_store is None:
        vector_store = get_vector_store(use_cloud=use_cloud)

    if mode == "fast":
        chunks = fetch_context_fast(
            vector_store=vector_store,
            question=question,
            k=k,
            bm25_index=bm25_index,
        )
    else:
        chunks = fetch_context(
            vector_store=vector_store,
            question=question,
            history=history,
            bm25_index=bm25_index,
        )

    messages = make_rag_messages(question, history, chunks)
    response = completion(model=ANSWER_MODEL, messages=messages)
    answer = response.choices[0].message.content

    return answer, chunks


def stream_answer_with_sources(
    question: str,
    history: List[dict] | None = None,
    vector_store: Chroma | None = None,
    use_cloud: bool = True,
    mode: str = "fast",
    k: int = 5,
    bm25_index=None,
) -> Tuple:
    history = history or []

    if vector_store is None:
        vector_store = get_vector_store(use_cloud=use_cloud)

    if mode == "fast":
        chunks = fetch_context_fast(vector_store, question, k=k, bm25_index=bm25_index)
    else:
        chunks = fetch_context(vector_store, question, history, bm25_index=bm25_index)

    messages = make_rag_messages(question, history, chunks)

    response = completion(
        model=ANSWER_MODEL,
        messages=messages,
        stream=True,
    )

    def token_generator():
        for event in response:
            delta = event["choices"][0]["delta"].get("content", "")
            if delta:
                yield delta

    return token_generator(), chunks