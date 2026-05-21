"""
answer.py — RAG answer pipeline for research papers/books.

Uses:
- ChromaDB collection created by ingest.py
- OpenAI embeddings for retrieval
- LiteLLM for answering/reranking
- metadata-aware context formatting

Entry points:
    answer_question("What is scaled dot-product attention?")
    quick_test("What BLEU score did Transformer achieve?")
"""

import os
import logging
from pathlib import Path
from typing import List, Tuple
import time
import chromadb
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential
from litellm import completion
from openai import OpenAI
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


load_dotenv(override=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# CONFIG
# ------------------------------------------------------------------ #

ANSWER_MODEL = "groq/openai/gpt-oss-120b"
RERANK_MODEL = "groq/llama-3.1-8b-instant"
REWRITE_MODEL = "groq/openai/gpt-oss-20b"

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "research_brain"

CHROMA_TENANT = os.getenv("CHROMA_TENANT", "")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE", "")
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY", "")

RETRIEVAL_K = 12
FINAL_K = 5

wait = wait_exponential(multiplier=1, min=10, max=240)

openai = OpenAI()


# ------------------------------------------------------------------ #
# MODELS
# ------------------------------------------------------------------ #

class RetrievedChunk(BaseModel):
    page_content: str
    metadata: dict
    score: float | None = None


class RankOrder(BaseModel):
    order: List[int] = Field(
        description="Chunk ids ordered from most relevant to least relevant."
    )


# ------------------------------------------------------------------ #
# VECTOR STORE
# ------------------------------------------------------------------ #

def get_embedding_model():
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=os.getenv("OPENAI_API_KEY"),
    )


def get_vector_store(use_cloud: bool = True) -> Chroma:
    embeddings = get_embedding_model()

    if use_cloud and CHROMA_TENANT and CHROMA_API_KEY:
        logger.info("Connecting to ChromaDB Cloud")
        client = chromadb.CloudClient(
            tenant=CHROMA_TENANT,
            database=CHROMA_DATABASE,
            api_key=CHROMA_API_KEY,
        )

        return Chroma(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
        )

    logger.info("Using local ChromaDB")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory="./chroma_db",
    )


# ------------------------------------------------------------------ #
# QUERY REWRITING
# ------------------------------------------------------------------ #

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
        messages=[
            {
                "role": "user",
                "content": prompt}
                ], model = "groq/openai/gpt-oss-20b"
                )
    

    return response.choices[0].message.content.strip()


# ------------------------------------------------------------------ #
# RETRIEVAL
# ------------------------------------------------------------------ #


def fetch_context_unranked(
    vector_store: Chroma,
    question: str,
    k: int = RETRIEVAL_K,
    include_references: bool = False,
) -> List[RetrievedChunk]:

    where = None

    if not include_references:
        where = {
            "section_title": {
                "$nin": [
                    "References",
                    "Preamble",
                    "Acknowledgements",
                    "Acknowledgments",
                    "Appendix",
                ]
            }
        }
    results = vector_store.similarity_search_with_score(
        question,
        k=k,
        filter=where,)

    chunks = []

    for doc, score in results:
        chunks.append(
            RetrievedChunk(
                page_content=doc.page_content,
                metadata=doc.metadata,
                score=score,
            )
        )

    return chunks


def merge_chunks(chunks_a: List[RetrievedChunk], chunks_b: List[RetrievedChunk]) -> List[RetrievedChunk]:
    merged = []
    seen = set()

    for chunk in chunks_a + chunks_b:
        key = (
            chunk.metadata.get("document_id", ""),
            chunk.metadata.get("chunk_index", ""),
            chunk.page_content[:100],
        )

        if key not in seen:
            seen.add(key)
            merged.append(chunk)

    return merged


  


# ------------------------------------------------------------------ #
# RERANKING
# ------------------------------------------------------------------ #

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
    time.sleep(3)
    response = completion(
        model="groq/llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=RankOrder,
    )

    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    
    reranked = []

    for i in order:
        if 1 <= i <= len(chunks):
            reranked.append(chunks[i - 1])

    return reranked


def fetch_context(
    vector_store: Chroma,
    question: str,
    history: List[dict] | None = None,
) -> List[RetrievedChunk]:
    history = history or []

    rewritten = rewrite_query(question, history)
    print(f"rewritten query: {rewritten}")

    query_text = f"{question} {rewritten}".lower()
    include_references = "reference" in query_text or "citation" in query_text

    chunks_original = fetch_context_unranked(vector_store, question, include_references = include_references)
    chunks_rewritten = fetch_context_unranked(vector_store, rewritten, include_references = include_references)

    merged = merge_chunks(chunks_original, chunks_rewritten)
    


    print(f"merged chunks from fetch_context: {merged}")
    reranked = rerank(question, merged)
    
    return reranked[:FINAL_K]

def fetch_context_fast(vector_store, question: str, k: int = 5):
    include_references = "reference" in question
    raw_chunks = fetch_context_unranked(
        include_references = include_references,
        vector_store=vector_store,
        question=question,
        k=15,
        
    )

    return (raw_chunks)[:k]


# ------------------------------------------------------------------ #
# ANSWERING
# ------------------------------------------------------------------ #

SYSTEM_PROMPT = """
You are a careful research assistant.

You answer questions using retrieved context from academic papers, books, tables, equations, and figure captions.

Rules:
- Use only the provided context.
- If the context does not contain the answer, say you don't know from the provided documents.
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
        # doc_type = meta.get("document_type", "")
        # tier = meta.get("tier", "")
        # Document type: {doc_type}
# Tier: {tier}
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
    k: int = 3,
) -> Tuple[str, List[RetrievedChunk]]:
    """
    mode="fast"
        - direct retrieval only
        - lower latency
        - ideal for voice/chat

    mode="accurate"
        - query rewrite + rerank
        - slower but higher quality
    """

    history = history or []

    if vector_store is None:
        vector_store = get_vector_store(use_cloud=use_cloud)

    # Fast mode
    if mode == "fast":
        chunks = fetch_context_fast(
            vector_store=vector_store,
            question=question,
            k=k,
        )

    # Accurate mode
    else:
        chunks = fetch_context(
            vector_store=vector_store,
            question=question,
            history=history,
        )

    messages = make_rag_messages(question, history, chunks)

    response = completion(
        model=ANSWER_MODEL,
        messages=messages,
    )

    answer = response.choices[0].message.content

    return answer, chunks


# ------------------------------------------------------------------ #
# QUICK TEST
# ------------------------------------------------------------------ #

def print_sources(chunks: List[RetrievedChunk]) -> None:
    print("\nSources:\n")

    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        source = Path(meta.get("source", "")).name
        section = meta.get("section_title", "")
        pages = f"{meta.get('page_start', '?')}-{meta.get('page_end', '?')}"
        topic = meta.get("topic", "")

        print(f"{i}. {source} | pages {pages} | {section}")
        if topic:
            print(f"   Topic: {topic}")
        print()
@retry(wait=wait)
def stream_answer_question(
    question: str,
    history: List[dict] | None = None,
    vector_store: Chroma | None = None,
    use_cloud: bool = True,
    mode: str = "fast",
    k: int = 5,
):
    """
    Streams the answer token-by-token.

    mode="fast"     → no rewrite/rerank, lower latency
    mode="accurate" → rewrite + rerank, better quality but slower

    Yields:
        text tokens/chunks
    """
    history = history or []

    if vector_store is None:
        vector_store = get_vector_store(use_cloud=use_cloud)

    if mode == "fast":
        chunks = fetch_context_fast(vector_store, question, k=k)
    else:
        chunks = fetch_context(vector_store, question, history)

    messages = make_rag_messages(question, history, chunks)

    try:
        response = completion(
            model=ANSWER_MODEL,
            messages=messages,
        )
    except Exception as e:
        print("LITELLM ERROR:", repr(e))
        raise

    for event in response:
        delta = event["choices"][0]["delta"].get("content", "")
        if delta:
            yield delta


def stream_answer_with_sources(
    question: str,
    history: List[dict] | None = None,
    vector_store: Chroma | None = None,
    use_cloud: bool = True,
    mode: str = "fast",
    k: int = 3,
):
    """
    Streams answer and also returns chunks after completion.

    Useful for notebooks/FastAPI later.
    """
    history = history or []

    if vector_store is None:
        vector_store = get_vector_store(use_cloud=use_cloud)

    if mode == "fast":
        chunks = fetch_context_fast(vector_store, question, k=k)
    else:
        chunks = fetch_context(vector_store, question, history)

    messages = make_rag_messages(question, history, chunks)

    response = completion(
        model=ANSWER_MODEL,
        messages=messages,
        stream=True,
    )

    full_answer = ""

    for event in response:
        delta = event["choices"][0]["delta"].get("content", "")
        if delta:
            full_answer += delta
            print(delta, end="", flush=True)

    print_sources(chunks)

    return full_answer, chunks

def quick_test(question: str, use_cloud: bool = False):
    answer, chunks = answer_question(
        question=question,
        use_cloud=use_cloud,
    )

    print("\nAnswer:\n")
    print(answer)

    print_sources(chunks)

    return answer, chunks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ask your research RAG system a question.")
    parser.add_argument("question", type=str)
    parser.add_argument("--cloud", action="store_true", help="Use Chroma Cloud")
    args = parser.parse_args()

    quick_test(args.question, use_cloud=args.cloud)