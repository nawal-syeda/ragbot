"""
core/vector_store.py — ChromaDB connection, embeddings, and BM25 index.

Single source of truth for vector store and keyword search setup.
Import from here in all other modules.
"""

import os
import re
import logging
from typing import List

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

load_dotenv(override=True)
logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "research_brain"

CHROMA_TENANT = os.getenv("CHROMA_TENANT", "")
CHROMA_DATABASE = os.getenv("CHROMA_DATABASE", "")
CHROMA_API_KEY = os.getenv("CHROMA_API_KEY", "")


class RetrievedChunk(BaseModel):
    page_content: str
    metadata: dict
    score: float | None = None


def get_embedding_model() -> OpenAIEmbeddings:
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


def build_bm25_index(vector_store: Chroma) -> tuple:
    results = vector_store.get(include=["documents", "metadatas"])

    documents = results["documents"]
    metadatas = results["metadatas"]
    ids = results["ids"]

    enriched_docs = []
    for doc, meta in zip(documents, metadatas):
        extra = " ".join([
            meta.get("section_title", ""),
            meta.get("topic", ""),
            meta.get("equation_description", ""),
        ])
        enriched_docs.append(f"{doc} {extra}")

    tokenized = [
        re.findall(r"\w+", doc.lower())
        for doc in enriched_docs
    ]

    bm25 = BM25Okapi(tokenized)
    return bm25, documents, metadatas, ids


def bm25_search(
    bm25: BM25Okapi,
    documents: List[str],
    metadatas: List[dict],
    ids: List[str],
    question: str,
    k: int = 10,
) -> List[RetrievedChunk]:
    tokenized_query = re.findall(r"\w+", question.lower())
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )[:k]

    return [
        RetrievedChunk(
            page_content=documents[i],
            metadata=metadatas[i],
            score=float(scores[i]),
        )
        for i in top_indices
        if scores[i] > 0
    ]