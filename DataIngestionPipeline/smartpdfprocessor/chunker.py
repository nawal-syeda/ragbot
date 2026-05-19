from langchain_core.documents import Document
from pydantic import BaseModel
from google.genai import types
from typing import List
import logging
import time
import re

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  PYDANTIC MODELS                                                     #
# ------------------------------------------------------------------ #

class ChunkOutput(BaseModel):
    section_title: str
    topic: str
    summary: str
    text: str
    page_start: int
    page_end: int


class ChunkingResponse(BaseModel):
    chunks: List[ChunkOutput]


# ------------------------------------------------------------------ #
#  CHUNKER                                                             #
# ------------------------------------------------------------------ #

class Chunker:
    """
    Semantic LLM chunking via Gemini 3 Flash.
    Batches documents into 150-page groups to stay within
    free tier token limits (250K TPM).
    65s sleep between batches resets the TPM counter.
    """

    LLM_MODEL = "gemini-3-flash-preview"
    MAX_PAGES_PER_BATCH = 150
    BATCH_SLEEP_SECONDS = 65

    SYSTEM_PROMPT = """You are a precise document chunking assistant for a RAG knowledge system.

Your job is to read a document and split it into semantically complete, self-contained chunks.

Rules:
- Each chunk must contain one complete concept, argument, or section — never split mid-idea
- Preserve all technical content exactly — do not paraphrase or summarize the text field
- section_title: the chapter or section this chunk belongs to
- topic: one concise line describing what this chunk is about
- summary: 1-2 sentences capturing the key point of this chunk
- text: the actual verbatim content of this chunk
- page_start and page_end: the page range this chunk spans, inferred from [Page X] markers
- Chunks should be substantial — avoid tiny chunks under 200 words
- Return only valid JSON matching the schema exactly — no preamble, no explanation"""

    def __init__(self, gemini_client):
        self.client = gemini_client

    # ------------------------------------------------------------------ #
    #  PUBLIC                                                              #
    # ------------------------------------------------------------------ #

    def chunk(self, text: str, metadata: dict) -> List[Document]:
        """
        Splits text into 150-page batches and chunks each via Gemini.
        Sleeps between batches to respect free tier TPM limits.
        """
        if len(text.strip()) < 100:
            logger.warning("Text too short to chunk — skipping")
            return []

        batches = self._split_into_batches(text)
        logger.info(f"Chunking {len(batches)} batch(es) of up to {self.MAX_PAGES_PER_BATCH} pages each")

        all_docs = []
        for i, batch in enumerate(batches):
            logger.info(f"Chunking batch {i + 1}/{len(batches)}")
            docs = self._chunk_with_retry(batch, metadata)
            all_docs.extend(docs)

            if i < len(batches) - 1:
                logger.info(f"Waiting {self.BATCH_SLEEP_SECONDS}s for rate limit reset...")
                time.sleep(self.BATCH_SLEEP_SECONDS)

        logger.info(f"Total chunks produced: {len(all_docs)}")
        return all_docs

    # ------------------------------------------------------------------ #
    #  INTERNAL                                                            #
    # ------------------------------------------------------------------ #

    def _split_into_batches(self, text: str) -> List[str]:
        """
        Splits text at [Page N] markers into batches of MAX_PAGES_PER_BATCH.
        Never cuts mid-page.
        """
        pages = re.split(r'(?=\[Page \d+\])', text)
        pages = [p for p in pages if p.strip()]

        batches = []
        for i in range(0, len(pages), self.MAX_PAGES_PER_BATCH):
            batch = "".join(pages[i : i + self.MAX_PAGES_PER_BATCH])
            batches.append(batch)

        return batches

    def _chunk_with_retry(self, text: str, metadata: dict) -> List[Document]:
        """
        Sends one batch to Gemini with retry on rate limit errors.
        Exponential backoff: 30s → 60s → 90s.
        """
        max_retries = 3

        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.LLM_MODEL,
                    contents=text,
                    config=types.GenerateContentConfig(
                        system_instruction=self.SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=ChunkingResponse,
                        thinking_config=types.ThinkingConfig(
                            thinking_level="minimal"
                        ),
                    )
                )

                parsed = ChunkingResponse.model_validate_json(response.text)

                docs = []
                for chunk in parsed.chunks:
                    docs.append(Document(
                        page_content=chunk.text,
                        metadata={
                            **metadata,
                            "section_title": chunk.section_title,
                            "topic": chunk.topic,
                            "summary": chunk.summary,
                            "page_start": chunk.page_start,
                            "page_end": chunk.page_end,
                        },
                    ))

                logger.info(f"Batch produced {len(docs)} chunks")
                return docs

            except Exception as e:
                if "429" in str(e) or "503" in str(e):
                    wait = 30 * (attempt + 1)
                    logger.warning(f"Rate limited — retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError(f"Chunking failed after {max_retries} retries")