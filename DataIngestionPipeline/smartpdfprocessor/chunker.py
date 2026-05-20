from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from groq import Groq
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List
import logging
import re

from .structure_detector import StructureDetector

logger = logging.getLogger(__name__)


class ChunkMetadata(BaseModel):
    chunk_index: int
    section_title: str
    topic: str
    summary: str


class EnrichmentResponse(BaseModel):
    chunks: List[ChunkMetadata]


class Chunker:
    LLM_MODEL = "llama-3.1-8b-instant"
    CHUNKS_PER_LLM_CALL = 8
    MAX_WORKERS = 3
    MAX_SECTION_SIZE = 3000

    SYSTEM_PROMPT = """You are a metadata enrichment assistant for a RAG knowledge system.

You will receive a batch of pre-split document chunks. For each chunk, generate semantic metadata.

For each chunk return:
- chunk_index: integer matching the input chunk's index
- section_title: the chapter or section this chunk belongs to
- topic: one concise line describing what this chunk is about
- summary: 1-2 sentences capturing the key point of this chunk

Rules:
- Do NOT modify or paraphrase the original text — only generate metadata
- Match every input chunk_index in your response
- Return only valid JSON matching the schema — no preamble, no explanation

Example output:
{"chunks": [{"chunk_index": 0, "section_title": "Chapter 1", "topic": "Introduction to AI", "summary": "Overview of AI history and current state."}]}"""

    def __init__(
        self,
        groq_api_key: str = "",
        chunk_size: int = 1800,
        chunk_overlap: int = 200,
    ):
        self.detector = StructureDetector()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.client = Groq(api_key=groq_api_key) if groq_api_key else None

    def chunk_fast(self, text: str, metadata: dict) -> List[Document]:
        if len(text.strip()) < 100:
            logger.warning("Text too short to chunk — skipping")
            return []

        structure = self.detector.detect(text)
        strategy = structure["recommended_strategy"]
        logger.info(f"Detected: {structure['document_type']} — using {strategy} strategy")

        if strategy == "section":
            chunks = self._chunk_by_sections(text, metadata)
        elif strategy == "header":
            chunks = self._chunk_by_headers(text, metadata)
        else:
            chunks = self._chunk_by_text_splitter(text, metadata)

        logger.info(f"Fast chunking done — {len(chunks)} chunks via {strategy}")

        cleaned_chunks = []

        for chunk in chunks:
            # Fix page metadata before removing page markers
            page_start, page_end = self._extract_page_range(chunk.page_content)
            if page_start:
                chunk.metadata["page_start"] = page_start
                chunk.metadata["page_end"] = page_end

            # Remove temporary/local image paths before embedding
            chunk.page_content = re.sub(
                r"!\[\]\([^)]+(?:AppData/Local/Temp|/tmp|Temp)[^)]+\)",
                "",
                chunk.page_content,
                flags=re.IGNORECASE,
            )

            # Remove remaining image markdown links
            chunk.page_content = re.sub(
                r"!\[\]\([^)]+\)",
                "",
                chunk.page_content,
            )

            # Remove page markers from final embedded text
            chunk.page_content = re.sub(
                r"\[Page \d+\]\n*",
                "",
                chunk.page_content,
            )

            # Collapse excessive newlines
            chunk.page_content = re.sub(r"\n{3,}", "\n\n", chunk.page_content)
            chunk.page_content = chunk.page_content.strip()

            # Skip broken extraction-noise tables
            if self._looks_like_broken_table(chunk.page_content):
                continue

            if len(chunk.page_content.strip()) > 30:
                cleaned_chunks.append(chunk)

        for i, chunk in enumerate(cleaned_chunks):
            chunk.metadata["chunk_index"] = i


        return cleaned_chunks

    def enrich(self, chunks: List[Document], show_progress: bool = False) -> List[Document]:
        """
        Enriches chunks with LLM metadata.

        If enrichment fails, raises an error so the caller can stop rich-tier
        embedding and fall back to fast-tier chunks.
        """
        if not chunks:
            return chunks

        if not self.client:
            raise RuntimeError(
                "Enrichment skipped: no Groq API key configured. "
                "Use fast-tier chunks or configure Groq for rich enrichment."
            )

        batches = self._group_into_batches(chunks)
        logger.info(f"Enriching {len(batches)} batch(es)")

        with ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            future_to_batch = {
                executor.submit(self._enrich_batch, batch): batch
                for batch in batches
            }

            iterator = as_completed(future_to_batch)

            if show_progress:
                from tqdm.auto import tqdm
                iterator = tqdm(iterator, total=len(batches), desc="Enriching")

            for future in iterator:
                batch = future_to_batch[future]

                try:
                    enriched = future.result()
                    self._apply_enrichment(batch, enriched)

                except Exception as e:
                    logger.error(f"Batch enrichment failed: {e}")

                    raise RuntimeError(
                        "Rich-tier enrichment failed. "
                        "Do not embed rich chunks. "
                        "Fallback to fast-tier chunks instead."
                    ) from e

        missing = [
            chunk.metadata.get("chunk_index")
            for chunk in chunks
            if not chunk.metadata.get("topic") or not chunk.metadata.get("summary")
        ]

        if missing:
            raise RuntimeError(
                f"Rich-tier enrichment incomplete for chunks: {missing}. "
                "Do not embed rich chunks. "
                "Fallback to fast-tier chunks instead."
            )

        logger.info(f"Enrichment done — {len(chunks)} chunks")
        return chunks
    def _chunk_by_sections(self, text: str, metadata: dict) -> List[Document]:
        sections = self.detector.split_by_sections(text)
        chunks = []

        for section in sections:
            content = section["content"]
            section_meta = {
                **metadata,
                "section_title": section["section_title"],
                "page_start": section["page_start"],
                "page_end": section["page_end"],
                "topic": "",
                "summary": "",
            }

            if len(content) > self.MAX_SECTION_SIZE:
                sub_chunks = self.text_splitter.create_documents(
                    texts=[content],
                    metadatas=[section_meta],
                )
                for sc in sub_chunks:
                    sc.metadata["chunk_index"] = len(chunks)
                    page_start, page_end = self._extract_page_range(sc.page_content)
                    if page_start:
                        sc.metadata["page_start"] = page_start
                        sc.metadata["page_end"] = page_end
                    chunks.append(sc)
            else:
                section_meta["chunk_index"] = len(chunks)
                chunks.append(Document(page_content=content, metadata=section_meta))

        return chunks

    def _chunk_by_headers(self, text: str, metadata: dict) -> List[Document]:
        sections = self.detector.split_by_headers(text)
        chunks = []

        for section in sections:
            content = section["content"]
            section_meta = {
                **metadata,
                "section_title": section["section_title"],
                "page_start": section["page_start"],
                "page_end": section["page_end"],
                "topic": "",
                "summary": "",
            }

            if len(content) > self.MAX_SECTION_SIZE:
                sub_chunks = self.text_splitter.create_documents(
                    texts=[content],
                    metadatas=[section_meta],
                )
                for sc in sub_chunks:
                    sc.metadata["chunk_index"] = len(chunks)
                    page_start, page_end = self._extract_page_range(sc.page_content)
                    if page_start:
                        sc.metadata["page_start"] = page_start
                        sc.metadata["page_end"] = page_end
                    chunks.append(sc)
            else:
                section_meta["chunk_index"] = len(chunks)
                chunks.append(Document(page_content=content, metadata=section_meta))

        return chunks

    def _chunk_by_text_splitter(self, text: str, metadata: dict) -> List[Document]:
        raw_chunks = self.text_splitter.create_documents(
            texts=[text],
            metadatas=[metadata],
        )

        for i, chunk in enumerate(raw_chunks):
            page_start, page_end = self._extract_page_range(chunk.page_content)
            chunk.metadata["chunk_index"] = i
            chunk.metadata["page_start"] = page_start
            chunk.metadata["page_end"] = page_end
            chunk.metadata["section_title"] = ""
            chunk.metadata["topic"] = ""
            chunk.metadata["summary"] = ""

        return raw_chunks

    def _extract_page_range(self, content: str) -> tuple:
        markers = re.findall(r"\[Page (\d+)\]", content)
        if not markers:
            return (0, 0)
        pages = [int(m) for m in markers]
        return (min(pages), max(pages))

    def _looks_like_broken_table(self, content: str) -> bool:
        """
        Detects OCR/extraction-noise tables and attention visualization garbage.
        """

        # Strong corruption indicators
        corruption_patterns = [
            r"\|\s*ehT\s*\|",     # reversed words
            r"\|\s*waL\s*\|",
            r">\s*SOE<",
            r">\s*pad<",
        ]

        if any(re.search(p, content) for p in corruption_patterns):
            return True

        lines = content.splitlines()

        table_lines = [
            line for line in lines
            if line.strip().startswith("|")
        ]

        if len(table_lines) < 5:
            return False

        tiny_cells = 0
        total_cells = 0
        weird_cells = 0

        for line in table_lines:
            cells = [
                cell.strip()
                for cell in line.split("|")[1:-1]
            ]

            total_cells += len(cells)

            for cell in cells:
                if 0 < len(cell) <= 3:
                    tiny_cells += 1

                # weird reversed/OCR fragments
                if re.fullmatch(r"[A-Za-z]{1,4}", cell):
                    weird_cells += 1

        if total_cells == 0:
            return False

        tiny_ratio = tiny_cells / total_cells
        weird_ratio = weird_cells / total_cells

        return (
            tiny_ratio > 0.60
            or weird_ratio > 0.75
        )
    def _group_into_batches(self, chunks: List[Document]) -> List[List[Document]]:
        return [
            chunks[i : i + self.CHUNKS_PER_LLM_CALL]
            for i in range(0, len(chunks), self.CHUNKS_PER_LLM_CALL)
        ]

    def _enrich_batch(self, batch: List[Document]) -> EnrichmentResponse:
        prompt = "Generate metadata for the following chunks:\n\n"
        for chunk in batch:
            idx = chunk.metadata["chunk_index"]
            preview = chunk.page_content[:500]
            prompt += f"--- Chunk index {idx} ---\n{preview}\n\n"

        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.LLM_MODEL,
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                )

                raw = response.choices[0].message.content
                raw = re.sub(
                    r"^```json\s*|^```\s*|```$",
                    "",
                    raw,
                    flags=re.MULTILINE,
                ).strip()

                return EnrichmentResponse.model_validate_json(raw)

            except Exception as e:
                if "429" in str(e) or "503" in str(e):
                    import time
                    wait = 15 * (attempt + 1)
                    logger.warning(
                        f"Rate limited — retrying in {wait}s "
                        f"(attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError(f"Enrichment failed after {max_retries} retries")

    def _apply_enrichment(self, batch: List[Document], enriched: EnrichmentResponse):
        enrichment_map = {item.chunk_index: item for item in enriched.chunks}

        for chunk in batch:
            idx = chunk.metadata["chunk_index"]
            meta = enrichment_map.get(idx)

            if meta:
                # Do not let LLM overwrite detected section titles
                if not chunk.metadata.get("section_title"):
                    chunk.metadata["section_title"] = meta.section_title

                chunk.metadata["topic"] = meta.topic
                chunk.metadata["summary"] = meta.summary
            else:
                if not chunk.metadata.get("section_title"):
                    chunk.metadata["section_title"] = ""
                if not chunk.metadata.get("topic"):
                    chunk.metadata["topic"] = ""
                if not chunk.metadata.get("summary"):
                    chunk.metadata["summary"] = ""