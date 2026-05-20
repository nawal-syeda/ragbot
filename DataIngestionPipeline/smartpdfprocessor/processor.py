import tempfile
import logging
from typing import List
from google import genai
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from .text_extractor import TextExtractor
from .table_extractor import TableExtractor
from .image_captioner import ImageCaptioner
from .chunker import Chunker
from .metadata import build_metadata, build_fast_metadata

logger = logging.getLogger(__name__)


class SmartPDFProcessor:
    """
    Two-tier PDF processor for RAG ingestion.

    Tier 1 — process_pdf_fast():
        PyPDFLoader → RecursiveCharacterTextSplitter → base metadata
        No LLM calls. Instant. Queryable immediately.

    Tier 2 — process_pdf_rich():
        pymupdf4llm + pdfplumber + Gemini image captioning
        → RecursiveCharacterTextSplitter
        → Groq Llama 4 Scout semantic metadata enrichment
        Full pipeline. Runs in background. Replaces Tier 1 chunks.

    Args:
        gemini_api_key  : Gemini API key (image captioning only)
        groq_api_key    : Groq API key (semantic metadata enrichment)
        gemini_model    : Gemini model for image captioning (default gemini-1.5-flash)
        max_workers     : Gemini batch parallelism (1 = sequential, free tier safe)
        document_type   : "book" | "research_paper" | "reference"
    """

    def __init__(
        self,
        gemini_api_key: str,
        groq_api_key: str,
        gemini_model: str = "gemini-2.5-flash-lite",
        max_workers: int = 1,
        document_type: str = "book",
    ):
        gemini_client = genai.Client(api_key=gemini_api_key)

        self.document_type   = document_type
        self.text_extractor  = TextExtractor()
        self.table_extractor = TableExtractor()
        self.image_captioner = ImageCaptioner(gemini_client, gemini_model, max_workers)
        self.chunker         = Chunker(groq_api_key=groq_api_key)

    # ------------------------------------------------------------------ #
    #  TIER 1 — FAST (no LLM)                                             #
    # ------------------------------------------------------------------ #

    def process_pdf_fast(self, pdf_path: str) -> List[Document]:
        """
        Tier 1 — instant ingestion.
        PyPDFLoader + RecursiveCharacterTextSplitter only.
        No LLM calls. Queryable immediately after upload.
        Chunks tagged tier='fast' so Tier 2 can replace them.
        """
        pdf_path = str(pdf_path)
        logger.info(f"Fast ingestion: {pdf_path}")

        try:
            pages = PyPDFLoader(pdf_path).load()
            first_page_meta = pages[0].metadata if pages else {}

            # Join pages with markers for page range tracking
            full_text = ""
            for page in pages:
                page_num = page.metadata.get("page", 0) + 1
                full_text += f"\n\n[Page {page_num}]\n{page.page_content}"

            metadata = build_fast_metadata(
                pdf_path=pdf_path,
                document_type=self.document_type,
                author=first_page_meta.get("author", ""),
                title=first_page_meta.get("title", ""),
            )

            # Text splitting only — no LLM
            chunks = self.chunker.chunk_fast(
                text=full_text,
                metadata=metadata,
            )

            logger.info(f"Fast done — {len(chunks)} chunks from {pdf_path}")
            return chunks

        except Exception as e:
            logger.error(f"Fast ingestion failed for {pdf_path}: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  TIER 2 — RICH (with LLM enrichment)                                #
    # ------------------------------------------------------------------ #

    def process_pdf_rich(self, pdf_path: str) -> List[Document]:
        """
        Tier 2 — full pipeline.
        1. pymupdf4llm extracts markdown + images
        2. pdfplumber extracts tables
        3. Gemini captions images
        4. RecursiveCharacterTextSplitter chunks the enriched text
        5. Groq Llama 4 Scout enriches each chunk with semantic metadata

        Caller should delete tier='fast' chunks for this source
        from the vector DB before inserting these.
        """
        pdf_path = str(pdf_path)
        logger.info(f"Rich ingestion: {pdf_path}")

        try:
            with tempfile.TemporaryDirectory() as img_dir:
                # Step 1 — text + images
                md_pages = self.text_extractor.extract(pdf_path, img_dir)

                # Step 2 — tables
                tables_by_page = self.table_extractor.extract(pdf_path)

                # Step 3 — image captions
                images_by_page = self.image_captioner.collect(img_dir)
                captions_by_page = self.image_captioner.caption(images_by_page)

            # Step 4 — build full enriched text
            full_text = self._build_full_text(
                md_pages, tables_by_page, captions_by_page
            )

            if len(full_text.strip()) < 100:
                logger.warning(f"Extracted text too short for {pdf_path}")
                return []

            first_page_meta = md_pages[0].get("metadata", {}) if md_pages else {}
            metadata = build_metadata(
                pdf_path=pdf_path,
                tier="rich",
                author=first_page_meta.get("author", ""),
                title=first_page_meta.get("title", ""),
                document_type=self.document_type,
            )

            # Step 5 — text split (instant)
            chunks = self.chunker.chunk_fast(
                text=full_text,
                metadata=metadata,
            )

            # Step 6 — semantic enrichment (LLM)
            chunks = self.chunker.enrich(chunks)

            logger.info(f"Rich done — {len(chunks)} chunks from {pdf_path}")
            return chunks

        except Exception as e:
            logger.error(f"Rich ingestion failed for {pdf_path}: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  INSPECTION                                                           #
    # ------------------------------------------------------------------ #

    def inspect_extraction(self, pdf_path: str) -> dict:
        """
        Runs extraction pipeline minus chunking.
        Use in a notebook to verify text, tables, and captions.
        """
        pdf_path = str(pdf_path)

        with tempfile.TemporaryDirectory() as img_dir:
            md_pages = self.text_extractor.extract(pdf_path, img_dir)
            tables_by_page = self.table_extractor.extract(pdf_path)
            images_by_page = self.image_captioner.collect(img_dir)
            captions_by_page = self.image_captioner.caption(images_by_page)

        return {
            "total_pages": len(md_pages),
            "pages": [
                {
                    "page": i + 1,
                    "text_preview": self.text_extractor.clean(page["text"])[:300],
                    "tables": tables_by_page.get(i + 1, []),
                    "captions": captions_by_page.get(i + 1, []),
                }
                for i, page in enumerate(md_pages)
            ],
        }

    # ------------------------------------------------------------------ #
    #  INTERNAL                                                             #
    # ------------------------------------------------------------------ #

    def _build_full_text(
        self,
        md_pages: list,
        tables_by_page: dict,
        captions_by_page: dict,
    ) -> str:
        """
        Concatenates all pages into one enriched document string.
        [Page N] markers injected for page range tracking.
        Tables and image captions injected inline at their source page.
        """
        sections = []

        for i, page_data in enumerate(md_pages):
            page_num = i + 1
            page_text = self.text_extractor.clean(page_data["text"])
            sections.append(f"\n\n[Page {page_num}]\n{page_text}")

            for table in tables_by_page.get(page_num, []):
                sections.append(f"\n\n{table}")

            for cap in captions_by_page.get(page_num, []):
                if cap.get("type") == "logo":
                    continue
                line = f"\n\n[{cap['type'].upper()}] {cap['caption']}"
                if cap.get("key_data"):
                    line += f" Key data: {cap['key_data']}"
                sections.append(line)

        return "".join(sections)