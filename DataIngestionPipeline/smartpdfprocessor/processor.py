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
        PyPDFLoader → join pages with markers → Gemini 3 Flash semantic chunking
        Text only. Queryable within seconds of upload.

    Tier 2 — process_pdf_rich():
        pymupdf4llm + pdfplumber + Gemini image captioning + Gemini 3 Flash chunking
        Full pipeline: markdown + tables + image captions + LLM chunks.
        Runs in background. Replaces Tier 1 chunks.

    Args:
        gemini_api_key  : Gemini API key (image captioning + semantic chunking)
        gemini_model    : Gemini model for image captioning (default gemini-1.5-flash)
        max_workers     : Gemini batch parallelism (1 = sequential, free tier safe)
        document_type   : "book" | "research_paper" | "reference"
    """

    def __init__(
        self,
        gemini_api_key: str,
        gemini_model: str = "gemini-2.5-flash-lite",
        max_workers: int = 1,
        document_type: str = "book",
    ):
        gemini_client = genai.Client(api_key=gemini_api_key)

        self.document_type   = document_type
        self.text_extractor  = TextExtractor()
        self.table_extractor = TableExtractor()
        self.image_captioner = ImageCaptioner(gemini_client, gemini_model, max_workers)
        self.chunker         = Chunker(gemini_client)

    def process_pdf_fast(self, pdf_path: str) -> List[Document]:
        pdf_path = str(pdf_path)
        logger.info(f"Fast ingestion: {pdf_path}")

        try:
            pages = PyPDFLoader(pdf_path).load()

            first_page_meta = pages[0].metadata if pages else {}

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

            chunks = self.chunker.chunk(
                text=full_text,
                metadata=metadata,
            )

            logger.info(f"Fast done — {len(chunks)} chunks from {pdf_path}")
            return chunks

        except Exception as e:
            logger.error(f"Fast ingestion failed for {pdf_path}: {e}")
            return []

    def process_pdf_rich(self, pdf_path: str) -> List[Document]:
        pdf_path = str(pdf_path)
        logger.info(f"Rich ingestion: {pdf_path}")

        try:
            with tempfile.TemporaryDirectory() as img_dir:
                md_pages = self.text_extractor.extract(pdf_path, img_dir)
                tables_by_page = self.table_extractor.extract(pdf_path)
                images_by_page = self.image_captioner.collect(img_dir)
                captions_by_page = self.image_captioner.caption(images_by_page)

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

            all_chunks = self.chunker.chunk(
                text=full_text,
                metadata=metadata,
            )

            logger.info(f"Rich done — {len(all_chunks)} chunks from {pdf_path}")
            return all_chunks

        except Exception as e:
            logger.error(f"Rich ingestion failed for {pdf_path}: {e}")
            return []

    def inspect_extraction(self, pdf_path: str) -> dict:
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

    def _build_full_text(
        self,
        md_pages: list,
        tables_by_page: dict,
        captions_by_page: dict,
    ) -> str:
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