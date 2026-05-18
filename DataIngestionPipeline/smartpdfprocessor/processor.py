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
        PyPDFLoader → split → tag metadata
        Text only. No tables, no images.
        Queryable within seconds of upload.

    Tier 2 — process_pdf_rich():
        pymupdf4llm + pdfplumber + Gemini → enriched chunks
        Full pipeline: markdown + tables + image captions.
        Designed to run in background and replace Tier 1 chunks.

    Args:
        gemini_api_key  : Gemini API key
        chunk_size      : Token target per chunk (default 1800 for books)
        chunk_overlap   : Overlap between chunks (default 200)
        gemini_model    : Gemini model name (default gemini-1.5-flash, 15 RPM free)
        max_workers     : Gemini batch parallelism (1 = sequential, safe for free tier)
        document_type   : "book" | "research_paper" | "reference"
    """

    def __init__(
        self,
        gemini_api_key: str,
        chunk_size: int = 1800,
        chunk_overlap: int = 200,
        gemini_model: str = "gemini-1.5-flash",
        max_workers: int = 1,
        document_type: str = "book",
    ):
        self.document_type = document_type

        client = genai.Client(api_key=gemini_api_key)

        self.text_extractor  = TextExtractor()
        self.table_extractor = TableExtractor()
        self.image_captioner = ImageCaptioner(client, gemini_model, max_workers)
        self.chunker         = Chunker(chunk_size, chunk_overlap)

    # ------------------------------------------------------------------ #
    #  TIER 1 — FAST                                                       #
    # ------------------------------------------------------------------ #

    def process_pdf_fast(self, pdf_path: str) -> List[Document]:
        """
        Tier 1 — fast ingestion using PyPDFLoader.
        Text only. Queryable within seconds of upload.
        Chunks tagged tier='fast' so Tier 2 can replace them.
        """
        pdf_path = str(pdf_path)
        logger.info(f"Fast ingestion: {pdf_path}")

        try:
            pages = PyPDFLoader(pdf_path).load()
            raw_chunks = self.chunker.text_splitter.split_documents(pages)

            chunks = []
            for chunk_index, chunk in enumerate(raw_chunks):
                chunk.metadata.update(
                    build_fast_metadata(pdf_path, self.document_type, chunk_index)
                )
                chunks.append(chunk)

            logger.info(f"Fast done — {len(chunks)} chunks from {pdf_path}")
            return chunks

        except Exception as e:
            logger.error(f"Fast ingestion failed for {pdf_path}: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  TIER 2 — RICH                                                       #
    # ------------------------------------------------------------------ #

    def process_pdf_rich(self, pdf_path: str) -> List[Document]:
        """
        Tier 2 — full pipeline.
        Runs in background. Caller should delete tier='fast' chunks
        for this source from the vector DB before inserting these.
        """
        pdf_path = str(pdf_path)
        logger.info(f"Rich ingestion: {pdf_path}")

        try:
            with tempfile.TemporaryDirectory() as img_dir:

                # Step 1 — text + images (single pymupdf4llm pass)
                md_pages = self.text_extractor.extract(pdf_path, img_dir)
                total_pages = len(md_pages)

                # Step 2 — tables
                tables_by_page = self.table_extractor.extract(pdf_path)

                # Step 3 — image captions
                images_by_page = self.image_captioner.collect(img_dir)
                captions_by_page = self.image_captioner.caption(images_by_page)

            # Step 4 — enrich and chunk
            all_chunks = []
            chunk_index = 0

            for page_num, page_data in enumerate(md_pages, start=1):
                page_meta = page_data.get("metadata", {})
                metadata = build_metadata(
                    pdf_path=pdf_path,
                    page_num=page_num,
                    total_pages=total_pages,
                    document_type=self.document_type,
                    tier="rich",
                    chunk_index=chunk_index,
                    author=page_meta.get("author", ""),
                    title=page_meta.get("title", ""),
                )

                page_chunks = self.chunker.enrich_and_chunk(
                    page_text=self.text_extractor.clean(page_data["text"]),
                    tables=tables_by_page.get(page_num, []),
                    captions=captions_by_page.get(page_num, []),
                    metadata=metadata,
                )

                chunk_index += len(page_chunks)
                all_chunks.extend(page_chunks)

            logger.info(f"Rich done — {len(all_chunks)} chunks from {pdf_path}")
            return all_chunks

        except Exception as e:
            logger.error(f"Rich ingestion failed for {pdf_path}: {e}")
            return []

    # ------------------------------------------------------------------ #
    #  INSPECTION                                                           #
    # ------------------------------------------------------------------ #

    def inspect_extraction(self, pdf_path: str) -> dict:
        """
        Runs the Tier 2 pipeline minus chunking.
        Use in a notebook to verify text, tables, and captions
        before committing to process_pdf_rich().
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