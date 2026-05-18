from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List
import logging

logger = logging.getLogger(__name__)


class Chunker:
    """
    Enriches page content with tables and image captions,
    then splits into chunks using RecursiveCharacterTextSplitter.

    Default chunk sizes are tuned for books (1800/200).
    Use smaller sizes for research papers (1000/100).
    """

    def __init__(self, chunk_size: int = 1800, chunk_overlap: int = 200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def enrich_and_chunk(
        self,
        page_text: str,
        tables: List[str],
        captions: List[dict],
        metadata: dict,
    ) -> List[Document]:
        enriched = self._enrich(page_text, tables, captions)

        if len(enriched.strip()) < 50:
            return []

        return self.text_splitter.create_documents(
            texts=[enriched],
            metadatas=[metadata],
        )

    def _enrich(
        self,
        page_text: str,
        tables: List[str],
        captions: List[dict],
    ) -> str:
        sections = [page_text.strip()]

        if tables:
            sections.append("\n\n<!-- TABLES -->")
            for i, table in enumerate(tables, start=1):
                sections.append(f"\n**Table {i}:**\n{table}\n")

        if captions:
            sections.append("\n\n<!-- IMAGES -->")
            for cap in captions:
                if cap.get("type") == "logo":
                    continue
                image_type = cap.get("type", "image")
                description = cap.get("caption", "")
                key_data = cap.get("key_data")
                line = f"\n**[{image_type.upper()}]** {description}"
                if key_data:
                    line += f" Key data: {key_data}"
                sections.append(line)

        return "\n".join(sections)