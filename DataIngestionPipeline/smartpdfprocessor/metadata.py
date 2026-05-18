import hashlib
from pathlib import Path
from datetime import datetime


def build_metadata(
    pdf_path: str,
    page_num: int,
    total_pages: int,
    document_type: str,
    tier: str,
    chunk_index: int = 0,
    author: str = "",
    title: str = "",
) -> dict:
    """
    Builds stable, rich metadata for every chunk.

    document_id  — MD5 of file path. Same across all chunks from same document.
    chunk_id     — MD5 of path + page + chunk_index. Unique per chunk.
    chunk_index  — sequential integer across the document.
    """
    document_id = hashlib.md5(pdf_path.encode()).hexdigest()
    chunk_id = hashlib.md5(
        f"{pdf_path}-{page_num}-{chunk_index}".encode()
    ).hexdigest()

    return {
        "source": pdf_path,
        "file_name": Path(pdf_path).name,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "page": page_num,
        "total_pages": total_pages,
        "document_type": document_type,
        "content_type": "pdf",
        "tier": tier,
        "chunk_method": "smart_pdf_processor",
        "author": author,
        "title": title,
        "ingested_at": datetime.utcnow().isoformat(),
    }


def build_fast_metadata(
    pdf_path: str,
    document_type: str,
    chunk_index: int,
) -> dict:
    """
    Metadata for Tier 1 fast chunks.
    Page number not available from PyPDFLoader in the same way,
    so chunk_index is used as the position reference.
    """
    document_id = hashlib.md5(pdf_path.encode()).hexdigest()
    chunk_id = hashlib.md5(
        f"{pdf_path}-fast-{chunk_index}".encode()
    ).hexdigest()

    return {
        "source": pdf_path,
        "file_name": Path(pdf_path).name,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "document_type": document_type,
        "content_type": "pdf",
        "tier": "fast",
        "chunk_method": "pypdf_fast",
        "ingested_at": datetime.utcnow().isoformat(),
    }