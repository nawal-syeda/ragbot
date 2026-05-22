import hashlib
from pathlib import Path
from datetime import datetime


def build_metadata(
    pdf_path: str,
    tier: str = "fast",
    author: str = "",
    title: str = "",
    document_type: str = "book",
) -> dict:
    document_id = hashlib.md5(pdf_path.encode()).hexdigest()

    return {
        "source": pdf_path,
        "document_id": document_id,
        "tier": tier,
        "author": author,
        "title": title,
        "document_type": document_type,
        "ingested_at": datetime.now().isoformat(),
    }