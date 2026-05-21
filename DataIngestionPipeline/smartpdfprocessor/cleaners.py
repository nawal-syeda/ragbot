"""
cleaners.py — Text cleaning and content detection for RAG chunks.

Handles:
- Cleaning extraction artifacts (temp paths, image refs, page markers)
- Detecting broken/corrupted tables
- Equation detection flag for chunk metadata
"""

import re

from .equation_extractor import EquationExtractor

_equation_extractor = EquationExtractor()


# ------------------------------------------------------------------ #
# TEXT CLEANING
# ------------------------------------------------------------------ #

def clean_chunk_text(content: str) -> str:
    """
    Cleans temporary artifacts from extracted text before embedding.
    """
    # temp file image refs (Windows + Linux)
    content = re.sub(
        r"!\[\]\([^)]+(?:AppData/Local/Temp|/tmp|Temp)[^)]+\)",
        "",
        content,
        flags=re.IGNORECASE,
    )

    # remaining markdown image refs
    content = re.sub(r"!\[\]\([^)]+\)", "", content)

    # page markers injected during extraction
    content = re.sub(r"\[Page \d+\]\n*", "", content)

    # collapse excessive newlines
    content = re.sub(r"\n{3,}", "\n\n", content)

    return content.strip()


