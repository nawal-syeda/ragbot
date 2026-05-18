import pdfplumber
import logging

logger = logging.getLogger(__name__)


class TableExtractor:
    """
    Extracts tables from PDFs using pdfplumber and converts
    them to clean markdown strings ready for embedding.
    """

    def extract(self, pdf_path: str) -> dict:
        """
        Extracts all tables from a PDF, grouped by page number.

        Returns:
            { page_num (1-indexed): [markdown_table_str, ...] }
        """
        tables_by_page = {}
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_num = i + 1
                    raw_tables = page.extract_tables()
                    md_tables = [
                        self._to_markdown(t)
                        for t in raw_tables
                        if t and len(t) >= 2
                    ]
                    md_tables = [t for t in md_tables if t]
                    if md_tables:
                        tables_by_page[page_num] = md_tables
        except Exception as e:
            logger.warning(f"Table extraction failed for {pdf_path}: {e}")

        return tables_by_page

    def _to_markdown(self, table: list) -> str:
        """
        Converts a pdfplumber raw table (list of lists) to a
        markdown table string.

        Handles:
        - Empty cells → empty string
        - HTML <br> tags in headers → space
        """
        if not table or len(table) < 2:
            return ""

        header = "| " + " | ".join(
            str(cell or "").strip().replace("<br>", " ")
            for cell in table[0]
        ) + " |"

        separator = "| " + " | ".join(
            "---" for _ in table[0]
        ) + " |"

        rows = [
            "| " + " | ".join(
                str(cell or "").strip() for cell in row
            ) + " |"
            for row in table[1:]
        ]

        return "\n".join([header, separator] + rows)