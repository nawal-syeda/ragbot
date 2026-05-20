import pdfplumber
import logging
import re

logger = logging.getLogger(__name__)


class TableExtractor:
    """
    Extracts tables from PDFs using pdfplumber and converts
    them to clean markdown strings ready for embedding.

    Skips:
    - broken OCR/extraction-noise tables
    - giant meaningless tables
    - appendix/reference-heavy pages
    """

    def extract(self, pdf_path: str) -> dict:
        tables_by_page = {}

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_num = i + 1
                    raw_tables = page.extract_tables()

                    md_tables = []

                    for table in raw_tables:
                        if not table or len(table) < 2:
                            continue

                        md = self._to_markdown(table)

                        if not md:
                            continue

                        if self._looks_like_broken_table(md):
                            continue

                        md_tables.append(md)

                    if not md_tables:
                        continue

                    if self._looks_like_appendix(page, md_tables):
                        continue

                    tables_by_page[page_num] = md_tables

        except Exception as e:
            logger.warning(f"Table extraction failed for {pdf_path}: {e}")

        return tables_by_page

    def _to_markdown(self, table: list) -> str:
        if not table or len(table) < 2:
            return ""

        table = [
            row for row in table
            if row and any(str(cell or "").strip() for cell in row)
        ]

        if len(table) < 2:
            return ""

        header_cells = [self._clean_cell(cell) for cell in table[0]]

        if len(header_cells) > 12 and sum(bool(c) for c in header_cells) < 2:
            return ""

        header = "| " + " | ".join(header_cells) + " |"
        separator = "| " + " | ".join("---" for _ in header_cells) + " |"

        rows = []

        for row in table[1:]:
            row_cells = [self._clean_cell(cell) for cell in row]

            if len(row_cells) < len(header_cells):
                row_cells += [""] * (len(header_cells) - len(row_cells))
            elif len(row_cells) > len(header_cells):
                row_cells = row_cells[:len(header_cells)]

            rows.append("| " + " | ".join(row_cells) + " |")

        return "\n".join([header, separator] + rows)

    def _clean_cell(self, cell) -> str:
        text = str(cell or "").strip()
        text = text.replace("<br>", " ")
        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)
        text = text.replace("|", " ")
        return text.strip()

    def _looks_like_broken_table(self, table_markdown: str) -> bool:
        lines = table_markdown.splitlines()
        table_lines = [line for line in lines if line.strip().startswith("|")]

        if len(table_lines) < 5:
            return False

        tiny_cells = 0
        total_cells = 0
        empty_cells = 0

        for line in table_lines:
            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            total_cells += len(cells)
            tiny_cells += sum(1 for cell in cells if 0 < len(cell) <= 3)
            empty_cells += sum(1 for cell in cells if not cell)

        if total_cells == 0:
            return False

        tiny_ratio = tiny_cells / total_cells
        empty_ratio = empty_cells / total_cells

        too_many_columns = max(
            len(line.split("|")[1:-1])
            for line in table_lines
        ) > 20

        return (
            tiny_ratio > 0.60
            or empty_ratio > 0.75
            or too_many_columns
        )

    def _looks_like_appendix(self, page, md_tables: list[str]) -> bool:
        try:
            text = (page.extract_text() or "").lower()
        except Exception:
            return False

        appendix_signals = [
            "appendix",
            "supplementary",
            "references",
            "bibliography",
            "attention visualizations",
            "additional results",
        ]

        if any(signal in text for signal in appendix_signals):
            return True

        if len(md_tables) >= 4:
            return True

        return False