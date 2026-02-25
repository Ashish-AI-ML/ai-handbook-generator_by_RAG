"""PDF text extraction and preprocessing."""

import pdfplumber
import re
from pathlib import Path


def extract_text(pdf_path: str | Path) -> str:
    """
    Extract all text from a PDF file using pdfplumber.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Cleaned, concatenated text from all pages.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages_text: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages_text.append(text)

    raw_text = "\n\n".join(pages_text)
    return _clean_text(raw_text)


def _clean_text(text: str) -> str:
    """Normalize whitespace, fix encoding artefacts, remove page numbers."""
    # Replace common ligatures / encoding issues
    replacements = {
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "--",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # Collapse runs of 3+ newlines → 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse runs of 3+ spaces → 1
    text = re.sub(r" {3,}", " ", text)
    # Strip trailing whitespace per line
    text = "\n".join(line.rstrip() for line in text.splitlines())

    return text.strip()


def get_text_stats(text: str) -> dict:
    """Return basic stats about extracted text."""
    words = text.split()
    return {
        "characters": len(text),
        "words": len(words),
        "lines": text.count("\n") + 1,
        "paragraphs": text.count("\n\n") + 1,
    }
