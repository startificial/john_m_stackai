"""
Text Extraction Service

Handles extraction of text content from various document formats.
Currently supports PDF files using PyMuPDF (fitz).

Text Extraction Considerations:
- PyMuPDF provides fast, C-based text extraction with layout preservation
- Using get_text("blocks") preserves document structure (paragraphs, columns)
- Page-by-page processing enables progress tracking and memory efficiency
- Text cleaning removes OCR artifacts and normalizes whitespace
"""

import re
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import fitz  # PyMuPDF


@dataclass
class ExtractedPage:
    """Container for extracted page content."""
    page_number: int
    text: str
    char_count: int


@dataclass
class ExtractedDocument:
    """Container for extracted document content."""
    pages: list[ExtractedPage]
    full_text: str
    page_count: int
    metadata: dict


class TextExtractor:
    """Handles text extraction from documents."""

    def __init__(self):
        pass

    def extract_from_pdf(self, file_path: str | Path) -> ExtractedDocument:
        """
        Extract text from a PDF file.

        Args:
            file_path: Path to the PDF file

        Returns:
            ExtractedDocument with pages and full text

        Raises:
            FileNotFoundError: If the PDF file doesn't exist
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        doc = fitz.open(file_path)
        try:
            pages = []
            all_text_parts = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                raw_text = self._extract_text_from_page(page)
                cleaned_text = self._clean_text(raw_text)

                if cleaned_text:
                    pages.append(ExtractedPage(
                        page_number=page_num + 1,  # 1-indexed
                        text=cleaned_text,
                        char_count=len(cleaned_text)
                    ))
                    all_text_parts.append(cleaned_text)

            metadata = self._extract_metadata(doc)

            return ExtractedDocument(
                pages=pages,
                full_text="\n\n".join(all_text_parts),
                page_count=len(doc),
                metadata=metadata
            )

        finally:
            doc.close()

    def _extract_text_from_page(self, page: fitz.Page) -> str:
        """
        Extract text from a single PDF page using block-based extraction.

        Uses 'blocks' mode to preserve paragraph structure and handle
        multi-column layouts better than simple text extraction.
        """
        blocks = page.get_text("blocks")
        text_blocks = []

        for block in blocks:
            if block[6] == 0:  # Text block (not image)
                text = block[4].strip()
                if text:
                    text_blocks.append(text)

        return "\n\n".join(text_blocks)

    def _clean_text(self, text: str) -> str:
        """Clean extracted text by removing extra whitespace and artifacts."""
        # Normalize multiple spaces to single space
        text = re.sub(r' +', ' ', text)
        # Limit multiple newlines to maximum of 2
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Strip whitespace from each line
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        return text.strip()

    def _extract_metadata(self, doc: fitz.Document) -> dict:
        """Extract metadata from PDF document."""
        metadata = doc.metadata
        return {
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
            "subject": metadata.get("subject", ""),
            "keywords": metadata.get("keywords", ""),
            "creator": metadata.get("creator", ""),
            "producer": metadata.get("producer", ""),
            "creation_date": metadata.get("creationDate", ""),
            "modification_date": metadata.get("modDate", ""),
        }

    def get_pdf_metadata(self, file_path: str | Path) -> dict:
        """Extract only metadata from PDF file without full text extraction."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        doc = fitz.open(file_path)
        try:
            metadata = self._extract_metadata(doc)
            metadata["page_count"] = len(doc)
            return metadata
        finally:
            doc.close()


# Singleton instance
text_extractor = TextExtractor()
