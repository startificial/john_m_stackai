"""
PDF Processing Service

Orchestrates text extraction and chunking for PDF documents.
Provides a unified interface for processing PDFs into hierarchical chunks.

This module acts as a facade over:
- text_extractor: Handles PDF text extraction using PyMuPDF
- chunker: Handles structural recursive chunking with embeddings
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Tuple

from app.services.text_extractor import TextExtractor, text_extractor, ExtractedDocument
from app.services.chunker import (
    StructuralRecursiveChunker,
    structural_chunker,
    Chunk,
    ChunkedDocument
)
from app.config import get_settings

settings = get_settings()


@dataclass
class ProcessedDocument:
    """Container for fully processed PDF document."""
    doc_id: str
    chunks: List[Chunk]
    parent_chunks: List[Chunk]
    leaf_chunks: List[Chunk]
    page_count: int
    metadata: dict


class PDFProcessor:
    """
    High-level PDF processor that combines extraction and chunking.

    Provides both the new structural chunking and legacy compatibility methods.
    """

    def __init__(
        self,
        extractor: Optional[TextExtractor] = None,
        chunker: Optional[StructuralRecursiveChunker] = None,
        # Legacy parameters for backward compatibility
        parent_chunk_size: int = None,
        child_chunk_size: int = None,
        chunk_overlap: int = None,
        min_chunk_size: int = None
    ):
        self.extractor = extractor or text_extractor
        self._chunker = chunker

        # Store legacy parameters
        self._parent_chunk_size = parent_chunk_size
        self._child_chunk_size = child_chunk_size
        self._chunk_overlap = chunk_overlap
        self._min_chunk_size = min_chunk_size

    @property
    def chunker(self) -> StructuralRecursiveChunker:
        """Lazy initialization of chunker with custom parameters."""
        if self._chunker is None:
            # Create chunker with custom parameters if provided
            if any([self._parent_chunk_size, self._child_chunk_size,
                    self._chunk_overlap, self._min_chunk_size]):
                self._chunker = StructuralRecursiveChunker(
                    max_chunk_size=(self._parent_chunk_size or settings.parent_chunk_size) * 4,
                    min_chunk_size=(self._min_chunk_size or settings.min_chunk_size) * 4,
                    overlap_size=self._chunk_overlap or settings.chunk_overlap,
                    lazy_load_embeddings=True
                )
            else:
                self._chunker = structural_chunker
        return self._chunker

    def process_pdf(
        self,
        file_path: str | Path,
        doc_id: Optional[str] = None,
        generate_embeddings: bool = True
    ) -> ProcessedDocument:
        """
        Process a PDF file with structural recursive chunking.

        Args:
            file_path: Path to the PDF file
            doc_id: Optional document identifier (defaults to filename)
            generate_embeddings: Whether to generate embeddings for chunks

        Returns:
            ProcessedDocument with chunks and metadata
        """
        file_path = Path(file_path)
        if doc_id is None:
            doc_id = file_path.stem

        # Extract text from PDF
        extracted = self.extractor.extract_from_pdf(file_path)

        # Prepare pages for chunking
        pages = [
            (page.page_number, page.text)
            for page in extracted.pages
        ]

        # Chunk the document
        chunked = self.chunker.chunk_document_by_pages(
            pages=pages,
            doc_id=doc_id,
            generate_embeddings=generate_embeddings
        )

        return ProcessedDocument(
            doc_id=doc_id,
            chunks=chunked.chunks,
            parent_chunks=chunked.parent_chunks,
            leaf_chunks=chunked.leaf_chunks,
            page_count=extracted.page_count,
            metadata=extracted.metadata
        )

    def process_pdf_hierarchical(self, file_path: str | Path) -> ChunkedDocument:
        """
        Process a PDF with hierarchical chunking.

        This is the recommended method for RAG applications.
        Uses structural boundaries to create parent-child chunk relationships.

        Args:
            file_path: Path to the PDF file

        Returns:
            ChunkedDocument with parent and leaf chunks
        """
        file_path = Path(file_path)
        doc_id = file_path.stem

        extracted = self.extractor.extract_from_pdf(file_path)

        pages = [
            (page.page_number, page.text)
            for page in extracted.pages
        ]

        return self.chunker.chunk_document_by_pages(
            pages=pages,
            doc_id=doc_id,
            generate_embeddings=True
        )

    def get_pdf_metadata(self, file_path: str | Path) -> dict:
        """Extract metadata from PDF file."""
        return self.extractor.get_pdf_metadata(file_path)

    def extract_text_from_page(self, page) -> str:
        """
        Extract text from a single PDF page.

        Legacy method for backward compatibility.
        """
        return self.extractor._extract_text_from_page(page)

    # =========================================================================
    # Legacy compatibility methods
    # =========================================================================

    def process_pdf_legacy(
        self,
        file_path: str | Path
    ) -> Tuple[List["LegacyTextChunk"], int]:
        """
        Legacy method for backward compatibility.

        Returns chunks in the old TextChunk format.
        """
        from app.utils.text_utils import TextChunk, recursive_chunk_text, clean_text
        import fitz

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        all_parent_chunks = []
        all_child_chunks = []
        doc = fitz.open(file_path)

        try:
            page_count = len(doc)
            parent_base_index = 0
            child_base_index = 0

            parent_chunk_size = self._parent_chunk_size or settings.parent_chunk_size
            child_chunk_size = self._child_chunk_size or settings.child_chunk_size
            chunk_overlap = self._chunk_overlap or settings.chunk_overlap
            min_chunk_size = self._min_chunk_size or settings.min_chunk_size

            for page_num in range(page_count):
                page = doc[page_num]
                raw_text = self.extractor._extract_text_from_page(page)
                cleaned_text = clean_text(raw_text)

                if cleaned_text:
                    parent_chunks, child_chunks = recursive_chunk_text(
                        text=cleaned_text,
                        page_number=page_num + 1,
                        parent_chunk_size=parent_chunk_size,
                        child_chunk_size=child_chunk_size,
                        chunk_overlap=chunk_overlap,
                        min_chunk_size=min_chunk_size
                    )

                    # Adjust indices to be globally unique
                    for chunk in parent_chunks:
                        old_parent_idx = chunk.chunk_index
                        chunk.chunk_index = parent_base_index + old_parent_idx
                        chunk.children_ids = [
                            f"child_{child_base_index + int(cid.split('_')[1])}"
                            for cid in chunk.children_ids
                        ]
                        all_parent_chunks.append(chunk)
                    parent_base_index = len(all_parent_chunks)

                    for chunk in child_chunks:
                        old_child_idx = chunk.chunk_index
                        chunk.chunk_index = child_base_index + old_child_idx
                        if chunk.parent_id:
                            old_parent_idx = int(chunk.parent_id.split('_')[1])
                            chunk.parent_id = f"parent_{parent_base_index - len(parent_chunks) + old_parent_idx}"
                        all_child_chunks.append(chunk)
                    child_base_index = len(all_child_chunks)

        finally:
            doc.close()

        # For legacy compatibility, return combined chunks
        all_chunks = all_parent_chunks + all_child_chunks
        return all_chunks, page_count


# Type alias for legacy compatibility
LegacyTextChunk = "TextChunk"


# Singleton instance
pdf_processor = PDFProcessor()
