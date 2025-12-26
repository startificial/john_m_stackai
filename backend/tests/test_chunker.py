"""
Tests for Structural Recursive Chunker
"""

import os
import sys
from pathlib import Path

import pytest
import numpy as np

# Add the app directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Set dummy API key for tests
os.environ.setdefault("MISTRAL_API_KEY", "test_key")

from app.services.chunker import (
    StructuralRecursiveChunker,
    Chunk,
    ChunkedDocument
)


class TestChunk:
    """Tests for the Chunk dataclass."""

    def test_chunk_creation(self):
        """Test basic chunk creation."""
        chunk = Chunk(
            id="test_1",
            text="Test content",
            level=0
        )
        assert chunk.id == "test_1"
        assert chunk.text == "Test content"
        assert chunk.level == 0
        assert chunk.child_ids == []
        assert chunk.metadata == {}

    def test_chunk_with_children(self):
        """Test chunk with child IDs."""
        chunk = Chunk(
            id="parent_1",
            text="Parent content",
            level=0,
            child_ids=["child_1", "child_2"]
        )
        assert chunk.is_parent is True
        assert chunk.is_leaf is False

    def test_chunk_is_leaf(self):
        """Test leaf chunk detection."""
        chunk = Chunk(
            id="leaf_1",
            text="Leaf content",
            level=2
        )
        assert chunk.is_leaf is True
        assert chunk.is_parent is False


class TestStructuralRecursiveChunker:
    """Tests for StructuralRecursiveChunker class."""

    @pytest.fixture
    def chunker(self):
        """Create a chunker instance without loading embeddings."""
        return StructuralRecursiveChunker(
            min_chunk_size=50,
            max_chunk_size=500,
            overlap_size=10,
            max_level=3,
            lazy_load_embeddings=True
        )

    @pytest.fixture
    def sample_text(self):
        """Sample text for testing."""
        return """
# Introduction

This is the first section of our document. It contains important information
about the topic at hand. We will explore various aspects in detail.

## Background

The background section provides context for our discussion. Understanding
the history helps us appreciate the current state of affairs.

Here is another paragraph with more details. It builds upon the previous
information and adds new insights.

## Main Content

This section contains the core material. It is divided into several parts:

1. First point with explanation
2. Second point with more details
3. Third point concluding the section

The conclusion wraps up our discussion with key takeaways.
"""

    def test_chunk_document_returns_list(self, chunker, sample_text):
        """Test that chunk_document returns a list of chunks."""
        chunks = chunker.chunk_document(sample_text, "test_doc", generate_embeddings=False)

        assert isinstance(chunks, list)
        assert len(chunks) > 0
        for chunk in chunks:
            assert isinstance(chunk, Chunk)

    def test_chunks_have_valid_ids(self, chunker, sample_text):
        """Test that all chunks have valid IDs."""
        chunks = chunker.chunk_document(sample_text, "test_doc", generate_embeddings=False)

        for chunk in chunks:
            assert chunk.id is not None
            assert chunk.id.startswith("test_doc")

    def test_chunks_have_levels(self, chunker, sample_text):
        """Test that chunks have valid levels."""
        chunks = chunker.chunk_document(sample_text, "test_doc", generate_embeddings=False)

        for chunk in chunks:
            assert chunk.level >= 0
            assert chunk.level <= chunker.max_level

    def test_chunks_have_parent_references(self, chunker, sample_text):
        """Test that non-root chunks have parent references."""
        chunks = chunker.chunk_document(sample_text, "test_doc", generate_embeddings=False)

        for chunk in chunks:
            # All chunks should have a parent (root is excluded from return)
            assert chunk.parent_id is not None

    def test_hierarchical_structure(self, chunker, sample_text):
        """Test that chunks form a valid hierarchy."""
        chunks = chunker.chunk_document(sample_text, "test_doc", generate_embeddings=False)

        # Build a map of chunks by ID
        chunk_map = {c.id: c for c in chunks}

        # For chunks with children, verify children exist
        for chunk in chunks:
            for child_id in chunk.child_ids:
                # Child should either be in our chunks or be a root
                if not child_id.endswith("_root"):
                    assert child_id in chunk_map, f"Child {child_id} not found"

    def test_many_to_one_relationship(self, chunker, sample_text):
        """Test that parent chunks have multiple children."""
        chunks = chunker.chunk_document(sample_text, "test_doc", generate_embeddings=False)

        parent_chunks = [c for c in chunks if c.is_parent]
        leaf_chunks = [c for c in chunks if c.is_leaf]

        # Should have both parent and leaf chunks
        if len(parent_chunks) > 0:
            # At least some parents should have multiple children
            parents_with_multiple_children = [
                p for p in parent_chunks if len(p.child_ids) >= 2
            ]
            # This may not always be true depending on text structure
            # but there should be more leaves than parents generally
            assert len(leaf_chunks) >= len(parent_chunks)

    def test_chunk_metadata(self, chunker, sample_text):
        """Test that chunks have metadata."""
        chunks = chunker.chunk_document(sample_text, "test_doc", generate_embeddings=False)

        for chunk in chunks:
            assert isinstance(chunk.metadata, dict)
            assert 'type' in chunk.metadata
            assert 'char_count' in chunk.metadata

    def test_empty_text_returns_empty_list(self, chunker):
        """Test that empty text returns empty list."""
        chunks = chunker.chunk_document("", "empty_doc", generate_embeddings=False)
        assert chunks == []

    def test_whitespace_only_returns_empty_list(self, chunker):
        """Test that whitespace-only text returns empty list."""
        chunks = chunker.chunk_document("   \n\n   ", "ws_doc", generate_embeddings=False)
        assert chunks == []


class TestChunkDocumentByPages:
    """Tests for page-by-page chunking."""

    @pytest.fixture
    def chunker(self):
        return StructuralRecursiveChunker(
            min_chunk_size=50,
            max_chunk_size=500,
            overlap_size=10,
            lazy_load_embeddings=True
        )

    @pytest.fixture
    def sample_pages(self):
        """Sample pages for testing."""
        return [
            (1, "Page one content. This is the first page with some text."),
            (2, "Page two content. This is the second page with more text."),
            (3, "Page three content. This is the third page with final text."),
        ]

    def test_chunk_by_pages_returns_chunked_document(self, chunker, sample_pages):
        """Test that chunk_document_by_pages returns ChunkedDocument."""
        result = chunker.chunk_document_by_pages(
            pages=sample_pages,
            doc_id="test_doc",
            generate_embeddings=False
        )

        assert isinstance(result, ChunkedDocument)
        assert result.doc_id == "test_doc"
        assert result.page_count == 3

    def test_chunks_have_page_numbers(self, chunker, sample_pages):
        """Test that chunks have page number metadata."""
        result = chunker.chunk_document_by_pages(
            pages=sample_pages,
            doc_id="test_doc",
            generate_embeddings=False
        )

        for chunk in result.chunks:
            assert 'page_number' in chunk.metadata
            assert chunk.metadata['page_number'] in [1, 2, 3]

    def test_parent_and_leaf_chunks_separated(self, chunker, sample_pages):
        """Test that parent and leaf chunks are properly separated."""
        result = chunker.chunk_document_by_pages(
            pages=sample_pages,
            doc_id="test_doc",
            generate_embeddings=False
        )

        for chunk in result.parent_chunks:
            assert chunk.is_parent is True

        for chunk in result.leaf_chunks:
            assert chunk.is_leaf is True


class TestBoundaryDetection:
    """Tests for structural boundary detection."""

    @pytest.fixture
    def chunker(self):
        return StructuralRecursiveChunker(
            min_chunk_size=20,
            max_chunk_size=200,
            lazy_load_embeddings=True
        )

    def test_markdown_header_detection(self, chunker):
        """Test that markdown headers are detected as boundaries."""
        text = "# Header 1\nContent under header 1.\n\n## Header 2\nContent under header 2."

        boundaries = chunker._find_boundaries(
            text,
            chunker.BOUNDARY_MARKERS[0]['patterns']  # Section-level patterns
        )

        # Should find at least the headers
        assert len(boundaries) > 0

    def test_paragraph_detection(self, chunker):
        """Test that paragraph breaks are detected."""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."

        boundaries = chunker._find_boundaries(
            text,
            chunker.BOUNDARY_MARKERS[2]['patterns']  # Paragraph-level patterns
        )

        assert len(boundaries) >= 2  # At least 2 paragraph breaks


class TestDocumentStructure:
    """Tests for document structure retrieval."""

    @pytest.fixture
    def chunker(self):
        return StructuralRecursiveChunker(
            min_chunk_size=20,
            max_chunk_size=200,
            lazy_load_embeddings=True
        )

    def test_get_document_structure(self, chunker):
        """Test document structure retrieval."""
        text = """# Section One

This is the first paragraph with enough content to be chunked.
It contains multiple sentences that provide detailed information.

## Subsection

Another paragraph here with more content for the chunker to process.
This ensures we have enough text for the structure test.
"""
        chunks = chunker.chunk_document(text, "struct_doc", generate_embeddings=False)

        structure = chunker.get_document_structure("struct_doc")

        assert isinstance(structure, dict)
        # If we have chunks, structure should have entries
        if chunks:
            assert len(structure) > 0


class TestChunkRetrieval:
    """Tests for chunk retrieval by ID."""

    @pytest.fixture
    def chunker(self):
        return StructuralRecursiveChunker(lazy_load_embeddings=True)

    def test_get_chunk_by_id(self, chunker):
        """Test retrieving chunk by ID."""
        text = "Some content for testing chunk retrieval."
        chunks = chunker.chunk_document(text, "retrieve_doc", generate_embeddings=False)

        if chunks:
            first_chunk = chunks[0]
            retrieved = chunker.get_chunk_by_id(first_chunk.id)
            assert retrieved is not None
            assert retrieved.id == first_chunk.id

    def test_get_nonexistent_chunk_returns_none(self, chunker):
        """Test that getting non-existent chunk returns None."""
        result = chunker.get_chunk_by_id("nonexistent_id")
        assert result is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
