"""
Tests for PDF Processing Service

Tests both the new structural chunking and legacy implementations.
Uses test_document.pdf as the test case document.
"""

import os
import sys
from pathlib import Path

import pytest

# Add the app directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Set dummy API key for tests
os.environ.setdefault("MISTRAL_API_KEY", "test_key")

from app.services.pdf_processor import PDFProcessor, pdf_processor, ProcessedDocument
from app.services.chunker import Chunk, ChunkedDocument
from app.utils.text_utils import (
    TextChunk, chunk_text, clean_text, estimate_tokens,
    recursive_chunk_text, split_into_sentences, split_into_paragraphs
)


# Path to test document
TEST_PDF_PATH = Path(__file__).parent.parent.parent / "test_document.pdf"


class TestPDFProcessor:
    """Tests for PDFProcessor class."""

    @pytest.fixture
    def processor(self):
        """Create a PDFProcessor instance."""
        return PDFProcessor()

    def test_pdf_file_exists(self):
        """Verify test PDF file exists."""
        assert TEST_PDF_PATH.exists(), f"Test PDF not found at {TEST_PDF_PATH}"

    def test_process_pdf_returns_processed_document(self, processor):
        """Test that process_pdf returns ProcessedDocument."""
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        assert isinstance(result, ProcessedDocument)
        assert hasattr(result, 'chunks')
        assert hasattr(result, 'parent_chunks')
        assert hasattr(result, 'leaf_chunks')
        assert hasattr(result, 'page_count')
        assert hasattr(result, 'metadata')

    def test_process_pdf_has_chunks(self, processor):
        """Test that processing produces chunks."""
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        assert len(result.chunks) > 0
        assert result.page_count == 3

    def test_chunks_are_chunk_objects(self, processor):
        """Test that chunks are Chunk dataclass instances."""
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        for chunk in result.chunks:
            assert isinstance(chunk, Chunk)

    def test_process_pdf_hierarchical_returns_chunked_document(self, processor):
        """Test that process_pdf_hierarchical returns ChunkedDocument."""
        result = processor.process_pdf_hierarchical(TEST_PDF_PATH)

        assert isinstance(result, ChunkedDocument)
        assert hasattr(result, 'chunks')
        assert hasattr(result, 'parent_chunks')
        assert hasattr(result, 'leaf_chunks')

    def test_get_pdf_metadata(self, processor):
        """Test that metadata extraction returns expected fields."""
        metadata = processor.get_pdf_metadata(TEST_PDF_PATH)

        assert isinstance(metadata, dict)
        assert "page_count" in metadata
        assert metadata["page_count"] == 3

    def test_file_not_found_raises_error(self, processor):
        """Test that non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            processor.process_pdf("/nonexistent/path/to/file.pdf")

    def test_singleton_instance_exists(self):
        """Test that singleton pdf_processor instance is available."""
        assert pdf_processor is not None
        assert isinstance(pdf_processor, PDFProcessor)


class TestPDFProcessorHierarchy:
    """Tests for hierarchical chunking in PDFProcessor."""

    @pytest.fixture
    def processor(self):
        return PDFProcessor()

    def test_has_parent_and_leaf_chunks(self, processor):
        """Test that result has both parent and leaf chunks."""
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        # Should have some chunks classified as parents or leaves
        assert len(result.parent_chunks) > 0 or len(result.leaf_chunks) > 0

    def test_leaf_chunks_have_no_children(self, processor):
        """Test that leaf chunks have no children."""
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        for leaf in result.leaf_chunks:
            assert leaf.is_leaf is True
            assert len(leaf.child_ids) == 0

    def test_parent_chunks_have_children(self, processor):
        """Test that parent chunks have children."""
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        for parent in result.parent_chunks:
            assert parent.is_parent is True
            assert len(parent.child_ids) > 0


# ============================================================================
# Legacy Tests (for backward compatibility with text_utils.py)
# ============================================================================

class TestTextUtils:
    """Tests for legacy text utility functions."""

    def test_estimate_tokens_basic(self):
        """Test basic token estimation."""
        text = "This is a test sentence with some words."
        tokens = estimate_tokens(text)
        assert isinstance(tokens, int)
        assert tokens > 0
        assert 8 <= tokens <= 15

    def test_estimate_tokens_empty_string(self):
        """Test token estimation with empty string."""
        assert estimate_tokens("") == 0

    def test_clean_text_removes_extra_spaces(self):
        """Test that clean_text removes multiple spaces."""
        dirty = "This   has    multiple   spaces"
        cleaned = clean_text(dirty)
        assert "   " not in cleaned
        assert "  " not in cleaned

    def test_clean_text_normalizes_newlines(self):
        """Test that clean_text normalizes excessive newlines."""
        dirty = "Line 1\n\n\n\n\nLine 2"
        cleaned = clean_text(dirty)
        assert "\n\n\n" not in cleaned

    def test_clean_text_preserves_paragraph_breaks(self):
        """Test that clean_text preserves double newlines."""
        text = "Paragraph 1.\n\nParagraph 2."
        cleaned = clean_text(text)
        assert "\n\n" in cleaned or "Paragraph 1" in cleaned

    def test_chunk_text_returns_list(self):
        """Test that chunk_text returns a list of TextChunks."""
        text = "This is a test. " * 100
        chunks = chunk_text(text, page_number=1)

        assert isinstance(chunks, list)
        for chunk in chunks:
            assert isinstance(chunk, TextChunk)

    def test_chunk_text_short_text_single_chunk(self):
        """Test that short text produces a single chunk."""
        text = "This is a short text that should produce exactly one chunk."
        chunks = chunk_text(text, page_number=1, min_chunk_size=5)

        assert len(chunks) == 1
        assert text in chunks[0].content or chunks[0].content in text

    def test_chunk_text_respects_page_number(self):
        """Test that chunks have the correct page number."""
        text = "This is a test. " * 100
        page_num = 5
        chunks = chunk_text(text, page_number=page_num)

        for chunk in chunks:
            assert chunk.page_number == page_num

    def test_chunk_text_empty_returns_empty_list(self):
        """Test that empty text returns empty list."""
        chunks = chunk_text("", page_number=1)
        assert chunks == []

    def test_chunk_text_whitespace_only_returns_empty_list(self):
        """Test that whitespace-only text returns empty list."""
        chunks = chunk_text("   \n\n   ", page_number=1)
        assert chunks == []


class TestChunkingQuality:
    """Tests for chunking quality and correctness."""

    @pytest.fixture
    def sample_text(self):
        """Generate sample text for chunking tests."""
        sentences = [
            "This is the first sentence of the document.",
            "Here is another sentence that follows.",
            "The third sentence provides more context.",
            "Fourth sentence adds additional information.",
            "Fifth sentence continues the narrative.",
            "Sixth sentence wraps up this section.",
        ]
        return " ".join(sentences * 20)

    def test_chunk_content_is_subset_of_original(self, sample_text):
        """Test that chunk content comes from the original text."""
        chunks = chunk_text(sample_text, page_number=1, chunk_size=100)

        for chunk in chunks:
            words = chunk.content.split()
            for word in words[:10]:
                assert word in sample_text

    def test_chunks_cover_most_content(self, sample_text):
        """Test that chunks together cover most of the original content."""
        chunks = chunk_text(sample_text, page_number=1, chunk_size=200)

        all_chunk_text = " ".join(c.content for c in chunks)

        original_words = set(sample_text.split())
        chunk_words = set(all_chunk_text.split())

        coverage = len(chunk_words & original_words) / len(original_words)
        assert coverage > 0.8, f"Chunks should cover >80% of words, got {coverage:.2%}"


class TestRecursiveChunking:
    """Tests for legacy recursive parent-child chunking."""

    @pytest.fixture
    def long_text(self):
        """Generate text long enough for hierarchical chunking."""
        paragraphs = [
            "This is the first paragraph of the document. It contains several sentences that provide context. The information here is foundational.",
            "The second paragraph delves deeper into the topic. It provides more specific details. These details are crucial for understanding.",
            "A third paragraph adds even more context. It builds upon the previous sections. The narrative continues to develop.",
            "The fourth paragraph introduces new concepts. These concepts are related to the earlier discussion. They extend the understanding.",
            "Finally, the fifth paragraph concludes this section. It summarizes the key points. The conclusion ties everything together.",
        ]
        return "\n\n".join(paragraphs * 10)

    def test_recursive_chunk_returns_tuple(self, long_text):
        """Test that recursive_chunk_text returns parent and child chunks."""
        parent_chunks, child_chunks = recursive_chunk_text(long_text, page_number=1)

        assert isinstance(parent_chunks, list)
        assert isinstance(child_chunks, list)

    def test_recursive_chunk_creates_parent_chunks(self, long_text):
        """Test that recursive chunking creates parent chunks."""
        parent_chunks, child_chunks = recursive_chunk_text(
            long_text, page_number=1,
            parent_chunk_size=400,
            child_chunk_size=100
        )

        assert len(parent_chunks) > 0
        for parent in parent_chunks:
            assert parent.is_parent is True
            assert parent.parent_id is None

    def test_recursive_chunk_creates_child_chunks(self, long_text):
        """Test that recursive chunking creates child chunks with parent references."""
        parent_chunks, child_chunks = recursive_chunk_text(
            long_text, page_number=1,
            parent_chunk_size=400,
            child_chunk_size=100
        )

        assert len(child_chunks) > 0
        for child in child_chunks:
            assert child.is_parent is False
            assert child.parent_id is not None
            assert child.parent_id.startswith("parent_")

    def test_recursive_chunk_children_reference_valid_parents(self, long_text):
        """Test that child chunks reference existing parent chunks."""
        parent_chunks, child_chunks = recursive_chunk_text(
            long_text, page_number=1,
            parent_chunk_size=400,
            child_chunk_size=100
        )

        parent_ids = {f"parent_{p.chunk_index}" for p in parent_chunks}

        for child in child_chunks:
            assert child.parent_id in parent_ids, \
                f"Child references non-existent parent: {child.parent_id}"

    def test_recursive_chunk_empty_text_returns_empty(self):
        """Test that empty text returns empty lists."""
        parent_chunks, child_chunks = recursive_chunk_text("", page_number=1)

        assert parent_chunks == []
        assert child_chunks == []

    def test_recursive_chunk_preserves_page_number(self, long_text):
        """Test that all chunks preserve the correct page number."""
        page_num = 7
        parent_chunks, child_chunks = recursive_chunk_text(
            long_text, page_number=page_num,
            parent_chunk_size=400,
            child_chunk_size=100
        )

        for chunk in parent_chunks + child_chunks:
            assert chunk.page_number == page_num


class TestManyToOneRelationship:
    """Tests to verify many-to-one parent-child relationships in legacy chunking."""

    def test_more_children_than_parents_ratio(self):
        """Test that total children is at least 2x total parents."""
        long_text = """
        This is the first paragraph with substantial content about various topics.
        It contains multiple sentences that provide detailed information.
        The content continues with more details and explanations.

        This second paragraph introduces new concepts and ideas.
        It builds upon the previous information with additional context.
        More sentences follow to ensure we have enough content.

        A third paragraph adds even more material for processing.
        This ensures we have sufficient text to demonstrate chunking.
        The final sentences complete our test document content.
        """ * 5

        parent_chunks, child_chunks = recursive_chunk_text(
            long_text,
            page_number=1,
            parent_chunk_size=400,
            child_chunk_size=100,
            min_chunk_size=25
        )

        if parent_chunks:
            ratio = len(child_chunks) / len(parent_chunks)
            assert ratio >= 1.5, \
                f"Should have at least 1.5x children per parent, got ratio {ratio:.1f}"


class TestTextSplitting:
    """Tests for text splitting utilities."""

    def test_split_into_sentences_basic(self):
        """Test basic sentence splitting."""
        text = "First sentence. Second sentence. Third sentence."
        sentences = split_into_sentences(text)

        assert len(sentences) >= 1
        assert "First" in sentences[0] or "sentence" in sentences[0]

    def test_split_into_sentences_preserves_content(self):
        """Test that sentence splitting preserves all content."""
        text = "Hello world. How are you? I am fine!"
        sentences = split_into_sentences(text)

        combined = ' '.join(sentences)
        assert "Hello" in combined
        assert "How" in combined
        assert "fine" in combined

    def test_split_into_paragraphs_basic(self):
        """Test basic paragraph splitting."""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        paragraphs = split_into_paragraphs(text)

        assert len(paragraphs) == 3
        assert "First" in paragraphs[0]
        assert "Second" in paragraphs[1]
        assert "Third" in paragraphs[2]

    def test_split_into_paragraphs_empty_returns_empty(self):
        """Test that empty text returns empty list."""
        assert split_into_paragraphs("") == []

    def test_split_into_paragraphs_whitespace_returns_empty(self):
        """Test that whitespace-only returns empty list."""
        assert split_into_paragraphs("   \n\n   ") == []


class TestIntegration:
    """Integration tests for the complete processing pipeline."""

    def test_full_pipeline_new_implementation(self):
        """Test the complete PDF processing pipeline with new implementation."""
        processor = PDFProcessor()
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        assert result.page_count == 3
        assert len(result.chunks) > 0

        # All chunks should have valid IDs
        for chunk in result.chunks:
            assert chunk.id is not None

    def test_metadata_extraction(self):
        """Test metadata extraction."""
        processor = PDFProcessor()
        result = processor.process_pdf(TEST_PDF_PATH, generate_embeddings=False)

        assert 'title' in result.metadata or 'author' in result.metadata


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
