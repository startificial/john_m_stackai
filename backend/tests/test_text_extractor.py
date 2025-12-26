"""
Tests for Text Extraction Service
"""

import os
import sys
from pathlib import Path

import pytest

# Add the app directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.text_extractor import TextExtractor, text_extractor, ExtractedDocument, ExtractedPage


# Path to test document
TEST_PDF_PATH = Path(__file__).parent.parent.parent / "test_document.pdf"


class TestTextExtractor:
    """Tests for TextExtractor class."""

    @pytest.fixture
    def extractor(self):
        """Create a TextExtractor instance."""
        return TextExtractor()

    def test_pdf_file_exists(self):
        """Verify test PDF file exists."""
        assert TEST_PDF_PATH.exists(), f"Test PDF not found at {TEST_PDF_PATH}"

    def test_extract_from_pdf_returns_extracted_document(self, extractor):
        """Test that extract_from_pdf returns ExtractedDocument."""
        result = extractor.extract_from_pdf(TEST_PDF_PATH)

        assert isinstance(result, ExtractedDocument)
        assert hasattr(result, 'pages')
        assert hasattr(result, 'full_text')
        assert hasattr(result, 'page_count')
        assert hasattr(result, 'metadata')

    def test_extract_from_pdf_has_pages(self, extractor):
        """Test that extraction produces pages."""
        result = extractor.extract_from_pdf(TEST_PDF_PATH)

        assert len(result.pages) > 0
        assert result.page_count == 3  # Test document has 3 pages

    def test_extracted_pages_have_correct_structure(self, extractor):
        """Test that each page has the expected structure."""
        result = extractor.extract_from_pdf(TEST_PDF_PATH)

        for page in result.pages:
            assert isinstance(page, ExtractedPage)
            assert isinstance(page.page_number, int)
            assert page.page_number >= 1
            assert isinstance(page.text, str)
            assert len(page.text) > 0
            assert isinstance(page.char_count, int)
            assert page.char_count > 0

    def test_page_numbers_are_sequential(self, extractor):
        """Test that page numbers are valid and sequential."""
        result = extractor.extract_from_pdf(TEST_PDF_PATH)

        page_numbers = [p.page_number for p in result.pages]
        for i, num in enumerate(page_numbers):
            assert num == i + 1, f"Expected page {i + 1}, got {num}"

    def test_full_text_contains_page_content(self, extractor):
        """Test that full_text contains content from all pages."""
        result = extractor.extract_from_pdf(TEST_PDF_PATH)

        # Check that content from each page appears in full text
        for page in result.pages:
            # At least some words from each page should be in full text
            page_words = page.text.split()[:5]
            for word in page_words:
                if len(word) > 3:  # Skip short words
                    assert word in result.full_text

    def test_metadata_has_expected_fields(self, extractor):
        """Test that metadata contains expected fields."""
        result = extractor.extract_from_pdf(TEST_PDF_PATH)

        expected_fields = ['title', 'author', 'subject', 'keywords']
        for field in expected_fields:
            assert field in result.metadata

    def test_get_pdf_metadata(self, extractor):
        """Test standalone metadata extraction."""
        metadata = extractor.get_pdf_metadata(TEST_PDF_PATH)

        assert isinstance(metadata, dict)
        assert 'page_count' in metadata
        assert metadata['page_count'] == 3

    def test_file_not_found_raises_error(self, extractor):
        """Test that non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            extractor.extract_from_pdf("/nonexistent/path/to/file.pdf")

    def test_singleton_instance_exists(self):
        """Test that singleton instance is available."""
        assert text_extractor is not None
        assert isinstance(text_extractor, TextExtractor)


class TestTextCleaning:
    """Tests for text cleaning functionality."""

    @pytest.fixture
    def extractor(self):
        return TextExtractor()

    def test_clean_text_removes_extra_spaces(self, extractor):
        """Test that cleaning removes multiple spaces."""
        dirty = "This   has    multiple   spaces"
        cleaned = extractor._clean_text(dirty)
        assert "   " not in cleaned
        assert "  " not in cleaned

    def test_clean_text_normalizes_newlines(self, extractor):
        """Test that cleaning normalizes excessive newlines."""
        dirty = "Line 1\n\n\n\n\nLine 2"
        cleaned = extractor._clean_text(dirty)
        assert "\n\n\n" not in cleaned

    def test_clean_text_strips_whitespace(self, extractor):
        """Test that cleaning strips leading/trailing whitespace."""
        dirty = "  \n  Content here  \n  "
        cleaned = extractor._clean_text(dirty)
        assert not cleaned.startswith(" ")
        assert not cleaned.endswith(" ")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
