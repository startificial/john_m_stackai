"""
Text Processing Utilities (Legacy Module)

NOTE: This module is maintained for backward compatibility.
For new code, use:
- app.services.text_extractor: For text extraction from documents
- app.services.chunker: For structural recursive chunking with StructuralRecursiveChunker

This module contains the original token-based chunking implementation.
The new chunker uses structural boundaries (paragraphs, sections, etc.) which
provides better semantic coherence.

Legacy Chunking Strategy (Recursive with Parent-Child):
- Creates hierarchical chunks for better context retrieval
- Parent chunks: Larger context windows (e.g., 800 tokens)
- Child chunks: Smaller, more precise chunks (e.g., 150 tokens)
- This allows retrieving precise chunks while having access to broader context
"""

import re
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TextChunk:
    content: str
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    is_parent: bool = False


def estimate_tokens(text: str) -> int:
    """Rough token estimation: ~4 characters per token for English text."""
    return len(text) // 4


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences while preserving sentence boundaries."""
    sentence_endings = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
    sentences = sentence_endings.split(text)
    return [s.strip() for s in sentences if s.strip()]


def split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs."""
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]


def clean_text(text: str) -> str:
    """Clean extracted text by removing extra whitespace and artifacts."""
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    return text.strip()


def recursive_chunk_text(
    text: str,
    page_number: int,
    parent_chunk_size: int = 800,
    child_chunk_size: int = 150,
    chunk_overlap: int = 50,
    min_chunk_size: int = 50
) -> tuple[list[TextChunk], list[TextChunk]]:
    """
    Recursively split text into parent and child chunks.

    Parent chunks provide context, child chunks are used for retrieval.
    Each child maintains a reference to its parent for context expansion.

    Ensures many-to-one relationship: each parent should have multiple children.
    Child chunk size should be ~4-5x smaller than parent chunk size.

    Returns:
        tuple: (parent_chunks, child_chunks)
    """
    if not text or not text.strip():
        return [], []

    text_tokens = estimate_tokens(text)

    # For very short text, create a single parent with the whole text as its child
    if text_tokens < min_chunk_size:
        chunk = TextChunk(
            content=text.strip(),
            page_number=page_number,
            chunk_index=0,
            start_char=0,
            end_char=len(text),
            is_parent=True,
            children_ids=["child_0"]
        )
        child = TextChunk(
            content=text.strip(),
            page_number=page_number,
            chunk_index=0,
            start_char=0,
            end_char=len(text),
            is_parent=False,
            parent_id="parent_0"
        )
        return [chunk], [child]

    # First pass: create parent chunks (larger context windows)
    parent_chunks = _create_chunks(
        text=text,
        page_number=page_number,
        chunk_size=parent_chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
        is_parent=True
    )

    # Second pass: create child chunks from each parent
    # Use smaller min_chunk_size for children to ensure many-to-one relationship
    child_min_size = max(20, min_chunk_size // 4)
    child_overlap = max(10, chunk_overlap // 4)

    child_chunks = []
    for parent in parent_chunks:
        parent_tokens = estimate_tokens(parent.content)

        # Dynamically adjust child chunk size to ensure multiple children
        # Target at least 2-3 children per parent
        effective_child_size = min(child_chunk_size, parent_tokens // 2)
        effective_child_size = max(effective_child_size, child_min_size)

        children = _create_chunks(
            text=parent.content,
            page_number=parent.page_number,
            chunk_size=effective_child_size,
            chunk_overlap=child_overlap,
            min_chunk_size=child_min_size,
            is_parent=False,
            parent_id=f"parent_{parent.chunk_index}",
            start_offset=parent.start_char
        )

        # If only one child was created and parent is large enough, force split
        if len(children) == 1 and parent_tokens > child_chunk_size:
            children = _force_split_into_children(
                parent=parent,
                target_children=max(2, parent_tokens // child_chunk_size),
                child_min_size=child_min_size
            )

        for child in children:
            child.chunk_index = len(child_chunks)
            parent.children_ids.append(f"child_{child.chunk_index}")
            child_chunks.append(child)

    return parent_chunks, child_chunks


def _force_split_into_children(
    parent: TextChunk,
    target_children: int,
    child_min_size: int
) -> list[TextChunk]:
    """Force split parent content into approximately target_children chunks."""
    sentences = split_into_sentences(parent.content)
    if len(sentences) < 2:
        # Can't split single sentence, return as-is
        return [TextChunk(
            content=parent.content,
            page_number=parent.page_number,
            chunk_index=0,
            start_char=parent.start_char,
            end_char=parent.end_char,
            is_parent=False,
            parent_id=f"parent_{parent.chunk_index}"
        )]

    # Distribute sentences across target number of children
    sentences_per_child = max(1, len(sentences) // target_children)
    children = []
    current_pos = parent.start_char

    for i in range(0, len(sentences), sentences_per_child):
        chunk_sentences = sentences[i:i + sentences_per_child]
        content = ' '.join(chunk_sentences)

        if estimate_tokens(content) >= child_min_size or i + sentences_per_child >= len(sentences):
            end_pos = current_pos + len(content)
            children.append(TextChunk(
                content=content,
                page_number=parent.page_number,
                chunk_index=len(children),
                start_char=current_pos,
                end_char=end_pos,
                is_parent=False,
                parent_id=f"parent_{parent.chunk_index}"
            ))
            current_pos = end_pos + 1

    return children if children else [TextChunk(
        content=parent.content,
        page_number=parent.page_number,
        chunk_index=0,
        start_char=parent.start_char,
        end_char=parent.end_char,
        is_parent=False,
        parent_id=f"parent_{parent.chunk_index}"
    )]


def _create_chunks(
    text: str,
    page_number: int,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
    is_parent: bool,
    parent_id: Optional[str] = None,
    start_offset: int = 0
) -> list[TextChunk]:
    """Internal function to create chunks at a single level."""
    sentences = split_into_sentences(text)
    chunks = []
    current_chunk = []
    current_tokens = 0
    chunk_start = 0
    char_position = 0
    chunk_index = 0

    for sentence in sentences:
        sentence_tokens = estimate_tokens(sentence)
        sentence_start = text.find(sentence, char_position)
        sentence_end = sentence_start + len(sentence) if sentence_start != -1 else char_position + len(sentence)

        if current_tokens + sentence_tokens > chunk_size and current_chunk:
            chunk_content = ' '.join(current_chunk)
            chunks.append(TextChunk(
                content=chunk_content,
                page_number=page_number,
                chunk_index=chunk_index,
                start_char=start_offset + chunk_start,
                end_char=start_offset + char_position,
                parent_id=parent_id,
                is_parent=is_parent
            ))
            chunk_index += 1

            # Calculate overlap
            overlap_tokens = 0
            overlap_sentences = []
            for s in reversed(current_chunk):
                s_tokens = estimate_tokens(s)
                if overlap_tokens + s_tokens <= chunk_overlap:
                    overlap_sentences.insert(0, s)
                    overlap_tokens += s_tokens
                else:
                    break

            current_chunk = overlap_sentences
            current_tokens = overlap_tokens
            chunk_start = char_position - sum(len(s) + 1 for s in overlap_sentences)

        current_chunk.append(sentence)
        current_tokens += sentence_tokens
        char_position = sentence_end

    # Handle remaining text
    if current_chunk and current_tokens >= min_chunk_size:
        chunk_content = ' '.join(current_chunk)
        chunks.append(TextChunk(
            content=chunk_content,
            page_number=page_number,
            chunk_index=chunk_index,
            start_char=start_offset + chunk_start,
            end_char=start_offset + len(text),
            parent_id=parent_id,
            is_parent=is_parent
        ))
    elif current_chunk and chunks:
        last_chunk = chunks[-1]
        chunks[-1] = TextChunk(
            content=last_chunk.content + ' ' + ' '.join(current_chunk),
            page_number=last_chunk.page_number,
            chunk_index=last_chunk.chunk_index,
            start_char=last_chunk.start_char,
            end_char=start_offset + len(text),
            parent_id=parent_id,
            is_parent=is_parent
        )

    return chunks


# Keep simple chunk_text for backward compatibility
def chunk_text(
    text: str,
    page_number: int,
    chunk_size: int = 800,
    chunk_overlap: int = 100,
    min_chunk_size: int = 100
) -> list[TextChunk]:
    """Simple chunking without parent-child relationships."""
    return _create_chunks(
        text=text,
        page_number=page_number,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
        is_parent=False
    )
