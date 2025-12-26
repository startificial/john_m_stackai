"""
Structural Recursive Chunker

Recursive chunker that uses structural boundaries (paragraphs, sections, etc.)
instead of semantic similarity for creating hierarchical chunks.

This implements the "retrieve small, read big" pattern:
- Small leaf chunks for precise retrieval
- Parent chunks for broader context during LLM generation
- Graph-based relationships for flexible context expansion
"""

from typing import List, Dict, Tuple, Optional
import re
import numpy as np
from dataclasses import dataclass, field
from collections import defaultdict

import networkx as nx
from sentence_transformers import SentenceTransformer

from app.config import get_settings

settings = get_settings()


@dataclass
class Chunk:
    """Represents a text chunk with hierarchical relationships."""
    id: str
    text: str
    level: int
    parent_id: Optional[str] = None
    child_ids: List[str] = None
    metadata: Dict = None
    embedding: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.child_ids is None:
            self.child_ids = []
        if self.metadata is None:
            self.metadata = {}

    @property
    def is_parent(self) -> bool:
        """Check if this chunk has children."""
        return len(self.child_ids) > 0

    @property
    def is_leaf(self) -> bool:
        """Check if this chunk is a leaf node (no children)."""
        return len(self.child_ids) == 0


@dataclass
class ChunkedDocument:
    """Container for chunked document results."""
    chunks: List[Chunk]
    parent_chunks: List[Chunk]
    leaf_chunks: List[Chunk]
    page_count: int
    doc_id: str

    @classmethod
    def from_chunks(cls, chunks: List[Chunk], page_count: int, doc_id: str) -> "ChunkedDocument":
        """Create ChunkedDocument from a list of chunks."""
        parent_chunks = [c for c in chunks if c.is_parent]
        leaf_chunks = [c for c in chunks if c.is_leaf]
        return cls(
            chunks=chunks,
            parent_chunks=parent_chunks,
            leaf_chunks=leaf_chunks,
            page_count=page_count,
            doc_id=doc_id
        )


class StructuralRecursiveChunker:
    """
    Recursive chunker that uses structural boundaries (paragraphs, sections, etc.)
    instead of semantic similarity for creating hierarchical chunks.
    """

    # Define boundary markers by priority/hierarchy level
    BOUNDARY_MARKERS = [
        # Level 0: Major sections
        {
            'patterns': [
                r'^#{1,2}\s+',  # Markdown headers (# or ##)
                r'^Chapter\s+\d+',  # Chapter markers
                r'^Section\s+\d+',  # Section markers
                r'\n{3,}',  # Multiple newlines
            ],
            'name': 'section'
        },
        # Level 1: Subsections
        {
            'patterns': [
                r'^#{3,4}\s+',  # Markdown subheaders (### or ####)
                r'^\d+\.\d+\s+',  # Numbered subsections (1.1, 1.2, etc.)
                r'^[A-Z][^.!?]*:$',  # Title case lines ending with colon
            ],
            'name': 'subsection'
        },
        # Level 2: Paragraphs
        {
            'patterns': [
                r'\n\n',  # Double newline (paragraph break)
                r'\n(?=[A-Z])',  # Newline followed by capital letter
            ],
            'name': 'paragraph'
        },
        # Level 3: Sentences
        {
            'patterns': [
                r'(?<=[.!?])\s+(?=[A-Z])',  # Sentence boundaries
                r'(?<=\.)\s+(?=\d+\.)',  # Numbered lists
                r';\s+',  # Semicolons as major breaks
            ],
            'name': 'sentence'
        }
    ]

    def __init__(
        self,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        min_chunk_size: int = None,
        max_chunk_size: int = None,
        overlap_size: int = None,
        max_level: int = 3,
        lazy_load_embeddings: bool = True
    ):
        """
        Initialize the chunker.

        Args:
            embed_model: SentenceTransformer model name for embeddings
            min_chunk_size: Minimum chunk size in characters
            max_chunk_size: Maximum chunk size in characters
            overlap_size: Number of words to overlap between chunks
            max_level: Maximum hierarchy depth (0-3)
            lazy_load_embeddings: If True, don't load embedding model until needed
        """
        self.embed_model_name = embed_model
        self._embed_model = None
        self.lazy_load_embeddings = lazy_load_embeddings

        # Use settings defaults if not specified
        self.min_chunk_size = min_chunk_size or (settings.min_chunk_size * 4)  # Convert tokens to chars
        self.max_chunk_size = max_chunk_size or (settings.parent_chunk_size * 4)
        self.overlap_size = overlap_size or settings.chunk_overlap
        self.max_level = min(max_level, len(self.BOUNDARY_MARKERS) - 1)

        self.chunk_graph = nx.DiGraph()
        self._chunk_counter = 0

    @property
    def embed_model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self._embed_model is None:
            self._embed_model = SentenceTransformer(self.embed_model_name)
        return self._embed_model

    def chunk_document(
        self,
        text: str,
        doc_id: str,
        generate_embeddings: bool = True
    ) -> List[Chunk]:
        """
        Recursively chunk document based on structural boundaries.

        Args:
            text: The document text to chunk
            doc_id: Unique identifier for the document
            generate_embeddings: Whether to generate embeddings for chunks

        Returns:
            List of Chunk objects (excluding root)
        """
        # Reset state for new document
        self._chunk_counter = 0
        self.chunk_graph = nx.DiGraph()

        # Clean and normalize text
        text = self._normalize_text(text)

        if not text.strip():
            return []

        # Create root chunk
        root_chunk = Chunk(
            id=f"{doc_id}_root",
            text=text,
            level=-1,
            metadata={'type': 'root', 'char_count': len(text)}
        )

        # Recursively chunk starting from level 0
        all_chunks = [root_chunk]
        child_chunks = self._recursive_chunk(text, doc_id, level=0, parent_id=root_chunk.id)
        all_chunks.extend(child_chunks)

        # Generate embeddings for all chunks (except root)
        if generate_embeddings:
            self._generate_embeddings(all_chunks)

        # Build relationships in graph
        self._build_chunk_graph(all_chunks)

        return [c for c in all_chunks if c.level >= 0]  # Exclude root from return

    def chunk_document_by_pages(
        self,
        pages: List[Tuple[int, str]],
        doc_id: str,
        generate_embeddings: bool = True
    ) -> ChunkedDocument:
        """
        Chunk a document page by page, maintaining page references.

        Args:
            pages: List of (page_number, page_text) tuples
            doc_id: Unique identifier for the document
            generate_embeddings: Whether to generate embeddings

        Returns:
            ChunkedDocument with all chunks organized
        """
        # Reset state
        self._chunk_counter = 0
        self.chunk_graph = nx.DiGraph()

        all_chunks = []

        for page_num, page_text in pages:
            page_text = self._normalize_text(page_text)
            if not page_text.strip():
                continue

            page_doc_id = f"{doc_id}_p{page_num}"

            # Create page-level root
            page_root = Chunk(
                id=f"{page_doc_id}_root",
                text=page_text,
                level=-1,
                metadata={'type': 'page_root', 'page_number': page_num, 'char_count': len(page_text)}
            )
            all_chunks.append(page_root)

            # Recursively chunk the page
            page_chunks = self._recursive_chunk(
                page_text,
                page_doc_id,
                level=0,
                parent_id=page_root.id
            )

            # Add page number to chunk metadata
            for chunk in page_chunks:
                chunk.metadata['page_number'] = page_num

            all_chunks.extend(page_chunks)

        # Generate embeddings
        if generate_embeddings:
            self._generate_embeddings(all_chunks)

        # Build graph
        self._build_chunk_graph(all_chunks)

        # Filter out roots
        result_chunks = [c for c in all_chunks if c.level >= 0]

        return ChunkedDocument.from_chunks(
            chunks=result_chunks,
            page_count=len(pages),
            doc_id=doc_id
        )

    def _normalize_text(self, text: str) -> str:
        """Normalize text while preserving structure markers."""
        # Normalize whitespace but preserve paragraph breaks
        text = re.sub(r' +', ' ', text)  # Multiple spaces to single
        text = re.sub(r'\n{4,}', '\n\n\n', text)  # Limit multiple newlines to 3
        text = text.strip()
        return text

    def _recursive_chunk(
        self,
        text: str,
        doc_id: str,
        level: int,
        parent_id: str,
        parent_start_pos: int = 0
    ) -> List[Chunk]:
        """Recursively split text based on structural boundaries."""

        # Base case: reached max level or text too small
        if level > self.max_level or len(text) < self.min_chunk_size:
            return []

        # Get boundary patterns for current level
        boundary_info = self.BOUNDARY_MARKERS[level]
        patterns = boundary_info['patterns']
        boundary_name = boundary_info['name']

        # Find all boundaries at this level
        boundaries = self._find_boundaries(text, patterns)

        # If no boundaries found or text is small enough, create single chunk
        if not boundaries or len(text) <= self.max_chunk_size:
            chunk_id = f"{doc_id}_L{level}_{self._chunk_counter}"
            self._chunk_counter += 1

            chunk = Chunk(
                id=chunk_id,
                text=text,
                level=level,
                parent_id=parent_id,
                metadata={
                    'type': boundary_name,
                    'char_count': len(text),
                    'position': parent_start_pos,
                    'has_boundaries': len(boundaries) > 0
                }
            )

            # If chunk is still too large, force split at next level
            if len(text) > self.max_chunk_size and level < self.max_level:
                child_chunks = self._force_split(
                    text, doc_id, level + 1, chunk_id, parent_start_pos
                )
                chunk.child_ids = [c.id for c in child_chunks]
                return [chunk] + child_chunks

            return [chunk]

        # Split text at boundaries
        chunks = []
        segments = self._split_at_boundaries(text, boundaries)

        for i, (segment_text, start_pos) in enumerate(segments):
            # Skip empty segments
            if not segment_text.strip():
                continue

            # Apply overlap with previous/next segments
            overlapped_text = self._apply_overlap(
                segments, i, segment_text, self.overlap_size
            )

            chunk_id = f"{doc_id}_L{level}_{self._chunk_counter}"
            self._chunk_counter += 1

            chunk = Chunk(
                id=chunk_id,
                text=overlapped_text,
                level=level,
                parent_id=parent_id,
                metadata={
                    'type': boundary_name,
                    'char_count': len(overlapped_text),
                    'position': parent_start_pos + start_pos,
                    'segment_index': i,
                    'total_segments': len(segments)
                }
            )

            # Recursively chunk if needed
            if len(overlapped_text) > self.max_chunk_size and level < self.max_level:
                child_chunks = self._recursive_chunk(
                    segment_text,  # Use original segment for children
                    doc_id,
                    level + 1,
                    chunk_id,
                    parent_start_pos + start_pos
                )
                chunk.child_ids = [c.id for c in child_chunks]
                chunks.extend(child_chunks)

            chunks.append(chunk)

        return chunks

    def _find_boundaries(self, text: str, patterns: List[str]) -> List[Tuple[int, int, str]]:
        """Find all boundary positions in text using given patterns."""
        boundaries = []

        for pattern in patterns:
            for match in re.finditer(pattern, text, re.MULTILINE):
                boundaries.append((match.start(), match.end(), pattern))

        # Sort by position and remove duplicates
        boundaries.sort(key=lambda x: x[0])

        # Merge overlapping boundaries
        merged = []
        for boundary in boundaries:
            if not merged or boundary[0] >= merged[-1][1]:
                merged.append(boundary)

        return merged

    def _split_at_boundaries(
        self,
        text: str,
        boundaries: List[Tuple[int, int, str]]
    ) -> List[Tuple[str, int]]:
        """Split text at boundary positions, returning (text, start_position) pairs."""
        if not boundaries:
            return [(text, 0)]

        segments = []
        last_end = 0

        for start, end, _ in boundaries:
            # Add segment before boundary
            if start > last_end:
                segment = text[last_end:start]
                if segment.strip():
                    segments.append((segment, last_end))
            last_end = end

        # Add final segment
        if last_end < len(text):
            segment = text[last_end:]
            if segment.strip():
                segments.append((segment, last_end))

        return segments

    def _apply_overlap(
        self,
        segments: List[Tuple[str, int]],
        current_idx: int,
        current_text: str,
        overlap_size: int
    ) -> str:
        """Apply overlap with adjacent segments."""
        if overlap_size <= 0:
            return current_text

        result = current_text

        # Add overlap from previous segment
        if current_idx > 0:
            prev_text = segments[current_idx - 1][0]
            prev_words = prev_text.split()
            if len(prev_words) > overlap_size:
                overlap_text = ' '.join(prev_words[-overlap_size:])
                result = overlap_text + ' ' + result

        # Add overlap from next segment
        if current_idx < len(segments) - 1:
            next_text = segments[current_idx + 1][0]
            next_words = next_text.split()
            if len(next_words) > overlap_size:
                overlap_text = ' '.join(next_words[:overlap_size])
                result = result + ' ' + overlap_text

        return result.strip()

    def _force_split(
        self,
        text: str,
        doc_id: str,
        level: int,
        parent_id: str,
        parent_start_pos: int
    ) -> List[Chunk]:
        """Force split text into smaller chunks when no natural boundaries exist."""
        chunks = []
        words = text.split()
        target_size = self.max_chunk_size // 2  # Aim for middle of acceptable range

        current_words = []
        current_size = 0

        for word in words:
            current_words.append(word)
            current_size += len(word) + 1  # +1 for space

            if current_size >= target_size:
                chunk_text = ' '.join(current_words)
                chunk_id = f"{doc_id}_L{level}_{self._chunk_counter}"
                self._chunk_counter += 1

                chunk = Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    level=level,
                    parent_id=parent_id,
                    metadata={
                        'type': 'forced_split',
                        'char_count': len(chunk_text),
                        'position': parent_start_pos
                    }
                )
                chunks.append(chunk)

                # Keep some overlap
                overlap_words = max(1, self.overlap_size // 10)  # Rough word count
                current_words = current_words[-overlap_words:]
                current_size = sum(len(w) + 1 for w in current_words)
                parent_start_pos += len(chunk_text) - (overlap_words * 10)  # Approximate

        # Add remaining words
        if current_words:
            chunk_text = ' '.join(current_words)
            chunk_id = f"{doc_id}_L{level}_{self._chunk_counter}"
            self._chunk_counter += 1

            chunk = Chunk(
                id=chunk_id,
                text=chunk_text,
                level=level,
                parent_id=parent_id,
                metadata={
                    'type': 'forced_split',
                    'char_count': len(chunk_text),
                    'position': parent_start_pos
                }
            )
            chunks.append(chunk)

        return chunks

    def _generate_embeddings(self, chunks: List[Chunk]):
        """Generate embeddings for chunks."""
        texts_to_embed = []
        chunks_to_embed = []

        for chunk in chunks:
            if chunk.level >= 0:  # Don't embed root
                texts_to_embed.append(chunk.text)
                chunks_to_embed.append(chunk)

        if texts_to_embed:
            embeddings = self.embed_model.encode(texts_to_embed, show_progress_bar=False)
            for chunk, embedding in zip(chunks_to_embed, embeddings):
                chunk.embedding = embedding

    def _build_chunk_graph(self, chunks: List[Chunk]):
        """Build NetworkX graph of chunk relationships."""
        for chunk in chunks:
            self.chunk_graph.add_node(chunk.id, chunk=chunk)

            if chunk.parent_id:
                self.chunk_graph.add_edge(chunk.parent_id, chunk.id)

    def retrieve_with_context(
        self,
        query: str,
        top_k: int = 5,
        expand_context: bool = True,
        expansion_strategy: str = "hierarchical"  # "hierarchical", "siblings", "adaptive"
    ) -> List[Tuple[Chunk, float]]:
        """
        Retrieve chunks with option to expand to related context.

        Args:
            query: Search query
            top_k: Number of top chunks to retrieve
            expand_context: Whether to expand to related chunks
            expansion_strategy: How to expand context

        Returns:
            List of (Chunk, score) tuples
        """
        query_embedding = self.embed_model.encode(query)

        # Score all leaf chunks (chunks with no children)
        leaf_scores = []
        for node_id in self.chunk_graph.nodes():
            chunk = self.chunk_graph.nodes[node_id]['chunk']
            if not chunk.child_ids and chunk.level >= 0 and chunk.embedding is not None:
                score = np.dot(query_embedding, chunk.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(chunk.embedding)
                )
                leaf_scores.append((chunk, float(score)))

        # Sort by score
        leaf_scores.sort(key=lambda x: x[1], reverse=True)
        top_chunks = leaf_scores[:top_k]

        if expand_context:
            if expansion_strategy == "hierarchical":
                expanded_chunks = self._expand_hierarchical(top_chunks)
            elif expansion_strategy == "siblings":
                expanded_chunks = self._expand_siblings(top_chunks)
            elif expansion_strategy == "adaptive":
                expanded_chunks = self._expand_adaptive(top_chunks, query)
            else:
                expanded_chunks = top_chunks
            return expanded_chunks

        return top_chunks

    def _expand_hierarchical(
        self,
        chunks: List[Tuple[Chunk, float]]
    ) -> List[Tuple[Chunk, float]]:
        """Expand to include full parent-child hierarchy."""
        expanded = {}

        for chunk, score in chunks:
            # Add the chunk itself
            expanded[chunk.id] = (chunk, score)

            # Add all ancestors
            current_id = chunk.parent_id
            decay_factor = 0.9
            current_score = score * decay_factor

            while current_id and current_id in self.chunk_graph:
                if current_id not in expanded:
                    ancestor = self.chunk_graph.nodes[current_id]['chunk']
                    expanded[current_id] = (ancestor, current_score)
                    current_id = ancestor.parent_id
                else:
                    break
                current_score *= decay_factor

            # Add immediate children (if any)
            for child_id in chunk.child_ids:
                if child_id not in expanded and child_id in self.chunk_graph:
                    child = self.chunk_graph.nodes[child_id]['chunk']
                    expanded[child_id] = (child, score * 0.7)

        return sorted(expanded.values(), key=lambda x: x[1], reverse=True)

    def _expand_siblings(
        self,
        chunks: List[Tuple[Chunk, float]]
    ) -> List[Tuple[Chunk, float]]:
        """Expand to include sibling chunks at the same level."""
        expanded = {}

        for chunk, score in chunks:
            # Add the chunk itself
            expanded[chunk.id] = (chunk, score)

            # Find siblings (chunks with same parent)
            if chunk.parent_id and chunk.parent_id in self.chunk_graph:
                siblings = [
                    n for n in self.chunk_graph.successors(chunk.parent_id)
                    if n != chunk.id
                ]

                for sib_id in siblings:
                    if sib_id not in expanded and sib_id in self.chunk_graph:
                        sibling = self.chunk_graph.nodes[sib_id]['chunk']
                        # Score based on distance from retrieved chunk
                        sib_idx = sibling.metadata.get('segment_index', 0)
                        chunk_idx = chunk.metadata.get('segment_index', 0)
                        distance_penalty = 1 / (1 + abs(sib_idx - chunk_idx))
                        expanded[sib_id] = (sibling, score * 0.6 * distance_penalty)

        return sorted(expanded.values(), key=lambda x: x[1], reverse=True)

    def _expand_adaptive(
        self,
        chunks: List[Tuple[Chunk, float]],
        query: str
    ) -> List[Tuple[Chunk, float]]:
        """Adaptively expand based on query characteristics."""
        # Analyze query to determine expansion needs
        query_words = query.lower().split()

        # Determine if query needs broad context
        broad_context_keywords = ['summary', 'overview', 'explain', 'describe', 'what is']
        needs_broad_context = any(keyword in ' '.join(query_words) for keyword in broad_context_keywords)

        # Determine if query is looking for specific details
        specific_keywords = ['specific', 'exact', 'precisely', 'quote', 'verbatim']
        needs_specific = any(keyword in query_words for keyword in specific_keywords)

        if needs_broad_context:
            # Expand more aggressively up the hierarchy
            return self._expand_hierarchical(chunks)
        elif needs_specific:
            # Minimal expansion, mostly just the retrieved chunks
            return chunks
        else:
            # Balanced expansion with siblings
            return self._expand_siblings(chunks)

    def get_document_structure(self, doc_id: str) -> Dict:
        """Get hierarchical structure of the document."""
        structure = defaultdict(list)

        for node_id in self.chunk_graph.nodes():
            chunk = self.chunk_graph.nodes[node_id]['chunk']
            if chunk.id.startswith(doc_id):
                structure[chunk.level].append({
                    'id': chunk.id,
                    'type': chunk.metadata.get('type', 'unknown'),
                    'size': chunk.metadata.get('char_count', 0),
                    'children': len(chunk.child_ids)
                })

        return dict(structure)

    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """Retrieve a chunk by its ID."""
        if chunk_id in self.chunk_graph:
            return self.chunk_graph.nodes[chunk_id]['chunk']
        return None

    def get_parent_chunk(self, chunk: Chunk) -> Optional[Chunk]:
        """Get the parent of a chunk."""
        if chunk.parent_id and chunk.parent_id in self.chunk_graph:
            return self.chunk_graph.nodes[chunk.parent_id]['chunk']
        return None

    def get_children_chunks(self, chunk: Chunk) -> List[Chunk]:
        """Get all children of a chunk."""
        children = []
        for child_id in chunk.child_ids:
            if child_id in self.chunk_graph:
                children.append(self.chunk_graph.nodes[child_id]['chunk'])
        return children


# Singleton instance with lazy loading
structural_chunker = StructuralRecursiveChunker(lazy_load_embeddings=True)
