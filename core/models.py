"""Shared data models (contracts) used by every module.

Each pipeline stage receives one of these objects and returns the next,
so modules can be built and tested independently.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ======================================================================
# Enums: fixed sets of allowed values
# ======================================================================
class FileType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    MARKDOWN = "md"
    CSV = "csv"
    XLSX = "xlsx"
    JSON = "json"
    IMAGE = "image"
    UNKNOWN = "unknown"


class ContentType(str, Enum):
    TEXT = "text"
    TABLE = "table"
    TABULAR_DATA = "tabular_data"
    OCR_TEXT = "ocr_text"
    SCHEMA = "schema"


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    ANALYZING = "analyzing"
    PROCESSING = "processing"
    INDEXED = "indexed"
    FAILED = "failed"


class QueryType(str, Enum):
    CONCEPTUAL = "conceptual"
    EXACT_LOOKUP = "exact_lookup"
    NUMERICAL = "numerical"
    COMPARISON = "comparison"
    MULTI_SECTION = "multi_section"


class RetrievalStrategy(str, Enum):
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    STRUCTURED = "structured"
    MULTI_QUERY = "multi_query"


# ======================================================================
# Stage 1: document analysis  ->  DocumentProfile
# ======================================================================
@dataclass
class PageProfile:
    """Measurements for one page of a document."""
    page_number: int
    char_count: int
    image_count: int = 0
    table_count: int = 0
    is_scanned: bool = False


@dataclass
class DocumentProfile:
    """Everything the analyzer learned about a document."""
    filename: str
    file_type: FileType
    size_bytes: int
    page_count: int = 0
    pages: List[PageProfile] = field(default_factory=list)
    has_headings: bool = False
    table_count: int = 0
    language: Optional[str] = None
    row_count: Optional[int] = None            # CSV / XLSX only
    column_names: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def scanned_page_count(self) -> int:
        return sum(1 for p in self.pages if p.is_scanned)

    @property
    def scanned_ratio(self) -> float:
        """Share of pages that need OCR (0.0 to 1.0)."""
        if self.page_count == 0:
            return 0.0
        return self.scanned_page_count / self.page_count


# ======================================================================
# Stage 2: preprocessing  ->  ContentBlock
# ======================================================================
@dataclass
class ContentBlock:
    """A piece of cleaned content with its origin."""
    text: str
    content_type: ContentType
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    table_id: Optional[str] = None
    confidence: float = 1.0                    # lower for OCR text
    extra: Dict[str, Any] = field(default_factory=dict)


# ======================================================================
# Stage 3: chunking  ->  Chunk
# ======================================================================
@dataclass
class Chunk:
    """A retrievable unit of text with full metadata."""
    chunk_id: str
    document_id: str
    filename: str
    text: str
    content_type: ContentType
    chunking_strategy: str
    token_count: int
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    table_id: Optional[str] = None
    row_range: Optional[str] = None
    parent_id: Optional[str] = None
    # False for parent chunks (stored, not embedded)
    embed: bool = True

    def to_metadata(self) -> Dict[str, Any]:
        """Flat dictionary for the vector database.

        ChromaDB accepts only str, int, float and bool values, so we
        convert the enum to text and leave out every None.
        """
        raw = {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "section_heading": self.section_heading,
            "content_type": self.content_type.value,
            "table_id": self.table_id,
            "row_range": self.row_range,
            "parent_id": self.parent_id,
            "chunking_strategy": self.chunking_strategy,
            "token_count": self.token_count,
        }
        return {key: value for key, value in raw.items() if value is not None}


# ======================================================================
# Query side: QueryPlan -> RetrievedContext -> Answer
# ======================================================================
@dataclass
class QueryPlan:
    """The query analyzer's decision about how to search."""
    question: str
    query_type: QueryType
    strategy: RetrievalStrategy
    top_k: int
    reason: str                                # why this strategy was chosen
    document_ids: List[str] = field(default_factory=list)  # empty = all
    # metadata filter, e.g. ["schema"]
    content_types: List[str] = field(default_factory=list)


@dataclass
class RetrievedItem:
    """One chunk returned by a search, with its score."""
    chunk: Chunk
    score: float
    method: str                                # "semantic", "keyword", ...


@dataclass
class RetrievedContext:
    """Everything the retrieval stage hands to the prompt builder."""
    items: List[RetrievedItem] = field(default_factory=list)
    strategy_used: Optional[RetrievalStrategy] = None
    structured_result: Optional[str] = None    # e.g. a computed total


@dataclass
class Citation:
    """A source reference shown next to an answer."""
    filename: str
    page_number: Optional[int] = None
    section_heading: Optional[str] = None
    chunk_id: Optional[str] = None


@dataclass
class Answer:
    """The final result returned to the user interface."""
    text: str
    citations: List[Citation] = field(default_factory=list)
    strategy_used: Optional[RetrievalStrategy] = None
    is_grounded: bool = True
    warnings: List[str] = field(default_factory=list)


# ======================================================================
# Authentication
# ======================================================================
@dataclass
class User:
    """A logged-in user. The password hash is never kept here."""
    id: int
    username: str


# ======================================================================
# Preprocessing result
# ======================================================================
@dataclass
class PreprocessingResult:
    """Output of the preprocessing router."""
    strategy: str
    blocks: List[ContentBlock] = field(default_factory=list)
    decision_log: List[str] = field(default_factory=list)


@dataclass
class ChunkingResult:
    """Output of the chunking router."""
    chunks: List[Chunk] = field(default_factory=list)
    decision_log: List[str] = field(default_factory=list)
