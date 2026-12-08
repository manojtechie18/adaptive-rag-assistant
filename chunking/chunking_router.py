"""Chunking router: decides how each content block is chunked."""
import itertools
from typing import List, Optional

import config
from chunking.chunking_analyzer import (
    decide_table, decide_tabular, decide_text, get_token_counter, measure_text,
)
from chunking.chunking_strategies import group_rows, load_tabular, split_recursive, with_heading
from core.exceptions import ProcessingError
from core.logging_setup import get_logger
from core.models import Chunk, ChunkingResult, ContentBlock, ContentType, PreprocessingResult
from preprocessing.table_extractor import table_to_text

logger = get_logger(__name__)


def _where(block: ContentBlock) -> str:
    place = f"page {block.page_number}" if block.page_number else "block"
    if block.table_id:
        place += f" table {block.table_id}"
    if block.section_heading:
        place += f" '{block.section_heading}'"
    return f"{block.content_type.value} {place}"


class _Builder:
    def __init__(self, document_id: str, filename: str) -> None:
        self.document_id = document_id
        self.filename = filename
        self.count = get_token_counter()
        self.chunks: List[Chunk] = []
        self.log: List[str] = []
        self._child_ids = itertools.count(1)
        self._parent_ids = itertools.count(1)

    def add(self, block: ContentBlock, text: str, strategy: str, row_range: Optional[str] = None,
            parent_id: Optional[str] = None, embed: bool = True) -> Chunk:
        number = next(self._child_ids if embed else self._parent_ids)
        chunk = Chunk(
            chunk_id=f"{self.document_id}_{'c' if embed else 'p'}{number:04d}",
            document_id=self.document_id, filename=self.filename, text=text,
            content_type=block.content_type, chunking_strategy=strategy,
            token_count=self.count(text), page_number=block.page_number,
            section_heading=block.section_heading, table_id=block.table_id,
            row_range=row_range, parent_id=parent_id, embed=embed)
        if embed and chunk.token_count > config.EMBEDDER_MAX_TOKENS - 2:
            self.log.append(f"WARNING {chunk.chunk_id} has {chunk.token_count} tokens "
                            f"(the embedder will cut it)")
        self.chunks.append(chunk)
        return chunk

    def note(self, block: ContentBlock, decision, tokens_note: str, start: int) -> None:
        made = len(self.chunks) - start
        self.log.append(f"{_where(block)}: {tokens_note} -> {decision.strategy} "
                        f"({decision.reason}) -> {made} chunk(s)")

    # ------------------------------------------------------------- text
    def text_block(self, block: ContentBlock) -> None:
        heading = block.section_heading
        prefix_tokens = self.count(heading) + 1 if heading else 0
        stats = measure_text(block.text, self.count)
        decision = decide_text(block, stats, prefix_tokens)
        start = len(self.chunks)
        body_target = max(decision.target_tokens - prefix_tokens, 40)

        if not decision.split:
            self.add(block, with_heading(
                heading, block.text), decision.strategy)
        elif decision.strategy == "parent_child":
            for parent_text in split_recursive(block.text, self.count, config.PARENT_TOKENS, 0):
                parent = self.add(block, with_heading(
                    heading, parent_text), "parent", embed=False)
                for piece in split_recursive(parent_text, self.count, body_target,
                                             decision.overlap_tokens):
                    self.add(block, with_heading(heading, piece), "parent_child",
                             parent_id=parent.chunk_id)
        else:
            for piece in split_recursive(block.text, self.count, body_target,
                                         decision.overlap_tokens):
                self.add(block, with_heading(heading, piece), "recursive")
        self.note(block, decision, f"{stats.tokens} tokens", start)

    # ------------------------------------------------------------ tables
    def table_block(self, block: ContentBlock) -> None:
        header, rows = block.extra["header"], block.extra["rows"]
        prefix = f"{block.section_heading}\n" if block.section_heading else ""
        whole = prefix + table_to_text(header, rows)
        total = self.count(whole)
        decision = decide_table(total)
        start = len(self.chunks)
        if not decision.split:
            self.add(block, whole, "table_aware",
                     row_range=f"0-{len(rows) - 1}" if rows else None)
        else:
            budget = decision.target_tokens - self.count(prefix)
            for first, last in group_rows(header, rows, self.count, budget):
                text = prefix + table_to_text(header, rows[first:last + 1])
                self.add(block, text, "table_aware",
                         row_range=f"{first}-{last}")
        self.note(block, decision, f"{len(rows)} rows, {total} tokens", start)

    def schema_block(self, block: ContentBlock) -> None:
        total = self.count(block.text)
        start = len(self.chunks)
        if total <= config.CHUNK_HARD_MAX_TOKENS:
            self.add(block, block.text, "schema")
        else:
            for piece in split_recursive(block.text, self.count, config.CHUNK_TARGET_TOKENS, 0):
                self.add(block, piece, "schema")
        self.log.append(f"{_where(block)}: {total} tokens -> schema -> "
                        f"{len(self.chunks) - start} chunk(s)")

    def tabular_block(self, block: ContentBlock) -> None:
        row_count = block.extra["rows"]
        decision = decide_tabular(row_count)
        start = len(self.chunks)
        if decision.strategy == "row_based":
            header, rows = load_tabular(block.extra)
            sheet = block.extra.get("sheet")
            title = f"Data from {self.filename}" + \
                (f" / {sheet}" if sheet else "")
            budget = decision.target_tokens - self.count(title) - 1
            for first, last in group_rows(header, rows, self.count, budget):
                text = title + "\n" + \
                    table_to_text(header, rows[first:last + 1])
                self.add(block, text, "row_based", row_range=f"{first}-{last}")
        self.note(block, decision, f"{row_count} rows", start)


def chunk_document(document_id: str, filename: str, result: PreprocessingResult) -> ChunkingResult:
    """Turn preprocessed blocks into chunks with full metadata."""
    builder = _Builder(document_id, filename)
    for block in result.blocks:
        kind = block.content_type
        if kind in (ContentType.TEXT, ContentType.OCR_TEXT):
            builder.text_block(block)
        elif kind == ContentType.TABLE:
            builder.table_block(block)
        elif kind == ContentType.SCHEMA:
            builder.schema_block(block)
        elif kind == ContentType.TABULAR_DATA:
            builder.tabular_block(block)
    if not builder.chunks:
        raise ProcessingError("No searchable content could be created from this document.",
                              details=f"{filename}: no chunks")
    logger.info("Chunked %s: %d chunks (%d embedded)", filename, len(builder.chunks),
                sum(c.embed for c in builder.chunks))
    return ChunkingResult(chunks=builder.chunks, decision_log=builder.log)
