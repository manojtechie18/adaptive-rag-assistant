"""Measure a content block and decide HOW it should be chunked."""
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import config
from core.logging_setup import get_logger
from core.models import ContentBlock, ContentType

logger = get_logger(__name__)
TokenCounter = Callable[[str], int]
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def get_token_counter() -> TokenCounter:
    """Token counter that uses the embedding model's own tokenizer.

    Only the tokenizer is loaded (a few MB), not the neural network.
    Falls back to an estimate if the tokenizer cannot be loaded.
    """
    for local_only in (True, False):
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                config.EMBEDDING_MODEL, local_files_only=local_only)
            tokenizer.model_max_length = 1_000_000      # silence length warnings

            def count(text: str) -> int:
                return len(tokenizer.encode(text, add_special_tokens=False))

            count("warm up")
            count.exact = True
            logger.info("Token counts use the embedding model's tokenizer")
            return count
        except Exception as exc:
            logger.warning(
                "Tokenizer unavailable (local_only=%s): %s", local_only, exc)

    logger.warning("Using an approximate token counter (words x 1.35)")

    def approximate(text: str) -> int:
        return int(len(text.split()) * 1.35) + 1

    approximate.exact = False
    return approximate


@dataclass
class BlockStats:
    tokens: int
    paragraphs: int
    max_paragraph_tokens: int
    avg_sentence_tokens: float


@dataclass
class ChunkingDecision:
    strategy: str
    target_tokens: int
    overlap_tokens: int
    reason: str
    split: bool = False        # True when the block must be divided


def measure_text(text: str, count: TokenCounter) -> BlockStats:
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
    sentence_tokens = [count(s) for s in sentences]
    return BlockStats(
        tokens=count(text),
        paragraphs=len(paragraphs),
        max_paragraph_tokens=max((count(p) for p in paragraphs), default=0),
        avg_sentence_tokens=(sum(sentence_tokens) / len(sentence_tokens)
                             if sentence_tokens else 0.0),
    )


def decide_text(block: ContentBlock, stats: BlockStats, prefix_tokens: int) -> ChunkingDecision:
    """Choose a strategy for TEXT and OCR_TEXT blocks from measured facts."""
    hard_max = config.CHUNK_HARD_MAX_TOKENS
    target = config.CHUNK_TARGET_TOKENS
    why = []

    if stats.avg_sentence_tokens > 35:
        target = int(target * 0.8)
        why.append(f"long sentences (avg {stats.avg_sentence_tokens:.0f} tokens), "
                   f"target lowered to {target}")

    if stats.tokens + prefix_tokens <= hard_max:
        name = "structure_aware" if block.section_heading else "single_chunk"
        why.append(
            f"block fits in one chunk ({stats.tokens}+{prefix_tokens} <= {hard_max})")
        return ChunkingDecision(name, target, 0, "; ".join(why))

    if stats.paragraphs > 1 and stats.max_paragraph_tokens <= target:
        overlap = 0
        why.append("paragraph-aligned split, so no overlap needed")
    else:
        overlap = round(target * config.CHUNK_OVERLAP_RATIO)
        why.append(
            f"long unbroken text, {overlap}-token overlap keeps context across edges")
    if block.content_type == ContentType.OCR_TEXT:
        why.append("OCR text has no reliable structure")

    if (block.content_type == ContentType.TEXT and block.section_heading
            and stats.tokens > config.PARENT_MIN_TOKENS):
        why.append(f"section over {config.PARENT_MIN_TOKENS} tokens: small child chunks "
                   f"for search, larger parent for the LLM")
        return ChunkingDecision("parent_child", target, overlap, "; ".join(why), split=True)
    return ChunkingDecision("recursive", target, overlap, "; ".join(why), split=True)


def decide_table(total_tokens: int) -> ChunkingDecision:
    hard_max = config.CHUNK_HARD_MAX_TOKENS
    if total_tokens <= hard_max:
        return ChunkingDecision(
            "table_aware", total_tokens, 0,
            f"whole table fits in one chunk ({total_tokens} tokens)")
    return ChunkingDecision(
        "table_aware", config.CHUNK_TARGET_TOKENS, 0,
        f"table has {total_tokens} tokens (> {hard_max}): row groups, header repeated",
        split=True)


def decide_tabular(rows: int) -> ChunkingDecision:
    limit = config.ROW_CHUNK_MAX_ROWS
    if rows <= limit:
        return ChunkingDecision(
            "row_based", config.CHUNK_TARGET_TOKENS, 0,
            f"{rows} rows <= {limit}: row groups, header repeated", split=True)
    return ChunkingDecision(
        "schema_only", 0, 0,
        f"{rows} rows > {limit}: no row chunks; exact and numeric questions go to SQL")
