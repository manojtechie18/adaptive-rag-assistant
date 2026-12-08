"""Chunking building blocks: recursive splitting, row groups, row loading."""
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from preprocessing.text_cleaner import read_text_file

TokenCounter = Callable[[str], int]
_SEPARATORS = ["\n\n", "\n", ". ", " "]       # paragraph, line, sentence, word


def with_heading(heading: Optional[str], text: str) -> str:
    """Put the section heading in front, so the embedding knows the topic."""
    if heading and not text.lstrip().startswith(heading):
        return f"{heading}\n{text}"
    return text


def _split_keep(text: str, sep: str) -> List[str]:
    parts = text.split(sep)
    pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
    return [p for p in pieces if p.strip()]


def _pieces(text: str, count: TokenCounter, limit: int, separators: List[str]) -> List[str]:
    """Break text into pieces of at most `limit` tokens, biggest boundary first."""
    if count(text) <= limit:
        return [text]
    if not separators:                          # one unbreakable run: cut by length
        size = max(1, int(len(text) * limit / max(count(text), 1)))
        return [text[i:i + size] for i in range(0, len(text), size)]
    out: List[str] = []
    for piece in _split_keep(text, separators[0]):
        out.extend(_pieces(piece, count, limit, separators[1:]))
    return out


def split_recursive(text: str, count: TokenCounter, target: int, overlap: int) -> List[str]:
    """Recursive splitting: paragraphs, then lines, then sentences, then words.

    Small pieces are merged back together up to `target` tokens. Each new
    chunk starts with the last pieces of the previous one (up to `overlap`).
    """
    pieces = _pieces(text.strip(), count, target, _SEPARATORS)
    counts = [count(p) for p in pieces]
    chunks: List[str] = []
    current: List[str] = []
    current_counts: List[int] = []
    total = 0
    for piece, size in zip(pieces, counts):
        if current and total + size > target:
            chunks.append("".join(current).strip())
            keep: List[Tuple[str, int]] = []
            kept = 0
            for p, pc in zip(reversed(current), reversed(current_counts)):
                if kept + pc > overlap:
                    break
                keep.append((p, pc))
                kept += pc
            keep.reverse()
            current = [p for p, _ in keep]
            current_counts = [pc for _, pc in keep]
            total = kept
        current.append(piece)
        current_counts.append(size)
        total += size
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def group_rows(header: List[str], rows: List[List[str]],
               count: TokenCounter, budget: int) -> List[Tuple[int, int]]:
    """Group rows so each group fits the budget. Returns (first, last) indexes."""
    base = count(" | ".join(header)) + \
        1       # the header is repeated in each chunk
    groups: List[Tuple[int, int]] = []
    start, used = 0, base
    for i, row in enumerate(rows):
        size = count(" | ".join(row)) + 1
        if i > start and used + size > budget:
            groups.append((start, i - 1))
            start, used = i, base
        used += size
    if rows:
        groups.append((start, len(rows) - 1))
    return groups


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def _fmt(value: Any) -> str:
    if _blank(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return " ".join(str(value).split())


def load_tabular(extra: Dict[str, Any]) -> Tuple[List[str], List[List[str]]]:
    """Load the rows of a CSV, XLSX sheet or JSON record list as text cells."""
    path = Path(extra["path"])
    if extra.get("json"):
        import_df = pd.json_normalize(json.loads(read_text_file(path)))
    elif extra.get("sheet"):
        import_df = pd.read_excel(path, sheet_name=extra["sheet"])
    else:
        import_df = None
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                import_df = pd.read_csv(path, sep=extra.get("delimiter", ","),
                                        encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
        if import_df is None:
            return [], []
    header = [str(c) for c in import_df.columns]
    rows = [[_fmt(v) for v in row]
            for row in import_df.itertuples(index=False, name=None)]
    return header, rows
