"""Turn raw table cells into ContentBlocks that keep header and rows."""
from typing import Any, List, Optional, Tuple

from core.models import ContentBlock, ContentType


def _cell(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def normalize_table(raw_rows: List[List[Any]]) -> Optional[Tuple[List[str], List[List[str]]]]:
    """Clean cells, drop empty rows, fix the header. Returns (header, rows)."""
    rows = [[_cell(c) for c in row] for row in raw_rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return None
    names: List[str] = []
    for i, name in enumerate(rows[0]):
        base, candidate, n = name or f"col{i + 1}", name or f"col{i + 1}", 2
        while candidate in names:                      # make names unique
            candidate, n = f"{base}_{n}", n + 1
        names.append(candidate)
    width = len(names)
    body = [(r + [""] * width)[:width] for r in rows[1:]]   # pad or trim
    return names, body


def table_to_text(header: List[str], rows: List[List[str]]) -> str:
    return "\n".join([" | ".join(header)] + [" | ".join(r) for r in rows])


def make_table_block(
    raw_rows: List[List[Any]],
    table_id: str,
    page_number: Optional[int] = None,
    section_heading: Optional[str] = None,
) -> Optional[ContentBlock]:
    """Build a TABLE block. The structure stays available in block.extra."""
    normalized = normalize_table(raw_rows)
    if normalized is None:
        return None
    header, rows = normalized
    return ContentBlock(
        text=table_to_text(header, rows),
        content_type=ContentType.TABLE,
        page_number=page_number,
        section_heading=section_heading,
        table_id=table_id,
        extra={"header": header, "rows": rows},
    )
