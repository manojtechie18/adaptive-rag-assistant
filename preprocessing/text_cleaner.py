"""Text cleaning helpers shared by every extractor."""
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import List, Optional, Set, Union

from core.models import ContentBlock, ContentType

_LIST_START = re.compile(r"^\s*([-*\u2022]|\d+[.)])\s+")
_PAGE_NUMBER = re.compile(
    r"^\s*(page\s+)?\d{1,3}(\s*(of|/)\s*\d{1,3})?\s*$", re.IGNORECASE
)
_HYPHEN_BREAK = re.compile(r"([a-z])-\n([a-z])")


def is_page_number(line: str) -> bool:
    return bool(_PAGE_NUMBER.match(line))


def _reflow(paragraph: str) -> str:
    """Join wrapped lines of one paragraph, but keep list items separate."""
    out: List[str] = []
    for raw in paragraph.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if out and not _LIST_START.match(line):
            out[-1] += " " + line
        else:
            out.append(line)
    return "\n".join(out)


def clean_text(text: str) -> str:
    """Normalize characters, fix line-end hyphenation, reflow paragraphs."""
    text = unicodedata.normalize("NFKC", text or "")   # ligatures, nbsp
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00ad", "")
    # "exam-\nple" -> "example"
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned = [re.sub(r"[ \t]+", " ", _reflow(p)) for p in paragraphs]
    return "\n\n".join(p for p in cleaned if p.strip())


def find_repeated_lines(
    pages_lines: List[List[str]], min_pages: int = 3, ratio: float = 0.5
) -> Set[str]:
    """Short lines that appear on at least half the pages are headers/footers."""
    total = len(pages_lines)
    if total < min_pages:
        return set()
    counts: Counter = Counter()
    for lines in pages_lines:
        counts.update({ln.strip()
                      for ln in lines if 0 < len(ln.strip()) <= 80})
    threshold = max(min_pages, ratio * total)
    return {line for line, count in counts.items() if count >= threshold}


def flush_paragraphs(
    out: List[ContentBlock],
    paras: List[str],
    page_number: Optional[int],
    heading: Optional[str],
) -> None:
    """Turn collected paragraphs into one TEXT block, then clear the list."""
    text = "\n\n".join(p for p in paras if p and p.strip())
    if text:
        out.append(ContentBlock(
            text=text, content_type=ContentType.TEXT,
            page_number=page_number, section_heading=heading,
        ))
    paras.clear()


def read_text_file(path: Union[str, Path]) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return Path(path).read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return Path(path).read_text(encoding="utf-8", errors="replace")
