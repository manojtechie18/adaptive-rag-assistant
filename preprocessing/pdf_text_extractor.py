"""Page-by-page PDF extraction: text, headings, tables, and OCR where needed."""
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import pymupdf

from core.logging_setup import get_logger
from core.models import ContentBlock, ContentType, DocumentProfile
from preprocessing.ocr_processor import LOW_CONFIDENCE, ocr_pdf_page
from preprocessing.table_extractor import make_table_block
from preprocessing.text_cleaner import (
    clean_text, find_repeated_lines, flush_paragraphs, is_page_number,
)

logger = get_logger(__name__)

HEADING_SIZE_RATIO = 1.2
MAX_HEADING_LENGTH = 100
MAX_BODY_SAMPLE_PAGES = 30

Progress = Optional[Callable[[int, int, str], None]]
RawBlock = Tuple[Tuple[float, float, float, float], List[Tuple[str, float]]]


def _read_blocks(page: pymupdf.Page) -> List[RawBlock]:
    """Compact copy of a page: (bbox, [(line text, font size)]) per text block."""
    blocks: List[RawBlock] = []
    for raw in page.get_text("dict")["blocks"]:
        if raw.get("type") != 0:               # 0 = text, 1 = image
            continue
        lines = []
        for line in raw["lines"]:
            spans = line["spans"]
            text = "".join(s["text"] for s in spans).strip()
            if text and spans:
                lines.append((text, round(spans[0]["size"], 1)))
        if lines:
            blocks.append((tuple(raw["bbox"]), lines))
    return blocks


def _inside(bbox, tables) -> bool:
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return any(t.bbox[0] <= cx <= t.bbox[2] and t.bbox[1] <= cy <= t.bbox[3] for t in tables)


def _page_sections(blocks, min_heading, repeated, page_number, heading):
    """Split one page into TEXT blocks, one per heading."""
    out: List[ContentBlock] = []
    paras: List[str] = []
    headings = 0
    for _bbox, lines in blocks:
        para: List[str] = []
        last_was_heading = False
        for text, size in lines:
            if text in repeated or is_page_number(text):
                # header / footer / page no.
                continue
            if size >= min_heading and len(text) <= MAX_HEADING_LENGTH:
                if para:
                    paras.append(clean_text("\n".join(para)))
                    para = []
                if last_was_heading:
                    heading = f"{heading} {text}"         # multi-line heading
                else:
                    flush_paragraphs(out, paras, page_number, heading)
                    heading, headings = text, headings + 1
                last_was_heading = True
            else:
                para.append(text)
                last_was_heading = False
        if para:
            paras.append(clean_text("\n".join(para)))
    flush_paragraphs(out, paras, page_number, heading)
    return out, heading, headings


def extract_pdf(
    path: Union[str, Path], profile: DocumentProfile, progress: Progress = None
) -> Tuple[List[ContentBlock], List[str]]:
    """Process a PDF page by page. Returns (blocks, decision log lines)."""
    log: List[str] = []
    result: List[ContentBlock] = []
    total = len(profile.pages)
    cache: Dict[int, tuple] = {}
    sizes: Counter = Counter()
    sampled = 0

    with pymupdf.open(path) as doc:
        # Pass 1: read every text page once and keep a small copy.
        for pp in profile.pages:
            if pp.is_scanned:
                continue
            page = doc[pp.page_number - 1]
            all_blocks = _read_blocks(page)
            if sampled < MAX_BODY_SAMPLE_PAGES:
                for _bbox, lines in all_blocks:
                    for text, size in lines:
                        sizes[size] += len(text)
                sampled += 1
            tables, rows_data = [], []
            if pp.table_count > 0:
                try:
                    tables = list(page.find_tables().tables)
                    rows_data = [t.extract() for t in tables]
                except Exception as exc:
                    logger.warning("Table extraction failed on page %d: %s",
                                   pp.page_number, exc)
                    tables, rows_data = [], []
            blocks = [b for b in all_blocks if not _inside(b[0], tables)]
            cache[pp.page_number] = (blocks, rows_data)

        body_size = sizes.most_common(1)[0][0] if sizes else 0.0
        min_heading = body_size * \
            HEADING_SIZE_RATIO if body_size else float("inf")
        repeated = find_repeated_lines(
            [[t for _b, ls in blocks for t, _s in ls]
                for blocks, _r in cache.values()]
        )
        log.append(
            f"Body font size {body_size}pt; headings are lines >= {min_heading:.1f}pt")
        log.append(f"Removed {len(repeated)} repeated header/footer line(s)")

        # Pass 2: build the blocks in page order.
        heading: Optional[str] = None
        for pp in profile.pages:
            n = pp.page_number
            if progress:
                progress(n, total, f"Processing page {n} of {total}")

            if pp.is_scanned:
                text, conf = ocr_pdf_page(doc[n - 1])
                if text.strip():
                    result.append(ContentBlock(
                        text=text, content_type=ContentType.OCR_TEXT, page_number=n,
                        section_heading=None, confidence=conf))
                log.append(f"Page {n}: scanned ({pp.char_count} chars, {pp.image_count} "
                           f"image) -> OCR, {len(text)} chars, confidence {conf:.0%}")
                if conf < LOW_CONFIDENCE:
                    log.append(f"Page {n}: WARNING low OCR confidence")
                continue

            blocks, rows_data = cache[n]
            page_blocks, heading, found = _page_sections(
                blocks, min_heading, repeated, n, heading)
            result.extend(page_blocks)
            table_blocks = 0
            for i, raw_rows in enumerate(rows_data, start=1):
                block = make_table_block(raw_rows, f"p{n}_t{i}", n, heading)
                if block:
                    result.append(block)
                    table_blocks += 1
            note = f"Page {n}: text ({pp.char_count} chars)"
            if table_blocks:
                note += f", {table_blocks} table(s) extracted"
            if found:
                note += f", {found} heading(s)"
            if not page_blocks and not table_blocks:
                note += " -> nothing extractable"
            log.append(note)
    return result, log
