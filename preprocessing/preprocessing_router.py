"""Preprocessing router: picks an extraction strategy from the DocumentProfile."""
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd
from docx import Document as DocxDocument
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph

from core.exceptions import ExtractionError
from core.logging_setup import get_logger
from core.models import (
    ContentBlock, ContentType, DocumentProfile, FileType, PreprocessingResult,
)
from preprocessing.ocr_processor import ocr_image_file
from preprocessing.pdf_text_extractor import extract_pdf
from preprocessing.table_extractor import make_table_block
from preprocessing.text_cleaner import clean_text, flush_paragraphs, read_text_file

logger = get_logger(__name__)
Progress = Optional[Callable[[int, int, str], None]]


# ------------------------------------------------------------ tabular data
def _label(dtype: str) -> str:
    d = dtype.lower()
    if "int" in d or "float" in d:
        return "number"
    if "datetime" in d:
        return "date"
    if "bool" in d:
        return "yes/no"
    return "text"


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def _columns_from_df(df: pd.DataFrame) -> List[Dict[str, Any]]:
    missing = df.isna().sum()
    return [{"name": str(c), "dtype": str(df[c].dtype), "missing": int(missing[c])}
            for c in df.columns]


def _tabular_blocks(filename, rows, columns, sample, extra, sheet, table_id):
    """A SCHEMA block (readable summary) and a TABULAR_DATA pointer block."""
    where = filename + (f" (sheet '{sheet}')" if sheet else "")
    lines = [
        f"Data table in {where}: {rows} rows, {len(columns)} columns.", "Columns:"]
    for col in columns:
        lines.append(
            f"- {col['name']} ({_label(col['dtype'])}, {col['missing']} missing)")
    lines.append("Sample rows:")
    for _, row in sample.iterrows():
        lines.append(" | ".join(
            f"{k}={'' if _blank(v) else v}" for k, v in row.items()))
    schema = ContentBlock(
        text="\n".join(lines), content_type=ContentType.SCHEMA,
        section_heading=sheet, table_id=table_id, extra={"columns": columns})
    data = ContentBlock(
        text=f"Table data from {where}: {rows} rows, {len(columns)} columns.",
        content_type=ContentType.TABULAR_DATA, section_heading=sheet, table_id=table_id,
        extra={**extra, "rows": rows, "column_names": [c["name"] for c in columns]})
    return [schema, data]


def _csv_head(path: Path, delimiter: str) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, sep=delimiter, nrows=3, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.DataFrame()


def _prep_csv(path, profile, log):
    meta = profile.metadata
    log.append(
        f"Tabular data: {profile.row_count} rows kept for SQL; schema block created")
    return "tabular_csv", _tabular_blocks(
        profile.filename, profile.row_count, meta["columns"], _csv_head(
            path, meta["delimiter"]),
        {"path": str(path), "delimiter": meta["delimiter"], "sheet": None}, None, "t1")


def _prep_xlsx(path, profile, log):
    blocks: List[ContentBlock] = []
    for index, sheet in enumerate(profile.metadata["sheets"], start=1):
        head = pd.read_excel(path, sheet_name=sheet["sheet"], nrows=3)
        blocks += _tabular_blocks(
            profile.filename, sheet["rows"], sheet["columns"], head,
            {"path": str(path), "sheet": sheet["sheet"]}, sheet["sheet"], f"s{index}")
        log.append(
            f"Sheet '{sheet['sheet']}': {sheet['rows']} rows -> schema + data blocks")
    return "tabular_xlsx_sheets", blocks


def _prep_json(path, profile, log):
    data = json.loads(read_text_file(path))
    if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
        df = pd.json_normalize(data[:1000])
        log.append(f"JSON list of {len(data)} records -> treated as a table")
        return "json_records", _tabular_blocks(
            profile.filename, len(data), _columns_from_df(df), df.head(3),
            {"path": str(path), "json": True}, None, "t1")
    log.append("JSON is not a list of records -> kept as formatted text")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return "json_text", [ContentBlock(text=text, content_type=ContentType.TEXT)]


# ------------------------------------------------------------- text formats
def _prep_docx(path, profile, log):
    doc = DocxDocument(path)
    blocks: List[ContentBlock] = []
    paras: List[str] = []
    heading: Optional[str] = None
    headings = tables = paragraphs = 0
    for item in doc.iter_inner_content():             # paragraphs and tables in order
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = (item.style.name or "").lower(
            ) if item.style is not None else ""
            if style.startswith(("heading", "title")):
                flush_paragraphs(blocks, paras, None, heading)
                heading, headings = text, headings + 1
            else:
                paras.append(clean_text(text))
                paragraphs += 1
        elif isinstance(item, DocxTable):
            flush_paragraphs(blocks, paras, None, heading)
            tables += 1
            raw = [[cell.text for cell in row.cells] for row in item.rows]
            block = make_table_block(raw, f"t{tables}", None, heading)
            if block:
                blocks.append(block)
    flush_paragraphs(blocks, paras, None, heading)
    log.append(f"DOCX read in document order: {headings} heading(s), "
               f"{paragraphs} paragraph(s), {tables} table(s)")
    return "structured_docx", blocks


_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")


def _prep_text(path, profile, log):
    text = read_text_file(path)
    blocks: List[ContentBlock] = []
    if profile.file_type == FileType.MARKDOWN:
        heading, buffer, in_code, headings = None, [], False, 0
        for line in text.splitlines():
            if line.strip().startswith("```"):
                in_code = not in_code
            match = None if in_code else _MD_HEADING.match(line)
            if match:
                flush_paragraphs(
                    blocks, [clean_text("\n".join(buffer))], None, heading)
                buffer, heading, headings = [], match.group(1), headings + 1
            else:
                buffer.append(line)
        flush_paragraphs(
            blocks, [clean_text("\n".join(buffer))], None, heading)
        log.append(f"Markdown split at {headings} heading(s)")
        return "markdown_sections", blocks
    flush_paragraphs(blocks, [clean_text(text)], None, None)
    log.append("Plain text cleaned (no structure found)")
    return "plain_text", blocks


def _prep_image(path, profile, log):
    text, conf = ocr_image_file(path)
    log.append(f"Image -> OCR, {len(text)} chars, confidence {conf:.0%}")
    blocks = []
    if text.strip():
        blocks.append(ContentBlock(text=text, content_type=ContentType.OCR_TEXT,
                                   page_number=1, confidence=conf))
    return "image_ocr", blocks


# --------------------------------------------------------------------- PDF
def _pdf_strategy(profile: DocumentProfile) -> str:
    scanned = profile.scanned_page_count
    if profile.page_count and scanned == profile.page_count:
        return "scanned_ocr"
    if scanned:
        return "mixed_per_page"
    if profile.table_count:
        return "text_with_tables"
    return "text_pdf"


def preprocess_document(
    path: Union[str, Path], profile: DocumentProfile, progress: Progress = None
) -> PreprocessingResult:
    """Choose a strategy from the profile and extract clean content blocks."""
    path = Path(path)
    log: List[str] = []
    file_type = profile.file_type

    if file_type == FileType.PDF:
        strategy = _pdf_strategy(profile)
        log.append(f"Strategy '{strategy}': {profile.page_count} page(s), "
                   f"{profile.scanned_page_count} scanned, {profile.table_count} table(s)")
        blocks, page_log = extract_pdf(path, profile, progress)
        log.extend(page_log)
    else:
        handlers = {
            FileType.DOCX: _prep_docx, FileType.TXT: _prep_text,
            FileType.MARKDOWN: _prep_text, FileType.CSV: _prep_csv,
            FileType.XLSX: _prep_xlsx, FileType.JSON: _prep_json,
            FileType.IMAGE: _prep_image,
        }
        strategy, blocks = handlers[file_type](path, profile, log)
        log.insert(0, f"Strategy '{strategy}' chosen for {file_type.value}")

    if not blocks:
        raise ExtractionError(
            "No readable content could be found in this document.",
            details=f"{path.name}: strategy={strategy}")
    logger.info("Preprocessed %s: strategy=%s blocks=%d",
                path.name, strategy, len(blocks))
    return PreprocessingResult(strategy=strategy, blocks=blocks, decision_log=log)
