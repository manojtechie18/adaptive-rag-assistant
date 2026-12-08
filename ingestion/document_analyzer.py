"""Analyze a document and build its DocumentProfile.

The profile drives every adaptive decision later: OCR, preprocessing,
chunking and retrieval routing.
"""
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import openpyxl
import pandas as pd
import pymupdf
from docx import Document as DocxDocument
from langdetect import DetectorFactory, detect
from PIL import Image
from core.exceptions import ExtractionError
from core.logging_setup import get_logger
from core.models import DocumentProfile, FileType, PageProfile
from ingestion.document_detector import verify_file

logger = get_logger(__name__)
DetectorFactory.seed = 0           # makes language detection repeatable

SCANNED_CHAR_THRESHOLD = 50        # fewer characters than this, plus an image
HEADING_SIZE_RATIO = 1.2           # heading text is 20% larger than the body
MAX_HEADING_PAGES = 30             # do not scan every page of a huge PDF
CSV_CHUNK_ROWS = 20_000
LANGUAGE_SAMPLE_CHARS = 2000


# ----------------------------------------------------------------- helpers
def _detect_language(text: str) -> Optional[str]:
    text = (text or "").strip()[:LANGUAGE_SAMPLE_CHARS]
    if len(text) < 20:
        return None
    try:
        return detect(text)
    except Exception:              # langdetect raises on odd input
        return None


def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _column_info(df: pd.DataFrame, missing: Optional[pd.Series] = None) -> List[Dict[str, Any]]:
    missing = df.isna().sum() if missing is None else missing
    return [
        {"name": str(col), "dtype": str(
            df[col].dtype), "missing": int(missing[col])}
        for col in df.columns
    ]


# --------------------------------------------------------------------- PDF
def _has_headings(doc: pymupdf.Document) -> bool:
    """True if some short line is clearly larger than the body text."""
    sizes: Counter = Counter()
    short_lines: List[float] = []
    for page_index in range(min(len(doc), MAX_HEADING_PAGES)):
        for block in doc[page_index].get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                text = "".join(span["text"] for span in line["spans"]).strip()
                if not text or not line["spans"]:
                    continue
                size = round(line["spans"][0]["size"], 1)
                sizes[size] += len(text)           # weight by characters
                if len(text) <= 100:
                    short_lines.append(size)
    if not sizes:
        return False
    body_size = sizes.most_common(1)[0][0]
    return any(size >= body_size * HEADING_SIZE_RATIO for size in short_lines)


def _analyze_pdf(path: Path, profile: DocumentProfile) -> None:
    try:
        data = path.read_bytes()              # no file handle stays open on Windows
        doc_handle = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ExtractionError("This PDF is damaged or could not be read.",
                              details=f"{type(exc).__name__}: {exc}") from exc
    with doc_handle as doc:
        profile.page_count = len(doc)

        language_text: List[str] = []
        for index, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            images = len(page.get_images())
            scanned = len(text) < SCANNED_CHAR_THRESHOLD and images > 0
            tables = 0
            if not scanned:                       # no point on picture pages
                try:
                    tables = len(page.find_tables().tables)
                except Exception as exc:
                    logger.warning(
                        "Table detection failed on page %d: %s", index, exc)
            profile.pages.append(PageProfile(
                index, len(text), images, tables, scanned))
            if not scanned and sum(map(len, language_text)) < LANGUAGE_SAMPLE_CHARS:
                language_text.append(text)
        profile.table_count = sum(p.table_count for p in profile.pages)
        profile.has_headings = _has_headings(doc)
        profile.language = _detect_language(" ".join(language_text))
        profile.metadata = {k: v for k, v in (doc.metadata or {}).items() if v}


# -------------------------------------------------------------------- DOCX
def _analyze_docx(path: Path, profile: DocumentProfile) -> None:
    doc = DocxDocument(path)
    paragraphs = [p for p in doc.paragraphs if p.text.strip()]
    text = "\n".join(p.text for p in paragraphs)
    profile.has_headings = any(
        (p.style.name or "").lower().startswith(("heading", "title")) for p in paragraphs
    )
    profile.table_count = len(doc.tables)
    profile.language = _detect_language(text)
    profile.page_count = 1                         # DOCX has no fixed pages
    profile.pages.append(PageProfile(
        1, len(text), 0, profile.table_count, False))
    profile.metadata = {"paragraphs": len(paragraphs), "char_count": len(text)}


# ----------------------------------------------------------- CSV and XLSX
def _sniff_delimiter(path: Path) -> str:
    sample = _read_text(path)[:4096]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _analyze_csv(path: Path, profile: DocumentProfile) -> None:
    delimiter = _sniff_delimiter(path)
    rows, missing, columns_df = 0, None, None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            rows, missing, columns_df = 0, None, None
            for chunk in pd.read_csv(path, sep=delimiter, encoding=encoding,
                                     chunksize=CSV_CHUNK_ROWS):
                rows += len(chunk)
                counts = chunk.isna().sum()
                missing = counts if missing is None else missing + counts
                if columns_df is None:
                    columns_df = chunk.head(1000)
            break
        except UnicodeDecodeError:
            continue
    if columns_df is None:
        return
    profile.row_count = rows
    profile.column_names = [str(c) for c in columns_df.columns]
    profile.page_count = 1
    profile.pages.append(PageProfile(1, 0, 0, 0, False))
    profile.metadata = {
        "delimiter": delimiter,
        "columns": _column_info(columns_df, missing),
        "numeric_columns": [str(c) for c in columns_df.select_dtypes("number").columns],
    }


def _analyze_xlsx(path: Path, profile: DocumentProfile) -> None:
    sheets = []
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        names = workbook.sheetnames
        for name in names:
            rows = max((workbook[name].max_row or 1) -
                       1, 0)   # minus the header
            sample = pd.read_excel(path, sheet_name=name, nrows=1000)
            sheets.append({
                "sheet": name,
                "rows": rows,
                "columns": _column_info(sample),
                "numeric_columns": [str(c) for c in sample.select_dtypes("number").columns],
            })
    finally:
        workbook.close()
    profile.page_count = len(sheets)
    profile.row_count = sum(s["rows"] for s in sheets)
    profile.column_names = [c["name"]
                            for c in sheets[0]["columns"]] if sheets else []
    profile.table_count = len(sheets)
    profile.pages = [PageProfile(i, 0, 0, 1, False)
                     for i in range(1, len(sheets) + 1)]
    profile.metadata = {"sheets": sheets}


# ------------------------------------------------- JSON, TXT/MD, IMAGE
def _analyze_json(path: Path, profile: DocumentProfile) -> None:
    data = json.loads(_read_text(path))
    profile.page_count = 1
    profile.pages.append(PageProfile(1, 0, 0, 0, False))
    if isinstance(data, list):
        profile.row_count = len(data)
        keys: List[str] = []
        for item in data[:100]:
            if isinstance(item, dict):
                keys.extend(k for k in item if k not in keys)
        profile.column_names = keys
        profile.metadata = {"json_shape": "list",
                            "records_are_objects": bool(keys)}
    elif isinstance(data, dict):
        profile.column_names = list(data.keys())
        profile.metadata = {"json_shape": "object"}
    else:
        profile.metadata = {"json_shape": type(data).__name__}


def _analyze_text(path: Path, profile: DocumentProfile) -> None:
    text = _read_text(path)
    if profile.file_type == FileType.MARKDOWN:
        profile.has_headings = any(line.lstrip().startswith("#")
                                   for line in text.splitlines())
    profile.language = _detect_language(text)
    profile.page_count = 1
    profile.pages.append(PageProfile(1, len(text.strip()), 0, 0, False))
    profile.metadata = {"char_count": len(text), "lines": text.count("\n") + 1}


def _analyze_image(path: Path, profile: DocumentProfile) -> None:
    with Image.open(path) as img:
        width, height = img.size
    profile.page_count = 1
    profile.pages.append(PageProfile(1, 0, 1, 0, True))   # a picture needs OCR
    profile.metadata = {"width": width, "height": height}


_ANALYZERS = {
    FileType.PDF: _analyze_pdf,
    FileType.DOCX: _analyze_docx,
    FileType.CSV: _analyze_csv,
    FileType.XLSX: _analyze_xlsx,
    FileType.JSON: _analyze_json,
    FileType.TXT: _analyze_text,
    FileType.MARKDOWN: _analyze_text,
    FileType.IMAGE: _analyze_image,
}


# ------------------------------------------------------------- public API
def analyze_document(path: Union[str, Path]) -> DocumentProfile:
    """Verify the file's real type, measure it, and return its profile."""
    path = Path(path)
    detection = verify_file(path)                  # raises on a mismatch
    file_type = detection.claimed_type
    profile = DocumentProfile(
        filename=path.name, file_type=file_type, size_bytes=path.stat().st_size
    )
    _ANALYZERS[file_type](path, profile)
    logger.info("Analyzed %s: type=%s pages=%d scanned=%d tables=%d",
                path.name, file_type.value, profile.page_count,
                profile.scanned_page_count, profile.table_count)
    return profile


def profile_to_json(profile: DocumentProfile) -> str:
    """Serialize a profile for the documents.profile_json column."""
    return json.dumps(asdict(profile), default=str)
