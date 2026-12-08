"""Detect a file's REAL type from its content, not its name.

The validator checks the name and size. This module checks that the
bytes inside the file match the extension the user gave it.
"""
import codecs
import csv
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

from core.exceptions import UnsupportedFileTypeError
from core.logging_setup import get_logger
from core.models import FileType

logger = get_logger(__name__)

HEAD_BYTES = 8192  # how much of the file we read to decide

EXTENSION_TO_TYPE = {
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
    ".txt": FileType.TXT,
    ".md": FileType.MARKDOWN,
    ".csv": FileType.CSV,
    ".xlsx": FileType.XLSX,
    ".json": FileType.JSON,
    ".png": FileType.IMAGE,
    ".jpg": FileType.IMAGE,
    ".jpeg": FileType.IMAGE,
}

_TEXT_FAMILY = {FileType.TXT, FileType.MARKDOWN, FileType.CSV, FileType.JSON}


@dataclass
class DetectionResult:
    filename: str
    claimed_type: FileType     # what the extension says
    detected_type: FileType    # what the content really is
    matches: bool
    reason: str


def _decode_text(head: bytes) -> Optional[Tuple[str, str]]:
    """Return (text, encoding) if the bytes look like text, else None."""
    if not head or b"\x00" in head:      # NUL bytes mean binary data
        return None
    try:
        # The incremental decoder tolerates a multi-byte character that
        # was cut in half at the end of our 8 KB sample.
        decoder = codecs.getincrementaldecoder("utf-8-sig")()
        return decoder.decode(head, final=False), "utf-8-sig"
    except UnicodeDecodeError:
        pass
    try:
        return head.decode("cp1252"), "cp1252"
    except UnicodeDecodeError:
        return None


def _looks_like_csv(text: str, truncated: bool) -> bool:
    """True if the first lines have a consistent number of columns."""
    lines = [line for line in text.splitlines() if line.strip()]
    if truncated and lines:
        # the last line was probably cut in half
        lines = lines[:-1]
    lines = lines[:20]
    if len(lines) < 2:
        return False
    for delimiter in (",", ";", "\t", "|"):
        counts = [len(row) for row in csv.reader(lines, delimiter=delimiter)]
        first = counts[0]
        if first >= 2 and sum(c == first for c in counts) / len(counts) >= 0.8:
            return True
    return False


def _classify_text(path: Path, text: str, encoding: str, truncated: bool) -> FileType:
    """Decide between JSON, CSV and plain text."""
    if text.lstrip()[:1] in ("{", "["):
        try:
            json.loads(path.read_text(encoding=encoding))
            return FileType.JSON
        except (ValueError, OSError):    # includes bad JSON and bad encoding
            pass
    if _looks_like_csv(text, truncated):
        return FileType.CSV
    return FileType.TXT


def _sniff_content(path: Path) -> Tuple[FileType, str]:
    """Look at the bytes and return (real type, how we know)."""
    with path.open("rb") as handle:
        head = handle.read(HEAD_BYTES)

    if not head:
        return FileType.UNKNOWN, "the file is empty"
    if b"%PDF-" in head[:1024]:
        return FileType.PDF, "PDF signature found"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return FileType.IMAGE, "PNG signature found"
    if head.startswith(b"\xff\xd8\xff"):
        return FileType.IMAGE, "JPEG signature found"

    if head.startswith(b"PK\x03\x04"):   # a ZIP archive: look inside
        try:
            with zipfile.ZipFile(path) as archive:
                names = set(archive.namelist())
        except zipfile.BadZipFile:
            return FileType.UNKNOWN, "damaged ZIP archive"
        if "word/document.xml" in names:
            return FileType.DOCX, "ZIP containing word/document.xml"
        if "xl/workbook.xml" in names:
            return FileType.XLSX, "ZIP containing xl/workbook.xml"
        return FileType.UNKNOWN, "ZIP archive that is not DOCX or XLSX"

    decoded = _decode_text(head)
    if decoded is None:
        return FileType.UNKNOWN, "binary content with no known signature"
    text, encoding = decoded
    truncated = path.stat().st_size > HEAD_BYTES
    return _classify_text(path, text, encoding, truncated), "readable text content"


def _compare(claimed: FileType, detected: FileType, how: str) -> Tuple[bool, str]:
    if claimed == FileType.UNKNOWN:
        return False, "the file extension is not supported"
    if detected == claimed:
        return True, how
    if claimed in (FileType.TXT, FileType.MARKDOWN) and detected in _TEXT_FAMILY:
        return True, f"text file (content looks like {detected.value})"
    if claimed == FileType.CSV and detected == FileType.TXT:
        return True, "text file (single column CSV)"
    return False, (
        f"extension says {claimed.value} but the content looks like "
        f"{detected.value} ({how})"
    )


def detect_file_type(path: Union[str, Path]) -> DetectionResult:
    """Compare what the extension claims with what the content really is."""
    path = Path(path)
    claimed = EXTENSION_TO_TYPE.get(path.suffix.lower(), FileType.UNKNOWN)
    detected, how = _sniff_content(path)
    matches, reason = _compare(claimed, detected, how)
    return DetectionResult(path.name, claimed, detected, matches, reason)


def verify_file(path: Union[str, Path]) -> DetectionResult:
    """Like detect_file_type, but raises if content and extension disagree."""
    result = detect_file_type(path)
    if not result.matches:
        logger.warning("Content mismatch for %s: %s",
                       result.filename, result.reason)
        raise UnsupportedFileTypeError(
            "The content of this file does not match its extension.",
            details=f"{result.filename}: {result.reason}",
        )
    return result
