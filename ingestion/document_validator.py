"""Upload validation: extension, size, safe filename, SHA-256 fingerprint.

Checking the file's real content is the job of
ingestion/document_detector.py. Both run before processing starts.
"""
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import config
from core.exceptions import (
    FileTooLargeError,
    UnsupportedFileTypeError,
    ValidationError,
)
from core.logging_setup import get_logger

logger = get_logger(__name__)

MAX_NAME_LENGTH = 100
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ -]")
_RESERVED_NAMES = (
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_HASH_BLOCK_BYTES = 1024 * 1024  # hash big files 1 MB at a time


@dataclass
class ValidatedFile:
    """The result of a successful validation."""
    original_name: str
    safe_name: str
    extension: str
    size_bytes: int
    sha256: str


def sanitize_filename(filename: str) -> str:
    """Return a safe version of a filename (no folders, no odd characters)."""
    # Treat both \ and / as folder separators, then keep only the last part.
    name = Path(filename.replace("\\", "/")).name
    path = Path(name)

    stem = _UNSAFE_CHARS.sub("_", path.stem).strip(" .")
    suffix = _UNSAFE_CHARS.sub("", path.suffix.lower())

    if not stem:
        stem = "document"
    if stem.lower() in _RESERVED_NAMES:
        stem = f"_{stem}"
    return stem[:MAX_NAME_LENGTH] + suffix


def _check_name_and_size(filename: str, size_bytes: int) -> str:
    """Run the checks that need only the name and size. Returns the extension."""
    if not filename or not filename.strip():
        raise ValidationError("The file has no name.")

    extension = Path(filename.replace("\\", "/")).suffix.lower()
    if extension not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".")
                            for e in config.ALLOWED_EXTENSIONS))
        label = f"'{extension}' files" if extension else "Files without an extension"
        logger.warning("Rejected unsupported type: %s", filename)
        raise UnsupportedFileTypeError(
            f"{label} are not supported. Allowed types: {allowed}.",
            details=f"name={filename} extension={extension!r}",
        )

    if size_bytes == 0:
        raise ValidationError("The file is empty.", details=f"name={filename}")

    if size_bytes > config.MAX_UPLOAD_BYTES:
        logger.warning("Rejected oversized file: %s (%d bytes)",
                       filename, size_bytes)
        raise FileTooLargeError(
            f"This file is larger than the {config.MAX_UPLOAD_MB} MB limit.",
            details=f"name={filename} size={size_bytes} limit={config.MAX_UPLOAD_BYTES}",
        )
    return extension


def _build(filename: str, extension: str, size_bytes: int, digest: str) -> ValidatedFile:
    result = ValidatedFile(
        original_name=filename,
        safe_name=sanitize_filename(filename),
        extension=extension,
        size_bytes=size_bytes,
        sha256=digest,
    )
    logger.info("Validated %s (%d bytes)", result.safe_name, size_bytes)
    return result


def validate_bytes(filename: str, data: bytes) -> ValidatedFile:
    """Validate an upload that is already in memory (what Streamlit gives us)."""
    extension = _check_name_and_size(filename, len(data))
    return _build(filename, extension, len(data), hashlib.sha256(data).hexdigest())


def validate_path(path: Union[str, Path]) -> ValidatedFile:
    """Validate a file on disk without loading the whole file into memory."""
    path = Path(path)
    if not path.is_file():
        raise ValidationError(
            "The file could not be found.", details=str(path))

    size_bytes = path.stat().st_size            # size check BEFORE reading
    extension = _check_name_and_size(path.name, size_bytes)

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return _build(path.name, extension, size_bytes, digest.hexdigest())
