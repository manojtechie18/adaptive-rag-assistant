"""Logging setup shared by the whole application.

Usage in any module:
    from core.logging_setup import get_logger
    logger = get_logger(__name__)
    logger.info("Document indexed: %s", filename)
"""
import logging
from logging.handlers import RotatingFileHandler

import config

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured = False


def _configure_root_logger() -> None:
    """Attach a file handler and a console handler, once per process."""
    global _configured
    if _configured:
        return

    config.LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    formatter = logging.Formatter(_LOG_FORMAT)

    # File handler: rotates at about 1 MB and keeps 3 old files,
    # so the log can never fill your disk.
    file_handler = RotatingFileHandler(
        config.LOG_DIR / "app.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Console handler: shows only warnings and errors in the terminal.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)
    for noisy in ("huggingface_hub", "httpx", "httpcore", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
        for noisy in ("huggingface_hub", "httpx", "httpcore", "chromadb", "sentence_transformers"):
            logging.getLogger(noisy).setLevel(logging.ERROR)
            logging.getLogger("asyncio").setLevel(logging.CRITICAL)

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Call with get_logger(__name__)."""
    _configure_root_logger()
    return logging.getLogger(name)
