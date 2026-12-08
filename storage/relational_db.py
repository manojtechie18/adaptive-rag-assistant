"""SQLite connection helper and database schema.

SQLite is the source of truth for users, documents, chunk text and chat.
The vector database is derived from it and can be rebuilt.
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

import config
from core.exceptions import DatabaseError
from core.logging_setup import get_logger

logger = get_logger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS documents (
    id                     TEXT PRIMARY KEY,
    user_id                INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename               TEXT NOT NULL,
    sha256                 TEXT NOT NULL,
    file_type              TEXT NOT NULL,
    size_bytes             INTEGER NOT NULL,
    status                 TEXT NOT NULL DEFAULT 'uploaded',
    profile_json           TEXT,
    preprocessing_strategy TEXT,
    chunking_strategy      TEXT,
    decision_log           TEXT,
    chunk_count            INTEGER NOT NULL DEFAULT 0,
    error_message          TEXT,
    created_at             TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (user_id, sha256)
);
CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id       TEXT,
    text            TEXT NOT NULL,
    page_number     INTEGER,
    section_heading TEXT,
    content_type    TEXT NOT NULL,
    table_id        TEXT,
    row_range       TEXT,
    token_count     INTEGER,
    metadata_json   TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

-- Keyword search (BM25). chunk_id is stored but not searchable.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    text
);

-- Triggers keep the keyword index in sync with the chunks table.
CREATE TRIGGER IF NOT EXISTS chunks_after_insert AFTER INSERT ON chunks
BEGIN
    INSERT INTO chunks_fts (chunk_id, text) VALUES (new.chunk_id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_after_delete AFTER DELETE ON chunks
BEGIN
    DELETE FROM chunks_fts WHERE chunk_id = old.chunk_id;
END;

CREATE TABLE IF NOT EXISTS processing_jobs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id    TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    last_page_done INTEGER NOT NULL DEFAULT 0,
    state          TEXT NOT NULL DEFAULT 'running',
    error          TEXT,
    updated_at     TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title      TEXT NOT NULL DEFAULT 'New chat',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    role          TEXT NOT NULL,
    content       TEXT NOT NULL,
    sources_json  TEXT,
    strategy_used TEXT,
    created_at    TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id);
"""


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """Open a connection, commit on success, roll back on any error.

    Usage:
        with get_connection() as conn:
            conn.execute("INSERT ... VALUES (?, ?)", (a, b))
    """
    path = Path(db_path) if db_path else config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row            # rows behave like dictionaries
    conn.execute("PRAGMA foreign_keys = ON")  # must be set on EVERY connection
    # readers do not block the writer
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create all tables if they do not exist. Safe to call many times."""
    try:
        with get_connection(db_path) as conn:
            conn.executescript(SCHEMA)
        logger.info("Database ready: %s", db_path or config.DB_PATH)
    except sqlite3.Error as exc:
        logger.error("Database initialisation failed: %s", exc)
        raise DatabaseError(details=str(exc)) from exc
