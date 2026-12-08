"""SQLite access for documents and chunks. Every query is parameterized."""
import json
import sqlite3
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from core.exceptions import AccessDeniedError, DuplicateDocumentError
from core.models import Chunk, ContentType, DocumentStatus
from storage.relational_db import get_connection


@dataclass
class DocumentRecord:
    id: str
    user_id: int
    filename: str
    sha256: str
    file_type: str
    size_bytes: int
    status: str
    preprocessing_strategy: Optional[str]
    chunking_strategy: Optional[str]
    decision_log: Optional[str]
    profile_json: Optional[str]
    chunk_count: int
    error_message: Optional[str]
    created_at: str


def _record(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(**{key: row[key] for key in DocumentRecord.__dataclass_fields__})


def new_document_id() -> str:
    return "d" + uuid.uuid4().hex[:12]


def create_document(user_id: int, document_id: str, filename: str,
                    sha256: str, file_type: str, size_bytes: int) -> None:
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO documents (id, user_id, filename, sha256, file_type, "
                "size_bytes, status) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (document_id, user_id, filename, sha256, file_type, size_bytes,
                 DocumentStatus.UPLOADED.value))
    except sqlite3.IntegrityError as exc:       # UNIQUE (user_id, sha256)
        raise DuplicateDocumentError(details=str(exc)) from exc


def find_by_hash(user_id: int, sha256: str) -> Optional[DocumentRecord]:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM documents WHERE user_id = ? AND sha256 = ?",
                           (user_id, sha256)).fetchone()
    return _record(row) if row else None


def get_document(user_id: int, document_id: str) -> DocumentRecord:
    """Return the document if this user owns it, otherwise raise AccessDeniedError."""
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ? AND user_id = ?",
                           (document_id, user_id)).fetchone()
    if row is None:                             # same error for "missing" and "not yours"
        raise AccessDeniedError(
            details=f"user={user_id} document={document_id}")
    return _record(row)


def list_documents(user_id: int) -> List[DocumentRecord]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM documents WHERE user_id = ? "
                            "ORDER BY created_at DESC, id", (user_id,)).fetchall()
    return [_record(r) for r in rows]


def set_status(document_id: str, status: str, error: Optional[str] = None) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE documents SET status = ?, error_message = ? WHERE id = ?",
                     (status, error, document_id))


def save_analysis(document_id: str, profile_json: str) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE documents SET profile_json = ? WHERE id = ?",
                     (profile_json, document_id))


def save_strategies(document_id: str, preprocessing: str, chunking: str, log: str) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE documents SET preprocessing_strategy = ?, "
                     "chunking_strategy = ?, decision_log = ? WHERE id = ?",
                     (preprocessing, chunking, log, document_id))


def save_chunks(chunks: List[Chunk]) -> None:
    rows = [
        (c.chunk_id, c.document_id, c.parent_id, c.text, c.page_number, c.section_heading,
         c.content_type.value, c.table_id, c.row_range, c.token_count,
         json.dumps({"chunking_strategy": c.chunking_strategy, "embed": c.embed}))
        for c in chunks
    ]
    with get_connection() as conn:
        conn.executemany(
            "INSERT INTO chunks (chunk_id, document_id, parent_id, text, page_number, "
            "section_heading, content_type, table_id, row_range, token_count, "
            "metadata_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)


def finish_document(document_id: str, chunk_count: int) -> None:
    with get_connection() as conn:
        conn.execute("UPDATE documents SET status = ?, chunk_count = ?, "
                     "error_message = NULL WHERE id = ?",
                     (DocumentStatus.INDEXED.value, chunk_count, document_id))


def _row_to_chunk(row: sqlite3.Row, filename: str) -> Chunk:
    meta = json.loads(row["metadata_json"] or "{}")
    return Chunk(
        chunk_id=row["chunk_id"], document_id=row["document_id"], filename=filename,
        text=row["text"], content_type=ContentType(row["content_type"]),
        chunking_strategy=meta.get("chunking_strategy", "unknown"),
        token_count=row["token_count"] or 0, page_number=row["page_number"],
        section_heading=row["section_heading"], table_id=row["table_id"],
        row_range=row["row_range"], parent_id=row["parent_id"],
        embed=bool(meta.get("embed", True)))


def get_chunks(user_id: int, document_id: str) -> List[Chunk]:
    document = get_document(user_id, document_id)
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_id",
                            (document_id,)).fetchall()
    return [_row_to_chunk(r, document.filename) for r in rows]


def delete_document(user_id: int, document_id: str) -> None:
    """Delete the document. Chunks and keyword-index rows follow by cascade."""
    get_document(user_id, document_id)          # ownership check
    with get_connection() as conn:
        conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?",
                     (document_id, user_id))


# ------------------------------------------------ index synchronization
def all_chunk_ids() -> Set[str]:
    with get_connection() as conn:
        return {r[0] for r in conn.execute("SELECT chunk_id FROM chunks")}


def embeddable_chunk_ids() -> Set[str]:
    """Chunks that SHOULD have a vector: embedded chunks of indexed documents."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT c.chunk_id FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE d.status = ? AND json_extract(c.metadata_json, '$.embed') = 1",
            (DocumentStatus.INDEXED.value,)).fetchall()
    return {r[0] for r in rows}


def chunks_for_embedding(chunk_ids: List[str]) -> List[Tuple[int, Chunk]]:
    """Load chunks (with their owner) so missing vectors can be rebuilt."""
    out: List[Tuple[int, Chunk]] = []
    with get_connection() as conn:
        for start in range(0, len(chunk_ids), 500):
            batch = chunk_ids[start:start + 500]
            # only "?" marks are built into the SQL
            marks = ",".join("?" * len(batch))
            rows = conn.execute(
                "SELECT c.*, d.user_id AS owner_id, d.filename AS doc_filename "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                f"WHERE c.chunk_id IN ({marks})", batch).fetchall()
            out.extend((r["owner_id"], _row_to_chunk(
                r, r["doc_filename"])) for r in rows)
    return out


def load_chunks(user_id: int, chunk_ids: List[str]) -> Dict[str, Chunk]:
    """Chunks by id, only those owned by this user (children and parents alike)."""
    return {c.chunk_id: c for owner, c in chunks_for_embedding(chunk_ids) if owner == user_id}
