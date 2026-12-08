"""Manual check of storage/relational_db.py using a throwaway database.

Run from the project root:
    python -m scripts.try_db
"""
import sqlite3

import config
from storage.relational_db import get_connection, init_db

TEST_DB = config.CACHE_DIR / "test_step4.db"


def cleanup() -> None:
    for leftover in config.CACHE_DIR.glob("test_step4.db*"):
        leftover.unlink()


cleanup()
init_db(TEST_DB)

# 1. Which tables exist? (hide SQLite's internal and FTS helper tables)
with get_connection(TEST_DB) as conn:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%' AND name NOT LIKE 'chunks_fts_%' "
        "ORDER BY name"
    ).fetchall()
print("1. tables:", [r["name"] for r in rows])

# 2. Insert a user, a document and two chunks (parameterized queries).
with get_connection(TEST_DB) as conn:
    conn.execute(
        "INSERT INTO users (username, password_hash) VALUES (?, ?)",
        ("manoj", "not-a-real-hash"),
    )
    conn.execute(
        "INSERT INTO documents (id, user_id, filename, sha256, file_type, size_bytes) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("doc1", 1, "hr_policy.pdf", "abc123", "pdf", 5000),
    )
    for chunk_id, text in [
        ("c1", "The probation period is six months."),
        ("c2", "Annual leave is twenty days per year."),
    ]:
        conn.execute(
            "INSERT INTO chunks (chunk_id, document_id, text, content_type) "
            "VALUES (?, ?, ?, ?)",
            (chunk_id, "doc1", text, "text"),
        )
with get_connection(TEST_DB) as conn:
    counts = [
        conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("users", "documents", "chunks")
    ]
print("2. inserted: users=%d documents=%d chunks=%d" % tuple(counts))

# 3. Keyword search with BM25 ranking through the FTS5 table.
with get_connection(TEST_DB) as conn:
    hits = conn.execute(
        "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank",
        ("probation",),
    ).fetchall()
print("3. search 'probation' ->", [h["chunk_id"] for h in hits])

# 4. Duplicate upload (same user + same sha256) must be blocked.
try:
    with get_connection(TEST_DB) as conn:
        conn.execute(
            "INSERT INTO documents (id, user_id, filename, sha256, file_type, size_bytes) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("doc2", 1, "copy.pdf", "abc123", "pdf", 5000),
        )
except sqlite3.IntegrityError as exc:
    print("4. duplicate blocked:", exc)

# 5. A document for a user that does not exist must be blocked.
try:
    with get_connection(TEST_DB) as conn:
        conn.execute(
            "INSERT INTO documents (id, user_id, filename, sha256, file_type, size_bytes) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("doc3", 999, "ghost.pdf", "zzz", "pdf", 1),
        )
except sqlite3.IntegrityError as exc:
    print("5. unknown user blocked:", exc)

# 6. Deleting the document must cascade to chunks and the keyword index.
with get_connection(TEST_DB) as conn:
    conn.execute("DELETE FROM documents WHERE id = ?", ("doc1",))
with get_connection(TEST_DB) as conn:
    chunks_left = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    fts_left = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
print("6. after delete: chunks=%d, fts rows=%d" % (chunks_left, fts_left))

# 7. The pragmas are active on a fresh connection.
with get_connection(TEST_DB) as conn:
    fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
print("7. foreign_keys =", fk, "| journal_mode =", mode)

cleanup()
print("Test database removed.")
