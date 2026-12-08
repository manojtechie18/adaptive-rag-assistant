"""Keyword search: SQLite FTS5 with BM25 ranking."""
import re
from typing import Iterable, List, Optional

from core.models import RetrievedItem
from storage import document_repository as repo
from storage.relational_db import get_connection

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "of", "in", "on", "at", "to",
    "for", "from", "by", "with", "and", "or", "what", "which", "who", "when", "where", "how",
    "does", "do", "did", "this", "that", "these", "those", "it", "its", "as", "about", "any",
    "there", "their", "have", "has", "had", "will", "can", "if", "me", "my", "i", "tell",
}


def build_match_query(text: str) -> Optional[str]:
    """Words only, each quoted: user text can never inject FTS5 syntax."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower())
             if len(w) > 1 and w not in STOPWORDS]
    unique = list(dict.fromkeys(words))
    return " OR ".join(f'"{w}"' for w in unique) if unique else None


def keyword_search(
    user_id: int,
    query: str,
    k: int = 10,
    document_ids: Optional[Iterable[str]] = None,
) -> List[RetrievedItem]:
    match = build_match_query(query)
    if not match:
        return []
    sql = (
        "SELECT chunks_fts.chunk_id AS chunk_id, bm25(chunks_fts) AS score "
        "FROM chunks_fts "
        "JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id "
        "JOIN documents d ON d.id = c.document_id "
        "WHERE chunks_fts MATCH ? AND d.user_id = ? AND d.status = 'indexed' "
        "AND json_extract(c.metadata_json, '$.embed') = 1"
    )
    params: list = [match, user_id]
    if document_ids:
        ids = list(document_ids)
        # only "?" marks are built in
        sql += " AND d.id IN (%s)" % ",".join("?" * len(ids))
        params += ids
    # bm25: lower is better
    sql += " ORDER BY score LIMIT ?"
    params.append(k)

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    chunks = repo.load_chunks(user_id, [r["chunk_id"] for r in rows])
    return [RetrievedItem(chunks[r["chunk_id"]], -r["score"], "keyword")
            for r in rows if r["chunk_id"] in chunks]


def query_terms(text: str) -> List[str]:
    """The meaningful words of a question (stop words removed)."""
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower())
             if len(w) > 1 and w not in STOPWORDS]
    return list(dict.fromkeys(words))
