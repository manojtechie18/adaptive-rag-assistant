"""Semantic search: embed the question and find the closest chunks."""
from typing import Iterable, List, Optional

from core.models import RetrievedItem
from embeddings.embedding_service import embed_query
from storage import document_repository as repo
from storage.vector_store import get_vector_store


def semantic_search(
    user_id: int,
    query: str,
    k: int = 10,
    document_ids: Optional[Iterable[str]] = None,
    content_types: Optional[Iterable[str]] = None,
) -> List[RetrievedItem]:
    hits = get_vector_store().search(
        embed_query(query), k=k, user_id=user_id,
        document_ids=document_ids or None, content_types=content_types or None)
    chunks = repo.load_chunks(user_id, [h.chunk_id for h in hits])
    return [RetrievedItem(chunks[h.chunk_id], h.score, "semantic")
            for h in hits if h.chunk_id in chunks]
