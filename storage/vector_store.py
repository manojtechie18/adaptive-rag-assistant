"""Persistent vector storage with ChromaDB.

The vector index is DERIVED data. SQLite is the source of truth, and this
index can always be rebuilt from the chunk text stored there.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import chromadb
from chromadb.config import Settings

import config
from core.exceptions import IndexingError
from core.logging_setup import get_logger
from core.models import Chunk

logger = get_logger(__name__)
_PAGE = 1000


@dataclass
class VectorHit:
    chunk_id: str
    text: str
    metadata: Dict[str, Any]
    score: float                  # cosine similarity, 1.0 means identical meaning


def _where(user_id: Optional[int], document_ids: Optional[Iterable[str]],
           content_types: Optional[Iterable[str]]) -> Optional[Dict[str, Any]]:
    conditions: List[Dict[str, Any]] = []
    if user_id is not None:
        conditions.append({"user_id": user_id})
    if document_ids:
        conditions.append({"document_id": {"$in": list(document_ids)}})
    if content_types:
        conditions.append({"content_type": {"$in": list(content_types)}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


class VectorStore:
    def __init__(self, path: Optional[Path] = None, collection_name: Optional[str] = None) -> None:
        path = Path(path or config.VECTOR_DIR)
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(path),
            # nothing leaves the machine
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name or config.VECTOR_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, user_id: int, chunks: List[Chunk], vectors: List[List[float]]) -> None:
        """Insert or update chunks. upsert makes repeated calls safe."""
        if len(chunks) != len(vectors):
            raise IndexingError(details="chunk and vector counts differ")
        if not chunks:
            return
        try:
            metadatas = []
            for chunk in chunks:
                meta = chunk.to_metadata()
                meta["user_id"] = user_id            # used for access control
                metadatas.append(meta)
            self._collection.upsert(
                ids=[c.chunk_id for c in chunks],
                embeddings=vectors,
                documents=[c.text for c in chunks],
                metadatas=metadatas,
            )
        except IndexingError:
            raise
        except Exception as exc:
            raise IndexingError(
                details=f"{type(exc).__name__}: {exc}") from exc

    def delete_document(self, document_id: str) -> None:
        self._collection.delete(where={"document_id": document_id})

    def delete_ids(self, ids: List[str]) -> None:
        for start in range(0, len(ids), 500):
            self._collection.delete(ids=ids[start:start + 500])

    def count(self) -> int:
        return self._collection.count()

    def all_ids(self) -> Set[str]:
        ids: Set[str] = set()
        offset = 0
        while True:
            batch = self._collection.get(
                include=[], limit=_PAGE, offset=offset)["ids"]
            if not batch:
                break
            ids.update(batch)
            offset += len(batch)
        return ids

    def search(
        self,
        query_vector: List[float],
        k: int = 5,
        user_id: Optional[int] = None,
        document_ids: Optional[Iterable[str]] = None,
        content_types: Optional[Iterable[str]] = None,
    ) -> List[VectorHit]:
        total = self.count()
        if total == 0:
            return []
        result = self._collection.query(
            query_embeddings=[query_vector],
            n_results=min(k, total),
            where=_where(user_id, document_ids, content_types),
            include=["documents", "metadatas", "distances"],
        )
        return [
            VectorHit(cid, doc, meta, 1.0 - dist)
            for cid, doc, meta, dist in zip(
                result["ids"][0], result["documents"][0],
                result["metadatas"][0], result["distances"][0])
        ]


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    return VectorStore()
