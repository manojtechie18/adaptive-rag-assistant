"""Upload pipeline: validate, analyze, preprocess, chunk, embed, index."""
import gc
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import config
from chunking.chunking_router import chunk_document
from core.exceptions import AppError, DuplicateDocumentError, ProcessingError
from core.logging_setup import get_logger
from core.models import DocumentStatus
from embeddings.embedding_service import embed_texts
from ingestion.document_analyzer import analyze_document, profile_to_json
from ingestion.document_detector import verify_file
from ingestion.document_validator import validate_bytes
from preprocessing.preprocessing_router import preprocess_document
from storage import document_repository as repo
from storage.vector_store import get_vector_store

logger = get_logger(__name__)
Progress = Optional[Callable[[str, float], None]]    # (message, fraction 0..1)
# chunks per ChromaDB write
EMBED_UPSERT_SIZE = 32


@dataclass
class IngestionResult:
    document_id: str
    filename: str
    chunk_count: int
    embedded_count: int
    preprocessing_strategy: str
    chunking_summary: str
    decision_log: List[str] = field(default_factory=list)
    seconds: float = 0.0


def _report(progress: Progress, message: str, fraction: float) -> None:
    if progress:
        progress(message, min(fraction, 1.0))


def _user_dir(user_id: int) -> Path:
    return config.UPLOAD_DIR / str(user_id)


def _display_name(filename: str) -> str:
    return Path(filename.replace("\\", "/")).name[:150]


def _fail(document_id: str, stored_path: Path, exc: Exception) -> None:
    """Clean up after a failed upload and record why."""
    if isinstance(exc, AppError):
        logger.warning("Ingestion failed for %s: %s | %s",
                       document_id, exc.user_message, exc.details)
    else:
        logger.exception("Unexpected ingestion failure for %s", document_id)
    try:
        get_vector_store().delete_document(document_id)
    except Exception:
        pass
    message = exc.user_message if isinstance(
        exc, AppError) else "The document could not be processed."
    repo.set_status(document_id, DocumentStatus.FAILED.value, message)
    for _ in range(5):
        try:
            stored_path.unlink(missing_ok=True)
            break
        except OSError:
            gc.collect()
            time.sleep(0.2)
    else:
        logger.error("Could not remove %s after a failed upload", stored_path)


def ingest_file(user_id: int, filename: str, data: bytes, progress: Progress = None) -> IngestionResult:
    """Run the full pipeline for one uploaded file."""
    started = time.perf_counter()
    _report(progress, "Validating file", 0.02)
    validated = validate_bytes(filename, data)

    existing = repo.find_by_hash(user_id, validated.sha256)
    if existing:
        if existing.status == DocumentStatus.INDEXED.value:
            raise DuplicateDocumentError(
                f"You already uploaded this file as '{existing.filename}'.",
                details=f"existing document {existing.id}")
        logger.warning("Removing unfinished earlier upload %s", existing.id)
        delete_document(user_id, existing.id)

    document_id = repo.new_document_id()
    display_name = _display_name(filename)
    user_dir = _user_dir(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)
    # never the user's name
    stored_path = user_dir / f"{document_id}{validated.extension}"
    stored_path.write_bytes(data)
    vectors = get_vector_store()

    try:
        _report(progress, "Checking file content", 0.05)
        verify_file(stored_path)
        repo.create_document(user_id, document_id, display_name, validated.sha256,
                             validated.extension.lstrip("."), validated.size_bytes)

        repo.set_status(document_id, DocumentStatus.ANALYZING.value)
        _report(progress, "Analyzing document", 0.10)
        profile = analyze_document(stored_path)
        # show the user's file name, not the stored one
        profile.filename = display_name
        repo.save_analysis(document_id, profile_to_json(profile))

        repo.set_status(document_id, DocumentStatus.PROCESSING.value)

        def page_progress(page: int, total: int, message: str) -> None:
            _report(progress, message, 0.15 + 0.30 * page / max(total, 1))

        _report(progress, "Extracting content", 0.15)
        pre = preprocess_document(stored_path, profile, progress=page_progress)

        _report(progress, "Chunking", 0.47)
        chunked = chunk_document(document_id, display_name, pre)
        # SQLite first: the source of truth
        repo.save_chunks(chunked.chunks)
        summary = ", ".join(f"{name} x{n}" for name, n in
                            Counter(c.chunking_strategy for c in chunked.chunks).items())
        decision_log = pre.decision_log + chunked.decision_log
        repo.save_strategies(document_id, pre.strategy,
                             summary, "\n".join(decision_log))

        to_embed = [c for c in chunked.chunks if c.embed]
        total = len(to_embed)
        for start in range(0, total, EMBED_UPSERT_SIZE):
            batch = to_embed[start:start + EMBED_UPSERT_SIZE]
            vectors.add_chunks(
                user_id, batch, embed_texts([c.text for c in batch]))
            done = min(start + EMBED_UPSERT_SIZE, total)
            _report(
                progress, f"Embedding {done} of {total} chunks", 0.50 + 0.45 * done / total)

        repo.finish_document(document_id, len(chunked.chunks))
        _report(progress, "Done", 1.0)
    except AppError as exc:
        _fail(document_id, stored_path, exc)
        raise
    except Exception as exc:
        _fail(document_id, stored_path, exc)
        raise ProcessingError(details=f"{type(exc).__name__}: {exc}") from exc

    return IngestionResult(
        document_id=document_id, filename=display_name,
        chunk_count=len(chunked.chunks), embedded_count=total,
        preprocessing_strategy=pre.strategy, chunking_summary=summary,
        decision_log=decision_log, seconds=time.perf_counter() - started)


def delete_document(user_id: int, document_id: str) -> None:
    """Delete from SQLite (the truth), then the vectors, then the stored file."""
    repo.delete_document(
        user_id, document_id)           # checks ownership first
    try:
        get_vector_store().delete_document(document_id)
    except Exception:
        logger.error(
            "Vector delete failed for %s; run reconcile_index()", document_id)
    for stored in _user_dir(user_id).glob(f"{document_id}.*"):
        stored.unlink(missing_ok=True)
    logger.info("Deleted document %s", document_id)


def reconcile_index() -> Dict[str, int]:
    """Repair drift between SQLite and ChromaDB.

    - vectors that SQLite does not know about are removed
    - chunks that lost their vector are embedded again
    """
    store = get_vector_store()
    in_vectors = store.all_ids()
    orphans = list(in_vectors - repo.all_chunk_ids())
    if orphans:
        store.delete_ids(orphans)

    missing = sorted(repo.embeddable_chunk_ids() - in_vectors)
    repaired = 0
    for start in range(0, len(missing), EMBED_UPSERT_SIZE):
        by_user: Dict[int, list] = {}
        for owner, chunk in repo.chunks_for_embedding(missing[start:start + EMBED_UPSERT_SIZE]):
            by_user.setdefault(owner, []).append(chunk)
        for owner, chunks in by_user.items():
            store.add_chunks(owner, chunks, embed_texts(
                [c.text for c in chunks]))
            repaired += len(chunks)
    logger.info("Reconciled index: %d orphans removed, %d re-embedded",
                len(orphans), repaired)
    return {"orphans_removed": len(orphans), "missing_embedded": repaired}
