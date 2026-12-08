"""Document operations for the UI. The UI never touches storage directly."""
import json
from typing import Any, Callable, Dict, List, Optional

from core.models import Chunk
from services import ingestion_service
from services.ingestion_service import IngestionResult
from storage import document_repository as repo
from storage.document_repository import DocumentRecord


def upload(user_id: int, filename: str, data: bytes,
           progress: Optional[Callable[[str, float], None]] = None) -> IngestionResult:
    return ingestion_service.ingest_file(user_id, filename, data, progress)


def list_documents(user_id: int) -> List[DocumentRecord]:
    return repo.list_documents(user_id)


def get_chunks(user_id: int, document_id: str) -> List[Chunk]:
    return repo.get_chunks(user_id, document_id)


def delete(user_id: int, document_id: str) -> None:
    ingestion_service.delete_document(user_id, document_id)


def profile_summary(document: DocumentRecord) -> Dict[str, Any]:
    """Readable facts from the stored DocumentProfile."""
    if not document.profile_json:
        return {}
    p = json.loads(document.profile_json)
    summary: Dict[str, Any] = {
        "File type": p.get("file_type"),
        "Size (KB)": round(p.get("size_bytes", 0) / 1024, 1),
        "Pages / sheets": p.get("page_count"),
        "Scanned pages": sum(1 for pg in p.get("pages", []) if pg.get("is_scanned")),
        "Tables": p.get("table_count"),
        "Has headings": p.get("has_headings"),
        "Language": p.get("language") or "n/a",
    }
    if p.get("row_count") is not None:
        summary["Rows"] = p["row_count"]
        summary["Columns"] = ", ".join(p.get("column_names", []))
    return summary
