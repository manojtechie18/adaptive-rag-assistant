"""System status and memory controls for the UI."""
from pathlib import Path
from typing import Any, Dict

import psutil

import config
from embeddings.embedding_service import is_loaded, unload_model
from generation.llm_service import check_status, unload_llm
from services.ingestion_service import reconcile_index
from storage.vector_store import get_vector_store


def _size_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1024 ** 2
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024 ** 2
    return 0.0


def get_status() -> Dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "llm": check_status(),
        "llm_model": config.LLM_MODEL,
        "num_ctx": config.LLM_NUM_CTX,
        "embedding_model": config.EMBEDDING_MODEL,
        "embedder_loaded": is_loaded(),
        "ram_total_gb": memory.total / 1024 ** 3,
        "ram_available_gb": memory.available / 1024 ** 3,
        "ram_percent": memory.percent,
        "db_mb": _size_mb(config.DB_PATH),
        "vector_mb": _size_mb(config.VECTOR_DIR),
        "vector_count": get_vector_store().count(),
    }


def free_llm() -> None:
    unload_llm()


def free_embedder() -> None:
    unload_model()


def repair_index() -> Dict[str, int]:
    return reconcile_index()


def make_backup() -> str:
    from services.backup_service import create_backup
    return create_backup().name
