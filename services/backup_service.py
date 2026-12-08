"""Backup and restore.

A backup holds a consistent SQLite snapshot plus the original uploaded files.
The vector index is NOT included: it is derived data, rebuilt from the chunk
text in SQLite after a restore.
"""
import datetime
import json
import shutil
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Union

import config
from core.exceptions import ProcessingError, ValidationError
from core.logging_setup import get_logger

logger = get_logger(__name__)
KEEP_BACKUPS = 5


def _integrity_ok(db_file: Path) -> bool:
    with closing(sqlite3.connect(db_file)) as conn:
        return conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def list_backups() -> List[Path]:
    return sorted(config.BACKUP_DIR.glob("backup_*.zip"), reverse=True)


def create_backup() -> Path:
    """Safe to run while the app is running (SQLite's online backup API)."""
    config.BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    target = config.BACKUP_DIR / f"backup_{stamp}.zip"
    snapshot = config.BACKUP_DIR / f"snapshot_{stamp}.tmp"
    try:
        with closing(sqlite3.connect(config.DB_PATH)) as source, \
                closing(sqlite3.connect(snapshot)) as dest:
            source.backup(dest)
        if not _integrity_ok(snapshot):
            raise ProcessingError("The database failed its integrity check, so no backup was made.",
                                  details=f"snapshot {snapshot.name}")
        files = ([p for p in config.UPLOAD_DIR.rglob("*") if p.is_file()]
                 if config.UPLOAD_DIR.exists() else [])
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(snapshot, "application.db")
            for path in files:
                archive.write(path, "uploads/" +
                              path.relative_to(config.UPLOAD_DIR).as_posix())
            archive.writestr("manifest.json", json.dumps({
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "uploaded_files": len(files),
                "database_bytes": snapshot.stat().st_size,
            }))
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        snapshot.unlink(missing_ok=True)
    for old in list_backups()[KEEP_BACKUPS:]:
        old.unlink(missing_ok=True)
    logger.info("Backup created: %s", target.name)
    return target


def _check_members(archive: zipfile.ZipFile) -> None:
    """Refuse archives that could write outside the data folder (zip-slip)."""
    for name in archive.namelist():
        parts = PurePosixPath(name).parts
        if name.startswith(("/", "\\")) or ".." in parts or ":" in name:
            raise ValidationError("This backup contains unsafe file paths and was not restored.",
                                  details=name)
        if name not in ("application.db", "manifest.json") and parts[0] != "uploads":
            raise ValidationError("This backup contains unexpected content and was not restored.",
                                  details=name)
    if "application.db" not in archive.namelist():
        raise ValidationError(
            "This backup has no database and cannot be restored.")


def restore_backup(backup_path: Union[str, Path]) -> Dict[str, Any]:
    """Replace the database and uploads from a backup. STOP the app first.

    The vector index is deleted here and rebuilt by reconcile_index().
    """
    backup_path = Path(backup_path)
    if not backup_path.exists() or not zipfile.is_zipfile(backup_path):
        raise ValidationError(
            "This is not a valid backup file.", details=str(backup_path))
    config.ensure_directories()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    staging = config.BACKUP_DIR / f"restore_{stamp}.tmp"

    with zipfile.ZipFile(backup_path) as archive:
        _check_members(archive)
        with archive.open("application.db") as src, staging.open("wb") as out:
            shutil.copyfileobj(src, out)
        if not _integrity_ok(staging):
            staging.unlink(missing_ok=True)
            raise ProcessingError(
                "The backup's database is damaged. Nothing was changed.")

        if config.DB_PATH.exists():                        # safety copy of what we replace
            shutil.copy2(config.DB_PATH, config.BACKUP_DIR /
                         f"before_restore_{stamp}.db")
        for suffix in ("", "-wal", "-shm"):
            Path(str(config.DB_PATH) + suffix).unlink(missing_ok=True)
        shutil.move(str(staging), str(config.DB_PATH))

        if config.UPLOAD_DIR.exists():
            shutil.rmtree(config.UPLOAD_DIR)
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        restored = 0
        for name in archive.namelist():
            if name.startswith("uploads/") and not name.endswith("/"):
                dest = config.UPLOAD_DIR / \
                    PurePosixPath(name).relative_to("uploads")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
                restored += 1

    if config.VECTOR_DIR.exists():
        shutil.rmtree(config.VECTOR_DIR)
    config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Restored %s (%d uploaded files)", backup_path.name, restored)
    return {"files_restored": restored}
