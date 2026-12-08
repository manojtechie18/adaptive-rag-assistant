"""Backup -> disaster -> restore round trip. Uses separate processes, like a real restore.

    python -m scripts.try_backup
"""
import config
import os
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE / "data" / "cache" / "backup_test"
stage = sys.argv[1] if len(sys.argv) > 1 else "main"

if stage == "main":
    shutil.rmtree(ROOT, ignore_errors=True)
    ROOT.mkdir(parents=True)
    env = {**os.environ, "RAG_DATA_DIR": str(ROOT)}

    def run(name: str) -> None:
        print(f"\n=== stage: {name} ===", flush=True)
        if subprocess.run([sys.executable, "-m", "scripts.try_backup", name],
                          cwd=BASE, env=env).returncode != 0:
            sys.exit(f"stage '{name}' failed")

    run("prepare")
    print("\n=== simulating a disaster: deleting database, vectors and uploads ===")
    for folder in ("database", "vector_store", "uploaded_documents"):
        shutil.rmtree(ROOT / folder, ignore_errors=True)
    print("database still exists:",
          (ROOT / "database" / "application.db").exists())
    run("restore")
    run("verify")
    shutil.rmtree(ROOT, ignore_errors=True)
    print("\nTest data removed.")
    sys.exit(0)


DOCS = BASE / "tests" / "sample_docs"

if stage == "prepare":
    config.ensure_directories()
    from services.auth_service import register_user
    from services.backup_service import create_backup
    from services.ingestion_service import ingest_file
    from storage import document_repository as repo
    from storage.relational_db import init_db
    from storage.vector_store import get_vector_store

    init_db()
    user = register_user("tester", "TestPass123")
    for name in ("text_policy.pdf", "sales_data.csv", "hr_handbook.docx"):
        ingest_file(user.id, name, (DOCS / name).read_bytes())
    print(f"documents={len(repo.list_documents(user.id))} chunks={len(repo.all_chunk_ids())} "
          f"vectors={get_vector_store().count()}")
    backup = create_backup()
    (config.DATA_DIR / "backup_name.txt").write_text(backup.name)
    print(
        f"backup created: {backup.name} ({backup.stat().st_size / 1024:.0f} KB)")

elif stage == "restore":
    from services.backup_service import restore_backup
    name = (config.DATA_DIR / "backup_name.txt").read_text().strip()
    print("restore:", restore_backup(config.BACKUP_DIR / name))
    from services.ingestion_service import reconcile_index
    print("reconcile:", reconcile_index())

elif stage == "verify":
    from retrieval.retrieval_router import retrieve
    from services.auth_service import login
    from storage import document_repository as repo
    from storage.vector_store import get_vector_store

    user = login("tester", "TestPass123")
    docs = repo.list_documents(user.id)
    vectors = get_vector_store().count()
    expected = len(repo.embeddable_chunk_ids())
    files = len([p for p in config.UPLOAD_DIR.rglob("*") if p.is_file()])
    _plan, ctx = retrieve(user.id, "How long is the probation period?")
    _plan2, ctx2 = retrieve(user.id, "Total revenue by region")
    checks = [
        ("login works with the restored password hash", True),
        ("3 documents restored", len(docs) == 3),
        ("3 original files restored", files == 3),
        (f"index rebuilt ({vectors} vectors, expected {expected})",
         vectors == expected > 0),
        ("search finds the probation policy",
         bool(ctx.items) and ctx.items[0].chunk.filename == "text_policy.pdf"),
        ("pandas answer works on the restored CSV",
         "revenue by region" in (ctx2.structured_result or "")),
    ]
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
