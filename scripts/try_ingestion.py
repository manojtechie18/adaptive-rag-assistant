"""End-to-end check of Phase 5 on a throwaway database and vector store.

Run from the project root:
    python -m scripts.try_ingestion            (ingest and search)
    python -m scripts.try_ingestion --check    (restart check, delete, repair drift)
"""
from storage.vector_store import get_vector_store
from storage.relational_db import init_db
from storage import document_repository as repo
from services.ingestion_service import delete_document, ingest_file, reconcile_index
from services.auth_service import login, register_user
from embeddings.embedding_service import embed_query
from core.models import Chunk, ContentType
from core.exceptions import AccessDeniedError, AppError
import shutil
import sys
import time

import psutil

import config

TEST_ROOT = config.CACHE_DIR / "phase5_test"
CHECK_MODE = "--check" in sys.argv

# Point the application at a throwaway location (the code reads config at call time).
config.DB_PATH = TEST_ROOT / "application.db"
config.VECTOR_DIR = TEST_ROOT / "chroma"
config.UPLOAD_DIR = TEST_ROOT / "uploads"


DOCS = config.BASE_DIR / "tests" / "sample_docs"
FILES = ["text_policy.pdf", "table_loans.pdf", "scanned_notice.pdf", "mixed_report.pdf",
         "hr_handbook.docx", "handbook.md", "company_info.txt", "sales_data.csv",
         "financial_statement.xlsx", "employees.json", "scanned_image.png",
         "fake_report.pdf", "notes.exe", "empty.txt"]


def ask(store, user_id, question, k=3):
    print(f"\nQ: {question}")
    for hit in store.search(embed_query(question), k=k, user_id=user_id):
        m = hit.metadata
        print(f"  {hit.score:.2f} | {m['filename']} page={m.get('page_number')} "
              f"{m['chunking_strategy']} | {hit.text[:55]!r}")


if not CHECK_MODE:
    shutil.rmtree(TEST_ROOT, ignore_errors=True)
    TEST_ROOT.mkdir(parents=True)
    init_db()
    user = register_user("tester", "TestPass123")
    other = register_user("other", "OtherPass123")
    store = get_vector_store()

    print(f"{'file':26} result")
    for name in FILES:
        data = (DOCS / name).read_bytes()
        try:
            r = ingest_file(user.id, name, data)
            print(f"{name:26} OK  chunks={r.chunk_count:3} embedded={r.embedded_count:3} "
                  f"{r.seconds:4.1f}s  {r.preprocessing_strategy} | {r.chunking_summary}")
        except AppError as err:
            print(f"{name:26} REJECTED: {err.user_message}")

    docs = repo.list_documents(user.id)
    print("\ndocuments:", len(docs), "| chunks in SQLite:", sum(d.chunk_count for d in docs),
          "| vectors in ChromaDB:", store.count())
    print("RAM of this process: %.2f GB" %
          (psutil.Process().memory_info().rss / 1024**3))

    ask(store, user.id, "How long is the probation period?")
    ask(store, user.id, "What interest rate applies to an income above 100000?")
    ask(store, user.id, "When will the head office be closed?")
    ask(store, user.id, "Which columns does the sales data have?")
    ask(store, user.id, "What is the daily expense limit for senior grade?")

    print("\n--- Duplicate, isolation ---")
    try:
        ingest_file(user.id, "text_policy.pdf",
                    (DOCS / "text_policy.pdf").read_bytes())
    except AppError as err:
        print("duplicate upload ->", err.user_message)
    vec = embed_query("How long is the probation period?")
    print("hits for another user:", len(
        store.search(vec, k=3, user_id=other.id)))
    try:
        repo.get_document(other.id, docs[0].id)
    except AccessDeniedError as err:
        print("other user opening my document ->", err.user_message)

    log = repo.get_document(user.id, next(
        d.id for d in docs if d.filename == "mixed_report.pdf"))
    print("\nStored decision log for mixed_report.pdf:\n" + (log.decision_log or ""))
    print("\nNow run:  python -m scripts.try_ingestion --check")

else:
    init_db()
    user = login("tester", "TestPass123")
    store = get_vector_store()
    docs = repo.list_documents(user.id)
    print("after restart: documents =", len(docs), "| chunks in SQLite =",
          len(repo.all_chunk_ids()), "| vectors =", store.count())

    target = next(d for d in docs if d.filename == "text_policy.pdf")
    before = store.count()
    delete_document(user.id, target.id)
    left = sum(1 for cid in repo.all_chunk_ids() if cid.startswith(target.id))
    print(f"deleted text_policy.pdf: vectors {before} -> {store.count()}, "
          f"its chunks left in SQLite = {left}")

    print("\nSimulating drift...")
    first_id = sorted(store.all_ids())[0]
    store.delete_ids([first_id])
    ghost = Chunk(chunk_id="ghost_chunk", document_id="ghost", filename="ghost.txt",
                  text="ghost", content_type=ContentType.TEXT,
                  chunking_strategy="manual", token_count=1)
    store.add_chunks(user.id, [ghost], [embed_query("ghost")])
    print("vectors:", store.count(), "| expected:",
          len(repo.embeddable_chunk_ids()))
    print("reconcile ->", reconcile_index())
    print("vectors:", store.count(), "| expected:",
          len(repo.embeddable_chunk_ids()))

    shutil.rmtree(TEST_ROOT, ignore_errors=True)
    print("\nTest data removed.")
