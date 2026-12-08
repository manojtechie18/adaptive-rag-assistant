"""Evaluate the whole system on a throwaway database and write docs/evaluation_report.md.

    python -m scripts.run_evaluation          (router, retrieval, floor, numbers)
    python -m scripts.run_evaluation --llm    (also end-to-end answers; needs Ollama)
"""
from storage.relational_db import init_db
from services.ingestion_service import ingest_file
from services.auth_service import register_user
from evaluation.rag_evaluation import run_evaluation
from evaluation import eval_data
import shutil
import sys

import config

ROOT = config.CACHE_DIR / "eval_run"
config.DB_PATH = ROOT / "application.db"
config.VECTOR_DIR = ROOT / "chroma"
config.UPLOAD_DIR = ROOT / "uploads"


WITH_LLM = "--llm" in sys.argv
shutil.rmtree(ROOT, ignore_errors=True)
ROOT.mkdir(parents=True)
init_db()
user = register_user("evaluator", "EvalPass123")

print("Ingesting the evaluation corpus...")
docs = config.BASE_DIR / "tests" / "sample_docs"
for name in eval_data.CORPUS:
    ingest_file(user.id, name, (docs / name).read_bytes())
ingest_file(user.id, "cafeteria_notes.txt",
            eval_data.CAFETERIA_TEXT.encode("utf-8"))

print("Evaluating...\n")
report = run_evaluation(user.id, WITH_LLM)
target = config.BASE_DIR / "docs" / "evaluation_report.md"
target.write_text(report, encoding="utf-8")
print(report)
print(f"\nSaved to {target}")
shutil.rmtree(ROOT, ignore_errors=True)
