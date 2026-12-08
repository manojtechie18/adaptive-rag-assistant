"""Measure performance on this laptop and write docs/performance_report.md.

    python -m scripts.measure_performance      (Ollama must be running)
"""
from storage.relational_db import init_db
from storage import chat_repository as chats
from services.ingestion_service import ingest_file
from services.chat_service import ask
from services.auth_service import register_user
from retrieval.retrieval_router import retrieve
from generation.llm_service import unload_llm
from embeddings.embedding_service import embed_texts, get_model, unload_model
import datetime
import shutil
import statistics
import time

import psutil
import pymupdf

import config

ROOT = config.CACHE_DIR / "perf_run"
config.DB_PATH = ROOT / "application.db"
config.VECTOR_DIR = ROOT / "chroma"
config.UPLOAD_DIR = ROOT / "uploads"


GB = 1024 ** 3
process = psutil.Process()
DOCS = config.BASE_DIR / "tests" / "sample_docs"


def free_gb():
    return psutil.virtual_memory().available / GB


def llm_gb():
    return sum(p.info["memory_info"].rss for p in psutil.process_iter(["name", "memory_info"])
               if p.info["memory_info"] and any(s in (p.info["name"] or "").lower()
                                                for s in ("llama", "ollama"))) / GB


def folder_mb(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024 ** 2


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" +
             "|".join("---" for _ in headers) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p))]


shutil.rmtree(ROOT, ignore_errors=True)
ROOT.mkdir(parents=True)
init_db()
user = register_user("perf", "PerfPass123")
report = [f"# Performance report ({datetime.date.today().isoformat()})", "",
          f"Hardware: {psutil.cpu_count(logical=True)} logical CPUs, "
          f"{psutil.virtual_memory().total / GB:.1f} GB RAM, no GPU. "
          f"Free RAM at start: {free_gb():.1f} GB. LLM: {config.LLM_MODEL} (num_ctx {config.LLM_NUM_CTX}).", ""]

# 1. embedding model
unload_model()
start = time.perf_counter()
get_model()
report += ["## 1. Embedding model", "",
           f"Load time: {time.perf_counter() - start:.1f} s. "
           f"Python process memory after loading: {process.memory_info().rss / GB:.2f} GB.", ""]
texts = ["The review committee reads every application and checks the supporting documents "
         "carefully before it records a decision. " * 8 + f" {i}" for i in range(48)]
rows = []
for batch_size in (8, 16, 32):
    start = time.perf_counter()
    embed_texts(texts, batch_size=batch_size)
    seconds = time.perf_counter() - start
    rows.append([batch_size, f"{seconds:.2f}", f"{len(texts) / seconds:.1f}"])
report += ["Embedding 48 chunks of about 170 tokens:", "",
           table(["Batch size", "Seconds", "Chunks per second"], rows), ""]

# 2. ingestion
rows = []
for name in ["text_policy.pdf", "table_loans.pdf", "scanned_notice.pdf", "mixed_report.pdf",
             "hr_handbook.docx", "sales_data.csv", "financial_statement.xlsx", "employees.json"]:
    data = (DOCS / name).read_bytes()
    start = time.perf_counter()
    result = ingest_file(user.id, name, data)
    rows.append([name, f"{len(data) / 1024:.0f} KB", result.chunk_count,
                 f"{time.perf_counter() - start:.1f}"])
big = pymupdf.open()
sentence = ("The review committee reads every application and checks the supporting "
            "documents carefully before it records a decision. ")
for number in range(1, 31):
    page = big.new_page()
    page.insert_text(
        (72, 80), f"{number}. Section {number}", fontsize=18, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(72, 100, 523, 780),
                        sentence * 14, fontsize=11, fontname="helv")
big_bytes = big.tobytes()
big.close()
start = time.perf_counter()
result = ingest_file(user.id, "big_policy.pdf", big_bytes)
big_seconds = time.perf_counter() - start
rows.append(["big_policy.pdf (30 pages)", f"{len(big_bytes) / 1024:.0f} KB",
             result.chunk_count, f"{big_seconds:.1f}"])
report += ["## 2. Ingestion (embedding model already loaded)", "",
           table(["File", "Size", "Chunks", "Seconds"], rows), "",
           f"The 30-page PDF took {big_seconds / 30:.1f} s per page. At that rate a 1,000-page "
           f"document would take about {big_seconds / 30 * 1000 / 60:.0f} minutes, so the prototype "
           "suits tens to low hundreds of pages, not gigabytes.", ""]

# 3. retrieval
questions = ["How long is the probation period?", "When will the head office be closed?",
             "What is the daily expense limit for senior grade?", "What was the total revenue in 2024?",
             "Total revenue by region", "Which columns does the sales data have?",
             "Explain the leave policy and the working hours", "What is the capital of France?"]
times = []
for _ in range(3):
    for question in questions:
        start = time.perf_counter()
        retrieve(user.id, question)
        times.append((time.perf_counter() - start) * 1000)
report += ["## 3. Retrieval (no LLM)", "",
           f"{len(times)} searches: median {statistics.median(times):.0f} ms, "
           f"95th percentile {percentile(times, 0.95):.0f} ms, slowest {max(times):.0f} ms.", ""]

# 4. LLM answers
unload_llm()
time.sleep(1)
session = chats.create_session(user.id)
rows = []
for label, question in [("cold (model loads)", "How long is the probation period?"),
                        ("warm", "When will the head office be closed?"),
                        ("warm", "What is the daily expense limit for senior grade?")]:
    free_before = free_gb()
    start = time.perf_counter()
    prepared, _answer = ask(user.id, session, question)
    total = time.perf_counter() - start
    rows.append([label, f"{prepared.timings.get('retrieval_s', 0):.2f}",
                 f"{prepared.timings.get('first_token_s', 0):.1f}", f"{total:.1f}",
                 f"{prepared.stats.get('prompt_tokens', 0):.0f}",
                 f"{prepared.stats.get('tokens_per_s', 0):.1f}", f"{free_before:.1f}"])
report += ["## 4. Question answering (retrieval + LLM)", "",
           table(["Run", "Retrieval s", "First token s", "Total s", "Prompt tokens",
                  "Tokens/s", "Free RAM before (GB)"], rows), "",
           f"Language model memory while loaded: {llm_gb():.2f} GB.", ""]

# 5. memory and storage
peak = getattr(process.memory_info(), "peak_wset", process.memory_info().rss)
report += ["## 5. Memory and storage", "",
           f"- Python process now: {process.memory_info().rss / GB:.2f} GB (peak {peak / GB:.2f} GB)",
           f"- Language model (Ollama): {llm_gb():.2f} GB",
           f"- Free system RAM now: {free_gb():.2f} GB",
           f"- Database {folder_mb(ROOT / 'application.db'):.2f} MB, "
           f"vector index {folder_mb(config.VECTOR_DIR):.2f} MB, "
           f"originals {folder_mb(config.UPLOAD_DIR):.2f} MB", ""]

target = config.BASE_DIR / "docs" / "performance_report.md"
target.write_text("\n".join(report), encoding="utf-8")
print("\n".join(report))
print(f"\nSaved to {target}")
shutil.rmtree(ROOT, ignore_errors=True)
