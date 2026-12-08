"""End-to-end check of Phase 6 retrieval on a throwaway database.

Run from the project root:
    python -m scripts.try_retrieval
"""
from storage.relational_db import init_db
from services.ingestion_service import ingest_file
from services.auth_service import register_user
from retrieval.retrieval_router import retrieve
from chunking.chunking_analyzer import get_token_counter
import shutil

import pandas as pd

import config

TEST_ROOT = config.CACHE_DIR / "phase6_test"
config.DB_PATH = TEST_ROOT / "application.db"
config.VECTOR_DIR = TEST_ROOT / "chroma"
config.UPLOAD_DIR = TEST_ROOT / "uploads"


DOCS = config.BASE_DIR / "tests" / "sample_docs"
shutil.rmtree(TEST_ROOT, ignore_errors=True)
TEST_ROOT.mkdir(parents=True)
init_db()
user = register_user("tester", "TestPass123")

print("Ingesting sample documents...")
for name in ["text_policy.pdf", "table_loans.pdf", "scanned_notice.pdf", "mixed_report.pdf",
             "hr_handbook.docx", "handbook.md", "company_info.txt", "sales_data.csv",
             "financial_statement.xlsx", "employees.json", "scanned_image.png"]:
    ingest_file(user.id, name, (DOCS / name).read_bytes())

paragraphs = [f"Step {i}: the review committee reads every application and checks the "
              "supporting documents carefully before it records a decision. " * 4
              for i in range(1, 13)]
ingest_file(user.id, "long_policy.md",
            ("# Review Process\n\n" + "\n\n".join(paragraphs)).encode("utf-8"))

results = {}


def show(question):
    plan, ctx = retrieve(user.id, question)
    results[question] = ctx
    print(f"\nQ: {question}")
    print(
        f"   type={plan.query_type.value}  strategy={plan.strategy.value}  k={plan.top_k}")
    print(f"   why: {plan.reason}")
    if ctx.structured_result:
        for line in ctx.structured_result.splitlines():
            print("   |", line)
    elif not ctx.items:
        print("   -> nothing relevant found")
    else:
        for item in ctx.items[:3]:
            c = item.chunk
            print(f"   {item.score:.3f} {item.method:16} {c.filename} p={c.page_number} "
                  f"| {c.text[:50]!r}")


QUESTIONS = [
    "What is artificial intelligence?",
    "How long is the probation period?",
    "What interest rate applies to an income above 100000?",
    "When will the head office be closed?",
    "What is the daily expense limit for senior grade?",
    "Which columns does the sales data have?",
    "What was the total revenue in 2024?",
    "Compare the revenue of 2023 and 2024",
    "Total revenue by region",
    "Average units per product",
    "How many rows are in the sales data?",
    "Highest revenue in the North region",
    "How many employees are in the Finance department?",
    "Explain the loan eligibility requirements and repayment conditions",
    "What is the capital of France?",
]
for question in QUESTIONS:
    show(question)

# Independent check: compute the same numbers directly with pandas.
sales = pd.read_csv(DOCS / "sales_data.csv")
sales["date"] = pd.to_datetime(sales["date"])


def fmt(x):
    return f"{int(round(x)):,}" if abs(x - round(x)) < 1e-9 else f"{x:,.2f}"


def text_of(question):
    return results[question].structured_result or ""


checks = {
    "total revenue 2024 (sales_data)": fmt(sales[sales.date.dt.year == 2024]["revenue"].sum())
    in text_of("What was the total revenue in 2024?"),
    "total revenue 2024 (Income sheet)": "1,710,000" in text_of("What was the total revenue in 2024?"),
    "compare 2023 vs 2024": "+260,000" in text_of("Compare the revenue of 2023 and 2024")
    and "+17.9%" in text_of("Compare the revenue of 2023 and 2024"),
    "revenue by region": all(f"{r}: {fmt(v)}" in text_of("Total revenue by region")
                             for r, v in sales.groupby("region")["revenue"].sum().items()),
    "average units per product": all(f"{p}: {fmt(v)}" in text_of("Average units per product")
                                     for p, v in sales.groupby("product")["units"].mean().items()),
    "row count": "200" in text_of("How many rows are in the sales data?"),
    "highest North revenue": fmt(sales[sales.region == "North"]["revenue"].max())
    in text_of("Highest revenue in the North region"),
    "finance employees": ": 1" in text_of("How many employees are in the Finance department?"),
}
print("\n--- Independent pandas verification ---")
for name, ok in checks.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")

# Parent-child expansion.
count = get_token_counter()
plan, ctx = retrieve(
    user.id, "How does the review committee check each application?")
top = ctx.items[0]
print("\n--- Parent expansion ---")
print("method:", top.method, "| chunk:", top.chunk.chunking_strategy,
      "| tokens:", count(top.chunk.text))

shutil.rmtree(TEST_ROOT, ignore_errors=True)
print("\nTest data removed.")
