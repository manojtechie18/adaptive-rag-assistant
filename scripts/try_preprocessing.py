"""Manual check of the preprocessing package.

Run from the project root:
    python -m scripts.try_preprocessing
"""
import time

import config
from ingestion.document_analyzer import analyze_document
from preprocessing.preprocessing_router import preprocess_document

DOCS = config.BASE_DIR / "tests" / "sample_docs"
FILES = [
    "text_policy.pdf", "table_loans.pdf", "scanned_notice.pdf", "mixed_report.pdf",
    "hr_handbook.docx", "handbook.md", "company_info.txt",
    "sales_data.csv", "financial_statement.xlsx", "employees.json", "scanned_image.png",
]

for name in FILES:
    path = DOCS / name
    start = time.perf_counter()
    result = preprocess_document(path, analyze_document(path))
    seconds = time.perf_counter() - start
    print(
        f"\n=== {name} | strategy={result.strategy} | blocks={len(result.blocks)} | {seconds:.1f}s")
    for line in result.decision_log:
        print("  log:", line)
    for b in result.blocks:
        preview = b.text.replace("\n", " / ")[:70]
        print(f"  [{b.content_type.value:12}] page={b.page_number} "
              f"heading={b.section_heading!r} table={b.table_id} "
              f"conf={b.confidence:.2f} | {preview}")

loans = preprocess_document(
    DOCS / "table_loans.pdf", analyze_document(DOCS / "table_loans.pdf"))
table = next(b for b in loans.blocks if b.table_id)
print("\nTable structure kept:", table.extra["header"], "|", len(
    table.extra["rows"]), "rows")

sales = preprocess_document(DOCS / "sales_data.csv",
                            analyze_document(DOCS / "sales_data.csv"))
print("\nSchema block for sales_data.csv:\n" + sales.blocks[0].text)
