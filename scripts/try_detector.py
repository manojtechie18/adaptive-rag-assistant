"""Manual check of ingestion/document_detector.py.

Run from the project root:
    python -m scripts.try_detector
"""
import shutil

import config
from core.exceptions import AppError
from ingestion.document_detector import detect_file_type, verify_file

DOCS = config.BASE_DIR / "tests" / "sample_docs"

print(f"{'file':26} {'claimed':9} {'detected':9} ok?")
print("-" * 60)
for path in sorted(DOCS.iterdir()):
    result = detect_file_type(path)
    flag = "OK" if result.matches else "MISMATCH"
    print(f"{path.name:26} {result.claimed_type.value:9} "
          f"{result.detected_type.value:9} {flag}")

print("\nReasons for the interesting cases:")
for name in ("fake_report.pdf", "notes.exe", "empty.txt", "handbook.md", "sales_data.csv"):
    print(f"  {name}: {detect_file_type(DOCS / name).reason}")

# A real DOCX renamed to .xlsx must be caught.
wrong = config.CACHE_DIR / "wrong.xlsx"
shutil.copy(DOCS / "hr_handbook.docx", wrong)
print("\nDOCX renamed to .xlsx:", detect_file_type(wrong).reason)
wrong.unlink()

# verify_file raises a friendly error for a mismatch.
try:
    verify_file(DOCS / "fake_report.pdf")
except AppError as err:
    print("\nverify_file ->", err.user_message)
    print("details      ->", err.details)
