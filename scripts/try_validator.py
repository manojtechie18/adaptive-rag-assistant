"""Manual check of ingestion/document_validator.py.

Run from the project root:
    python -m scripts.try_validator
"""
import config
from core.exceptions import AppError
from ingestion.document_validator import (
    sanitize_filename,
    validate_bytes,
    validate_path,
)

DOCS = config.BASE_DIR / "tests" / "sample_docs"

# 1. A good file.
ok = validate_path(DOCS / "text_policy.pdf")
print("1.", ok.safe_name, "|", ok.extension, "|", ok.size_bytes, "bytes |",
      "sha256", ok.sha256[:12])

# 2. Files that must be rejected.
for name in ("notes.exe", "empty.txt"):
    try:
        validate_path(DOCS / name)
    except AppError as err:
        print(f"2. {name}: {err.user_message}")

# 3. Too large (we lower the limit for this test only).
original_limit = config.MAX_UPLOAD_BYTES
config.MAX_UPLOAD_BYTES = 100
try:
    validate_bytes("big.txt", b"x" * 101)
except AppError as err:
    print("3.", err.user_message, "| details:", err.details)
config.MAX_UPLOAD_BYTES = original_limit

# 4. Filename sanitizing.
print("4. sanitized names:")
for raw in [
    "../../etc/passwd.txt",
    "C:\\Users\\x\\my report (final).pdf",
    "con.txt",
    "résumé.pdf",
    "a" * 300 + ".txt",
]:
    cleaned = sanitize_filename(raw)
    shown = raw if len(raw) < 40 else raw[:10] + "...(300 chars)"
    print(
        f"   {shown!r:42} -> {cleaned if len(cleaned) < 40 else str(len(cleaned)) + ' chars, ends ' + cleaned[-8:]!r}")

# 5. Same content gives the same fingerprint (this powers duplicate detection).
data = (DOCS / "text_policy.pdf").read_bytes()
print("5. bytes vs path give the same hash:",
      validate_bytes("copy.pdf", data).sha256 == ok.sha256)
print("   different file gives a different hash:",
      validate_path(DOCS / "table_loans.pdf").sha256 != ok.sha256)

# 6. The validator checks only the name: a fake PDF still passes here.
fake = validate_path(DOCS / "fake_report.pdf")
print("6. fake_report.pdf passes the validator:",
      fake.safe_name, "(content check is Step 4)")
