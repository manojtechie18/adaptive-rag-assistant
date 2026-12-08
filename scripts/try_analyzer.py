"""Manual check of ingestion/document_analyzer.py.

Run from the project root:
    python -m scripts.try_analyzer
"""
import config
from core.exceptions import AppError
from ingestion.document_analyzer import analyze_document, profile_to_json

DOCS = config.BASE_DIR / "tests" / "sample_docs"

print(f"{'file':26} {'type':6} {'pages':>5} {'scan':>4} {'tbl':>3} "
      f"{'head':>5} {'lang':>5} {'rows':>5}  columns")
print("-" * 96)
for path in sorted(DOCS.iterdir()):
    try:
        p = analyze_document(path)
    except AppError as err:
        print(f"{path.name:26} REJECTED: {err.user_message}")
        continue
    cols = ", ".join(p.column_names[:5])
    print(f"{p.filename:26} {p.file_type.value:6} {p.page_count:>5} "
          f"{p.scanned_page_count:>4} {p.table_count:>3} {str(p.has_headings):>5} "
          f"{str(p.language):>5} {str(p.row_count):>5}  {cols}")

mixed = analyze_document(DOCS / "mixed_report.pdf")
print("\nmixed_report.pdf per page:")
for pg in mixed.pages:
    print(f"  page {pg.page_number}: chars={pg.char_count} images={pg.image_count} "
          f"tables={pg.table_count} scanned={pg.is_scanned}")
print("scanned ratio:", round(mixed.scanned_ratio, 2))

csv_profile = analyze_document(DOCS / "sales_data.csv")
print("\nsales_data.csv columns:")
for col in csv_profile.metadata["columns"]:
    print(" ", col)
print("numeric:", csv_profile.metadata["numeric_columns"])

print("\nprofile JSON length:", len(profile_to_json(mixed)), "characters")
