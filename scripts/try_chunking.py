"""Manual check of the chunking package.

Run from the project root:
    python -m scripts.try_chunking
"""
from collections import Counter

import config
from chunking.chunking_analyzer import get_token_counter
from chunking.chunking_router import chunk_document
from core.models import ContentBlock, ContentType, PreprocessingResult
from ingestion.document_analyzer import analyze_document
from preprocessing.preprocessing_router import preprocess_document

DOCS = config.BASE_DIR / "tests" / "sample_docs"
count = get_token_counter()
print("Exact tokenizer in use:", getattr(count, "exact", False))


def real(name):
    path = DOCS / name
    return chunk_document("doc", path.name, preprocess_document(path, analyze_document(path)))


def manual(blocks):
    return chunk_document("doc", "manual.txt", PreprocessingResult("manual", blocks))


def summary(label, result):
    embedded = [c for c in result.chunks if c.embed]
    strategies = dict(Counter(c.chunking_strategy for c in result.chunks))
    biggest = max((c.token_count for c in embedded), default=0)
    print(f"{label:26} chunks={len(result.chunks):3} embedded={len(embedded):3} "
          f"max_tokens={biggest:3} {strategies}")


print("\n--- Real documents ---")
results = {}
for name in ["text_policy.pdf", "table_loans.pdf", "scanned_notice.pdf", "mixed_report.pdf",
             "hr_handbook.docx", "handbook.md", "company_info.txt", "sales_data.csv",
             "financial_statement.xlsx", "employees.json"]:
    results[name] = real(name)
    summary(name, results[name])

print("\n--- Synthetic documents that need splitting ---")
sentence = "The committee reviews each application carefully before a decision is made. "

parent = manual([ContentBlock(text="\n\n".join(sentence * 6 for _ in range(10)),
                              content_type=ContentType.TEXT, section_heading="Review Process")])
summary("long section (heading)", parent)
parents = {c.chunk_id for c in parent.chunks if not c.embed}
children = [c for c in parent.chunks if c.embed]
print("  every child points to a real parent:",
      all(c.parent_id in parents for c in children))

flat = manual(
    [ContentBlock(text=sentence * 30, content_type=ContentType.TEXT)])
summary("long text (no heading)", flat)
print("  end of chunk 1  :", repr(flat.chunks[0].text[-60:]))
print("  start of chunk 2:", repr(flat.chunks[1].text[:60]))

rows = [[f"Emp{i:03d}", "Finance", "G3", "B2"] for i in range(60)]
big = manual([ContentBlock(text="", content_type=ContentType.TABLE, table_id="t1",
                           section_heading="Staff Directory",
                           extra={"header": ["Employee", "Department", "Grade", "Band"],
                                  "rows": rows})])
summary("large table (60 rows)", big)
print("  row ranges:", [c.row_range for c in big.chunks][:4], "...")
print("  header repeated in every chunk:",
      all("Employee | Department" in c.text for c in big.chunks))

print("\n--- Sample chunks ---")
c = results["text_policy.pdf"].chunks[0]
print("text_policy chunk 1 metadata:", c.to_metadata())
print("text:", repr(c.text[:110]))

row_chunk = results["sales_data.csv"].chunks[1]
print("\nsales_data first row chunk (row_range =", row_chunk.row_range, "):")
print(row_chunk.text)

print("\nmixed_report.pdf decisions:")
for line in results["mixed_report.pdf"].decision_log:
    print(" ", line)

print("\nLargest embedded chunk anywhere:",
      max(c.token_count for r in list(results.values()) + [parent, flat, big]
          for c in r.chunks if c.embed),
      "tokens (embedder limit is", config.EMBEDDER_MAX_TOKENS, ")")
