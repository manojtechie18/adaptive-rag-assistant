"""Quick manual check of core/models.py.

Run from the project root:
    python -m scripts.try_models
"""
from core.models import Chunk, ContentType, DocumentProfile, FileType, PageProfile

# 1. A chunk converts to flat metadata: enum -> text, None values dropped.
chunk = Chunk(
    chunk_id="doc1_p5_c0",
    document_id="doc1",
    filename="loan_policy.pdf",
    text="Income | Min Score | Max Amount",
    content_type=ContentType.TABLE,
    chunking_strategy="table_aware",
    token_count=120,
    page_number=5,
)
print("1.", chunk.to_metadata())

# 2. Computed properties on a profile with one scanned page.
profile = DocumentProfile(
    filename="report.pdf",
    file_type=FileType.PDF,
    size_bytes=250_000,
    page_count=2,
    pages=[
        PageProfile(page_number=1, char_count=2300),
        PageProfile(page_number=2, char_count=0,
                    image_count=1, is_scanned=True),
    ],
)
print("2. scanned pages:", profile.scanned_page_count,
      "| ratio:", profile.scanned_ratio)

# 3. Each object gets its own dictionary (default_factory works).
p1 = DocumentProfile(filename="a.pdf", file_type=FileType.PDF, size_bytes=1)
p2 = DocumentProfile(filename="b.pdf", file_type=FileType.PDF, size_bytes=1)
p1.metadata["author"] = "Manoj"
print("3.", p1.metadata, "|", p2.metadata)

# 4. Enums: look up by value, read the name.
print("4.", FileType("csv").name, FileType.PDF.value)
