"""Check that every document library imports and report its version.

Run from the project root:
    python -m scripts.check_doc_libs
"""
import pytesseract
import pypdf
import PIL
import pandas
import openpyxl
import langdetect
import fitz            # PyMuPDF (its import name is fitz)
import docx            # python-docx
from importlib.metadata import PackageNotFoundError, version

PACKAGES = [
    "pymupdf", "pypdf", "python-docx", "pandas",
    "openpyxl", "pytesseract", "pillow", "langdetect",
]

for name in PACKAGES:
    try:
        print(f"{name:14s} {version(name)}")
    except PackageNotFoundError:
        print(f"{name:14s} MISSING")

# Check the imports the project will actually use.

print("\nAll imports OK")

# Check that Python can talk to the Tesseract program.
try:
    print("Tesseract program:", pytesseract.get_tesseract_version())
except Exception as exc:
    print("Tesseract NOT reachable:", exc)
