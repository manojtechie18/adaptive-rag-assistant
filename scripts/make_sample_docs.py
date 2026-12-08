"""Create sample documents for testing Phase 2 onward.

Run from the project root:
    python -m scripts.make_sample_docs
"""
import io
import json
import random

import pandas as pd
import pymupdf
from docx import Document
from PIL import Image, ImageDraw, ImageFont

import config

OUT = config.BASE_DIR / "tests" / "sample_docs"
OUT.mkdir(parents=True, exist_ok=True)

POLICY_SECTIONS = [
    ("1. Annual Leave",
     "Full-time employees receive twenty days of paid annual leave per calendar "
     "year. Leave must be requested at least two weeks in advance through the HR "
     "portal. Unused leave of up to five days may be carried over to the next year."),
    ("2. Probation Period",
     "All new employees serve a probation period of six months. During probation "
     "either party may end the employment with seven days written notice. "
     "Performance is reviewed at the end of the third and sixth month."),
    ("3. Working Hours",
     "Standard working hours are nine to six, Monday to Friday, with a one hour "
     "lunch break. Overtime must be approved by a manager in advance and is "
     "compensated at one and a half times the normal hourly rate."),
]

LOAN_HEADER = ["Income Band", "Min Score", "Max Amount", "Interest Rate"]
LOAN_ROWS = [
    ["Below 30000", 650, 100000, "11.5%"],
    ["30000-60000", 680, 250000, "10.2%"],
    ["60000-100000", 700, 500000, "9.4%"],
    ["Above 100000", 720, 1000000, "8.9%"],
]

SCAN_LINES = [
    "OFFICE NOTICE",
    "",
    "The head office will be closed on 25 December.",
    "All staff must submit leave forms before 15 December.",
    "Contact the HR desk for questions.",
]


# ---------------------------------------------------------------- helpers
def add_text_page(doc, heading, body):
    """One page with a large bold heading and a body paragraph."""
    page = doc.new_page()
    page.insert_text((72, 90), heading, fontsize=20, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(72, 110, 523, 400), body,
                        fontsize=11, fontname="helv")


def add_table_page(doc, heading, header, rows):
    """One page with a heading and a ruled table (lines make it detectable)."""
    page = doc.new_page()
    page.insert_text((72, 90), heading, fontsize=20, fontname="hebo")
    col_w, row_h, x0, y0 = 110, 26, 72, 120
    for r, row in enumerate([header] + rows):
        for c, value in enumerate(row):
            cell = pymupdf.Rect(x0 + c * col_w, y0 + r * row_h,
                                x0 + (c + 1) * col_w, y0 + (r + 1) * row_h)
            page.draw_rect(cell, color=(0, 0, 0), width=0.8)
            page.insert_text((cell.x0 + 6, cell.y0 + 17), str(value), fontsize=10,
                             fontname="hebo" if r == 0 else "helv")


def make_scan_png(lines):
    """Draw text onto a white image, like a scanner would produce."""
    img = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        font = ImageFont.load_default(size=40)
    y = 150
    for line in lines:
        draw.text((100, y), line, fill="black", font=font)
        y += 70
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def add_scanned_page(doc, png_bytes):
    """A page that holds only a picture: no text layer at all."""
    page = doc.new_page()
    page.insert_image(page.rect, stream=png_bytes)


def save(doc, name):
    doc.save(OUT / name)
    doc.close()


# ------------------------------------------------------------------- PDFs
doc = pymupdf.open()
for heading, body in POLICY_SECTIONS:
    add_text_page(doc, heading, body)
save(doc, "text_policy.pdf")

doc = pymupdf.open()
add_table_page(doc, "Loan Eligibility Criteria", LOAN_HEADER, LOAN_ROWS)
save(doc, "table_loans.pdf")

scan_png = make_scan_png(SCAN_LINES)
doc = pymupdf.open()
add_scanned_page(doc, scan_png)
save(doc, "scanned_notice.pdf")

(OUT / "scanned_image.png").write_bytes(scan_png)

doc = pymupdf.open()
add_text_page(doc, *POLICY_SECTIONS[0])
add_table_page(doc, "Loan Eligibility Criteria", LOAN_HEADER, LOAN_ROWS)
add_scanned_page(doc, scan_png)
save(doc, "mixed_report.pdf")

# ------------------------------------------------------------- CSV and XLSX
random.seed(42)
products = {"Laptop": 55000, "Phone": 24000, "Tablet": 18000, "Monitor": 12000}
regions = ["North", "South", "East", "West"]
dates = pd.date_range("2024-01-01", periods=200, freq="D")
rows = []
for date in dates:
    product = random.choice(list(products))
    units = random.randint(1, 50)
    rows.append({
        "date": date.strftime("%Y-%m-%d"),
        "region": random.choice(regions),
        "product": product,
        "units": units,
        "revenue": units * products[product],
    })
sales = pd.DataFrame(rows)
for missing_row in (5, 17, 42):
    sales.loc[missing_row, "revenue"] = None
sales.to_csv(OUT / "sales_data.csv", index=False)

income = pd.DataFrame({
    "Year": [2022, 2023, 2024],
    "Revenue": [1200000, 1450000, 1710000],
    "Expenses": [980000, 1100000, 1290000],
})
income["Net Profit"] = income["Revenue"] - income["Expenses"]
balance = pd.DataFrame({
    "Year": [2022, 2023, 2024],
    "Total Assets": [2500000, 2900000, 3400000],
    "Total Liabilities": [1100000, 1200000, 1350000],
})
with pd.ExcelWriter(OUT / "financial_statement.xlsx") as writer:
    income.to_excel(writer, sheet_name="Income", index=False)
    balance.to_excel(writer, sheet_name="Balance Sheet", index=False)

# --------------------------------------------------------------------- DOCX
word = Document()
word.add_heading("Employee Handbook", level=1)
word.add_heading("Code of Conduct", level=2)
word.add_paragraph("All employees must treat colleagues with respect and follow "
                   "company policies at all times.")
word.add_heading("Expense Claims", level=2)
word.add_paragraph("Expense claims must be submitted within thirty days with "
                   "original receipts attached.")
table = word.add_table(rows=3, cols=3)
table.style = "Table Grid"
for r, row in enumerate([["Grade", "Daily Limit", "Hotel Limit"],
                         ["Junior", 1500, 4000],
                         ["Senior", 2500, 7000]]):
    for c, value in enumerate(row):
        table.cell(r, c).text = str(value)
word.save(OUT / "hr_handbook.docx")

# ------------------------------------------------- MD, TXT, JSON, test cases
(OUT / "handbook.md").write_text(
    "# Company Handbook\n\n## Remote Work\nEmployees may work remotely two days "
    "per week.\n\n## Equipment\nLaptops are replaced every three years.\n",
    encoding="utf-8")
(OUT / "company_info.txt").write_text(
    "Acme Industries was founded in 1998. It employs about 450 people across "
    "three offices. The head office is located in Chennai.\n", encoding="utf-8")
(OUT / "employees.json").write_text(json.dumps([
    {"id": 1, "name": "Asha", "department": "Finance", "salary_band": "B2"},
    {"id": 2, "name": "Ravi", "department": "IT", "salary_band": "B3"},
    {"id": 3, "name": "Meena", "department": "HR", "salary_band": "B2"},
], indent=2), encoding="utf-8")

(OUT / "fake_report.pdf").write_text(
    "This is plain text pretending to be a PDF.\n", encoding="utf-8")
(OUT / "notes.exe").write_text("not a real program\n", encoding="utf-8")
(OUT / "empty.txt").write_text("", encoding="utf-8")

# ------------------------------------------------------------- report + checks
print(f"Created in {OUT}:\n")
for path in sorted(OUT.iterdir()):
    print(f"  {path.name:28s} {path.stat().st_size:>9,d} bytes")

print("\nQuick checks:")
with pymupdf.open(OUT / "text_policy.pdf") as d:
    print("  text_policy.pdf   : pages =", len(d),
          "| text chars on page 1 =", len(d[0].get_text().strip()))
with pymupdf.open(OUT / "scanned_notice.pdf") as d:
    print("  scanned_notice.pdf: text chars =", len(d[0].get_text().strip()),
          "| images =", len(d[0].get_images()))
with pymupdf.open(OUT / "table_loans.pdf") as d:
    print("  table_loans.pdf   : tables found =",
          len(d[0].find_tables().tables))
