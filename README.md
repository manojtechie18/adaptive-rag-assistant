# Adaptive RAG Assistant

Ask questions about your own documents. The assistant **decides, per document and per question,
how to process and search**, and everything runs **locally**: no paid APIs, no cloud services,
no document ever leaves the machine.

Built to run on a modest laptop (Intel i3, 8 GB RAM, no GPU).

## What makes it adaptive

| Stage | Decision | Based on |
|---|---|---|
| Extraction | Text, table, or OCR, **page by page** | Characters per page, images, `find_tables()` |
| Chunking | Structure-aware, recursive, parent-child, table-aware, row-based, or schema-only | Headings, token counts, table size, row count |
| Retrieval | Semantic, hybrid (BM25 + vectors), pandas/SQL, or multi-query | Question type |
| Answering | Refuses when evidence is weak; numbers come from code, not the LLM | Relevance floor, validator |

Every decision is logged, stored with the document, and visible in the UI.

## Features

- Formats: PDF (text, tables, scanned), DOCX, TXT, Markdown, CSV, XLSX, JSON, PNG/JPG (OCR)
- Content-based type detection (a text file renamed `.pdf` is rejected)
- Chunks sized from the embedding model's own token limit (never silently truncated)
- Numeric and comparison questions computed with pandas, then verified
- Source citations, answer validation, and prompt-injection defence
- Accounts, per-user document isolation, login lockout, bcrypt hashing
- Streaming chat, chat history, document manager, chunk inspector, system status
- Backup and restore, index repair, evaluation and performance scripts

## Architecture

```
Streamlit UI (frontend/)  ->  services/  ->  ingestion, preprocessing, chunking,
                                             retrieval, generation
                                                   |
                       SQLite (truth, FTS5)   ChromaDB (vectors)   Ollama (LLM)   Tesseract (OCR)
```

The UI only calls `services/`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for diagrams and design decisions.

## Technology (all free and open source)

| Part | Choice | Type |
|---|---|---|
| UI | Streamlit | Open-source software |
| LLM | Qwen2.5 1.5B Instruct (4-bit) via Ollama | Open-weight model, Apache 2.0 |
| Embeddings | all-MiniLM-L6-v2 (Sentence Transformers) | Open-weight model |
| Vector DB | ChromaDB (persistent, cosine) | Open-source |
| Database | SQLite with FTS5 (BM25) | Public domain |
| Documents | PyMuPDF, python-docx, pandas, openpyxl | Open-source (PyMuPDF is AGPL) |
| OCR | Tesseract | Open-source |

Internet is needed once, to download packages and models. After that the app works offline.

## Setup (Windows 11, PowerShell)

1. Install Python 3.11, Ollama, and Tesseract (UB Mannheim build).
2. Then:

```powershell
git clone <your-repo-url>
cd adaptive_rag_assistant
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:1.5b-instruct
python -m scripts.download_models        # one-time embedding model download
python -m scripts.make_sample_docs       # optional: sample documents for the tests
streamlit run app.py
```

Open http://localhost:8501, create an account, upload documents, and ask questions.
Settings live in `config.py` and can be overridden through a `.env` file (see `.env.example`).

## Testing and evaluation

| Command | What it does |
|---|---|
| `python -m pytest -q` | Unit tests (no models needed) |
| `python -m scripts.try_ingestion` | End-to-end ingestion, search, isolation, restart check |
| `python -m scripts.try_retrieval` | Retrieval strategies and numeric answers vs independent pandas |
| `python -m scripts.try_generation` | Validator tests, full chat, prompt-injection test |
| `python -m scripts.run_evaluation --llm` | Router accuracy, Precision/Recall/MRR, relevance floor, answers |
| `python -m scripts.run_security_tests` | Authentication, uploads, access control, injection |
| `python -m scripts.try_backup` | Backup, simulated disaster, restore |
| `python -m scripts.measure_performance` | Timing and memory report |

## Results (own corpus of 12 small documents, this laptop)

| Measure | Result |
|---|---|
| Query router accuracy | 29/29 (in-sample: the rules were written with these questions) |
| Retrieval Hit@3 / MRR | semantic 85.7% / 0.84, keyword 92.9% / 0.95, hybrid 100% / 0.93, **full router 100% / 0.96** |
| End-to-end answers | 11/11 correct, including 2 out-of-scope questions refused |
| Prompt-injection test | Hidden instruction not followed after sanitising (it was followed before) |
| Numeric answers | 8/8 match independent pandas |
| Local LLM | about 1.1 GB RAM, 14 to 17 tokens/s, about 6 s per answer |

Full reports: `docs/evaluation_report.md` and `docs/performance_report.md`.

## Known limitations

- **Hardware-bound:** built for tens to hundreds of pages. A 1 to 10 GB collection needs a server, background workers and a different vector store.
- **Small model:** a 1.5B model rarely writes citation markers itself, so citations are attributed by word overlap and validated. It can still make mistakes, and the app shows warnings.
- **Each question is answered independently** (no follow-up rewriting yet).
- **Prompt injection** is reduced (sanitising, delimiters, validation), not eliminated.
- **Spreadsheet queries load the whole table** into memory (up to 500,000 rows).
- Router and retrieval numbers come from a small, self-made set. Treat them as regression tests.
- English-only OCR and language handling by default.

## Project structure

```
app.py  config.py  frontend/  services/  ingestion/  preprocessing/  chunking/
embeddings/  storage/  retrieval/  generation/  evaluation/  scripts/  tests/  docs/
```

## License note

PyMuPDF is AGPL-licensed. That is fine for personal and portfolio use. Distributing this
software commercially needs a commercial PyMuPDF license or a different PDF library.