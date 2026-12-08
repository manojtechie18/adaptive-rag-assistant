# Performance report (2026-12-07)

Hardware: 8 logical CPUs, 7.8 GB RAM, no GPU. Free RAM at start: 1.2 GB. LLM: qwen2.5:1.5b-instruct (num_ctx 3072).

## 1. Embedding model

Load time: 8.9 s. Python process memory after loading: 0.59 GB.

Embedding 48 chunks of about 170 tokens:

| Batch size | Seconds | Chunks per second |
|---|---|---|
| 8 | 1.25 | 38.5 |
| 16 | 1.21 | 39.6 |
| 32 | 1.25 | 38.3 |

## 2. Ingestion (embedding model already loaded)

| File | Size | Chunks | Seconds |
|---|---|---|---|
| text_policy.pdf | 3 KB | 3 | 1.7 |
| table_loans.pdf | 6 KB | 1 | 0.8 |
| scanned_notice.pdf | 6375 KB | 1 | 0.9 |
| mixed_report.pdf | 6382 KB | 3 | 1.7 |
| hr_handbook.docx | 36 KB | 3 | 0.2 |
| sales_data.csv | 7 KB | 21 | 1.0 |
| financial_statement.xlsx | 5 KB | 4 | 0.3 |
| employees.json | 0 KB | 2 | 0.2 |
| big_policy.pdf (30 pages) | 26 KB | 30 | 7.7 |

The 30-page PDF took 0.3 s per page. At that rate a 1,000-page document would take about 4 minutes, so the prototype suits tens to low hundreds of pages, not gigabytes.

## 3. Retrieval (no LLM)

24 searches: median 25 ms, 95th percentile 56 ms, slowest 59 ms.

## 4. Question answering (retrieval + LLM)

| Run | Retrieval s | First token s | Total s | Prompt tokens | Tokens/s | Free RAM before (GB) |
|---|---|---|---|---|---|---|
| cold (model loads) | 0.03 | 9.2 | 9.7 | 588 | 16.7 | 2.0 |
| warm | 0.03 | 4.9 | 5.6 | 605 | 20.5 | 1.2 |
| warm | 0.03 | 6.5 | 7.3 | 883 | 19.1 | 1.1 |

Language model memory while loaded: 1.14 GB.

## 5. Memory and storage

- Python process now: 0.25 GB (peak 1.02 GB)
- Language model (Ollama): 1.14 GB
- Free system RAM now: 1.07 GB
- Database 0.00 MB, vector index 1.09 MB, originals 12.54 MB
