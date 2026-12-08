# Performance report (2026-12-08)

Hardware: 8 logical CPUs, 7.8 GB RAM, no GPU. Free RAM at start: 0.5 GB. LLM: qwen2.5:1.5b-instruct (num_ctx 3072).

## 1. Embedding model

Load time: 54.4 s. Python process memory after loading: 0.49 GB.

Embedding 48 chunks of about 170 tokens:

| Batch size | Seconds | Chunks per second |
|---|---|---|
| 8 | 1.46 | 33.0 |
| 16 | 1.45 | 33.1 |
| 32 | 1.33 | 36.0 |

## 2. Ingestion (embedding model already loaded)

| File | Size | Chunks | Seconds |
|---|---|---|---|
| text_policy.pdf | 3 KB | 3 | 3.7 |
| table_loans.pdf | 6 KB | 1 | 0.9 |
| scanned_notice.pdf | 6375 KB | 1 | 2.5 |
| mixed_report.pdf | 6382 KB | 3 | 1.7 |
| hr_handbook.docx | 36 KB | 3 | 0.2 |
| sales_data.csv | 7 KB | 21 | 1.1 |
| financial_statement.xlsx | 5 KB | 4 | 0.3 |
| employees.json | 0 KB | 2 | 0.2 |
| big_policy.pdf (30 pages) | 26 KB | 30 | 9.6 |

The 30-page PDF took 0.3 s per page. At that rate a 1,000-page document would take about 5 minutes, so the prototype suits tens to low hundreds of pages, not gigabytes.

## 3. Retrieval (no LLM)

24 searches: median 34 ms, 95th percentile 84 ms, slowest 87 ms.

## 4. Question answering (retrieval + LLM)

| Run | Retrieval s | First token s | Total s | Prompt tokens | Tokens/s | Free RAM before (GB) |
|---|---|---|---|---|---|---|
| cold (model loads) | 0.03 | 13.0 | 14.4 | 588 | 12.7 | 0.7 |
| warm | 0.50 | 6.5 | 8.5 | 605 | 16.6 | 0.8 |
| warm | 0.27 | 7.8 | 9.3 | 883 | 16.8 | 1.0 |

Language model memory while loaded: 1.15 GB.

## 5. Memory and storage

- Python process now: 0.41 GB (peak 0.79 GB)
- Language model (Ollama): 1.15 GB
- Free system RAM now: 0.80 GB
- Database 0.00 MB, vector index 1.10 MB, originals 12.54 MB
