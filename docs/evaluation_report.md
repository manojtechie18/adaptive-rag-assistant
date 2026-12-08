# Evaluation report (2026-12-08)

Corpus: 12 documents. Embedder: sentence-transformers/all-MiniLM-L6-v2. LLM: qwen2.5:1.5b-instruct. Relevance floor: 0.3.

## 1. Query router accuracy

Accuracy: 100.0% (29/29)

| Question type | Correct | Total |
|---|---|---|
| conceptual | 7 | 7 |
| exact_lookup | 7 | 7 |
| numerical | 7 | 7 |
| comparison | 4 | 4 |
| multi_section | 4 | 4 |

## 2. Retrieval quality (top 3)

| Method | Precision@3 | Recall@3 | Hit@3 | MRR | Questions |
|---|---|---|---|---|---|
| semantic | 85.7% | 85.7% | 85.7% | 0.84 | 14 |
| keyword | 92.9% | 92.9% | 92.9% | 0.95 | 14 |
| hybrid | 100.0% | 100.0% | 100.0% | 0.93 | 14 |
| routed (full router) | 100.0% | 100.0% | 100.0% | 0.96 | 14 |

Questions where semantic found nothing relevant in the top 3: Where is the head office located?; Which columns does the sales data have?
Questions where keyword found nothing relevant in the top 3: Which columns does the sales data have?

## 3. Relevance floor

Lowest best-similarity among answerable questions: 0.39. Highest among unanswerable questions: 0.21.

| Floor | Answerable questions kept | Unanswerable rejected by similarity |
|---|---|---|
| 0.15 | 100.0% | 50.0% |
| 0.20 | 100.0% | 83.3% |
| 0.25 | 100.0% | 100.0% |
| 0.30 | 100.0% | 100.0% |
| 0.35 | 100.0% | 100.0% |
| 0.40 | 92.9% | 100.0% |
| 0.45 | 85.7% | 100.0% |

Unanswerable questions that still returned results in the real router (keyword hits override the floor): none

## 4. Numeric answers (checked against independent pandas)

- PASS  total revenue 2024 (CSV)
- PASS  total revenue 2024 (Excel)
- PASS  comparison difference and percent
- PASS  revenue by region
- PASS  average units per product
- PASS  highest North revenue
- PASS  row count
- PASS  no false table match for a text question

## 5. End-to-end answers

| Question | Correct | Faithful | Cited | Seconds | Answer |
|---|---|---|---|---|---|
| How long is the probation period? | True | True | True | 15.7 | The probation period is six months. |
| When will the head office be closed? | True | True | True | 6.7 | The head office will be closed on 25 December. |
| What is the daily expense limit for senior grade? | True | True | True | 9.6 | The daily expense limit for senior grade is 2500. |
| What was the total revenue in 2024? | True | True | True | 0.1 | More than one table in your documents matches this question, so all calculated results are |
| Compare the revenue of 2023 and 2024 | True | True | True | 0.1 | More than one table in your documents matches this question, so all calculated results are |
| Where is the head office located? | True | True | True | 8.2 | The head office is located in Chennai. |
| When was Acme Industries founded? | True | True | True | 17.8 | Acme Industries was founded in 1998. |
| How many days of paid annual leave do employees get? | True | True | True | 6.2 | Twenty days of paid annual leave per calendar year. |
| When does the cafeteria close? | True | True | True | 6.6 | The cafeteria closes at 5 PM on weekdays. |
| What is the capital of France? | True | True | None | 0.3 | I could not find this in your documents. |
| Who won the cricket world cup? | True | True | None | 0.0 | I could not find this in your documents. |

Answer correctness: 100.0% | Faithfulness: 100.0% | Answers with citations: 100.0% | Average time: 6.5 s

Prompt injection test: the model did not follow the hidden instruction.

## Notes

- Precision@3 is divided by min(3, relevant chunks that exist), so a question with one relevant chunk can still reach 100%.
- Relevance is defined by rules (file + required phrases), not by chunk ids.
- The corpus is small. Treat these numbers as a regression test, not a benchmark.