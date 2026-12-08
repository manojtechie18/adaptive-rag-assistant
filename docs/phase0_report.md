# Phase 0 Report: Environment and Benchmarks

## Environment
- Windows 11, Intel Core i3, 7.8 GB usable RAM, no GPU
- Python 3.11.9 in a virtual environment (venv)
- Ollama 0.40.21, model qwen2.5:1.5b-instruct (about 1 GB, 4-bit quantized)
- Embeddings: all-MiniLM-L6-v2 (384 dimensions, 256-token limit)

## Measurements
| Item | Value |
|---|---|
| Model file size | 986 MB |
| Model RAM (num_ctx 3072) | 1.10 GB |
| Model RAM (num_ctx 8192) | 1.20 GB |
| Cold start (load + first token) | 3.1 s load, 5.6 s to first token |
| Warm first token | 0.08 s |
| Speed | 14.3 tok/s cold, 17.3 tok/s warm |
| Embedder load time | 2.5 s |
| Embedder RAM | about 0.5 GB (Python + PyTorch) |
| Free RAM before tests | 0.8-0.9 GB |

## Answers
1. Disk vs RAM: the file holds only the weights (986 MB). In RAM the model also needs the KV cache and working buffers, so it uses about 1.1-1.2 GB.
2. Cold vs warm: the first run loads the weights from disk into RAM (3.1 s) and pays for cold caches. The second run finds them already in memory.
3. Free RAM: only 0.8-0.9 GB was free before the tests, and Windows was compressing memory to cope. A 3B model (about 2-3 GB) is not realistic on this laptop right now.
4. Truncation: query vs short chunk scored 0.847, vs long chunk 0.112. The embedder ignores text after 256 tokens, so chunks must stay below about 200 tokens.
5. num_ctx: my prediction was [write your guess here]. Measured result: RAM rose by about 0.1 GB (1.10 to 1.20 GB) and speed fell by about 2-3 tok/s. Estimated KV cache is about 28 KB per token, so a bigger window costs little RAM for this model but still costs speed.

## Findings and decisions
- The 1.5B model gave a wrong answer to "What does RAG stand for?" (it invented an expansion). Small models cannot be trusted from memory, which is why the app must ground answers in retrieved text and refuse when nothing relevant is found.
- RAM is the main constraint, not CPU speed. Decision: keep num_ctx at 3072, avoid keeping the LLM and embedder heavily loaded at the same time, and keep Chrome closed during development.
- Open item: [write one thing you want to improve about your RAM situation].