"""Benchmark the local LLM: load time, time-to-first-token, tokens/sec, RAM.

Run from the project root:
    python -m scripts.benchmark_llm
"""
import config
import psutil
import ollama
import sys
import time
from pathlib import Path

# The project root must be on Python's search path BEFORE "import config".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


PROMPT = "In three short sentences, explain what a vector database is."


def ollama_ram_gb() -> float:
    """Add up the RAM used by every Ollama-related process.

    The model itself runs inside 'llama-server', so we match both
    'ollama' and 'llama' in the process name.
    """
    total_bytes = 0
    for proc in psutil.process_iter(["name", "memory_info"]):
        name = (proc.info["name"] or "").lower()
        if ("ollama" in name or "llama" in name) and proc.info["memory_info"]:
            total_bytes += proc.info["memory_info"].rss
    return total_bytes / (1024 ** 3)


def run_once(client: ollama.Client, label: str) -> None:
    start = time.perf_counter()
    first_token_at = None
    pieces = []
    last = None

    # stream=True gives the answer in small pieces as it is generated.
    for chunk in client.generate(
        model=config.LLM_MODEL,
        prompt=PROMPT,
        stream=True,
        options={
            "num_ctx": config.LLM_NUM_CTX,
            "num_predict": config.LLM_MAX_NEW_TOKENS,
            "temperature": config.LLM_TEMPERATURE,
        },
    ):
        if first_token_at is None and chunk["response"]:
            first_token_at = time.perf_counter()
        pieces.append(chunk["response"])
        last = chunk  # the final piece carries the timing statistics

    total = time.perf_counter() - start
    ttft = (first_token_at - start) if first_token_at else float("nan")

    load_s = (last.get("load_duration") or 0) / 1e9
    out_tokens = last.get("eval_count") or 0
    eval_s = (last.get("eval_duration") or 1) / 1e9
    prompt_tokens = last.get("prompt_eval_count") or 0

    print(f"\n--- {label} ---")
    print(f"Answer          : {''.join(pieces).strip()[:300]}")
    print(f"Model load time : {load_s:.2f} s")
    print(f"Time to 1st tok : {ttft:.2f} s")
    print(f"Prompt tokens   : {prompt_tokens}")
    print(f"Output tokens   : {out_tokens}")
    print(f"Speed           : {out_tokens / eval_s:.1f} tokens/s")
    print(f"Total time      : {total:.2f} s")
    print(f"Ollama RAM      : {ollama_ram_gb():.2f} GB")


def main() -> None:
    client = ollama.Client(host=config.OLLAMA_HOST)
    mem = psutil.virtual_memory()
    print(f"Model: {config.LLM_MODEL} | num_ctx: {config.LLM_NUM_CTX}")
    print(f"System RAM total: {mem.total / 1024**3:.1f} GB | "
          f"available now: {mem.available / 1024**3:.1f} GB")
    print(f"Ollama RAM before: {ollama_ram_gb():.2f} GB")

    run_once(client, "Run 1 (may include model load)")
    run_once(client, "Run 2 (model already warm)")


if __name__ == "__main__":
    main()
