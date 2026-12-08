"""Load the embedding model, measure RAM/time, and demonstrate truncation.

Run from the project root:
    python -m scripts.embedding_demo
"""
import config
from sentence_transformers import SentenceTransformer, util
import psutil
import sys
import time
from pathlib import Path

# The project root must be on Python's search path BEFORE "import config".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def process_ram_gb() -> float:
    """RAM used by THIS Python process, in GB."""
    return psutil.Process().memory_info().rss / (1024 ** 3)


def main() -> None:
    print(
        f"System RAM available: {psutil.virtual_memory().available / 1024**3:.2f} GB")
    print(f"Python RAM before loading model: {process_ram_gb():.2f} GB")

    t0 = time.perf_counter()
    model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    print(f"Model loaded in {time.perf_counter() - t0:.1f} s")
    print(f"Python RAM after loading model : {process_ram_gb():.2f} GB")
    print(f"Embedding dimension : {model.get_sentence_embedding_dimension()}")
    print(f"Max sequence length : {model.max_seq_length} tokens")

    # Test 1: similar meaning should score higher than unrelated text.
    sentences = [
        "Employees get 20 days of paid annual leave.",
        "Staff are entitled to twenty vacation days each year.",
        "The server crashed because the disk was full.",
    ]
    vectors = model.encode(sentences, convert_to_tensor=True)
    print("\n[Test 1] Meaning vs. wording")
    print(f"  leave vs vacation (same meaning)   : "
          f"{util.cos_sim(vectors[0], vectors[1]).item():.3f}")
    print(f"  leave vs server   (unrelated)      : "
          f"{util.cos_sim(vectors[0], vectors[2]).item():.3f}")

    # Test 2: truncation. The important fact sits AFTER the 256-token limit.
    filler = "The company holds regular meetings about general topics. " * 60
    secret = "The probation period is exactly six months."
    long_text = filler + secret
    query = "How long is the probation period?"

    q_vec = model.encode(query, convert_to_tensor=True)
    long_vec = model.encode(long_text, convert_to_tensor=True)
    short_vec = model.encode(secret, convert_to_tensor=True)

    print("\n[Test 2] Truncation (fact hidden at the END of a long chunk)")
    print(
        f"  Query vs long chunk  : {util.cos_sim(q_vec, long_vec).item():.3f}")
    print(
        f"  Query vs short chunk : {util.cos_sim(q_vec, short_vec).item():.3f}")

    # Test 3: batch speed.
    batch = ["This is a sample chunk of text for timing purposes."] * 64
    t0 = time.perf_counter()
    model.encode(batch, batch_size=16)
    elapsed = time.perf_counter() - t0
    print(f"\n[Test 3] Encoded 64 short chunks in {elapsed:.2f} s "
          f"({64 / elapsed:.0f} chunks/s)")
    print(f"\nPython RAM at the end: {process_ram_gb():.2f} GB")


if __name__ == "__main__":
    main()
