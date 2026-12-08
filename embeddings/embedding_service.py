"""Local embeddings with Sentence Transformers (lazy loaded, can be unloaded)."""
import gc
import time
from typing import List, Optional

import config
from core.exceptions import IndexingError
from core.logging_setup import get_logger

logger = get_logger(__name__)
_model = None


def get_model():
    """Load the embedding model on first use (about 0.5 GB of RAM with PyTorch)."""
    global _model
    if _model is None:
        from huggingface_hub.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        from sentence_transformers import SentenceTransformer
        start = time.perf_counter()
        _model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
        logger.info("Embedding model loaded in %.1fs",
                    time.perf_counter() - start)
    return _model


def unload_model() -> None:
    """Free the RAM, for example before the LLM needs it."""
    global _model
    _model = None
    gc.collect()
    logger.info("Embedding model unloaded")


def embed_texts(texts: List[str], batch_size: Optional[int] = None) -> List[List[float]]:
    """Embed texts into normalized vectors (cosine similarity = dot product)."""
    if not texts:
        return []
    try:
        vectors = get_model().encode(
            texts,
            batch_size=batch_size or config.EMBED_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise IndexingError(details=f"{type(exc).__name__}: {exc}") from exc
    return vectors.tolist()


def embed_query(text: str) -> List[float]:
    return embed_texts([text])[0]


def is_loaded() -> bool:
    return _model is not None
