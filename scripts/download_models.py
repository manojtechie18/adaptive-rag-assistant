"""One-time download of the embedding model (needs internet).

    python -m scripts.download_models
"""
from sentence_transformers import SentenceTransformer
import config
import os

# set BEFORE anything imports huggingface_hub
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"


SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
print("Embedding model ready:", config.EMBEDDING_MODEL)
