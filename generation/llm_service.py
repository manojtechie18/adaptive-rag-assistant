"""Local LLM access through Ollama, with streaming."""
from typing import Any, Dict, Iterator, List, Optional

import httpx
import ollama

import config
from core.exceptions import LLMUnavailableError
from core.logging_setup import get_logger

logger = get_logger(__name__)
KEEP_ALIVE = "10m"          # keep the model in RAM between questions


def _client() -> ollama.Client:
    return ollama.Client(host=config.OLLAMA_HOST, timeout=180)


def stream_chat(messages: List[Dict[str, str]],
                stats: Optional[Dict[str, float]] = None) -> Iterator[str]:
    """Yield the answer piece by piece. `stats` receives the token statistics."""
    try:
        for chunk in _client().chat(
            model=config.LLM_MODEL,
            messages=messages,
            stream=True,
            keep_alive=KEEP_ALIVE,
            options={
                "num_ctx": config.LLM_NUM_CTX,
                "num_predict": config.LLM_MAX_NEW_TOKENS,
                "temperature": config.LLM_TEMPERATURE,
            },
        ):
            piece = chunk["message"]["content"]
            if piece:
                yield piece
            if stats is not None and chunk.get("done"):
                output = chunk.get("eval_count") or 0
                seconds = (chunk.get("eval_duration") or 0) / 1e9
                stats["prompt_tokens"] = chunk.get("prompt_eval_count") or 0
                stats["output_tokens"] = output
                stats["tokens_per_s"] = output / seconds if seconds else 0.0
    except (httpx.HTTPError, ConnectionError, ollama.ResponseError) as exc:
        logger.error("LLM request failed: %s", exc)
        raise LLMUnavailableError(
            details=f"{type(exc).__name__}: {exc}") from exc


def check_status() -> Dict[str, Any]:
    """Is Ollama running, is the model installed, is it loaded in RAM?"""
    status = {"running": False, "installed": False,
              "loaded": False, "model": config.LLM_MODEL}
    try:
        client = _client()
        installed = [getattr(m, "model", "") for m in client.list().models]
        status["running"] = True
        status["installed"] = config.LLM_MODEL in installed
        status["loaded"] = config.LLM_MODEL in [
            getattr(m, "model", "") for m in client.ps().models]
    except Exception as exc:
        logger.warning("Ollama status check failed: %s", exc)
    return status


def unload_llm() -> None:
    """Free the model's RAM."""
    try:
        _client().generate(model=config.LLM_MODEL, prompt="", keep_alive=0)
    except Exception as exc:
        logger.warning("Could not unload the LLM: %s", exc)
