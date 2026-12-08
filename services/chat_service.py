"""Chat orchestration: retrieve, build the prompt, stream, validate, save.

Three calls so a user interface can stream:
    prepared = prepare_question(...)
    text = <show> stream_answer(prepared)         # a generator of text pieces
    answer = finish_answer(prepared, text)
"""
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import psutil

import config
from core.exceptions import ValidationError
from core.logging_setup import get_logger
from core.models import Answer, Citation, QueryPlan, RetrievedContext
from embeddings.embedding_service import unload_model
from generation.answer_validator import validate_answer
from generation.llm_service import stream_chat
from generation.prompt_builder import NOT_FOUND, PromptBundle, build_prompt
from retrieval.retrieval_router import retrieve
from storage import chat_repository as chats
from storage.chat_repository import ChatMessage, ChatSession

logger = get_logger(__name__)


@dataclass
class PreparedQuestion:
    user_id: int
    session_id: int
    question: str
    plan: QueryPlan
    context: RetrievedContext
    # None: nothing to send to the LLM
    bundle: Optional[PromptBundle]
    direct_text: Optional[str] = None           # answer shown without the LLM
    timings: Dict[str, float] = field(default_factory=dict)
    stats: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


def prepare_question(user_id: int, session_id: int, question: str,
                     document_ids: Optional[List[str]] = None) -> PreparedQuestion:
    question = (question or "").strip()
    if not question:
        raise ValidationError("Please type a question.")
    if len(question) > config.MAX_QUESTION_CHARS:
        raise ValidationError(
            f"Questions can have at most {config.MAX_QUESTION_CHARS} characters.")

    session = chats.get_session(user_id, session_id)          # ownership check
    chats.add_message(session_id, "user", question)
    if session.title == "New chat":
        chats.set_title(user_id, session_id,
                        question[:50] + ("..." if len(question) > 50 else ""))

    started = time.perf_counter()
    plan, context = retrieve(user_id, question, document_ids)
    timings = {"retrieval_s": time.perf_counter() - started}
    bundle = build_prompt(question, context) if (
        context.items or context.structured_result) else None

    direct = None
    if context.structured_result and context.structured_result.count("Source: ") > 1:
        # Several tables match: show every calculated result instead of letting a
        # small model pick one.
        direct = ("More than one table in your documents matches this question, "
                  "so all calculated results are shown:\n\n" + context.structured_result)
    return PreparedQuestion(user_id, session_id, question, plan, context, bundle, direct, timings)


def _free_memory_if_needed(prepared: PreparedQuestion) -> None:
    available = psutil.virtual_memory().available / 1024 ** 3
    if available < config.LOW_RAM_GB:
        unload_model()                           # the embedder reloads on the next question
        prepared.notes.append(
            f"embedder unloaded (only {available:.1f} GB RAM was free)")
        logger.info(
            "Low RAM (%.1f GB): embedder unloaded before generation", available)


def stream_answer(prepared: PreparedQuestion) -> Iterator[str]:
    """Yield the answer text piece by piece."""
    if prepared.direct_text:
        yield prepared.direct_text
        return
    if prepared.bundle is None:                  # no evidence: do not ask the model
        yield NOT_FOUND
        return
    _free_memory_if_needed(prepared)
    started = time.perf_counter()
    first = True
    for piece in stream_chat(prepared.bundle.messages, prepared.stats):
        if first:
            prepared.timings["first_token_s"] = time.perf_counter() - started
            first = False
        yield piece
    prepared.timings["generation_s"] = time.perf_counter() - started


def finish_answer(prepared: PreparedQuestion, text: str) -> Answer:
    """Validate the streamed text, build citations, save the assistant message."""
    if prepared.direct_text:
        citations = [Citation(i.chunk.filename, i.chunk.page_number,
                              i.chunk.section_heading, i.chunk.chunk_id)
                     for i in prepared.context.items]
        answer = Answer(prepared.direct_text, citations,
                        prepared.plan.strategy, True, [])
    elif prepared.bundle is None:
        answer = Answer(NOT_FOUND, [], prepared.plan.strategy, False, [])
    else:
        answer = validate_answer(text, prepared.question, prepared.bundle,
                                 prepared.context.structured_result, prepared.plan.strategy)
        if answer.is_grounded:
            for number in prepared.bundle.injection_flags:
                answer.warnings.append(
                    f"Source [{number}] contained instruction-like text. "
                    "It was removed before the model read it.")
    chats.add_message(prepared.session_id, "assistant", answer.text,
                      [asdict(c) for c in answer.citations], prepared.plan.strategy.value)
    return answer


def ask(user_id: int, session_id: int, question: str,
        document_ids: Optional[List[str]] = None) -> Tuple[PreparedQuestion, Answer]:
    """Run the whole flow without streaming (tests and scripts)."""
    prepared = prepare_question(user_id, session_id, question, document_ids)
    text = "".join(stream_answer(prepared))
    return prepared, finish_answer(prepared, text)


# ---- history helpers for the user interface ---------------------------
def new_session(user_id: int) -> int:
    return chats.create_session(user_id)


def list_sessions(user_id: int) -> List[ChatSession]:
    return chats.list_sessions(user_id)


def load_messages(user_id: int, session_id: int) -> List[ChatMessage]:
    return chats.get_messages(user_id, session_id)


def remove_session(user_id: int, session_id: int) -> None:
    chats.delete_session(user_id, session_id)
