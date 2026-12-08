"""Chat screen: conversations, streaming answers, citations, retrieved context."""
import streamlit as st

from core.exceptions import AppError
from services import chat_service, document_service


def _md(text: str) -> str:
    return text.replace("\n", "  \n")           # keep line breaks in markdown


def _show_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            page = f", page {s['page_number']}" if s.get("page_number") else ""
            section = f", section: {s['section_heading']}" if s.get(
                "section_heading") else ""
            st.markdown(f"- **{s['filename']}**{page}{section}")


def _show_debug(prepared) -> None:
    plan, t, s = prepared.plan, prepared.timings, prepared.stats
    with st.expander("How this answer was found"):
        st.markdown(f"**Question type:** {plan.query_type.value}  \n"
                    f"**Search strategy:** {plan.strategy.value}  \n**Why:** {plan.reason}")
        st.caption(f"retrieval {t.get('retrieval_s', 0):.1f}s · first token "
                   f"{t.get('first_token_s', 0):.1f}s · generation {t.get('generation_s', 0):.1f}s · "
                   f"prompt {s.get('prompt_tokens', 0):.0f} tokens · {s.get('tokens_per_s', 0):.1f} tok/s")
        for note in prepared.notes:
            st.caption(f"note: {note}")
        if prepared.context.structured_result:
            st.markdown("**Calculated result**")
            st.code(prepared.context.structured_result, language=None)
        st.markdown(
            f"**Retrieved context ({len(prepared.context.items)} item(s))**")
        for i, item in enumerate(prepared.context.items, start=1):
            c = item.chunk
            st.markdown(f"**[{i}]** {c.filename} · page {c.page_number or '-'} · "
                        f"score {item.score:.3f} · {item.method}")
            st.code(c.text, language=None)


def _answer_live(user, session_id: int, question: str, scope) -> None:
    with st.chat_message("user"):
        st.markdown(_md(question))
    with st.chat_message("assistant"):
        holder = st.empty()
        try:
            prepared = chat_service.prepare_question(
                user.id, session_id, question, scope)
            pieces = []
            for piece in chat_service.stream_answer(prepared):
                pieces.append(piece)
                holder.markdown(_md("".join(pieces)) + " ▌")
            answer = chat_service.finish_answer(prepared, "".join(pieces))
        except AppError as err:
            holder.error(err.user_message)
            return
        # the validated final text
        holder.markdown(_md(answer.text))
        for warning in answer.warnings:
            st.warning(warning)
        _show_sources([{"filename": c.filename, "page_number": c.page_number,
                        "section_heading": c.section_heading} for c in answer.citations])
        _show_debug(prepared)


def render(user) -> None:
    st.header("Chat")
    docs = [d for d in document_service.list_documents(
        user.id) if d.status == "indexed"]
    if not docs:
        st.info(
            "Upload and index a document first (Upload page), then ask questions here.")
        return

    sessions = chat_service.list_sessions(user.id)
    ids = [s.id for s in sessions]
    if st.session_state.get("chat_session_id") not in ids:
        st.session_state.chat_session_id = ids[0] if ids else None

    top = st.columns([5, 1, 1])
    if ids:
        titles = {s.id: s.title for s in sessions}
        st.session_state.chat_session_id = top[0].selectbox(
            "Conversation", ids, index=ids.index(st.session_state.chat_session_id),
            format_func=lambda i: titles[i], label_visibility="collapsed")
    else:
        top[0].caption("No conversations yet. Ask your first question below.")
    if top[1].button("New chat"):
        st.session_state.chat_session_id = chat_service.new_session(user.id)
        st.rerun()
    if ids and top[2].button("Delete"):
        chat_service.remove_session(user.id, st.session_state.chat_session_id)
        st.session_state.chat_session_id = None
        st.rerun()

    names = {d.id: d.filename for d in docs}
    scope = st.multiselect("Search in", list(names), format_func=lambda i: names[i],
                           placeholder="All documents")

    session_id = st.session_state.chat_session_id
    if session_id:
        for message in chat_service.load_messages(user.id, session_id):
            with st.chat_message(message.role):
                st.markdown(_md(message.content))
                if message.role == "assistant":
                    _show_sources(message.sources)

    question = st.chat_input("Ask about your documents")
    if question:
        if session_id is None:
            session_id = chat_service.new_session(user.id)
            st.session_state.chat_session_id = session_id
        _answer_live(user, session_id, question, scope or None)
