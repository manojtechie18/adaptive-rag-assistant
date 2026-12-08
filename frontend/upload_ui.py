"""Upload screen: multiple files, live progress, analysis results."""
import streamlit as st

import config
from core.exceptions import AppError
from services import document_service


def _process(user, uploaded) -> dict:
    with st.status(f"Processing {uploaded.name}", expanded=True) as status:
        bar = st.progress(0.0, text="Starting")

        def on_progress(message: str, fraction: float) -> None:
            bar.progress(min(max(fraction, 0.0), 1.0), text=message)

        try:
            result = document_service.upload(
                user.id, uploaded.name, uploaded.getvalue(), on_progress)
        except AppError as err:
            status.update(
                label=f"{uploaded.name}: {err.user_message}", state="error")
            return {"name": uploaded.name, "ok": False, "message": err.user_message}
        status.update(label=f"{uploaded.name}: indexed ({result.chunk_count} chunks)",
                      state="complete")
    return {"name": uploaded.name, "ok": True, "result": result}


def _show_results() -> None:
    results = st.session_state.get("upload_results")
    if not results:
        return
    st.subheader("Results")
    for item in results:
        if not item["ok"]:
            st.error(f"**{item['name']}**: {item['message']}")
            continue
        r = item["result"]
        with st.expander(f"✅ {r.filename}: {r.preprocessing_strategy}, {r.chunk_count} chunks, "
                         f"{r.seconds:.1f} s"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Chunks", r.chunk_count)
            c2.metric("Embedded", r.embedded_count)
            c3.metric("Time (s)", f"{r.seconds:.1f}")
            st.write(f"**Extraction strategy:** {r.preprocessing_strategy}")
            st.write(f"**Chunking strategies:** {r.chunking_summary}")
            st.markdown("**Why these decisions were made**")
            st.code("\n".join(r.decision_log), language=None)


def render(user) -> None:
    st.header("Upload documents")
    allowed = sorted(e.lstrip(".") for e in config.ALLOWED_EXTENSIONS)
    st.caption(f"Allowed: {', '.join(allowed)} · up to {config.MAX_UPLOAD_MB} MB each · "
               "processed on this computer. The first file is slower because the embedding "
               "model must load.")
    key = f"uploader_{st.session_state.get('uploader_key', 0)}"
    files = st.file_uploader("Choose one or more files", accept_multiple_files=True,
                             type=allowed, key=key)
    if files and st.button(f"Process {len(files)} file(s)", type="primary"):
        st.session_state.upload_results = [_process(user, f) for f in files]
        st.session_state.uploader_key = st.session_state.get(
            "uploader_key", 0) + 1
        st.rerun()
    _show_results()
