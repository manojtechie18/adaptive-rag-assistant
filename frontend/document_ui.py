"""Document management: list, analysis, decisions, chunk inspector, delete."""
import streamlit as st

from core.exceptions import AppError
from services import document_service


def render(user) -> None:
    st.header("Documents")
    docs = document_service.list_documents(user.id)
    if not docs:
        st.info("No documents yet. Use the Upload page.")
        return

    st.dataframe([{
        "File": d.filename, "Type": d.file_type, "Status": d.status, "Chunks": d.chunk_count,
        "Extraction": d.preprocessing_strategy or "-", "Chunking": d.chunking_strategy or "-",
        "Uploaded": d.created_at,
    } for d in docs], hide_index=True)

    names = {d.id: d.filename for d in docs}
    selected = st.selectbox("Inspect a document", list(
        names), format_func=lambda i: names[i])
    doc = next(d for d in docs if d.id == selected)
    if doc.status == "failed":
        st.error(f"This upload failed: {doc.error_message}")

    analysis, decisions, chunks_tab, delete_tab = st.tabs(
        ["Analysis", "Decisions", "Chunks", "Delete"])

    with analysis:
        summary = document_service.profile_summary(doc)
        if summary:
            st.table([{"Property": k, "Value": str(v)}
                     for k, v in summary.items()])
        else:
            st.caption("No analysis stored.")

    with decisions:
        st.write(
            f"**Extraction strategy:** {doc.preprocessing_strategy or '-'}")
        st.write(f"**Chunking strategies:** {doc.chunking_strategy or '-'}")
        st.code(doc.decision_log or "No decision log stored.", language=None)

    with chunks_tab:
        chunks = document_service.get_chunks(user.id, doc.id)
        if not chunks:
            st.caption("No chunks.")
        else:
            st.dataframe([{
                "Chunk": c.chunk_id, "Page": str(c.page_number or "-"),
                "Section": c.section_heading or "-", "Type": c.content_type.value,
                "Strategy": c.chunking_strategy, "Tokens": c.token_count,
                "Rows": c.row_range or "-", "Embedded": c.embed,
            } for c in chunks], hide_index=True)
            labels = {c.chunk_id: f"{c.chunk_id} · {c.chunking_strategy} · {c.token_count} tokens"
                      for c in chunks}
            chosen = st.selectbox("View chunk text", list(
                labels), format_func=lambda i: labels[i])
            st.code(next(c.text for c in chunks if c.chunk_id ==
                    chosen), language=None)

    with delete_tab:
        st.warning("Deleting removes the file, its chunks and its search vectors. "
                   "This cannot be undone.")
        confirmed = st.checkbox("I understand", key=f"confirm_{doc.id}")
        if st.button("Delete this document", disabled=not confirmed):
            try:
                document_service.delete(user.id, doc.id)
                st.success("Document deleted.")
                st.rerun()
            except AppError as err:
                st.error(err.user_message)
