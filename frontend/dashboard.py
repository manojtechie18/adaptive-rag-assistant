"""Dashboard: counts, system status and memory controls."""
import streamlit as st

from services import chat_service, document_service, system_service


def render(user) -> None:
    st.header("Dashboard")
    docs = document_service.list_documents(user.id)
    indexed = [d for d in docs if d.status == "indexed"]
    failed = [d for d in docs if d.status == "failed"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(docs))
    c2.metric("Indexed", len(indexed))
    c3.metric("Chunks", sum(d.chunk_count for d in indexed))
    c4.metric("Conversations", len(chat_service.list_sessions(user.id)))
    if failed:
        st.warning(
            f"{len(failed)} document(s) failed to process. See the Documents page.")

    st.subheader("Memory controls")
    st.caption("This computer has little free RAM. Unloading a model frees memory; it "
               "reloads automatically on next use.")
    a, b, c = st.columns(3)
    if a.button("Unload language model"):
        system_service.free_llm()
        st.success("Language model unloaded.")
    if b.button("Unload embedding model"):
        system_service.free_embedder()
        st.success("Embedding model unloaded.")
    if c.button("Check and repair index"):
        result = system_service.repair_index()
        st.success(f"Index checked: {result['orphans_removed']} stray vector(s) removed, "
                   f"{result['missing_embedded']} chunk(s) re-embedded.")
    if st.button("Create backup"):
        st.success(
            f"Backup saved in data/backups: {system_service.make_backup()}")

    st.subheader("System status")
    status = system_service.get_status()
    left, right = st.columns(2)
    llm = status["llm"]
    with left:
        st.markdown("**Language model**")
        st.write(
            f"Model: `{status['llm_model']}` (context {status['num_ctx']} tokens)")
        st.write("Ollama running: " +
                 ("✅ yes" if llm["running"] else "❌ no, start Ollama"))
        st.write("Model installed: " +
                 ("✅ yes" if llm["installed"] else "❌ no"))
        st.write("Loaded in RAM: " +
                 ("✅ yes" if llm["loaded"] else "no (loads on first question)"))
        st.markdown("**Embedding model**")
        st.write(f"`{status['embedding_model']}`")
        st.write("Loaded in RAM: " +
                 ("✅ yes" if status["embedder_loaded"] else "no (loads when needed)"))
    with right:
        st.markdown("**Memory and storage**")
        st.progress(min(status["ram_percent"] / 100, 1.0),
                    text=f"RAM used {status['ram_percent']:.0f}% "
                         f"({status['ram_available_gb']:.1f} of {status['ram_total_gb']:.1f} GB free)")
        st.write(f"Database: {status['db_mb']:.1f} MB")
        st.write(
            f"Vector index: {status['vector_mb']:.1f} MB, {status['vector_count']} vectors in total")
