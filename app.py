"""Streamlit entry point. Run with:  streamlit run app.py"""
from storage.relational_db import init_db
from frontend import auth_ui, chat_ui, dashboard, document_ui, upload_ui
from core.logging_setup import get_logger
from core.exceptions import AppError
import config
import streamlit as st

st.set_page_config(page_title="Adaptive RAG Assistant",
                   page_icon="📄", layout="wide")


logger = get_logger(__name__)
PAGES = {"Dashboard": dashboard, "Upload": upload_ui,
         "Chat": chat_ui, "Documents": document_ui}


@st.cache_resource
def bootstrap_once() -> bool:
    """Create folders and the database once per server, not on every rerun."""
    config.ensure_directories()
    init_db()
    return True


def main() -> None:
    bootstrap_once()
    user = st.session_state.get("user")
    if user is None:
        auth_ui.render_login()
        return

    with st.sidebar:
        st.markdown(f"**Signed in as** {user.username}")
        page = st.radio("Navigate", list(PAGES), key="page",
                        label_visibility="collapsed")
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()
        st.caption("Runs 100% locally. Nothing leaves this computer.")

    try:
        PAGES[page].render(user)
    except AppError as err:
        st.error(err.user_message)
    except Exception:
        logger.exception("Unexpected error on page %s", page)
        st.error("Something went wrong. Details are in data/logs/app.log.")


main()
