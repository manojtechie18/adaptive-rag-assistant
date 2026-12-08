"""Login and registration screen."""
import streamlit as st

from core.exceptions import AppError
from services import auth_service


def render_login() -> None:
    st.title("📄 Adaptive RAG Assistant")
    st.caption(
        "Ask questions about your own documents. Everything runs on this computer.")
    login_tab, register_tab = st.tabs(["Log in", "Create account"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in")
        if submitted:
            try:
                st.session_state.user = auth_service.login(username, password)
                st.rerun()
            except AppError as err:
                st.error(err.user_message)

    with register_tab:
        with st.form("register_form"):
            username = st.text_input("Choose a username")
            password = st.text_input(
                "Choose a password (at least 8 characters)", type="password")
            confirm = st.text_input("Repeat the password", type="password")
            submitted = st.form_submit_button("Create account")
        if submitted:
            if password != confirm:
                st.error("The passwords do not match.")
            else:
                try:
                    st.session_state.user = auth_service.register_user(
                        username, password)
                    st.rerun()
                except AppError as err:
                    st.error(err.user_message)
