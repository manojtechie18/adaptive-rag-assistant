"""SQLite access for chat sessions and messages (always checks ownership)."""
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from core.exceptions import AccessDeniedError
from storage.relational_db import get_connection


@dataclass
class ChatSession:
    id: int
    title: str
    created_at: str


@dataclass
class ChatMessage:
    id: int
    role: str
    content: str
    sources: List[Dict[str, Any]]
    strategy: Optional[str]
    created_at: str


def create_session(user_id: int, title: str = "New chat") -> int:
    with get_connection() as conn:
        cursor = conn.execute("INSERT INTO chat_sessions (user_id, title) VALUES (?, ?)",
                              (user_id, title))
        return cursor.lastrowid


def get_session(user_id: int, session_id: int) -> ChatSession:
    with get_connection() as conn:
        row = conn.execute("SELECT id, title, created_at FROM chat_sessions "
                           "WHERE id = ? AND user_id = ?", (session_id, user_id)).fetchone()
    if row is None:
        raise AccessDeniedError(details=f"user={user_id} session={session_id}")
    return ChatSession(row["id"], row["title"], row["created_at"])


def list_sessions(user_id: int) -> List[ChatSession]:
    with get_connection() as conn:
        rows = conn.execute("SELECT id, title, created_at FROM chat_sessions "
                            "WHERE user_id = ? ORDER BY id DESC", (user_id,)).fetchall()
    return [ChatSession(r["id"], r["title"], r["created_at"]) for r in rows]


def set_title(user_id: int, session_id: int, title: str) -> None:
    get_session(user_id, session_id)
    with get_connection() as conn:
        conn.execute(
            "UPDATE chat_sessions SET title = ? WHERE id = ?", (title, session_id))


def delete_session(user_id: int, session_id: int) -> None:
    get_session(user_id, session_id)
    with get_connection() as conn:
        conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))


def add_message(session_id: int, role: str, content: str,
                sources: Optional[List[Dict[str, Any]]] = None,
                strategy: Optional[str] = None) -> int:
    with get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, sources_json, strategy_used) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, json.dumps(sources or []), strategy))
        return cursor.lastrowid


def get_messages(user_id: int, session_id: int) -> List[ChatMessage]:
    get_session(user_id, session_id)
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id",
                            (session_id,)).fetchall()
    return [ChatMessage(r["id"], r["role"], r["content"], json.loads(r["sources_json"] or "[]"),
                        r["strategy_used"], r["created_at"]) for r in rows]
