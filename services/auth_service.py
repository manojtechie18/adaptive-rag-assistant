"""User registration and login with bcrypt password hashing."""
import re
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional

import bcrypt

from core.exceptions import AuthError, InvalidCredentialsError, ValidationError
from core.logging_setup import get_logger
from core.models import User
from storage.relational_db import get_connection

logger = get_logger(__name__)

USERNAME_PATTERN = re.compile(r"^[a-z0-9_.-]{3,30}$")
MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72  # bcrypt ignores everything after 72 bytes

# Checked against when the username does not exist, so a missing user
# takes about as long to reject as a wrong password.
_DUMMY_HASH = bcrypt.hashpw(b"dummy-password", bcrypt.gensalt())

_FAILED: Dict[str, List[float]] = {}     # username -> times of recent failures
MAX_FAILED, WINDOW_SECONDS = 5, 300


def _check_lock(username: str) -> None:
    now = time.time()
    recent = [t for t in _FAILED.get(username, []) if now - t < WINDOW_SECONDS]
    _FAILED[username] = recent
    if len(recent) >= MAX_FAILED:
        minutes = int((WINDOW_SECONDS - (now - recent[0])) // 60) + 1
        raise AuthError(
            f"Too many failed attempts. Please try again in {minutes} minute(s).")


def _record_failure(username: str) -> None:
    _FAILED.setdefault(username, []).append(time.time())


def hash_password(password: str) -> str:
    """Return a salted bcrypt hash as text."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """True if the password matches the stored hash."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > MAX_PASSWORD_BYTES:
        return False
    return bcrypt.checkpw(password_bytes, password_hash.encode("utf-8"))


def _clean_username(username: str) -> str:
    return (username or "").strip().lower()


def register_user(
    username: str, password: str, db_path: Optional[Path] = None
) -> User:
    """Create a new account. Raises ValidationError for bad input."""
    username = _clean_username(username)

    if not USERNAME_PATTERN.match(username):
        raise ValidationError(
            "Username must be 3-30 characters: letters, numbers, dot, dash or underscore."
        )
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValidationError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters."
        )
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise ValidationError("Password is too long (maximum 72 bytes).")

    password_hash = hash_password(password)
    try:
        with get_connection(db_path) as conn:
            cursor = conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash),
            )
            user_id = cursor.lastrowid
    except sqlite3.IntegrityError:
        raise ValidationError("That username is already taken.")

    logger.info("User registered: %s", username)
    return User(id=user_id, username=username)


def login(username: str, password: str, db_path: Optional[Path] = None) -> User:
    """Check credentials. Raises InvalidCredentialsError on any failure."""
    username = _clean_username(username)
    # applies to unknown names too: nothing to enumerate
    _check_lock(username)

    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if row is None:
        verify_password(password, _DUMMY_HASH.decode("utf-8"))
        _record_failure(username)
        logger.warning("Login failed (unknown user): %s", username)
        raise InvalidCredentialsError()

    if not verify_password(password, row["password_hash"]):
        _record_failure(username)
        logger.warning("Login failed (wrong password): %s", username)
        raise InvalidCredentialsError()

    _FAILED.pop(username, None)
    logger.info("User logged in: %s", username)
    return User(id=row["id"], username=row["username"])
