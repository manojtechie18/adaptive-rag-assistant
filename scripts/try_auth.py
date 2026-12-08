"""Manual check of services/auth_service.py using a throwaway database.

Run from the project root:
    python -m scripts.try_auth
"""
import time

import config
from core.exceptions import InvalidCredentialsError, ValidationError
from services.auth_service import hash_password, login, register_user, verify_password
from storage.relational_db import get_connection, init_db

TEST_DB = config.CACHE_DIR / "test_auth.db"


def cleanup() -> None:
    for leftover in config.CACHE_DIR.glob("test_auth.db*"):
        leftover.unlink()


cleanup()
init_db(TEST_DB)

# 1. Salting: the same password gives two different hashes.
h1 = hash_password("MyStrongPass1")
h2 = hash_password("MyStrongPass1")
print("1.", h1[:7], "| two hashes differ:", h1 != h2)

# 2. Verification.
print("2. right password:", verify_password("MyStrongPass1", h1),
      "| wrong password:", verify_password("WrongPass99", h1))

# 3. Registration, with timing (bcrypt is slow on purpose).
start = time.perf_counter()
user = register_user("Manoj", "MyStrongPass1", TEST_DB)
print("3. registered id=%d username=%s | took %.2f s"
      % (user.id, user.username, time.perf_counter() - start))

# 4. The same username in a different case is a duplicate.
try:
    register_user("MANOJ", "AnotherPass22", TEST_DB)
except ValidationError as err:
    print("4.", err.user_message)

# 5. Bad input is rejected.
for bad_name, bad_pass in [("manoj2", "short"), ("a b!", "LongEnough1")]:
    try:
        register_user(bad_name, bad_pass, TEST_DB)
    except ValidationError as err:
        print("5.", err.user_message)

# 6. Login: success, wrong password, unknown user (same message for both failures).
ok = login("manoj", "MyStrongPass1", TEST_DB)
print("6a. login ok:", ok.username)
messages = []
for name, pwd in [("manoj", "WrongPass99"), ("nobody", "MyStrongPass1")]:
    try:
        login(name, pwd, TEST_DB)
    except InvalidCredentialsError as err:
        messages.append(err.user_message)
print("6b.", messages[0], "| same message for both:",
      messages[0] == messages[1])

# 7. The database holds a hash, never the password.
with get_connection(TEST_DB) as conn:
    stored = conn.execute("SELECT password_hash FROM users").fetchone()[0]
print("7. stored value starts with",
      stored[:7], "| equals password:", stored == "MyStrongPass1")

# 8. A SQL injection attempt is treated as plain text and fails safely.
try:
    login("admin' OR '1'='1", "x", TEST_DB)
except InvalidCredentialsError:
    print("8. injection attempt rejected")
with get_connection(TEST_DB) as conn:
    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
print("   users in table:", count)

cleanup()
print("Test database removed.")
