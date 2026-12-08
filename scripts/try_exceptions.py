"""Quick manual check of core/exceptions.py.

Run from the project root:
    python -m scripts.try_exceptions
"""
from core.exceptions import (
    AppError,
    AuthError,
    DuplicateDocumentError,
    ExtractionError,
    FileTooLargeError,
    ValidationError,
)

# 1. A default message appears with no arguments.
e1 = FileTooLargeError()
print("1.", e1.user_message)

# 2. Inheritance: child classes are also instances of their parents.
print("2.", isinstance(e1, ValidationError), isinstance(
    e1, AppError), isinstance(e1, AuthError))

# 3. The user message and the technical details are kept separately.
e2 = ExtractionError(details="page=7 reason=corrupt stream")
print("3.", e2.user_message, "|", e2.details)

# 4. Catching the parent class also catches the child.
try:
    raise DuplicateDocumentError()
except ValidationError as err:
    print("4. caught by group:", err.user_message)
