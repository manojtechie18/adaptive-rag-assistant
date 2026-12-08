"""Custom exceptions for the Adaptive RAG Assistant.

Every error we raise on purpose inherits from AppError, so the UI can
catch AppError and show a safe, friendly message.
"""
from typing import Optional


class AppError(Exception):
    """Base class for all application errors.

    user_message : safe text the UI may show to the user.
    details      : technical information for the log file only.
    """

    default_message = "Something went wrong. Please try again."

    def __init__(
        self,
        user_message: Optional[str] = None,
        details: Optional[str] = None,
    ) -> None:
        self.user_message = user_message or self.default_message
        self.details = details
        super().__init__(self.user_message)


# --- Validation: the user gave us something we cannot accept ------------
class ValidationError(AppError):
    default_message = "The input is not valid."


class UnsupportedFileTypeError(ValidationError):
    default_message = "This file type is not supported."


class FileTooLargeError(ValidationError):
    default_message = "This file is larger than the allowed size."


class DuplicateDocumentError(ValidationError):
    default_message = "You have already uploaded this document."


# --- Processing: a pipeline step failed ----------------------------------
class ProcessingError(AppError):
    default_message = "The document could not be processed."


class ExtractionError(ProcessingError):
    default_message = "Text could not be extracted from this document."


class IndexingError(ProcessingError):
    default_message = "The document could not be added to the search index."


# --- Authentication and access ------------------------------------------
class AuthError(AppError):
    default_message = "Authentication failed."


class InvalidCredentialsError(AuthError):
    default_message = "Incorrect username or password."


class AccessDeniedError(AuthError):
    default_message = "You do not have permission to access this."


# --- Infrastructure ------------------------------------------------------
class DatabaseError(AppError):
    default_message = "A database error occurred."


class LLMUnavailableError(AppError):
    default_message = (
        "The language model is not available. "
        "Please make sure Ollama is running."
    )
