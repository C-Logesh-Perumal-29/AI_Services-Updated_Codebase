"""Utilities for detecting and parsing extraction error responses from the AI/OCR pipeline.

When the AI service fails (e.g. connection error, timeout), it returns text in the form
[Error: <reason>] with accuracy 0. These helpers identify such responses and extract
the reason for consistent handling in single-file and batch endpoints.
"""

from typing import Optional


def is_extraction_error(text: Optional[str]) -> bool:
    """Return True if text is an extraction error message from the AI service.

    Error messages follow the pattern [Error: ...] as produced in services/ai/ai_service.py.

    Args:
        text: The extracted text to check (may be None).

    Returns:
        True if text is not None and, after strip, matches [Error: ...].
    """
    if text is None:
        return False
    s = text.strip()
    if not s:
        return False
    return s.startswith("[Error:") and s.endswith("]")


def parse_extraction_error_reason(text: str) -> str:
    """Extract the reason from an extraction error string.

    Given "[Error: Connection failed]", returns "Connection failed".
    If the pattern does not match, returns the full string or a generic message.

    Args:
        text: The extraction error text (e.g. "[Error: Connection failed]").

    Returns:
        The inner reason string, or "Extraction failed" if pattern does not match.
    """
    if not text:
        return "Extraction failed"
    s = text.strip()
    if s.startswith("[Error:") and s.endswith("]"):
        inner = s[7:-1].strip()  # strip "[Error:" and "]"
        return inner if inner else "Extraction failed"
    return s if s else "Extraction failed"
