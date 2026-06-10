"""AI service for OCR and document processing"""

from .ai_service import (
    extract_with_ai,
    detect_document_type,
    extract_structured_data,
    extract_dynamic_key_value_pairs,
    get_last_dynamic_extraction_meta,
    get_last_structured_extraction_meta,
    summarize_text,
)

__all__ = [
    "extract_with_ai",
    "detect_document_type",
    "extract_structured_data",
    "extract_dynamic_key_value_pairs",
    "get_last_dynamic_extraction_meta",
    "get_last_structured_extraction_meta",
    "summarize_text",
]

