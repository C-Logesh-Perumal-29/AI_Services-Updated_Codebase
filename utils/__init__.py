"""Utility functions module"""

from .file_utils import (
    cleanup_file,
    format_time,
    get_file_extension,
    ensure_directory_exists,
    is_supported_file,
)
from .token_utils import (
    estimate_token_count,
    split_text_into_chunks,
    merge_extraction_results,
)
from .image_utils import (
    compress_image,
    compress_image_aggressive,
)
from .accuracy import (
    calculate_native_extraction_accuracy,
    parse_ai_response_with_confidence,
    estimate_ai_confidence,
)
from .logging_utils import (
    setup_logging,
    save_to_csv,
    log_extraction_details,
)
from .docx_utils import (
    convert_docx_to_pdf_libreoffice,
)
from .validation_utils import (
    validate_required_keys,
)
from .extraction_utils import (
    is_extraction_error,
    parse_extraction_error_reason,
)
from .field_filter_utils import (
    apply_empty_field_handling_to_document_indices,
    apply_empty_field_handling_to_structured_data,
    filter_empty_document_indices,
    filter_empty_structured_data,
    is_empty_field_value,
)

__all__ = [
    "cleanup_file",
    "format_time",
    "get_file_extension",
    "ensure_directory_exists",
    "is_supported_file",
    "estimate_token_count",
    "split_text_into_chunks",
    "merge_extraction_results",
    "compress_image",
    "compress_image_aggressive",
    "calculate_native_extraction_accuracy",
    "parse_ai_response_with_confidence",
    "estimate_ai_confidence",
    "setup_logging",
    "save_to_csv",
    "log_extraction_details",
    "convert_docx_to_pdf_libreoffice",
    "validate_required_keys",
    "is_extraction_error",
    "parse_extraction_error_reason",
    "is_empty_field_value",
    "filter_empty_structured_data",
    "filter_empty_document_indices",
    "apply_empty_field_handling_to_structured_data",
    "apply_empty_field_handling_to_document_indices",
]

