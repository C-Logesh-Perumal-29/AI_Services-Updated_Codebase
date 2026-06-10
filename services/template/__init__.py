"""Template management service"""

from .template_manager import (
    load_templates,
    get_template_keys,
    get_template_key_names,
    get_available_template_types,
    get_template_description,
    get_doc_type_id,
    reload_templates,
    get_template_by_id,
    normalize_document_type,
    normalize_key,
    TEMPLATES,
)

__all__ = [
    "load_templates",
    "get_template_keys",
    "get_template_key_names",
    "get_available_template_types",
    "get_template_description",
    "get_doc_type_id",
    "reload_templates",
    "get_template_by_id",
    "normalize_document_type",
    "normalize_key",
    "TEMPLATES",
]

