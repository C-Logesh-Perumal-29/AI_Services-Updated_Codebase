"""Filter empty/unmapped fields from extract-template API responses."""

from typing import Any, Dict, List

from config.settings import EMPTY_FIELD_HANDLING


def is_empty_field_value(value: Any) -> bool:
    """Return True if a field value should be treated as empty/unmapped."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def filter_empty_structured_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of structured_data with empty keys removed."""
    if not data:
        return {}
    return {key: value for key, value in data.items() if not is_empty_field_value(value)}


def filter_empty_document_indices(indices: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return documentIndices with entries whose value is empty removed."""
    if not indices:
        return []
    return [item for item in indices if not is_empty_field_value(item.get("value"))]


def apply_empty_field_handling_to_structured_data(
    data: Dict[str, Any],
) -> Dict[str, Any]:
    """Apply EMPTY_FIELD_HANDLING to structured_data when enabled."""
    if not EMPTY_FIELD_HANDLING:
        return data
    return filter_empty_structured_data(data)


def apply_empty_field_handling_to_document_indices(
    indices: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Apply EMPTY_FIELD_HANDLING to documentIndices when enabled."""
    if not EMPTY_FIELD_HANDLING:
        return indices
    return filter_empty_document_indices(indices)
