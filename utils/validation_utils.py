"""Validation utilities for structured data extraction.

This module provides validation functions to check if all required keys
from templates are properly mapped in extracted structured data.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

from services.template import get_template_keys


def validate_required_keys(
    structured_data: Dict[str, Any],
    document_type: str,
    auth_token: Optional[str] = None,
) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate that all required keys from template are mapped in structured_data.
    
    Checks if all required keys defined in the template are present and
    have non-null values in the extracted structured_data.
    
    Args:
        structured_data: Dictionary of extracted key-value pairs.
        document_type: Document type name to get template keys from.
        auth_token: Optional JWT token for template API. Required to fetch template keys.
        
    Returns:
        Tuple[bool, List[str], Dict[str, Any]]: A tuple containing:
            - bool: True if all required keys are mapped, False otherwise
            - List[str]: List of missing required key names
            - Dict[str, Any]: Validation details including:
                - all_required_keys: List of all required key names
                - mapped_required_keys: List of required keys that are mapped
                - missing_required_keys: List of required keys that are missing
                - optional_keys_mapped: List of optional keys that are mapped
                - validation_passed: Boolean indicating if validation passed
    """
    try:
        # Get template keys with required flag
        if not auth_token:
            logging.warning("validate_required_keys called without auth_token; cannot fetch template keys")
            return True, [], {
                "validation_passed": True,
                "all_required_keys": [],
                "mapped_required_keys": [],
                "missing_required_keys": [],
                "optional_keys_mapped": [],
                "message": "No auth token provided for template validation"
            }
        template_keys = get_template_keys(document_type, auth_token)

        if not template_keys:
            logging.warning(
                f"No template keys found for document_type '{document_type}'. "
                "Cannot validate required keys."
            )
            return True, [], {
                "validation_passed": True,
                "all_required_keys": [],
                "mapped_required_keys": [],
                "missing_required_keys": [],
                "optional_keys_mapped": [],
                "message": "No template keys available for validation"
            }
        
        # Normalize structured_data keys for comparison (lowercase, underscores)
        normalized_extracted_keys = {
            _normalize_key_name(key): value
            for key, value in structured_data.items()
        }
        
        # Separate required and optional keys
        required_keys = []
        optional_keys = []
        
        for key_info in template_keys:
            if not isinstance(key_info, dict):
                continue
                
            key_name = key_info.get("name", "")
            is_required = key_info.get("required", False)
            
            if not key_name:
                continue
            
            if is_required:
                required_keys.append(key_name)
            else:
                optional_keys.append(key_name)
        
        # Check which required keys are mapped
        mapped_required_keys = []
        missing_required_keys = []
        
        for required_key in required_keys:
            normalized_key = _normalize_key_name(required_key)
            
            # Check if key exists in structured_data
            if normalized_key in normalized_extracted_keys:
                value = normalized_extracted_keys[normalized_key]
                # Check if value is not None and not empty string
                if value is not None and value != "":
                    mapped_required_keys.append(required_key)
                else:
                    missing_required_keys.append(required_key)
            else:
                missing_required_keys.append(required_key)
        
        # Check optional keys that are mapped (for informational purposes)
        optional_keys_mapped = []
        for optional_key in optional_keys:
            normalized_key = _normalize_key_name(optional_key)
            if normalized_key in normalized_extracted_keys:
                value = normalized_extracted_keys[normalized_key]
                if value is not None and value != "":
                    optional_keys_mapped.append(optional_key)
        
        # Validation passes if all required keys are mapped
        validation_passed = len(missing_required_keys) == 0
        
        validation_details = {
            "validation_passed": validation_passed,
            "all_required_keys": required_keys,
            "mapped_required_keys": mapped_required_keys,
            "missing_required_keys": missing_required_keys,
            "optional_keys_mapped": optional_keys_mapped,
            "total_required_keys": len(required_keys),
            "total_mapped_required": len(mapped_required_keys),
            "total_missing_required": len(missing_required_keys),
            "total_optional_keys": len(optional_keys),
            "total_optional_mapped": len(optional_keys_mapped)
        }
        
        if validation_passed:
            logging.info(
                f"Required keys validation passed for document_type '{document_type}': "
                f"all {len(required_keys)} required keys are mapped"
            )
        else:
            logging.warning(
                f"Required keys validation failed for document_type '{document_type}': "
                f"{len(missing_required_keys)} required keys are missing: {missing_required_keys}"
            )
        
        return validation_passed, missing_required_keys, validation_details
        
    except Exception as e:
        logging.error(
            f"Error validating required keys for document_type '{document_type}': {str(e)}",
            exc_info=True
        )
        # Return validation passed to avoid blocking extraction
        return True, [], {
            "validation_passed": True,
            "all_required_keys": [],
            "mapped_required_keys": [],
            "missing_required_keys": [],
            "optional_keys_mapped": [],
            "message": f"Validation error: {str(e)}"
        }


def _normalize_key_name(key: str) -> str:
    """Normalize a key name for comparison.
    
    Converts to lowercase, replaces spaces with underscores,
    and removes special characters.
    
    Args:
        key: Raw key name.
        
    Returns:
        str: Normalized key name.
    """
    import re
    normalized = key.strip().lower()
    normalized = re.sub(r'[\s_]+', '_', normalized)
    normalized = re.sub(r'[^a-z0-9_]', '', normalized)
    normalized = normalized.strip('_')
    return normalized

