"""Template management service.

This module provides template management functionality for document types.
Fetches templates from external document metadata service APIs.
Maintains backward compatibility with function-based API.
"""

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from config import DOC_METADATA_SERVICE_BASE_URL, TEMPLATE_CACHE_TTL
from services.api_client import DocMetadataClient


class TemplateManager:
    """Manages document templates for structured data extraction.
    
    Fetches templates from external document metadata service APIs.
    Implements caching to reduce API calls and improve performance.
    
    Attributes:
        templates: Dictionary mapping document type names to template data.
                  Each template contains 'description' and 'keys' fields.
        _api_client: Document metadata API client instance.
        _doc_type_id_map: Mapping from normalized document type name to API ID.
        _cache: Cache for document types and their indices.
        _cache_timestamps: Timestamps for cache entries.
    """
    
    def __init__(self, api_client: Optional[DocMetadataClient] = None) -> None:
        """Initialize TemplateManager.
        
        Args:
            api_client: Optional DocMetadataClient instance. If None, creates a new one.
        """
        if api_client is None:
            self._api_client = DocMetadataClient(
                doc_metadata_base_url=DOC_METADATA_SERVICE_BASE_URL,
            )
        else:
            self._api_client = api_client

        self.templates: Dict[str, Dict[str, Any]] = {}
        self._doc_type_id_map: Dict[str, str] = {}  # normalized_name -> API ID
        self._cache: Dict[str, Any] = {}  # Cache for API responses
        self._cache_timestamps: Dict[str, float] = {}  # Cache timestamps
        self._cache_ttl = TEMPLATE_CACHE_TTL
        self._lock = threading.RLock()
    
    def _normalize_document_type(self, document_type: str) -> str:
        """Normalize document type name.
        
        Converts to lowercase, replaces spaces with underscores,
        removes invalid characters, and trims underscores.
        
        Args:
            document_type: Raw document type name.
            
        Returns:
            str: Normalized document type name.
        """
        normalized = document_type.strip().lower()
        normalized = re.sub(r'[\s_]+', '_', normalized)
        normalized = re.sub(r'[^a-z0-9_]', '', normalized)
        normalized = normalized.strip('_')
        return normalized
    
    def _normalize_key(self, key: str) -> str:
        """Normalize a template key name.
        
        Args:
            key: Raw key name.
            
        Returns:
            str: Normalized key name.
        """
        cleaned = key.strip().lower()
        cleaned = re.sub(r'[\s_]+', '_', cleaned)
        cleaned = re.sub(r'[^a-z0-9_]', '', cleaned)
        cleaned = cleaned.strip('_')
        return cleaned

    def normalize_document_type(self, document_type: str) -> str:
        """Normalize document type name (public API).
        
        Same logic as _normalize_document_type for use by endpoints and callers.
        """
        return self._normalize_document_type(document_type)

    def normalize_key(self, key: str) -> str:
        """Normalize a template key name (public API).
        
        Same logic as _normalize_key for use by extraction and callers.
        """
        return self._normalize_key(key)

    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if a cache entry is still valid.
        
        Args:
            cache_key: Cache key to check.
            
        Returns:
            bool: True if cache entry exists and is valid, False otherwise.
        """
        with self._lock:
            if cache_key not in self._cache:
                return False
            timestamp = self._cache_timestamps.get(cache_key, 0)
            return (time.time() - timestamp) < self._cache_ttl
    
    def _get_from_cache(self, cache_key: str) -> Optional[Any]:
        """Get value from cache if valid.
        
        Args:
            cache_key: Cache key.
            
        Returns:
            Optional[Any]: Cached value if valid, None otherwise.
        """
        with self._lock:
            if self._is_cache_valid(cache_key):
                return self._cache[cache_key]
            return None
    
    def _set_cache(self, cache_key: str, value: Any) -> None:
        """Set value in cache with current timestamp.
        
        Args:
            cache_key: Cache key.
            value: Value to cache.
        """
        with self._lock:
            self._cache[cache_key] = value
            self._cache_timestamps[cache_key] = time.time()

    def _build_template_keys(self, indices: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build normalized template keys from document-type indices."""
        keys: List[Dict[str, Any]] = []
        for idx in indices:
            key_id = idx.get("id", "")
            index_id = str(idx.get("index_id", "")).strip()
            key_name = idx.get("name", "")
            required = idx.get("required", "0")

            if key_name:
                normalized_key_name = self._normalize_key(key_name)
                if normalized_key_name and index_id:
                    keys.append({
                        "id": str(key_id),
                        "index_id": index_id,
                        "name": normalized_key_name,
                        "required": required == "1"
                    })
                elif normalized_key_name:
                    logging.warning(
                        "Skipping template key '%s' because index_id is missing",
                        normalized_key_name,
                    )
        return keys
    
    def load_templates(self, auth_token: str) -> bool:
        """Load templates from document metadata service APIs.
        
        Fetches all document types from API 1 and builds the templates
        dictionary. Caches the results for performance.
        
        Args:
            auth_token: Caller-provided JWT token for document metadata API.
        
        Returns:
            bool: True if templates were loaded successfully, False otherwise.
        """
        with self._lock:
            return self._load_templates_impl(auth_token)

    def _load_templates_impl(self, auth_token: str) -> bool:
        """Implementation of load_templates (call with _lock held)."""
        try:
            # Check cache first
            cached_doc_types = self._get_from_cache("document_types")
            if cached_doc_types is not None:
                logging.debug("Using cached document types")
                doc_types = cached_doc_types
            else:
                # Fetch from API
                logging.info("Fetching document types from API...")
                doc_types = self._api_client.get_document_types(auth_token)
                
                if not doc_types:
                    logging.warning("No document types fetched from API")
                    # Keep existing templates if API fails
                    if not self.templates:
                        self.templates.clear()
                    return False
                
                # Cache the result
                self._set_cache("document_types", doc_types)
            
            # Build templates dictionary and ID mapping
            new_templates: Dict[str, Dict[str, Any]] = {}
            new_id_map: Dict[str, str] = {}
            
            for doc_type in doc_types:
                doc_type_id = doc_type.get("id")
                doc_type_name = doc_type.get("name", "")
                
                if not doc_type_id or not doc_type_name:
                    continue
                
                # Normalize document type name
                normalized_name = self._normalize_document_type(doc_type_name)
                
                if not normalized_name:
                    continue
                
                # Store mapping
                new_id_map[normalized_name] = str(doc_type_id)
                
                # Initialize template structure (keys will be fetched on demand)
                new_templates[normalized_name] = {
                    "id": str(doc_type_id),  # Store document type ID
                    "description": doc_type_name,  # Use original name as description
                    "keys": []  # Will be populated when get_template_keys is called
                }
            
            # Update internal state
            self.templates.clear()
            self.templates.update(new_templates)
            self._doc_type_id_map.clear()
            self._doc_type_id_map.update(new_id_map)
            
            logging.info(f"Loaded {len(self.templates)} document templates from API")
            return True
            
        except Exception as e:
            logging.error(f"Error loading templates from API: {str(e)}", exc_info=True)
            # Keep existing templates if available
            if not self.templates:
                self.templates.clear()
            return False
    
    def get_template_keys(self, document_type: str, auth_token: str) -> List[Dict[str, Any]]:
        """Get extraction keys for a specific document type.
        
        Fetches keys from API 2 if not cached. Caches results for performance.
        Returns keys with id, name, and required fields.
        
        Args:
            document_type: The document type name (normalized).
            auth_token: Caller-provided JWT token for document metadata API.
            
        Returns:
            List[Dict[str, Any]]: List of key dictionaries with 'id', 'name', and 'required' fields.
                      Returns empty list if document type not found.
        """
        with self._lock:
            # Normalize document type
            normalized_type = self._normalize_document_type(document_type)
            
            if not normalized_type or normalized_type not in self.templates:
                return []
            
            template = self.templates[normalized_type]
            cache_key = f"indices_{normalized_type}"

            # Check cache first so TTL controls key freshness.
            cached_indices = self._get_from_cache(cache_key)
            if cached_indices is not None:
                logging.debug(f"Using cached indices for document type: {normalized_type}")
                keys = self._build_template_keys(cached_indices)
                template["keys"] = keys
                return keys

            # If cache expired, clear stale keys persisted in template map.
            template["keys"] = []
            
            # Fetch from API
            doc_type_id = self._doc_type_id_map.get(normalized_type)
            if not doc_type_id:
                logging.warning(f"Document type ID not found for: {normalized_type}")
                return []
            
            try:
                logging.debug(f"Fetching indices for document type: {normalized_type} (ID: {doc_type_id})")
                indices = self._api_client.get_document_type_indices(doc_type_id, auth_token)
                
                if not indices:
                    logging.warning(f"No indices fetched for document type: {normalized_type}")
                    return []
                
                # Cache the indices
                self._set_cache(cache_key, indices)
                
                # Extract and normalize keys with id, index_id, name, and required
                keys = self._build_template_keys(indices)
                
                # Store in template
                template["keys"] = keys
                
                logging.debug(f"Fetched {len(keys)} keys for document type: {normalized_type}")
                return keys
                
            except Exception as e:
                logging.error(
                    f"Error fetching indices for document type {normalized_type}: {str(e)}",
                    exc_info=True
                )
                return []
    
    def get_template_key_names(self, document_type: str, auth_token: str) -> List[str]:
        """Get extraction key names only (for backward compatibility with extraction).
        
        Args:
            document_type: The document type name (normalized).
            auth_token: Caller-provided JWT token for document metadata API.
            
        Returns:
            List[str]: List of key names (normalized).
        """
        keys = self.get_template_keys(document_type, auth_token)
        return [key.get("name", "") for key in keys if isinstance(key, dict) and key.get("name")]
    
    def get_available_template_types(self) -> List[str]:
        """Get list of all available document types.
        
        Returns:
            List[str]: List of document type names.
        """
        with self._lock:
            return list(self.templates.keys())
    
    def get_template_description(self, document_type: str) -> str:
        """Get description for a specific document type.
        
        Args:
            document_type: The document type name (normalized).
            
        Returns:
            str: Template description. Returns empty string if not found.
        """
        with self._lock:
            normalized_type = self._normalize_document_type(document_type)
            if normalized_type in self.templates:
                return self.templates[normalized_type].get("description", "")
            return ""

    def get_doc_type_id(self, document_type: str) -> Optional[str]:
        """Get document type ID (from getDocTypes API) for a normalized document type.
        
        Args:
            document_type: The document type name (normalized, e.g. 'invoice').
            
        Returns:
            Optional[str]: The doc type ID string, or None if not found.
        """
        with self._lock:
            normalized_type = self._normalize_document_type(document_type)
            doc_type_id = self._doc_type_id_map.get(normalized_type)
            if doc_type_id is not None:
                return str(doc_type_id)
            if normalized_type in self.templates:
                return str(self.templates[normalized_type].get("id", "")) or None
            return None
    
    def get_template_by_id(self, template_id: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Get template by ID.
        
        Finds a template by its ID and returns both the normalized name and template data.
        
        Args:
            template_id: The template ID (as string).
            
        Returns:
            Optional[Tuple[str, Dict[str, Any]]]: Tuple of (normalized_name, template_data) if found,
                                                  None otherwise.
        """
        if not template_id:
            return None
        with self._lock:
            template_id_str = str(template_id).strip()
            for normalized_name, template_data in self.templates.items():
                if isinstance(template_data, dict):
                    template_id_in_data = str(template_data.get("id", "")).strip()
                    if template_id_in_data == template_id_str:
                        return (normalized_name, template_data)
            return None
    
    def reload_templates(self, auth_token: str) -> Dict[str, Dict[str, Any]]:
        """Reload templates from API.
        
        Clears cache and fetches fresh data from APIs.
        
        Args:
            auth_token: Caller-provided JWT token for document metadata API.
        
        Returns:
            Dict[str, Dict[str, Any]]: The reloaded templates dictionary.
        """
        with self._lock:
            self._cache.clear()
            self._cache_timestamps.clear()
            self._load_templates_impl(auth_token)
            return dict(self.templates)


# ============================================================================
# Global singleton instance for backward compatibility
# ============================================================================

_template_manager: Optional[TemplateManager] = None


def _get_template_manager(api_client: Optional[DocMetadataClient] = None) -> TemplateManager:
    """Get or create the global template manager instance.
    
    Args:
        api_client: Optional DocMetadataClient to use. Only used if template manager
                   doesn't exist yet. If None and manager doesn't exist, creates a new client.
    
    Returns:
        TemplateManager: The global template manager instance.
    """
    global _template_manager
    if _template_manager is None:
        _template_manager = TemplateManager(api_client=api_client)
    return _template_manager


# Expose templates dictionary for backward compatibility
TEMPLATES: Dict[str, Dict[str, Any]] = {}


def _sync_templates() -> None:
    """Synchronize global TEMPLATES with template manager."""
    TEMPLATES.clear()
    TEMPLATES.update(_get_template_manager().templates)


# ============================================================================
# Function-based API for backward compatibility
# ============================================================================

def load_templates(api_client: Optional[DocMetadataClient] = None, auth_token: Optional[str] = None) -> bool:
    """Load templates from document metadata service APIs.
    
    Backward compatibility function that delegates to TemplateManager.
    Requires auth_token for document metadata API access.
    
    Args:
        api_client: Optional DocMetadataClient to use. Only used if template manager
                   doesn't exist yet.
        auth_token: Caller-provided JWT token. Required to fetch templates.
    
    Returns:
        bool: True if templates were loaded successfully, False otherwise.
    """
    if not auth_token:
        logging.warning("load_templates called without auth_token; cannot fetch from API")
        return False
    result = _get_template_manager(api_client=api_client).load_templates(auth_token)
    _sync_templates()
    return result


def get_template_keys(document_type: str, auth_token: str) -> List[Dict[str, Any]]:
    """Get keys for a specific document type.
    
    Backward compatibility function that delegates to TemplateManager.
    
    Args:
        document_type: The document type name.
        auth_token: Caller-provided JWT token for document metadata API.
        
    Returns:
        List[Dict[str, Any]]: List of key dictionaries with 'id', 'name', and 'required' fields.
    """
    result = _get_template_manager().get_template_keys(document_type, auth_token)
    # Sync templates after keys are loaded
    _sync_templates()
    return result


def get_template_key_names(document_type: str, auth_token: str) -> List[str]:
    """Get extraction key names only (for backward compatibility with extraction).
    
    Backward compatibility function that delegates to TemplateManager.
    
    Args:
        document_type: The document type name.
        auth_token: Caller-provided JWT token for document metadata API.
        
    Returns:
        List[str]: List of key names (normalized).
    """
    return _get_template_manager().get_template_key_names(document_type, auth_token)


def get_available_template_types() -> List[str]:
    """Get list of all available document types.
    
    Backward compatibility function that delegates to TemplateManager.
    
    Returns:
        List[str]: List of document type names.
    """
    return _get_template_manager().get_available_template_types()


def get_template_description(document_type: str) -> str:
    """Get description for a specific document type.
    
    Backward compatibility function that delegates to TemplateManager.
    
    Args:
        document_type: The document type name.
        
    Returns:
        str: Template description.
    """
    return _get_template_manager().get_template_description(document_type)


def get_doc_type_id(document_type: str) -> Optional[str]:
    """Get document type ID for a normalized document type.
    
    Backward compatibility function that delegates to TemplateManager.
    
    Args:
        document_type: The document type name (normalized).
        
    Returns:
        Optional[str]: The doc type ID string, or None if not found.
    """
    return _get_template_manager().get_doc_type_id(document_type)


def reload_templates(auth_token: str) -> Dict[str, Dict[str, Any]]:
    """Reload templates from API.
    
    Backward compatibility function that delegates to TemplateManager.
    
    Args:
        auth_token: Caller-provided JWT token for document metadata API.
    
    Returns:
        Dict[str, Dict[str, Any]]: The reloaded templates dictionary.
    """
    result = _get_template_manager().reload_templates(auth_token)
    _sync_templates()
    return result


def get_template_by_id(template_id: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Get template by ID.
    
    Backward compatibility function that delegates to TemplateManager.
    
    Args:
        template_id: The template ID (as string).
        
    Returns:
        Optional[Tuple[str, Dict[str, Any]]]: Tuple of (normalized_name, template_data) if found,
                                              None otherwise.
    """
    return _get_template_manager().get_template_by_id(template_id)


def normalize_document_type(document_type: str) -> str:
    """Normalize document type name for validation and lookup.
    
    Converts to lowercase, replaces spaces with underscores, removes invalid
    characters, and trims underscores. Use when comparing or storing
    user-provided document_type so it matches template_manager keys.
    
    Args:
        document_type: Raw document type name (e.g. 'Sales Invoice').
        
    Returns:
        str: Normalized document type name (e.g. 'sales_invoice').
    """
    return _get_template_manager().normalize_document_type(document_type)


def normalize_key(key: str) -> str:
    """Normalize a template key name for extraction and validation.
    
    Same normalization as template keys so LLM response keys can be
    matched to template key names.
    
    Args:
        key: Raw key name (e.g. 'Invoice Number').
        
    Returns:
        str: Normalized key name (e.g. 'invoice_number').
    """
    return _get_template_manager().normalize_key(key)


# Templates are loaded on first request that provides a valid auth token
# (e.g. via reload_templates(auth_token) or load_templates(auth_token=...)).
# No template load at module init.
