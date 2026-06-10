"""Configuration settings for Document Text Extractor.

This module contains all configuration constants and utility functions
for initializing external service clients and token encodings.
All configuration values are loaded from .env file in the project root.
"""

import logging
import os
from typing import List, Optional

import tiktoken
from openai import OpenAI

# ============================================================================
# Environment Variable Loading
# ============================================================================

# Get the directory where this config file is located
_CONFIG_DIR: str = os.path.dirname(os.path.abspath(__file__))
# Get the project root (parent of config directory)
_PROJECT_ROOT: str = os.path.dirname(_CONFIG_DIR)

# Load .env file from project root directory
# This is required - all configuration must come from .env file
try:
    from dotenv import load_dotenv
    env_path = os.path.join(_PROJECT_ROOT, ".env")
    if not os.path.exists(env_path):
        raise FileNotFoundError(
            f".env file not found at {env_path}. "
            "Please create .env file with all required configuration values."
        )
    load_dotenv(dotenv_path=env_path)
except ImportError:
    raise ImportError(
        "python-dotenv package is required. "
        "Please install it using: pip install python-dotenv"
    )

# ============================================================================
# Helper function to get required environment variables
# ============================================================================

def get_required_env(key: str) -> str:
    """Get required environment variable from .env file.
    
    Args:
        key: Environment variable name.
        
    Returns:
        str: Environment variable value.
        
    Raises:
        ValueError: If environment variable is not set in .env file.
    """
    value = os.getenv(key)
    if value is None:
        raise ValueError(
            f"Required environment variable '{key}' is not set in .env file. "
            f"Please add {key}=<value> to your .env file."
        )
    return value


def get_required_env_int(key: str) -> int:
    """Get required integer environment variable from .env file.
    
    Args:
        key: Environment variable name.
        
    Returns:
        int: Environment variable value as integer.
        
    Raises:
        ValueError: If environment variable is not set or cannot be converted to int.
    """
    value = get_required_env(key)
    try:
        return int(value)
    except ValueError:
        raise ValueError(
            f"Environment variable '{key}' must be a valid integer. "
            f"Current value: '{value}'"
        )


# ============================================================================
# Model Configuration Constants
# ============================================================================

MODEL: str = get_required_env("MODEL")
"""AI model name to use for text extraction and processing."""

BASE_URL: str = get_required_env("BASE_URL")
"""Base URL for OpenAI-compatible API endpoint. Includes /v1 path."""

API_KEY: str = get_required_env("API_KEY")
"""API key for OpenAI-compatible API endpoint."""

FASTAPI_PORT: int = get_required_env_int("FASTAPI_PORT")
"""Port number for FastAPI server."""

FASTAPI_HOST: str = get_required_env("FASTAPI_HOST")
"""Host address for FastAPI server."""

# ============================================================================
# Token Limit Configuration Constants
# ============================================================================

MODEL_MAX_TOKENS: int = get_required_env_int("MODEL_MAX_TOKENS")
"""Maximum context length supported by the AI model."""

DYNAMIC_EXTRACTED_TEXT_LIMIT: int = get_required_env_int("DYNAMIC_EXTRACTED_TEXT_LIMIT")
"""Maximum tokens for extracted text. Reserves space for prompts."""

PROMPT_RESERVE_TOKENS: int = get_required_env_int("PROMPT_RESERVE_TOKENS")
"""Number of tokens reserved for prompt construction."""

# ============================================================================
# File Upload Configuration
# ============================================================================

MAX_FILE_SIZE_MB: int = get_required_env_int("MAX_FILE_SIZE_MB")
"""Maximum file size for uploads in megabytes."""

# ============================================================================
# CORS Configuration
# ============================================================================

def get_cors_origins() -> List[str]:
    """Get CORS allowed origins from environment variable in .env file.
    
    Returns:
        List[str]: List of allowed origins.
    """
    cors_origins_env = get_required_env("CORS_ORIGINS")
    environment = get_required_env("ENVIRONMENT").lower()
    
    if cors_origins_env == "*" or not cors_origins_env:
        if environment == "production":
            logging.warning(
                "CORS_ORIGINS is set to '*' in production. "
                "This is insecure. Please set specific origins."
            )
        return ["*"]
    
    # Split by comma and strip whitespace
    origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
    return origins if origins else ["*"]

CORS_ORIGINS: List[str] = get_cors_origins()
"""List of allowed CORS origins."""

# ============================================================================
# Logging Configuration
# ============================================================================

LOG_LEVEL: str = get_required_env("LOG_LEVEL")
"""Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)."""

LOG_FILE: str = get_required_env("LOG_FILE")
"""Path to the log file."""

ENVIRONMENT: str = get_required_env("ENVIRONMENT")
"""Environment name (development, staging, production)."""

# ============================================================================
# File Path Configuration
# ============================================================================

# Template file in project root
TEMPLATES_FILE: str = os.path.join(_PROJECT_ROOT, "templates.json")
"""Absolute path to the templates JSON file."""

# CV File Manager paths
CV_FILE_MANAGER_ROOT: str = os.path.join(_PROJECT_ROOT, "app")  # For local development
# CV_FILE_MANAGER_ROOT: str = os.path.join(_PROJECT_ROOT) # For production
"""Root path for app directory (data/workspaces, uploads, etc.)."""

UPLOADS_FOLDER: str = os.path.join(
    CV_FILE_MANAGER_ROOT, "data", "Workspaces", "uploads"
)
"""Absolute path to uploads folder containing JOBID folders."""

INPUT_JSON_FILES_FOLDER: str = os.path.join(
    CV_FILE_MANAGER_ROOT, "data", "Workspaces", "inputJsonFiles"
)
"""Absolute path to inputJsonFiles folder for JOBID.json output files."""

FAILURE_CASES_FOLDER: str = os.path.join(
    CV_FILE_MANAGER_ROOT, "data", "Workspaces", "failureCases"
)
"""Absolute path to failureCases folder for failed validation JOBID.json files."""

EMBEDDED_IMAGES_BASE_FOLDER: str = os.path.join(
    CV_FILE_MANAGER_ROOT, "data", "Workspaces", "Embedded Images"
)
"""Root folder for persisted embedded images from batch jobs (domain/jobid subfolders)."""


def _parse_optional_bool_env(*keys: str, default: bool = False) -> bool:
    """Return True if the first set env among keys is a truthy string."""
    raw: Optional[str] = None
    for key in keys:
        v = os.getenv(key)
        if v is not None and v.strip() != "":
            raw = v
            break
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


EMBEDDED_IMAGE_STORE: bool = _parse_optional_bool_env(
    "EMBEDDED_IMAGE_STORE",
    "embedded_image_store",
    default=False,
)
"""When True and batch supplies a save directory, PDF/DOCX embedded images are written to disk."""

_EMBEDDED_IMAGE_COUNT_CEILING: int = 100


def _parse_embedded_image_count() -> int:
    """Max embedded images to process per PDF page (and per DOCX file for flat extractors)."""
    raw: Optional[str] = None
    for key in ("EMBEDDED_IMAGE_COUNT", "Embedded_Image_Count"):
        v = os.getenv(key)
        if v is not None and v.strip() != "":
            raw = v
            break
    if raw is None:
        return 3
    try:
        n = int(raw.strip())
    except ValueError:
        return 3
    return max(1, min(n, _EMBEDDED_IMAGE_COUNT_CEILING))


EMBEDDED_IMAGE_COUNT: int = _parse_embedded_image_count()
"""PDF: max FPDF_PAGEOBJ_IMAGE objects OCR'd per text-rich page. DOCX: max images per file (no page map)."""


# ============================================================================
# Document Metadata API Configuration
# ============================================================================

DOC_METADATA_SERVICE_BASE_URL: str = get_required_env("DOC_METADATA_SERVICE_BASE_URL")
"""Base URL for document metadata service (e.g., http://10.4.10.182:8096 / http://3.151.229.56:8096)."""

def _get_auth_token_secret_key() -> str:
    """Load and validate AUTH_TOKEN_SECRET_KEY (stripped, non-empty)."""
    value = get_required_env("AUTH_TOKEN_SECRET_KEY").strip()
    if not value:
        raise ValueError(
            "AUTH_TOKEN_SECRET_KEY is set but empty after stripping whitespace. "
            "Use a non-empty value in .env (no spaces around =, or quote the value)."
        )
    return value


AUTH_TOKEN_SECRET_KEY: str = _get_auth_token_secret_key()
"""Secret key used to validate JWT auth tokens sent by callers in Authorization header."""

def _parse_template_cache_ttl(default: int = 3600) -> int:
    """Parse TEMPLATE_CACHE_TTL as positive integer with safe fallback."""
    raw = os.getenv("TEMPLATE_CACHE_TTL")
    if raw is None:
        return default

    try:
        ttl = int(raw.strip())
    except (TypeError, ValueError):
        logging.warning(
            "Invalid TEMPLATE_CACHE_TTL value '%s'; using default %s seconds.",
            raw,
            default,
        )
        return default

    if ttl <= 0:
        logging.warning(
            "Non-positive TEMPLATE_CACHE_TTL value '%s'; using default %s seconds.",
            raw,
            default,
        )
        return default

    return ttl

# Optional: Template cache TTL in seconds (default: 3600 = 1 hour)
TEMPLATE_CACHE_TTL: int = _parse_template_cache_ttl(default=3600)
"""Template cache time-to-live in seconds. Default: 3600 (1 hour)."""

# ============================================================================
# AIP Status API Configuration
# ============================================================================

AIP_STATUS_URL: str = (os.getenv("AIP_STATUS_URL") or "http://localhost:3000").rstrip("/")
"""Base URL for AIP status reporting service (POST /api/status)."""

STATUS_REPORTING_ENABLED: bool = _parse_optional_bool_env(
    "STATUS_REPORTING_ENABLED",
    default=False,
)
"""When True, extract-template batch jobs POST progress to AIP_STATUS_URL."""

EMPTY_FIELD_HANDLING: bool = _parse_optional_bool_env(
    "EMPTY_FIELD_HANDLING",
    default=False,
)
"""When True, omit empty/unmapped fields from /extract-template and /batch/extract-template responses."""

# ============================================================================
# Module-Level Cached Instances
# ============================================================================

_token_encoding: Optional[tiktoken.Encoding] = None
"""Cached tiktoken encoding instance for token counting."""

_openai_client: Optional[OpenAI] = None
"""Cached OpenAI client instance."""


def get_token_encoding() -> tiktoken.Encoding:
    """Get or create tiktoken encoding using cl100k_base.
    
    Directly uses cl100k_base encoding (GPT-4 compatible) for token counting.
    
    Returns:
        tiktoken.Encoding: The encoding instance for token counting.
        
    Raises:
        Exception: If cl100k_base encoding cannot be initialized.
    """
    global _token_encoding
    
    if _token_encoding is None:
        try:
            logging.info("Initializing tiktoken encoding with 'cl100k_base'.")
            _token_encoding = tiktoken.get_encoding("cl100k_base")
            logging.info("Successfully initialized tiktoken encoding 'cl100k_base'.")
        except Exception as e:
            logging.error(
                f"Failed to initialize tiktoken encoding 'cl100k_base': {str(e)}."
            )
            raise
    
    return _token_encoding


def get_openai_client() -> OpenAI:
    """Get or create OpenAI client instance.
    
    Creates a singleton OpenAI client instance configured with the
    API key and base URL from configuration. Subsequent calls return
    the same cached instance.
    
    The client is configured with:
    - Timeout: (10.0, 120.0) seconds - (connect_timeout, read_timeout)
      This provides a default timeout for any API calls that don't specify
      their own timeout. Individual API calls can override this with their
      own timeout values.
    - Max retries: 0 (retries are handled at the service layer)
      The service layer in ai_service.py has comprehensive retry logic
      with proper error handling, so SDK-level retries are disabled to
      prevent duplicate retry attempts.
    
    Note:
        When API calls specify their own timeout parameter (e.g., timeout=120),
        it overrides this client-level timeout. The call-level timeout is
        treated as a total timeout (not separate connect/read).
    
    Returns:
        OpenAI: Configured OpenAI client instance.
        
    Raises:
        Exception: If client initialization fails (rare, as this
            only sets configuration values).
    """
    global _openai_client
    
    if _openai_client is None:
        try:
            _openai_client = OpenAI(
                api_key=API_KEY,
                base_url=BASE_URL,
                timeout=(10.0, 120.0),  # (connect_timeout, read_timeout) in seconds
                max_retries=0  # Disable SDK retries - we handle retries at service layer
            )
        except Exception as e:
            logging.error(f"Failed to initialize OpenAI client: {str(e)}")
            raise
    
    return _openai_client

