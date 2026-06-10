"""FastAPI application setup.

This module initializes the FastAPI application with CORS middleware
and registers all API endpoints.
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import CORS_ORIGINS, ENVIRONMENT

# Create FastAPI application instance
app = FastAPI(
    title="Document Text Extractor API",
    description=(
        "Extract text from PDFs, DOCX, and images with accuracy scoring. "
        "Supports template-based structured data extraction and dynamic "
        "key-value pair extraction."
    ),
    version="2.0.0",
    docs_url="/docs" if ENVIRONMENT != "production" else None,
    redoc_url="/redoc" if ENVIRONMENT != "production" else None,
)

# CORS middleware configuration
# Uses environment variable CORS_ORIGINS or defaults to ["*"] for development
if ENVIRONMENT == "production" and "*" in CORS_ORIGINS:
    logging.warning(
        "CORS is configured to allow all origins in production. "
        "This is a security risk. Please set CORS_ORIGINS environment variable."
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Import endpoints to register routes (must be after app creation)
from . import endpoints  # noqa: F401, E402

