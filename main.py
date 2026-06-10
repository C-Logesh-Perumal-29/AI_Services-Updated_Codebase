"""Main entry point for Document Text Extractor.

This module initializes the application, sets up logging, and starts the FastAPI server.
Templates are loaded on first request that provides a valid Bearer token (no sign-in at startup).
"""

import logging

import uvicorn

from api.main import app
from config import FASTAPI_HOST, FASTAPI_PORT
from utils.logging_utils import setup_logging


def main() -> None:
    """Main application entry point.

    Initializes the application by:
    1. Setting up logging
    2. Starting FastAPI server

    Templates and document metadata are loaded when a caller sends a valid
    Authorization: Bearer <token> with their request. No sign-in at startup.

    Note:
        This function runs the FastAPI server and blocks until interrupted.
    """
    setup_logging()

    print("=" * 80)
    print("Document Text Extractor API")
    print("=" * 80)
    print(f"FastAPI: http://{FASTAPI_HOST}:{FASTAPI_PORT}")
    print(f"API Docs: http://{FASTAPI_HOST}:{FASTAPI_PORT}/docs")
    print(f"Health: http://{FASTAPI_HOST}:{FASTAPI_PORT}/health")
    print("=" * 80)

    try:
        uvicorn.run(
            app,
            host=FASTAPI_HOST,
            port=FASTAPI_PORT,
            log_level="info"
        )
    except KeyboardInterrupt:
        logging.info("Application interrupted by user")
    except Exception as e:
        logging.error(f"Error starting FastAPI server: {str(e)}")
        raise


if __name__ == "__main__":
    main()
