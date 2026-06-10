"""FastAPI dependencies for auth and shared request handling."""

import logging

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config import AUTH_TOKEN_SECRET_KEY
from utils.auth import validate_auth_token

# Security scheme: Bearer token in Authorization header
_http_bearer = HTTPBearer()


def get_validated_auth_token(
    credentials: HTTPAuthorizationCredentials = Depends(_http_bearer),
) -> str:
    """Extract and validate the Bearer token from the request.

    Reads Authorization header, verifies the JWT with AUTH_TOKEN_SECRET_KEY,
    and returns the raw token string for use in doc-metadata and template calls.

    Returns:
        The validated auth token string.

    Raises:
        HTTPException: 401 if header is missing, not Bearer, or token is invalid/expired.
    """
    token = credentials.credentials
    if not token or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or empty Bearer token",
        )
    try:
        validate_auth_token(token.strip(), AUTH_TOKEN_SECRET_KEY)
        return token.strip()
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Auth token has expired",
        )
    except jwt.InvalidTokenError as e:
        logging.debug("JWT validation failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid auth token",
        )
