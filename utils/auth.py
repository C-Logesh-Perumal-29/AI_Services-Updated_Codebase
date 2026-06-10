"""JWT token validation for caller-provided auth tokens."""

import base64
import logging
from typing import Any, Dict

import jwt


# Try both common algorithms; issuer may use HS256 or HS512
JWT_ALGORITHMS = ["HS256", "HS512"]

# Required claims after decode (at least one of sub or userName; tenantId and roomId for payload shape)
REQUIRED_CLAIMS = ["tenantId", "roomId"]

# Allow 60s leeway on exp to avoid 401 from minor server/client clock skew
EXPIRATION_LEEWAY_SECONDS = 60


def _decode_with_key(token: str, key: Any, algorithms: list) -> Dict[str, Any]:
    """Decode and verify JWT with the given key (str or bytes) and algorithm list."""
    return jwt.decode(
        token,
        key,
        algorithms=algorithms,
        options={"verify_signature": True, "verify_exp": True},
        leeway=EXPIRATION_LEEWAY_SECONDS,
    )


def _validate_claims(payload: Dict[str, Any]) -> None:
    """Ensure payload has required claims (sub or userName; tenantId, roomId). Raises InvalidTokenError if not."""
    if not payload.get("sub") and not payload.get("userName"):
        raise jwt.InvalidTokenError("Missing required claim: sub or userName")
    for claim in REQUIRED_CLAIMS:
        if not payload.get(claim):
            raise jwt.InvalidTokenError(f"Missing required claim: {claim}")


def validate_auth_token(token: str, secret_key: str) -> Dict[str, Any]:
    """Verify a JWT token with the given secret key.

    Tries HS256 then HS512, then secret as-is (string), then base64-decoded bytes.
    After decode, validates required claims: at least one of sub or userName,
    and tenantId, roomId (payload shape from auth service).

    Args:
        token: Raw JWT token string (e.g. from Authorization: Bearer <token>).
        secret_key: Secret key used to sign the token (raw string or base64-encoded).

    Returns:
        Dict containing the decoded JWT payload.

    Raises:
        jwt.InvalidTokenError: If the token is invalid, expired, or signature verification fails.
    """
    last_error = None
    # Try with string secret (both algorithms)
    try:
        payload = _decode_with_key(token, secret_key, JWT_ALGORITHMS)
        _validate_claims(payload)
        return payload
    except jwt.ExpiredSignatureError:
        logging.debug("Auth token has expired")
        raise
    except jwt.InvalidTokenError as e:
        last_error = e
        logging.debug("Invalid auth token (string secret): %s", e)

    # Try with base64-decoded secret
    try:
        key_bytes = base64.b64decode(secret_key, validate=True)
        payload = _decode_with_key(token, key_bytes, JWT_ALGORITHMS)
        _validate_claims(payload)
        return payload
    except jwt.ExpiredSignatureError:
        logging.debug("Auth token has expired")
        raise
    except Exception as e:
        if last_error is not None:
            raise last_error
        raise e
