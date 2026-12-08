"""API-key auth for the service (D-001, ARCHITECTURE §8.2).

Why an API key: the caller is the lender's loan system, not a person, and the audit log
holds sensitive decisions. A shared key per client is the standard machine-to-machine
gate; OAuth2/OIDC is the documented production path (D-001 option 3).

Rules, each from D-001:
- keys come only from the env var VERIREASON_API_KEYS, comma-separated, so a new key can
  be added before the old one is removed (rotation without downtime);
- the header is compared with hmac.compare_digest against EVERY configured key, with no
  early exit, so the response time does not reveal how much of a key was right, or
  which key matched;
- a missing or wrong key gives 401 {"detail": "Unauthorized"}, with nothing about why;
- no keys configured = nobody gets in (fail closed);
- what the rest of the service sees is a short key id, sha256(key)[:8], never the key.
"""

import hashlib
import hmac
import os

from fastapi import Header, HTTPException, status

API_KEYS_ENV = "VERIREASON_API_KEYS"
KEY_ID_CHARS = 8  # D-001: "first 8 chars of a SHA-256 of the key"


def load_keys() -> list[str]:
    """The configured keys, read from the environment on every call.

    Blank entries ("a,,b", a trailing comma, an unset variable) are dropped: an empty
    string must never be a valid key.
    """
    raw = os.environ.get(API_KEYS_ENV, "")
    keys = []
    for part in raw.split(","):
        key = part.strip()
        if key:
            keys.append(key)
    return keys


def key_id(key: str) -> str:
    """The audit log's client id: the first 8 hex chars of sha256(key)."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:KEY_ID_CHARS]


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """FastAPI dependency: the caller's key id, or 401 (D-001).

    The loop never breaks early: every key is compared, whatever the result so far.
    Bytes, not str: compare_digest rejects non-ASCII str, and a caller's header could
    contain anything.
    """
    unauthorized = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized")
    if not x_api_key:
        raise unauthorized
    given = x_api_key.encode("utf-8")
    matched = False
    for key in load_keys():
        if hmac.compare_digest(given, key.encode("utf-8")):
            matched = True
    if not matched:
        raise unauthorized
    return key_id(x_api_key)
