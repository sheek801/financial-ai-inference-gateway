import hashlib
import hmac
import json
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_text(canonical_json(value))


def keyed_hash(key: bytes, value: Any) -> str:
    """For values that could be guessed from a plain hash, such as account numbers."""
    return hmac.new(key, canonical_json(value).encode(), hashlib.sha256).hexdigest()
