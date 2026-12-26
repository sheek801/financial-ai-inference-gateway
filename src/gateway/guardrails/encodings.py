"""Finds readable text hidden in base64, hex or percent-encoding."""

import base64
import binascii
import re
from collections.abc import Iterator
from urllib.parse import unquote_to_bytes

_BASE64 = re.compile(r"[A-Za-z0-9+/_-]{11,}={0,2}")
_HEX = re.compile(r"(?:[0-9a-fA-F]{2}[\s:]?){8,}")
_PERCENT = re.compile(r"(?:[A-Za-z0-9._~+-]*%[0-9a-fA-F]{2}[A-Za-z0-9._~+-]*){4,}")


def _printable(raw: bytes) -> str | None:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return text if len(text) >= 8 and sum(c.isprintable() for c in text) >= 0.9 * len(text) else None


def _from_base64(body: str) -> bytes:
    body = body.rstrip("=").replace("-", "+").replace("_", "/")
    return base64.b64decode(body + "=" * (-len(body) % 4))


def encoded_spans(text: str) -> Iterator[tuple[int, int, str]]:
    """(start, end, hidden text) for each encoded piece."""
    decoders = (
        (_PERCENT, unquote_to_bytes),
        (_HEX, lambda body: bytes.fromhex(re.sub(r"[\s:]", "", body))),
        (_BASE64, _from_base64),
    )
    for pattern, decode in decoders:
        for match in pattern.finditer(text):
            try:
                hidden = _printable(decode(match[0]))
            except (binascii.Error, ValueError):
                continue
            if hidden:
                yield match.start(), match.end(), hidden
