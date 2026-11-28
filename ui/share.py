"""Settings in a link: every setting packed into the URL (compact JSON, zlib, URL-safe
base64), so a plan can be shared without storing anything on the server."""

from __future__ import annotations

import base64
import json
import zlib

from ui.names import VERSION


def plain(value) -> bool:
    """A value JSON keeps as it is (what widgets hold)."""
    return (
        value is None
        or isinstance(value, (bool, int, float, str))
        or (isinstance(value, (list, tuple)) and all(plain(x) for x in value))
    )


def encode_share(settings: dict) -> str:
    """Settings -> URL-safe text: compact JSON, zlib, base64 without padding."""
    raw = json.dumps({"v": VERSION, "s": settings}, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(zlib.compress(raw, 9)).decode().rstrip("=")


def decode_share(text: str) -> dict | None:
    """Inverse of encode_share: {"v": version, "s": settings}, or None if the text is not
    a valid shared plan (ui.settings migrates older versions' names)."""
    try:
        compressed = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(compressed, 1_000_000)
        if decompressor.unconsumed_tail:  # refuse anything implausibly large
            return None
        decoded = json.loads(raw)
    except (ValueError, zlib.error, TypeError):
        return None
    if (
        not isinstance(decoded, dict)
        or not isinstance(decoded.get("s"), dict)
        or not isinstance(decoded.get("v"), int)
        or decoded["v"] > VERSION
    ):
        return None
    return decoded
