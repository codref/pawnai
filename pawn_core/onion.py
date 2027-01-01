"""Onion (Tor) addresses: recognise them, check them, give them a scheme.

A v3 address carries a checksum, so a mistyped or invented one is caught here
instead of after a long wait for a site that does not exist. Nothing in this
module touches the network: an onion name must never reach a DNS server.
"""

from __future__ import annotations

import base64
import hashlib
import re
from urllib.parse import urlsplit

_LABEL = re.compile(r"^[a-z2-7]{56}$")


def host_of(url: str) -> str:
    """Lower-case host of a URL or of a bare ``host[:port][/path]``."""
    text = (url or "").strip()
    try:
        return (urlsplit(text if "://" in text else f"//{text}").hostname or "").rstrip(".").lower()
    except ValueError:
        return ""


def is_onion(host: str) -> bool:
    host = (host or "").strip().rstrip(".").lower()
    return host == "onion" or host.endswith(".onion")


def is_onion_url(url: str) -> bool:
    return is_onion(host_of(url))


def valid_onion(host: str) -> bool:
    """True for a v3 address (subdomains allowed) whose checksum matches."""
    host = (host or "").strip().rstrip(".").lower()
    if not host.endswith(".onion"):
        return False
    label = host[: -len(".onion")].rsplit(".", 1)[-1]
    if not _LABEL.match(label):
        return False
    raw = base64.b32decode(label.upper())
    key, checksum, version = raw[:32], raw[32:34], raw[34:]
    digest = hashlib.sha3_256(b".onion checksum" + key + version).digest()
    return version == b"\x03" and digest[:2] == checksum


def default_scheme(host: str) -> str:
    """Onion sites are plain http (Tor already encrypts end to end)."""
    return "http" if is_onion(host) else "https"


def with_scheme(url: str) -> str:
    """*url*, with the default scheme when it is a bare host."""
    text = (url or "").strip()
    if not text or "://" in text:
        return text
    return f"{default_scheme(host_of(text))}://{text}"
