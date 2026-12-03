"""Unpack a CRX3 and keep its Web Store id.

An extension loaded unpacked gets an id derived from its folder path, and the
Browse relay refuses any origin but the store id. Writing the store's public
key into ``manifest.json`` as ``key`` makes Chromium derive the store id
instead (docs/plans/BROWSE.md §9).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import struct
import zipfile
from pathlib import Path
from typing import Iterator


class CrxError(ValueError):
    pass


def extension_id(public_key: bytes) -> str:
    """Chromium's id for a public key: first 128 bits of SHA-256, as a-p."""
    digest = hashlib.sha256(public_key).hexdigest()[:32]
    return "".join(chr(ord("a") + int(ch, 16)) for ch in digest)


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        if pos >= len(data):
            raise CrxError("truncated varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            return value, pos


def _fields(data: bytes) -> Iterator[tuple[int, bytes]]:
    """Length-delimited protobuf fields as ``(number, bytes)``; skips varints."""
    pos = 0
    while pos < len(data):
        key, pos = _varint(data, pos)
        number, wire = key >> 3, key & 7
        if wire == 2:
            size, pos = _varint(data, pos)
            yield number, data[pos : pos + size]
            pos += size
        elif wire == 0:
            _, pos = _varint(data, pos)
        else:
            raise CrxError(f"unsupported protobuf wire type {wire}")


def split_crx(data: bytes) -> tuple[list[bytes], bytes]:
    """Return ``(public_keys, zip_bytes)`` of a CRX3 file."""
    if data[:4] != b"Cr24":
        raise CrxError("not a CRX file")
    if struct.unpack("<I", data[4:8])[0] != 3:
        raise CrxError("only CRX3 is supported")
    header_len = struct.unpack("<I", data[8:12])[0]
    header = data[12 : 12 + header_len]
    keys: list[bytes] = []
    # CrxFileHeader.sha256_with_rsa = 2, sha256_with_ecdsa = 3;
    # AsymmetricKeyProof.public_key = 1.
    for number, proof in _fields(header):
        if number in (2, 3):
            for inner, value in _fields(proof):
                if inner == 1:
                    keys.append(value)
    return keys, data[12 + header_len :]


def unpack_with_key(crx_path: Path, dest: Path, want_id: str) -> str:
    """Unpack *crx_path* into *dest* with the key whose id is *want_id*.

    Returns the extension version. *dest* is replaced.
    """
    keys, payload = split_crx(crx_path.read_bytes())
    key = next((k for k in keys if extension_id(k) == want_id), None)
    if key is None:
        raise CrxError(f"no key in the CRX matches extension id {want_id}")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise CrxError(f"unsafe path in CRX: {member.filename}")
        archive.extractall(dest)
    shutil.rmtree(dest / "_metadata", ignore_errors=True)
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["key"] = base64.b64encode(key).decode("ascii")
    manifest.pop("update_url", None)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return str(manifest.get("version") or "")
