"""Guarded HTTP for resolvers: small metadata GETs and streaming downloads.

Every URL (and every redirect) goes through the link preview's address guard,
so a resolver cannot be pointed at the server's own network unless
``portal.link_preview.allow_private`` is set.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional
from urllib.parse import unquote, urljoin, urlsplit

import requests

from pawn_server.core import link_preview as lp
from pawn_server.core.sources.bundle import SourceError

MAX_META_BYTES = 8 * 1024 * 1024  # feeds of long-running shows reach a few MB
MAX_REDIRECTS = 8
CHUNK = 1024 * 256


@dataclass
class Response:
    url: str
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        found = re.search(r"charset=([\w.-]+)", self.headers.get("content-type", ""), re.I)
        try:
            return self.body.decode(found.group(1) if found else "utf-8", errors="replace")
        except LookupError:
            return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        import json  # noqa: PLC0415

        return json.loads(self.body or b"null")


@dataclass
class Download:
    path: str
    size: int
    sha256: str
    mime: str
    url: str
    filename: str


#: Platforms (Spotify) send a JS shell without metadata to browser UAs and the
#: full page to plain clients, and podcast hosts expect a podcast app.
DEFAULT_UA = "Mozilla/5.0 (compatible; Pawn/1.0; +podcast fetcher)"


def user_agent(cfg: Any) -> str:
    return str(getattr(getattr(cfg, "sources", None), "user_agent", "") or "") or DEFAULT_UA


def _allow_private(cfg: Any) -> bool:
    try:
        return bool(cfg.portal.link_preview.allow_private)
    except AttributeError:
        return False


def _timeout(cfg: Any) -> float:
    return float(getattr(getattr(cfg, "sources", None), "timeout_s", 20.0) or 20.0)


def _open(
    url: str,
    cfg: Any,
    *,
    headers: Optional[dict[str, str]] = None,
    session: Optional[requests.Session] = None,
    timeout_s: Optional[float] = None,
) -> requests.Response:
    """Follow redirects by hand so each hop is checked."""
    http = session or requests.Session()
    allow = _allow_private(cfg)
    current = lp.check_url(url, allow_private=allow)
    timeout = timeout_s or _timeout(cfg)
    hdrs = {"User-Agent": user_agent(cfg), "Accept-Language": "en,it;q=0.8", **(headers or {})}
    for _ in range(MAX_REDIRECTS + 1):
        try:
            resp = http.get(
                current,
                headers=hdrs,
                allow_redirects=False,
                stream=True,
                timeout=(min(10.0, timeout), timeout),
            )
        except requests.RequestException as exc:
            raise SourceError(f"could not load {urlsplit(current).netloc}: {exc}") from exc
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
            nxt = urljoin(current, resp.headers["location"])
            resp.close()
            try:
                current = lp.check_url(nxt, allow_private=allow)
            except lp.PreviewError as exc:
                raise SourceError(str(exc)) from exc
            continue
        resp.url = current
        return resp
    raise SourceError("too many redirects")


def get(
    url: str,
    cfg: Any,
    *,
    accept: str = "*/*",
    max_bytes: int = MAX_META_BYTES,
    session: Optional[requests.Session] = None,
) -> Response:
    """A small GET (pages, feeds, JSON APIs). Raises :class:`SourceError` on
    a bad address or a network failure; HTTP errors come back as ``status``."""
    try:
        resp = _open(url, cfg, headers={"Accept": accept}, session=session)
    except lp.PreviewError as exc:
        raise SourceError(str(exc)) from exc
    body = b""
    try:
        for chunk in resp.iter_content(65536):
            body += chunk
            if len(body) > max_bytes:
                raise SourceError(f"{urlsplit(url).netloc} sent more than {max_bytes >> 20} MB")
    except requests.RequestException as exc:
        raise SourceError(f"could not read {urlsplit(url).netloc}: {exc}") from exc
    finally:
        resp.close()
    return Response(
        url=resp.url,
        status=resp.status_code,
        headers={k.lower(): v for k, v in resp.headers.items()},
        body=body,
    )


def head_size(url: str, cfg: Any, *, session: Optional[requests.Session] = None) -> Optional[int]:
    """Content length of ``url`` without downloading it (None when unknown)."""
    try:
        resp = _open(url, cfg, headers={"Range": "bytes=0-0"}, session=session, timeout_s=15.0)
    except (SourceError, lp.PreviewError):
        return None
    try:
        rng = resp.headers.get("content-range", "")
        if "/" in rng and rng.rsplit("/", 1)[1].isdigit():
            return int(rng.rsplit("/", 1)[1])
        length = resp.headers.get("content-length", "")
        return int(length) if resp.status_code == 200 and length.isdigit() else None
    finally:
        resp.close()


def _filename(url: str, mime: str, disposition: str) -> str:
    found = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', disposition or "", re.I)
    name = unquote(found.group(1)) if found else unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    name = re.sub(r"[^\w .()-]+", "_", name).strip() or "download"
    if "." not in name:
        ext = {
            "audio/mpeg": "mp3",
            "audio/mp3": "mp3",
            "audio/mp4": "m4a",
            "audio/x-m4a": "m4a",
            "audio/aac": "aac",
            "audio/ogg": "ogg",
        }.get(mime, "")
        name = f"{name}.{ext}" if ext else name
    return name[:200]


def download(
    url: str,
    cfg: Any,
    *,
    dest_dir: str,
    max_bytes: int,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    session: Optional[requests.Session] = None,
) -> Download:
    """Stream ``url`` into a new file under ``dest_dir``, hashing as it goes.

    Stops (and removes the file) past ``max_bytes``. ``progress(done, total)``
    is called about once a second."""
    os.makedirs(dest_dir, exist_ok=True)
    try:
        resp = _open(url, cfg, session=session, timeout_s=60.0)
    except lp.PreviewError as exc:
        raise SourceError(str(exc)) from exc
    if resp.status_code >= 400:
        resp.close()
        raise SourceError(f"the file is not available (HTTP {resp.status_code})")
    length = resp.headers.get("content-length", "")
    total = int(length) if length.isdigit() else None
    if total is not None and total > max_bytes:
        resp.close()
        raise SourceError(
            f"the file is {total >> 20} MB, over the {max_bytes >> 20} MB limit "
            "(sources.max_download_mb)"
        )
    mime = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
    name = _filename(resp.url, mime, resp.headers.get("content-disposition", ""))
    fd, path = tempfile.mkstemp(prefix="dl-", suffix="." + name.rsplit(".", 1)[-1], dir=dest_dir)
    digest = hashlib.sha256()
    done = 0
    last = 0.0
    try:
        with os.fdopen(fd, "wb") as fh:
            for chunk in resp.iter_content(CHUNK):
                if not chunk:
                    continue
                done += len(chunk)
                if done > max_bytes:
                    raise SourceError(
                        f"the file is over the {max_bytes >> 20} MB limit (sources.max_download_mb)"
                    )
                fh.write(chunk)
                digest.update(chunk)
                if progress and time.monotonic() - last > 1.0:
                    last = time.monotonic()
                    progress(done, total)
    except requests.RequestException as exc:
        os.unlink(path)
        raise SourceError(f"the download broke off: {exc}") from exc
    except BaseException:
        os.unlink(path)
        raise
    finally:
        resp.close()
    if total is not None and done < total:
        os.unlink(path)
        raise SourceError(f"the download stopped at {done} of {total} bytes")
    if progress:
        progress(done, total)
    return Download(
        path=path, size=done, sha256=digest.hexdigest(), mime=mime, url=resp.url, filename=name
    )
