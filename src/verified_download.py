"""Resumable, verified file downloads (moved out of ``manga_models`` so every build can use them).

Bytes go to ``<file>.partial``; an interrupted or cancelled download keeps it and the next call resumes with
``Range``. After the last byte the size and sha256 are checked and the file is renamed into place atomically.
``manga_models.download`` (manga / OCR / NER models) and ``ollamapull`` (split GGUF parts) both use it.
"""

from __future__ import annotations

import errno
import hashlib
import http.client
import os
import shutil
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional

USER_AGENT = "Glossarion"
PARTIAL_SUFFIX = ".partial"


@dataclass(frozen=True)
class DownloadProgress:
    """A progress report. ``phase`` is 'download', 'verify' or 'done'."""

    key: str
    downloaded: int
    total: int
    bytes_per_sec: float = 0.0
    resumed_from: int = 0
    phase: str = "download"

    @property
    def fraction(self) -> float:
        return min(1.0, self.downloaded / self.total) if self.total > 0 else 0.0

    @property
    def percent(self) -> int:
        return int(self.fraction * 100)


def format_size(num_bytes: int) -> str:
    """'11 MB', '206 MB', '1.2 GB', '512 KB'."""
    value = float(max(0, int(num_bytes or 0)))
    for unit, step in (("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)):
        if value >= step:
            scaled = value / step
            return f"{scaled:.1f} {unit}" if scaled < 10 else f"{scaled:.0f} {unit}"
    return f"{int(value)} B"


class ModelDownloadError(Exception):
    """A model could not be downloaded (network, HTTP status, disk)."""


class ChecksumMismatch(ModelDownloadError):
    """The downloaded bytes are not the pinned file (size or sha256); nothing is kept."""


class DownloadCancelled(ModelDownloadError):
    """The download was cancelled; the partial file is kept for resuming."""


class InsufficientSpace(ModelDownloadError):
    """Not enough free storage for the remaining bytes."""


class _IncompleteDownload(OSError):
    """The connection ended before the whole file arrived (retried with Range)."""


class _RangeMismatch(Exception):
    """The server answered a Range request with another range (restart from zero)."""


def file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def cancelled(cancel: Any) -> bool:
    if cancel is None:
        return False
    try:
        if hasattr(cancel, "is_set"):
            return bool(cancel.is_set())
        return bool(cancel())
    except Exception:
        return False


def wait(cancel: Any, seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if cancelled(cancel):
            raise DownloadCancelled("download cancelled")
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def sha256_file(path: str, cancel: Any = None, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            if cancelled(cancel):
                raise DownloadCancelled("verification cancelled")
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_content_range(value: Optional[str]):
    """'bytes 100-199/1000' -> (100, 199, 1000); total None for '*'."""
    text = str(value or "").strip()
    if not text.lower().startswith("bytes "):
        return None
    try:
        span, _, total = text[6:].partition("/")
        start, _, end = span.partition("-")
        return int(start), int(end), (None if total.strip() == "*" else int(total))
    except ValueError:
        return None


def remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def retryable_http(code: int) -> bool:
    return code in (408, 425, 429) or code >= 500


def check_space(directory: str, needed: int, margin: int = 32 * 1024 * 1024) -> None:
    try:
        free = shutil.disk_usage(directory).free
    except OSError:
        return
    if free < needed + margin:
        raise InsufficientSpace(
            f"Not enough free storage: {format_size(needed)} needed, {format_size(free)} free"
        )


def _report(report: Optional[Callable[[DownloadProgress], Any]], progress: DownloadProgress) -> None:
    if report is not None:
        report(progress)


def fetch(filename: str, key: str, size: int, partial: str, url: str,
          report: Optional[Callable[[DownloadProgress], Any]], cancel: Any, timeout: float,
          chunk_size: int, throttle: float) -> None:
    """One HTTP attempt: resume ``partial`` with Range when it has bytes, else start over."""
    offset = file_size(partial) if os.path.isfile(partial) else 0
    if offset > size:
        remove(partial)
        offset = 0
    if offset == size:
        return  # complete on disk; the caller verifies it
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and offset:
            raise _RangeMismatch(f"HTTP 416 for bytes={offset}-") from exc
        raise
    with response:
        status_code = getattr(response, "status", None) or response.getcode()
        mode = "wb"
        if offset and status_code == 206:
            parsed = parse_content_range(response.headers.get("Content-Range"))
            if parsed is None or parsed[0] != offset:
                raise _RangeMismatch(f"Content-Range {response.headers.get('Content-Range')!r} for bytes={offset}-")
            if parsed[2] is not None and parsed[2] != size:
                remove(partial)
                raise ChecksumMismatch(
                    f"{filename}: the server has {parsed[2]} bytes, expected {size} (file changed upstream?)"
                )
            mode = "ab"
        else:
            offset = 0  # 200: the server sent the whole file (Range ignored)
        length = (response.headers.get("Content-Length") or "").strip()
        if length.isdigit() and offset + int(length) != size:
            remove(partial)
            raise ChecksumMismatch(
                f"{filename}: the server has {offset + int(length)} bytes, expected {size}"
            )
        downloaded = offset
        started = time.monotonic()
        last = 0.0
        _report(report, DownloadProgress(key, downloaded, size, 0.0, offset))
        with open(partial, mode) as fh:
            while True:
                if cancelled(cancel):
                    raise DownloadCancelled(f"{filename}: download cancelled at {downloaded} bytes")
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if downloaded > size:
                    fh.close()
                    remove(partial)
                    raise ChecksumMismatch(f"{filename}: received more than {size} bytes")
                now = time.monotonic()
                if now - last >= throttle or downloaded == size:
                    last = now
                    speed = (downloaded - offset) / max(now - started, 1e-6)
                    _report(report, DownloadProgress(key, downloaded, size, speed, offset))
        if downloaded < size:
            raise _IncompleteDownload(f"{filename}: connection closed at {downloaded} of {size} bytes")


def download_file(filename: str, key: str, size: int, sha256: str, target: str, url: str, *,
                  report: Optional[Callable[[DownloadProgress], Any]] = None, cancel: Any = None,
                  timeout: float = 60.0, retries: int = 3, chunk_size: int = 256 * 1024, throttle: float = 0.1,
                  backoff: float = 1.0) -> str:
    """Download (or resume) ``url`` into ``target`` and return it once its size and sha256 match.

    Raises DownloadCancelled (partial kept), ChecksumMismatch (partial deleted), InsufficientSpace, or
    ModelDownloadError (network/HTTP after ``retries`` consecutive failed attempts; an attempt that received
    bytes before the connection dropped resets the count, so a slow, flaky connection still finishes)."""
    partial = target + PARTIAL_SUFFIX
    directory = os.path.dirname(target) or "."
    os.makedirs(directory, exist_ok=True)
    if cancelled(cancel):
        raise DownloadCancelled(f"{filename}: download cancelled")
    check_space(directory, max(0, size - (file_size(partial) if os.path.isfile(partial) else 0)))
    failures = 0
    restarted = False
    while True:
        before = file_size(partial) if os.path.isfile(partial) else 0
        try:
            fetch(filename, key, size, partial, url, report, cancel, timeout, chunk_size, throttle)
            break
        except (DownloadCancelled, ChecksumMismatch):
            raise
        except _RangeMismatch:
            remove(partial)  # the partial does not match what the server serves now
            if restarted:
                raise ModelDownloadError(f"{filename}: the server does not resume consistently")
            restarted = True
        except urllib.error.HTTPError as exc:
            if not retryable_http(exc.code):
                raise ModelDownloadError(f"{filename}: HTTP {exc.code} {exc.reason}") from exc
            failures += 1
            if failures > retries:
                raise ModelDownloadError(f"{filename}: HTTP {exc.code} {exc.reason}") from exc
            wait(cancel, backoff * failures)
        except (urllib.error.URLError, http.client.HTTPException, socket.timeout, OSError) as exc:
            if getattr(exc, "errno", None) == errno.ENOSPC:
                raise InsufficientSpace(f"{filename}: storage is full") from exc
            if (file_size(partial) if os.path.isfile(partial) else 0) > before:
                failures = 0  # the attempt made progress: only consecutive stalls count
            failures += 1
            if failures > retries:
                reason = getattr(exc, "reason", None) or exc
                raise ModelDownloadError(f"{filename}: download failed: {reason}") from exc
            wait(cancel, backoff * failures)
    _report(report, DownloadProgress(key, size, size, 0.0, 0, "verify"))
    received = file_size(partial)
    if received != size:
        remove(partial)
        raise ChecksumMismatch(f"{filename}: size {received} != {size}")
    digest = sha256_file(partial, cancel)
    if digest != sha256:
        remove(partial)
        raise ChecksumMismatch(f"{filename}: sha256 {digest} != {sha256}")
    os.replace(partial, target)
    _report(report, DownloadProgress(key, size, size, 0.0, 0, "done"))
    return target
