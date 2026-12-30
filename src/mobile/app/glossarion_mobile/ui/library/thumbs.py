"""Thumbnails of the Interactive Images pictures, kept for the whole session by path, size and change time: a gallery,
picker or Characters page opened again shows them at once, and a picture redrawn under the same name is read again."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any, Iterable, Optional

__all__ = ["cached", "file_bytes", "file_stamp", "moving_files", "read", "read_many", "stamp_of", "turned"]

#: The JPEG bytes kept (the oldest used go first)
MAX_BYTES = 64 * 1024 * 1024
WORKERS = 3

_CACHE: "OrderedDict[tuple, bytes]" = OrderedDict()
_LOCK = threading.Lock()
_USED = [0]
#: Held while a picture file is open to read and while a change moves the files: Windows refuses to move an open file
FILES = threading.Lock()


def stamp_of(stat: Any) -> tuple:
    return stat.st_mtime_ns, stat.st_size


def file_stamp(path: Any) -> Optional[tuple]:
    """``(change time, size)`` of the file now, None when it is gone."""
    try:
        return stamp_of(os.stat(path))
    except (OSError, TypeError, ValueError):
        return None


def file_bytes(path: Any) -> bytes:
    """Blocking: the file's bytes (decoded from memory afterwards, so the file is open for a moment only)."""
    with FILES, open(path, "rb") as handle:
        return handle.read()


def moving_files(step: Any, *args: Any) -> Any:
    """Blocking: ``step(*args)``, a change that moves picture files, while none of them is being read."""
    with FILES:
        return step(*args)


def _key(path: Any, stamp: Optional[tuple], size: int) -> tuple:
    return os.path.normcase(os.path.abspath(str(path))), stamp, int(size)


def cached(path: Any, stamp: Optional[tuple], size: int) -> Optional[bytes]:
    """The thumbnail when it is in memory (reads no file)."""
    if stamp is None:
        return None
    with _LOCK:
        key = _key(path, stamp, size)
        data = _CACHE.get(key)
        if data is not None:
            _CACHE.move_to_end(key)
        return data


def turned(picture: Any) -> int:
    """The EXIF orientation of an open picture that is stored turned or mirrored (a phone photo), else 0."""
    if picture.format == "PNG" and "exif" not in picture.info:
        return 0   # (asking a PNG would decode all of it)
    value = picture.getexif().get(0x0112, 1)
    return value if value in range(2, 9) else 0


def _upright(data: bytes, size: int) -> BytesIO:
    """The file for ``gallery_thumbnail``, which ignores the EXIF rotation: a turned picture is made upright here."""
    from PIL import ImageOps
    from safe_image import open_image

    try:
        with open_image(BytesIO(data)) as picture:
            if turned(picture):
                upright, out = ImageOps.exif_transpose(picture).convert("RGB"), BytesIO()
                upright.thumbnail((size, size))
                upright.save(out, format="PNG")
                return BytesIO(out.getvalue())
    except Exception:
        pass   # not a picture: the thumbnail says so
    return BytesIO(data)


def read(path: Any, size: int) -> Optional[bytes]:
    """Blocking: the thumbnail (the shared ``gallery_thumbnail``), decoded once per file state; None: no picture."""
    import interactive_images_progress_core as ipc

    stamp = file_stamp(path)
    if stamp is None:
        return None
    data = cached(path, stamp, size)
    if data is None:
        try:
            picture = _upright(file_bytes(path), size)
        except OSError:
            return None
        data = ipc.gallery_thumbnail(picture, size)
        if data and file_stamp(path) == stamp:   # not a picture replaced while it was read
            with _LOCK:
                key = _key(path, stamp, size)
                _USED[0] += len(data) - len(_CACHE.pop(key, b""))
                _CACHE[key] = data
                while _USED[0] > MAX_BYTES and len(_CACHE) > 1:
                    _USED[0] -= len(_CACHE.popitem(last=False)[1])
    return data


def read_many(paths: Iterable[Any], size: int) -> list:
    """Blocking: :func:`read` of each path, a few at a time."""
    paths = list(paths)
    if len(paths) < 2:
        return [read(path, size) for path in paths]
    with ThreadPoolExecutor(min(WORKERS, len(paths)), thread_name_prefix="gl-thumbs") as pool:
        return list(pool.map(lambda path: read(path, size), paths))
