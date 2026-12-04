"""Flet Mini's desktop window: the packaged Windows / macOS / Linux builds of this app (build-flet-mini.yml).

The PySide6 GUI stays Glossarion's main desktop app; Flet Mini is the same app as the phones, built with
``flet build windows|macos|linux`` and shown as "Glossarion Mobile for Windows / macOS / Linux".

* :func:`desktop_platform`: ``windows`` / ``macos`` / ``linux`` for a desktop client (never web), else "".
* :func:`is_desktop_build`: the built app, not a ``flet run`` window: the build template's client sets
  ``FLET_PLATFORM`` to the platform (a ``flet run`` client does not).
* :func:`window_title`: "Glossarion Mobile for <platform>" on a desktop client, "Glossarion" elsewhere.
* :func:`window_plan`: the window the app opens with. A built app opens resizable at the size it had last time
  (``desktop_window.json`` in the per-user app data folder, which the build template points at the platform's
  application support folder, separate from the PySide app's config), else at :data:`DEFAULT_SIZE`; a
  ``flet run`` window stays phone-sized (:data:`DEV_SIZE`) for checking the phone layout.
* :func:`unsupported_cpu`: why this computer cannot run every part of the built app (the macOS build is Apple
  silicon only, but Flutter's .app also launches on an Intel Mac), else "".
* :func:`remember`: store the size (the app calls it on resize, at most once a second, and when it goes to the
  background).

Pure module: no Flet import, no backend import.
"""

from __future__ import annotations

import json
import os
import platform as _platform
import time
from typing import Any, Optional

__all__ = ["DEFAULT_SIZE", "DEV_SIZE", "MIN_SIZE", "STATE_FILE", "desktop_platform", "is_desktop_build",
           "remember", "saved_size", "unsupported_cpu", "window_plan", "window_title"]

#: A built app's first window (logical pixels): the tablet layout with the side panel
DEFAULT_SIZE = (1180, 820)
#: The smallest window the layout stays usable in (the phone layout)
MIN_SIZE = (380, 560)
#: ``flet run``: a phone-sized window, as before
DEV_SIZE = (412, 860)
#: Larger saved sizes are ignored (a corrupt file or a monitor that is gone)
MAX_SIDE = 8000
STATE_FILE = "desktop_window.json"
PLATFORM_NAMES = {"windows": "Windows", "macos": "macOS", "linux": "Linux"}
_LAST_WRITE: list = [0.0, None]


def desktop_platform(page: Any) -> str:
    if page is None or getattr(page, "web", False):
        return ""
    platform = getattr(page, "platform", None)
    value = str(getattr(platform, "value", platform) or "").lower()
    return value if value in PLATFORM_NAMES else ""


def is_desktop_build(page: Any) -> bool:
    platform = desktop_platform(page)
    return bool(platform) and os.environ.get("FLET_PLATFORM", "").strip().lower() == platform


def window_title(page: Any) -> str:
    platform = desktop_platform(page)
    return f"Glossarion Mobile for {PLATFORM_NAMES[platform]}" if platform else "Glossarion"


def unsupported_cpu(page: Any, machine: Optional[str] = None) -> str:
    """The built macOS app on an Intel Mac: its Python packages are arm64 only (``[tool.flet.macos]
    target_arch``), so the on-device engine, OCR and other native parts cannot load there."""
    if desktop_platform(page) != "macos" or not is_desktop_build(page):
        return ""
    machine = (machine if machine is not None else _platform.machine()).lower()
    if machine in ("x86_64", "amd64", "i386"):
        return ("Glossarion Mobile for macOS is built for Apple silicon. On this Intel Mac its on-device engine, "
                "OCR and other native parts cannot load.")
    return ""


def saved_size(data_dir: Any) -> Optional[tuple]:
    """The remembered ``(width, height)``, None when there is none or it is unusable."""
    if not data_dir:
        return None
    try:
        with open(os.path.join(str(data_dir), STATE_FILE), encoding="utf-8") as stream:
            data = json.load(stream)
        width, height = int(data["width"]), int(data["height"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if not (MIN_SIZE[0] <= width <= MAX_SIDE and MIN_SIZE[1] <= height <= MAX_SIDE):
        return None
    return width, height


def window_plan(page: Any, data_dir: Any = None) -> Optional[dict]:
    """The window settings for ``page`` (None on a phone, a tablet or the web)."""
    if not desktop_platform(page):
        return None
    if not is_desktop_build(page):
        width, height = DEV_SIZE
        return {"width": width, "height": height}
    width, height = saved_size(data_dir) or DEFAULT_SIZE
    return {"width": width, "height": height, "min_width": MIN_SIZE[0], "min_height": MIN_SIZE[1],
            "resizable": True}


def remember(data_dir: Any, width: Any, height: Any, *, force: bool = False,
             clock: Any = time.monotonic) -> bool:
    """Store the window size (at most once a second unless ``force``); True when it was written."""
    try:
        size = (int(width), int(height))
    except (TypeError, ValueError):
        return False
    if not data_dir or not (MIN_SIZE[0] <= size[0] <= MAX_SIDE and MIN_SIZE[1] <= size[1] <= MAX_SIDE):
        return False
    now = clock()
    if size == _LAST_WRITE[1] or (not force and now - _LAST_WRITE[0] < 1.0):
        return False
    path = os.path.join(str(data_dir), STATE_FILE)
    try:
        os.makedirs(str(data_dir), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump({"width": size[0], "height": size[1]}, stream)
        os.replace(tmp, path)
    except OSError:
        return False
    _LAST_WRITE[0], _LAST_WRITE[1] = now, size
    return True
