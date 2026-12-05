"""Flet Mini's desktop window: the packaged Windows / macOS / Linux builds of this app (build-flet-mini.yml).

The PySide6 GUI stays Glossarion's main desktop app; Flet Mini is the same app as the phones, built with
``flet build windows|macos|linux``. On the desktop it is just "Glossarion" (no phone wording there).

* :func:`desktop_platform`: ``windows`` / ``macos`` / ``linux`` for a desktop client (never web), else "".
* :func:`is_desktop_build`: the built app, not a ``flet run`` window: the build template's client sets
  ``FLET_PLATFORM`` to the platform (a ``flet run`` client does not).
* :func:`window_title`: "Glossarion" (the desktop builds' product name, as the PySide app's).
* :func:`window_plan`: the window the app opens with. A built app opens resizable with the size, position and
  maximised state it had last time (``desktop_window.json`` in the per-user app data folder, which the build
  template points at the platform's application support folder, separate from the PySide app's config), else
  centred at :data:`DEFAULT_SIZE` (the desktop layout: sidebar, chat and room for the side panel). Both are
  clamped to the screen's work area where it can be read (:func:`screen_size`: Windows); a saved position that
  is off every screen now (a monitor that is gone) is dropped and the window is centred. A ``flet run`` window
  stays phone-sized (:data:`DEV_SIZE`) for checking the phone layout.
* :func:`unsupported_cpu`: why this computer cannot run every part of the built app (the macOS build is Apple
  silicon only, but Flutter's .app also launches on an Intel Mac), else "".
* :func:`remember`: store the size, position and maximised state (the app calls it on resize and window moves, at
  most once a second, and when it goes to the background or the window is maximised / restored).

Pure module: no Flet import, no backend import.
"""

from __future__ import annotations

import json
import os
import platform as _platform
import time
from typing import Any, Optional

__all__ = ["DEFAULT_SIZE", "DEV_SIZE", "MIN_SIZE", "STATE_FILE", "desktop_platform", "is_desktop_build",
           "remember", "saved_size", "saved_state", "screen_size", "unsupported_cpu", "window_plan", "window_title"]

#: A built app's first window (logical pixels): the wide desktop layout (sidebar, chat, side panel room)
DEFAULT_SIZE = (1280, 800)
#: Kept free around a clamped window (title bar, taskbar edge)
SCREEN_MARGIN = 32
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
    if not platform:
        return False
    if os.environ.get("GLOSSARION_FLET_MINI"):  # launch_Flet_Mini.bat / .sh: Flet Mini run from source
        return True
    return os.environ.get("FLET_PLATFORM", "").strip().lower() == platform


def window_title(page: Any) -> str:
    """The window title: "Glossarion" everywhere, the desktop builds included (the owner wants no "Mobile"
    wording on the desktop; [tool.flet] product is "Glossarion" too)."""
    return "Glossarion"


def unsupported_cpu(page: Any, machine: Optional[str] = None) -> str:
    """The built macOS app on an Intel Mac: its Python packages are arm64 only (``[tool.flet.macos]
    target_arch``), so the on-device engine, OCR and other native parts cannot load there."""
    if desktop_platform(page) != "macos" or not is_desktop_build(page):
        return ""
    machine = (machine if machine is not None else _platform.machine()).lower()
    if machine in ("x86_64", "amd64", "i386"):
        return ("Glossarion for macOS is built for Apple silicon. On this Intel Mac its on-device engine, "
                "OCR and other native parts cannot load.")
    return ""


def saved_state(data_dir: Any) -> Optional[dict]:
    """The remembered window: ``{"width", "height"}`` plus ``left`` / ``top`` / ``maximized`` when they were
    stored; None when there is none or its size is unusable."""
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
    state: dict = {"width": width, "height": height}
    try:
        left, top = int(data["left"]), int(data["top"])
        if abs(left) <= MAX_SIDE and abs(top) <= MAX_SIDE:
            state["left"], state["top"] = left, top
    except (ValueError, TypeError, KeyError):
        pass
    if isinstance(data.get("maximized"), bool):
        state["maximized"] = data["maximized"]
    return state


def saved_size(data_dir: Any) -> Optional[tuple]:
    """The remembered ``(width, height)``, None when there is none or it is unusable."""
    state = saved_state(data_dir)
    return (state["width"], state["height"]) if state else None


def screen_size(platform: Optional[str] = None) -> Optional[tuple]:
    """The primary screen's work area in logical pixels (the taskbar left out), None where it cannot be read
    without a GUI toolkit (macOS, Linux: the window is not clamped there)."""
    if (platform or ("windows" if os.name == "nt" else "")) != "windows":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        rect = wintypes.RECT()
        if not ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):  # SPI_GETWORKAREA
            return None
        width, height = rect.right - rect.left, rect.bottom - rect.top
        try:
            scale = ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100.0  # DEVICE_PRIMARY
        except Exception:
            scale = 1.0
        scale = scale if scale >= 1.0 else 1.0
        return int(width / scale), int(height / scale)
    except Exception:
        return None


def _clamped(width: int, height: int, screen: Optional[tuple]) -> tuple:
    if not screen:
        return width, height
    return (max(MIN_SIZE[0], min(width, screen[0] - SCREEN_MARGIN)),
            max(MIN_SIZE[1], min(height, screen[1] - SCREEN_MARGIN)))


def window_plan(page: Any, data_dir: Any = None, *, screen: Any = "auto") -> Optional[dict]:
    """The window settings for ``page`` (None on a phone, a tablet or the web). ``screen``: the work area
    ``(width, height)`` to clamp to (default: :func:`screen_size`; None: no clamping)."""
    platform = desktop_platform(page)
    if not platform:
        return None
    if not is_desktop_build(page):
        width, height = DEV_SIZE
        return {"width": width, "height": height}
    if screen == "auto":
        screen = screen_size(platform)
    state = saved_state(data_dir) or {"width": DEFAULT_SIZE[0], "height": DEFAULT_SIZE[1]}
    width, height = _clamped(state["width"], state["height"], screen)
    plan: dict = {"width": width, "height": height, "min_width": MIN_SIZE[0], "min_height": MIN_SIZE[1],
                  "resizable": True}
    left, top = state.get("left"), state.get("top")
    on_screen = left is not None and top is not None and (
        not screen or (-width + 64 <= left <= screen[0] - 64 and 0 <= top <= screen[1] - 32))
    if on_screen:
        plan["left"], plan["top"] = left, top
    else:
        plan["center"] = True  # first launch, or the saved spot is off every screen now
    if state.get("maximized"):
        plan["maximized"] = True
    return plan


def remember(data_dir: Any, width: Any, height: Any, *, left: Any = None, top: Any = None,
             maximized: Optional[bool] = None, force: bool = False, clock: Any = time.monotonic) -> bool:
    """Store the window size, position and maximised state (at most once a second unless ``force``); True when
    it was written. While maximised the size and position of the restored window are kept as they were, so
    un-maximising next time goes back to them."""
    try:
        size = (int(width), int(height))
    except (TypeError, ValueError):
        return False
    if not data_dir or not (MIN_SIZE[0] <= size[0] <= MAX_SIDE and MIN_SIZE[1] <= size[1] <= MAX_SIDE):
        return False
    try:
        position = (int(left), int(top)) if left is not None and top is not None else None
    except (TypeError, ValueError):
        position = None
    record: dict = {"width": size[0], "height": size[1]}
    if maximized:
        previous = saved_state(data_dir) or {}
        record = {key: previous[key] for key in ("width", "height", "left", "top") if key in previous} or record
        record["maximized"] = True
    else:
        if position is not None:
            record["left"], record["top"] = position
        if maximized is not None:
            record["maximized"] = False
    now = clock()
    if record == _LAST_WRITE[1] or (not force and now - _LAST_WRITE[0] < 1.0):
        return False
    path = os.path.join(str(data_dir), STATE_FILE)
    try:
        os.makedirs(str(data_dir), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(record, stream)
        os.replace(tmp, path)
    except OSError:
        return False
    _LAST_WRITE[0], _LAST_WRITE[1] = now, record
    return True
