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
  most once a second, and when it goes to the background or the window is maximised / restored). A write that the
  once-a-second limit holds back is kept and written by :func:`flush_pending` (the app calls it a second later),
  so the last spot of a move is never lost.

Windows (the built app): the window is placed natively (:func:`place_native_window`), not through Flet's logical
``left`` / ``top`` / ``alignment``. Flet's window_manager converts those with the scale of the monitor the window
is on *now*, so a spot saved on a monitor with another scale (150 % next to 100 %) comes back on the wrong monitor,
straddling the edge, where every DPI change resizes it again; and the window showed at the template's
(10, 10) / 1280 x 720 first, then jumped twice. The native placement stores the window's screen rectangle in
physical pixels with the monitor's DPI (:func:`read_native_window`), restores it onto the monitor it is on when
that monitor is still there (rescaled when that monitor's scale changed), else centres the window on the monitor
it opened on, and moves it with asynchronous ``SetWindowPos`` calls (the Python thread never waits for the UI
thread). :func:`ensure_window_shown` shows the window when Flet hid it at start: Flet's first window state snapshot
can be taken before the runner shows the window (``visible: false``), and its first window update then hides the
window for good (the process runs, nothing is on screen: "it did not launch the first time").

Pure module: no Flet import, no backend import (ctypes only, on Windows).
"""

from __future__ import annotations

import json
import os
import platform as _platform
import time
from typing import Any, Optional

__all__ = ["DEFAULT_SIZE", "DEV_SIZE", "MIN_SIZE", "STATE_FILE", "desktop_platform", "ensure_window_shown",
           "flush_pending", "has_pending", "is_desktop_build", "monitors", "native_placement", "native_target",
           "own_window", "place_native_window", "read_native_window", "remember", "saved_size", "saved_state", "screen_size", "unsupported_cpu",
           "window_plan", "window_title"]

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
#: Larger physical sides of a saved native rectangle are ignored (a 4K monitor at 300 % stays well below)
MAX_PHYSICAL_SIDE = 20000
#: The Flutter runner's top-level window class (flet build template, windows/runner/win32_window.cpp)
RUNNER_WINDOW_CLASS = "FLUTTER_RUNNER_WIN32_WINDOW"
_LAST_WRITE: list = [0.0, None]
_PENDING: list = [None, None]  # [data_dir, record] held back by the once-a-second limit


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


def is_source_run(page: Any) -> bool:
    """Flet Mini run from source (launch_Flet_Mini.bat / .sh): the window is Flet's stock desktop client, which
    holds no Dart side of the in-repo extension, so the built app's OS notifications cannot be posted."""
    platform = desktop_platform(page)
    return bool(platform and os.environ.get("GLOSSARION_FLET_MINI")
                and os.environ.get("FLET_PLATFORM", "").strip().lower() != platform)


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
    native = _valid_native(data.get("win"))
    if native:
        state["win"] = native
    return state


def _valid_native(value: Any) -> Optional[dict]:
    """A stored native window record ``{"rect": [l, t, r, b], "dpi": int, "maximized": bool}`` (physical pixels,
    screen coordinates) when it is usable, else None."""
    if not isinstance(value, dict):
        return None
    try:
        left, top, right, bottom = (int(v) for v in value["rect"])
        dpi = int(value.get("dpi") or 96)
    except (KeyError, TypeError, ValueError):
        return None
    if not (0 < right - left <= MAX_PHYSICAL_SIDE and 0 < bottom - top <= MAX_PHYSICAL_SIDE):
        return None
    if max(abs(left), abs(top)) > 4 * MAX_PHYSICAL_SIDE or not 48 <= dpi <= 960:
        return None
    return {"rect": [left, top, right, bottom], "dpi": dpi, "maximized": value.get("maximized") is True}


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


def native_placement(page: Any) -> bool:
    """The built Windows app: the window is placed with :func:`place_native_window` (see the module notes)."""
    return os.name == "nt" and desktop_platform(page) == "windows" and is_desktop_build(page)


def window_plan(page: Any, data_dir: Any = None, *, screen: Any = "auto", native: bool = False) -> Optional[dict]:
    """The window settings for ``page`` (None on a phone, a tablet or the web). ``screen``: the work area
    ``(width, height)`` to clamp to (default: :func:`screen_size`; None: no clamping). ``native``
    (:func:`native_placement`): size, spot and maximised state are left to :func:`place_native_window`.

    A built app's plan always says ``visible: True``: Flet's first window snapshot can say ``visible: false``
    (taken before the runner showed the window), and its first window update would then hide the window."""
    platform = desktop_platform(page)
    if not platform:
        return None
    if not is_desktop_build(page):
        width, height = DEV_SIZE
        return {"width": width, "height": height}
    if native:
        return {"min_width": MIN_SIZE[0], "min_height": MIN_SIZE[1], "resizable": True, "visible": True}
    if screen == "auto":
        screen = screen_size(platform)
    state = saved_state(data_dir) or {"width": DEFAULT_SIZE[0], "height": DEFAULT_SIZE[1]}
    width, height = _clamped(state["width"], state["height"], screen)
    plan: dict = {"width": width, "height": height, "min_width": MIN_SIZE[0], "min_height": MIN_SIZE[1],
                  "resizable": True, "visible": True}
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
             maximized: Optional[bool] = None, force: bool = False, clock: Any = time.monotonic,
             native: Optional[dict] = None) -> bool:
    """Store the window size, position and maximised state (at most once a second unless ``force``); True when
    it was written. While maximised the size and position of the restored window are kept as they were, so
    un-maximising next time goes back to them. A write held back by the once-a-second limit is kept for
    :func:`flush_pending`. ``native``: :func:`read_native_window` (Windows), stored as ``win``."""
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
    native = _valid_native(native)
    if native:
        record["win"] = native
    now = clock()
    if record == _LAST_WRITE[1]:
        _PENDING[:] = [None, None]
        return False
    if not force and now - _LAST_WRITE[0] < 1.0:
        _PENDING[:] = [data_dir, record]  # written by flush_pending: the last spot of a move must not be lost
        return False
    return _write(data_dir, record, now)


def _write(data_dir: Any, record: dict, now: float) -> bool:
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
    _PENDING[:] = [None, None]
    return True


def has_pending() -> bool:
    """A write :func:`remember` held back (the app then calls :func:`flush_pending` a second later)."""
    return _PENDING[1] is not None


def flush_pending(clock: Any = time.monotonic) -> bool:
    """Write the record :func:`remember` held back by its once-a-second limit; True when one was written."""
    data_dir, record = _PENDING
    if record is None:
        return False
    if record == _LAST_WRITE[1]:
        _PENDING[:] = [None, None]
        return False
    return _write(data_dir, record, clock())


# ---------------------------------------------------------------------------------------------------------------
# Windows: native placement (physical pixels, per-monitor DPI)
# ---------------------------------------------------------------------------------------------------------------

_SWP_NOSIZE = 0x0001
_SWP_NOZORDER = 0x0004
_SWP_NOACTIVATE = 0x0010
_SWP_ASYNCWINDOWPOS = 0x4000
_SW_SHOW = 5
_SW_MAXIMIZE = 3
_OWN_WINDOW: list = [None]


def _user32() -> Any:
    if os.name != "nt":
        return None
    try:
        import ctypes

        return ctypes.windll.user32
    except Exception:
        return None


def window_pids() -> set:
    """The processes whose runner window is ours: this one (the built app runs Python inside the runner) and its
    children (Flet Mini from source: ``flet_desktop`` starts Flet's own client as a child process, whose window
    the app never found, so it was never placed or centred: "window placed: None")."""
    pids = {os.getpid()}
    parents = _process_parents()
    grew = True
    while grew:  # every descendant (``flet.exe`` is a child; its own helpers would be grandchildren)
        children = {pid for pid, parent in parents.items() if parent in pids} - pids
        pids |= children
        grew = bool(children)
    return pids


def _process_parents() -> dict:
    """Windows: ``{pid: parent pid}`` of every process (a Toolhelp snapshot, ctypes only: the app's venv has no
    psutil); {} elsewhere or when it cannot be read."""
    if os.name != "nt":
        return {}
    try:
        import ctypes
        from ctypes import wintypes

        class Entry(ctypes.Structure):
            _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                        ("th32DefaultHeapID", ctypes.c_void_p), ("th32ModuleID", wintypes.DWORD),
                        ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                        ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                        ("szExeFile", ctypes.c_wchar * 260)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if not snapshot or snapshot == wintypes.HANDLE(-1).value:
            return {}
        out: dict = {}
        try:
            entry = Entry()
            entry.dwSize = ctypes.sizeof(Entry)
            ok = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
            while ok:
                out[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
                ok = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        finally:
            kernel32.CloseHandle(snapshot)
        return out
    except Exception:
        return {}


def own_window(user32: Any = None) -> Optional[int]:
    """This app's Flutter runner window (in this process, or a child process for a source run), else None."""
    user32 = user32 or _user32()
    if user32 is None:
        return None
    cached = _OWN_WINDOW[0]
    if cached and user32.IsWindow(cached):
        return cached
    try:
        import ctypes
        from ctypes import wintypes

        found: list = []
        pids = window_pids()
        proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def visit(hwnd: Any, _param: Any) -> bool:
            owner = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
            if owner.value in pids:
                name = ctypes.create_unicode_buffer(64)
                user32.GetClassNameW(hwnd, name, 64)
                if name.value == RUNNER_WINDOW_CLASS:
                    found.append(hwnd)
                    return False
            return True

        user32.EnumWindows(proc(visit), 0)
    except Exception:
        return None
    _OWN_WINDOW[0] = found[0] if found else None
    return _OWN_WINDOW[0]


def monitors(user32: Any = None) -> list:
    """Every monitor: ``{"rect", "work": (l, t, r, b) physical screen pixels, "dpi", "primary"}``."""
    user32 = user32 or _user32()
    if user32 is None:
        return []
    out: list = []
    try:
        import ctypes
        from ctypes import wintypes

        class MonitorInfo(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                        ("dwFlags", wintypes.DWORD)]

        proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT),
                                  wintypes.LPARAM)

        def visit(handle: Any, _dc: Any, _rect: Any, _param: Any) -> bool:
            info = MonitorInfo()
            info.cbSize = ctypes.sizeof(MonitorInfo)
            if user32.GetMonitorInfoW(handle, ctypes.byref(info)):
                dpi_x, dpi_y = wintypes.UINT(96), wintypes.UINT(96)
                try:
                    ctypes.windll.shcore.GetDpiForMonitor(handle, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
                except Exception:
                    pass
                m, w = info.rcMonitor, info.rcWork
                out.append({"rect": (m.left, m.top, m.right, m.bottom), "work": (w.left, w.top, w.right, w.bottom),
                            "dpi": int(dpi_x.value or 96), "primary": bool(info.dwFlags & 1)})
            return True

        user32.EnumDisplayMonitors(None, None, proc(visit), 0)
    except Exception:
        return []
    return out


def _overlap(a: Any, b: Any) -> tuple:
    return max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _monitor_for(rect: Any, screens: list) -> Optional[dict]:
    """The monitor whose work area shows most of ``rect``; None when no work area shows a grabbable strip of it
    (64 x 32 physical pixels: the title bar can still be reached)."""
    best, best_area = None, 0
    for screen in screens:
        width, height = _overlap(rect, screen["work"])
        if width >= 64 and height >= 32 and width * height > best_area:
            best, best_area = screen, width * height
    return best


def native_target(saved: Optional[dict], screens: list, *, opened_on: Any = None) -> Optional[dict]:
    """Where the window goes: ``{"rect": [l, t, r, b], "dpi", "maximized"}`` in physical screen pixels.

    ``saved`` (``win`` from :func:`saved_state`) comes back onto the monitor that shows it, its size rescaled when
    that monitor's DPI is not the one it was saved with, clamped into the work area. Without one, or when the
    monitor it was on is gone, the window is :data:`DEFAULT_SIZE` (at the monitor's scale) centred on the monitor
    it opened on (``opened_on``: its current rectangle), else the primary one. Pure function."""
    if not screens:
        return None
    native = _valid_native(saved)
    screen = _monitor_for(native["rect"], screens) if native else None
    if screen is not None:
        left, top, right, bottom = native["rect"]
        scale = screen["dpi"] / float(native["dpi"])
        width, height = round((right - left) * scale), round((bottom - top) * scale)
        maximized = native["maximized"]
    else:
        screen = (_monitor_for(opened_on, screens) if opened_on else None) or next(
            (s for s in screens if s["primary"]), screens[0])
        scale = screen["dpi"] / 96.0
        width, height = round(DEFAULT_SIZE[0] * scale), round(DEFAULT_SIZE[1] * scale)
        left = top = None
        maximized = False
    wl, wt, wr, wb = screen["work"]
    margin = round(SCREEN_MARGIN * screen["dpi"] / 96.0)
    width = max(1, min(width, wr - wl - margin))
    height = max(1, min(height, wb - wt - margin))
    if left is None:
        left, top = wl + (wr - wl - width) // 2, wt + (wb - wt - height) // 2
    left = max(wl, min(left, wr - width))
    top = max(wt, min(top, wb - height))
    return {"rect": [left, top, left + width, top + height], "dpi": screen["dpi"], "maximized": maximized}


def _window_rect(user32: Any, hwnd: Any) -> Optional[list]:
    import ctypes
    from ctypes import wintypes

    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return [rect.left, rect.top, rect.right, rect.bottom]


def read_native_window(hwnd: Any = None, user32: Any = None) -> Optional[dict]:
    """The window as :func:`native_target` takes it back: its restored (not maximised) screen rectangle in
    physical pixels, the DPI of the monitor showing it and whether it is maximised. None while it is minimised
    or hidden (nothing worth keeping), off Windows, or when it cannot be read."""
    user32 = user32 or _user32()
    hwnd = hwnd or own_window(user32)
    if user32 is None or not hwnd:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return None
        maximized = bool(user32.IsZoomed(hwnd))
        rect = _window_rect(user32, hwnd)
        if rect is None:
            return None
        if maximized:
            class Placement(ctypes.Structure):
                _fields_ = [("length", wintypes.UINT), ("flags", wintypes.UINT), ("showCmd", wintypes.UINT),
                            ("ptMinPosition", wintypes.POINT), ("ptMaxPosition", wintypes.POINT),
                            ("rcNormalPosition", wintypes.RECT)]

            placement = Placement()
            placement.length = ctypes.sizeof(Placement)
            if not user32.GetWindowPlacement(hwnd, ctypes.byref(placement)):
                return None
            normal = placement.rcNormalPosition
            # rcNormalPosition is in workspace coordinates (the primary monitor's work area is the origin)
            primary = next((s for s in monitors(user32) if s["primary"]), None)
            dx = primary["work"][0] - primary["rect"][0] if primary else 0
            dy = primary["work"][1] - primary["rect"][1] if primary else 0
            rect = [normal.left + dx, normal.top + dy, normal.right + dx, normal.bottom + dy]
        screen = _monitor_for(rect, monitors(user32))
        dpi = screen["dpi"] if screen else int(user32.GetDpiForWindow(hwnd) or 96)
    except Exception:
        return None
    return _valid_native({"rect": rect, "dpi": dpi, "maximized": maximized})


def place_native_window(data_dir: Any, hwnd: Any = None, user32: Any = None,
                        screens: Optional[list] = None) -> Optional[dict]:
    """Windows: put the window where :func:`native_target` says, with asynchronous ``SetWindowPos`` calls (posted
    to the UI thread: the caller never waits for it). Crossing to a monitor with another DPI moves the window
    first and sizes it second, so the runner's own DPI-change resize cannot leave it at the wrong size. Returns
    the target, None when nothing was done."""
    user32 = user32 or _user32()
    hwnd = hwnd or own_window(user32)
    if user32 is None or not hwnd:
        return None
    try:
        screens = screens if screens is not None else monitors(user32)
        state = saved_state(data_dir) or {}
        target = native_target(state.get("win"), screens, opened_on=_window_rect(user32, hwnd))
        if target is None:
            return None
        left, top, right, bottom = target["rect"]
        flags = _SWP_NOZORDER | _SWP_NOACTIVATE | _SWP_ASYNCWINDOWPOS
        current_dpi = int(user32.GetDpiForWindow(hwnd) or 0)
        if current_dpi and current_dpi != target["dpi"]:
            user32.SetWindowPos(hwnd, None, left, top, 0, 0, flags | _SWP_NOSIZE)
        user32.SetWindowPos(hwnd, None, left, top, right - left, bottom - top, flags)
        if target["maximized"]:
            user32.ShowWindowAsync(hwnd, _SW_MAXIMIZE)
    except Exception:
        return None
    return target


def ensure_window_shown(hwnd: Any = None, user32: Any = None) -> bool:
    """Windows: show the window when it is hidden (Flet's start-up race, see the module notes) and not minimised;
    True when it had to. Asynchronous (``ShowWindowAsync``)."""
    user32 = user32 or _user32()
    hwnd = hwnd or own_window(user32)
    if user32 is None or not hwnd:
        return False
    try:
        if user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return False
        user32.ShowWindowAsync(hwnd, _SW_SHOW)
    except Exception:
        return False
    return True
