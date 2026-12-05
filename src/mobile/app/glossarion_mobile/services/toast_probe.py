"""Flet Mini on Windows: does the Windows notification service answer before the toast plug-in is started?

The extension posts toasts through flutter_local_notifications_windows 3.1.x, whose ``init`` (``ffi_api.cpp``)
calls ``ToastNotificationManager::CreateToastNotifier`` synchronously on the Flutter UI thread. On a computer whose
notification service is slow or not answering that COM call blocks for minutes, and the whole window freezes with
it: no frames, no clicks ("Allow notifications" froze the program). A Dart-side timeout cannot fire, its timer runs
on the blocked thread (upstream issue and fix: flutter_local_notifications PR #2826, merged after the last release,
4.0.1, which also needs a newer Flutter).

So the same WinRT call (``RoGetActivationFactory`` + ``IToastNotificationManagerStatics::CreateToastNotifierWithId``
for the app's AppUserModelID) is made here first, on a Python thread of its own: :func:`service_answers` waits up to
:data:`PROBE_TIMEOUT` seconds. ``True``: the service answered (also with an error HRESULT: it does not block, so
the plug-in's call will not either). ``False``: it did not answer in time, and ``NativeBridge.init_notifications``
leaves the plug-in alone instead of freezing the window; a later call asks again (one probe thread at a time; a
probe that answers late counts from then on).

ctypes only; importing this module touches nothing native. Off Windows every probe answers ``True``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Any, Callable, Optional

log = logging.getLogger("glossarion.toast_probe")

__all__ = ["APP_USER_MODEL_ID", "PROBE_TIMEOUT", "create_toast_notifier", "last_error", "reset", "service_answers",
           "start_probe"]

#: Must match ``DesktopNotifications.kWindowsAppUserModelId`` (the extension's desktop_notifications.dart)
APP_USER_MODEL_ID = "Glossarion.FletMini"
#: Seconds :func:`service_answers` waits for the notification service (it answers in milliseconds when healthy)
PROBE_TIMEOUT = 4.0

_TOAST_MANAGER = "Windows.UI.Notifications.ToastNotificationManager"
_IID_TOAST_MANAGER_STATICS = "{50AC103F-D235-4598-BBEF-98FE4D1A3AD4}"
_RO_INIT_MULTITHREADED = 1
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106: the thread already has another apartment (still usable)

_LOCK = threading.Lock()
#: ``thread``: the running probe; ``done``: its event; ``answered``: a probe returned; ``error``: what it returned
_STATE: dict = {"thread": None, "done": None, "answered": False, "error": "", "started": 0.0}


def create_toast_notifier(aumid: str = APP_USER_MODEL_ID) -> str:
    """The toast plug-in's blocking call, made on the calling thread: "" when the notifier was created, else what
    failed (an HRESULT or an exception). Either way the service answered; a stuck service never returns."""
    if os.name != "nt":
        return ""
    import ctypes
    from ctypes import wintypes

    combase = ctypes.WinDLL("combase")
    ole32 = ctypes.WinDLL("ole32")
    initialised = combase.RoInitialize(_RO_INIT_MULTITHREADED)
    hstrings: list = []
    objects: list = []

    def hstring(text: str) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        hr = combase.WindowsCreateString(ctypes.c_wchar_p(text), len(text), ctypes.byref(handle))
        if hr < 0:
            raise OSError(f"WindowsCreateString 0x{hr & 0xFFFFFFFF:08X}")
        hstrings.append(handle)
        return handle

    def method(obj: ctypes.c_void_p, index: int, *argtypes: Any) -> Any:
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtable[index])

    try:
        class Guid(ctypes.Structure):
            _fields_ = [("Data1", wintypes.DWORD), ("Data2", wintypes.WORD), ("Data3", wintypes.WORD),
                        ("Data4", ctypes.c_ubyte * 8)]

        iid = Guid()
        hr = ole32.IIDFromString(ctypes.c_wchar_p(_IID_TOAST_MANAGER_STATICS), ctypes.byref(iid))
        if hr < 0:
            return f"IIDFromString 0x{hr & 0xFFFFFFFF:08X}"
        factory = ctypes.c_void_p()
        hr = combase.RoGetActivationFactory(hstring(_TOAST_MANAGER), ctypes.byref(iid), ctypes.byref(factory))
        if hr < 0 or not factory:
            return f"RoGetActivationFactory 0x{hr & 0xFFFFFFFF:08X}"
        objects.append(factory)
        notifier = ctypes.c_void_p()
        # IInspectable (6 slots), then CreateToastNotifier, CreateToastNotifierWithId, GetTemplateContent
        hr = method(factory, 7, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))(
            factory, hstring(aumid), ctypes.byref(notifier))
        if notifier:
            objects.append(notifier)
        return "" if hr >= 0 else f"CreateToastNotifierWithId 0x{hr & 0xFFFFFFFF:08X}"
    except Exception as exc:  # a broken COM set-up answers too: it does not block
        return f"{type(exc).__name__}: {exc}"
    finally:
        for obj in objects:
            try:
                method(obj, 2)(obj)  # IUnknown::Release
            except Exception:
                pass
        for handle in hstrings:
            combase.WindowsDeleteString(handle)
        if initialised >= 0:
            combase.RoUninitialize()


def start_probe(runner: Callable[[], str] = create_toast_notifier) -> threading.Event:
    """Start a probe thread unless one is still running; its event is set when the call returned."""
    with _LOCK:
        done = _STATE["done"]
        if done is not None and not done.is_set():
            return done  # still waiting for the service: never a second stuck thread
        done = threading.Event()
        _STATE.update(done=done, started=time.monotonic())

    def run() -> None:
        try:
            error = runner()
        except BaseException as exc:  # noqa: BLE001 - anything the call raised is an answer
            error = f"{type(exc).__name__}: {exc}"
        with _LOCK:
            _STATE["answered"] = True
            _STATE["error"] = str(error or "")
        if error:
            log.info("notification service answered with an error: %s", error)
        done.set()

    thread = threading.Thread(target=run, name="gl-toast-probe", daemon=True)
    _STATE["thread"] = thread
    thread.start()
    return done


async def service_answers(timeout: float = PROBE_TIMEOUT,
                          runner: Callable[[], str] = create_toast_notifier) -> bool:
    """True once a probe returned (this one or an earlier one), False when the service did not answer within
    ``timeout`` seconds (the probe keeps waiting in the background)."""
    if _STATE["answered"]:
        return True
    done = start_probe(runner)
    deadline = time.monotonic() + max(0.0, timeout)
    while not done.is_set():
        left = deadline - time.monotonic()
        if left <= 0:
            log.warning("the Windows notification service did not answer in %.0f s (waiting %.0f s so far)",
                        timeout, time.monotonic() - _STATE["started"])
            return False
        await asyncio.sleep(min(0.05, left))
    return True


def last_error() -> str:
    """What the last probe's call returned ("" when it worked or none ran)."""
    return str(_STATE["error"])


def reset() -> None:
    """Forget every probe (tests)."""
    with _LOCK:
        _STATE.update(thread=None, done=None, answered=False, error="", started=0.0)


def state() -> Optional[dict]:
    """``{"answered", "waiting", "error"}`` for diagnostics."""
    done = _STATE["done"]
    return {"answered": bool(_STATE["answered"]), "waiting": bool(done is not None and not done.is_set()),
            "error": str(_STATE["error"])}
