"""Flet Mini start-up on Windows (owner's multi-monitor test of v9.15.26): the window Flet hid at start, the native
placement across monitors with different scales, starts that hang (WMI, a stuck start, a warm import that never
ends) and the notification permission that froze the window (toast_probe)."""
from __future__ import annotations

import asyncio
import json
import os
import platform as std_platform
import re
import sys
import threading
import time
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
for _entry in (str(MOBILE_DIR / "extensions" / "flet_glossarion_native" / "src"), str(APP_DIR),
               str(MOBILE_DIR.parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

ft = pytest.importorskip("flet")

import flet_glossarion_native as gn  # noqa: E402
from glossarion_mobile import desktop_window  # noqa: E402
from glossarion_mobile import runtime_bootstrap as rb  # noqa: E402
from glossarion_mobile.services import native as native_mod  # noqa: E402
from glossarion_mobile.services import toast_probe  # noqa: E402
from glossarion_mobile.services.background import BackgroundExecution  # noqa: E402
from glossarion_mobile.services.notifications import JobNotifications  # noqa: E402


def run(coro):
    return asyncio.run(coro)


def _page(platform: str, web: bool = False):
    return types.SimpleNamespace(platform=types.SimpleNamespace(value=platform), web=web)


@pytest.fixture(autouse=True)
def _fresh_probe():
    toast_probe.reset()
    yield
    toast_probe.reset()


# ---------------------------------------------------------------- problem 5: the notification permission froze


def test_probe_answers_and_a_silent_service_times_out_with_one_thread():
    assert run(toast_probe.service_answers(1.0, runner=lambda: "")) is True
    assert run(toast_probe.service_answers(0.0, runner=lambda: 1 / 0)) is True  # answered once: stays answered

    toast_probe.reset()
    release = threading.Event()
    calls: list = []

    def stuck() -> str:
        calls.append(1)
        release.wait(5)
        return ""

    started = time.monotonic()
    assert run(toast_probe.service_answers(0.2, runner=stuck)) is False
    assert time.monotonic() - started < 2  # the caller never waits for the stuck call
    assert run(toast_probe.service_answers(0.1, runner=stuck)) is False
    assert calls == [1]  # still the first probe: never a second stuck thread
    assert toast_probe.state()["waiting"] is True
    release.set()
    deadline = time.monotonic() + 3
    while toast_probe.state()["waiting"] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert run(toast_probe.service_answers(0.1, runner=stuck)) is True  # a late answer counts from then on


def test_an_error_from_the_service_is_still_an_answer():
    assert run(toast_probe.service_answers(1.0, runner=lambda: "CreateToastNotifierWithId 0x80070490")) is True
    assert toast_probe.last_error().startswith("CreateToastNotifierWithId")


@pytest.mark.skipif(os.name != "nt", reason="the WinRT call exists on Windows only")
def test_the_real_winrt_call_returns_on_this_computer():
    assert toast_probe.create_toast_notifier() == ""


class Recorder:
    def __init__(self, results=None):
        self.calls: list = []
        self.results = {"init_notifications": True, **(results or {})}

    async def __call__(self, method, arguments=None, timeout=None):
        self.calls.append((method, arguments))
        return self.results.get(method)

    def names(self):
        return [name for name, _args in self.calls]


def _windows_bridge(monkeypatch, results=None):
    monkeypatch.setenv("FLET_PLATFORM", "windows")
    page = _page("windows")
    native = gn.GlossarionNative()
    native._page_or_none = lambda: page
    recorder = Recorder(results)
    native._invoke_method = recorder
    return native_mod.NativeBridge(page, native=native), recorder


def test_windows_never_starts_the_toast_plugin_while_the_service_is_silent(monkeypatch):
    bridge, recorder = _windows_bridge(monkeypatch, {
        "get_platform_info": {"notifications_enabled": False, "notifications_initialized": False}})
    answers = iter([False, False, True])

    async def probe(*_args, **_kwargs):
        return next(answers)

    monkeypatch.setattr(toast_probe, "service_answers", probe)
    notes = JobNotifications(bridge, platform="desktop")
    background = BackgroundExecution(bridge, platform="desktop", notifications=notes, prefs=None)

    status = run(background.request_notification_permission())
    assert "init_notifications" not in recorder.names()  # the UI thread was never handed the blocking call
    assert bridge.notification_error == native_mod.NOTIFICATION_SERVICE_SILENT
    assert status == ""  # not a definite answer: asked again later
    state = run(background.notification_status())
    assert state["state"] == "unknown" and state["error"] == native_mod.NOTIFICATION_SERVICE_SILENT

    from glossarion_mobile.ui.screens.pages_feature import AccountsProfilesFeature as PagesFeature
    welcome_state = run(PagesFeature.permission_status(background))
    assert welcome_state == {"notifications": False, "notifications_error": native_mod.NOTIFICATION_SERVICE_SILENT}

    assert run(notes.ensure_init()) is False  # second try: still silent, still not cached as "off"
    assert run(notes.ensure_init()) is True  # the service answered: now the plug-in starts
    assert recorder.names().count("init_notifications") == 1 and bridge.notification_error == ""


def test_the_welcome_says_why_notifications_could_not_be_asked():
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.screens.welcome import WelcomeScreen

    screen = WelcomeScreen(parse_route("/welcome"), current_model=lambda: "",
                           config_get=lambda key, default=None: default)
    screen.permission_state = {"notifications": False, "notifications_error": "service silent"}
    control = screen._permission_control("notifications", "Notifications allowed", "Allow notifications", None)
    keys = [getattr(c, "key", None) for c in control.controls]
    assert keys == ["welcome-ask-notifications", "welcome-error-notifications"]
    assert control.controls[1].value == "service silent"
    screen.permission_state = {"notifications": False}
    plain = screen._permission_control("notifications", "Notifications allowed", "Allow notifications", None)
    assert plain.key == "welcome-ask-notifications"


# ---------------------------------------------------------------- problem 3: starts that hang end visibly


@pytest.mark.skipif(os.name != "nt", reason="platform asks WMI on Windows only")
def test_platform_answers_without_wmi(monkeypatch):
    import subprocess

    monkeypatch.setattr(std_platform, "_wmi_query", std_platform._wmi_query)
    monkeypatch.setattr(std_platform, "_syscmd_ver", std_platform._syscmd_ver)
    monkeypatch.setattr(std_platform, "_uname_cache", None, raising=False)
    rb._skip_wmi_queries()
    with pytest.raises(OSError):
        std_platform._wmi_query("OS", "Version")

    def no_spawn(*args, **kwargs):  # the fallback must not run "cmd /c ver" either
        raise AssertionError(f"spawned {args}")

    monkeypatch.setattr(subprocess, "check_output", no_spawn)
    version = sys.getwindowsversion()
    major, minor, _build = (version.platform_version or version[:3])[:3]
    assert re.fullmatch(rf"{major}\.{minor}\.\d+", std_platform.uname().version)
    assert std_platform.machine() in ("AMD64", "ARM64", "x86")


@pytest.fixture
def watchdog_state(monkeypatch):
    monkeypatch.setattr(rb, "_STARTUP", {"done": None, "stage": "", "since": 0.0, "thread": None})


def test_a_stuck_start_logs_where_it_waits_and_asks(watchdog_state, caplog):
    asked: list = []
    quit_calls: list = []
    rb.startup_stage("loading the app")
    with caplog.at_level("ERROR", logger="glossarion.bootstrap"):
        thread = rb.start_startup_watchdog(0.05, ask=lambda text: asked.append(text) or False,
                                           quit_app=lambda: quit_calls.append(1))
        thread.join(3)
    assert quit_calls == [1] and len(asked) == 1
    assert "loading the app" in asked[0] and "Retry" in asked[0] and "run.log" in asked[0]
    assert "start-up stalled" in caplog.text and "--- thread MainThread" in caplog.text


def test_retry_keeps_waiting_and_the_first_page_ends_the_watch(watchdog_state):
    asked: list = []

    def keep_waiting(text: str) -> bool:
        asked.append(text)
        return True

    thread = rb.start_startup_watchdog(0.05, ask=keep_waiting, quit_app=lambda: pytest.fail("quit"))
    deadline = time.monotonic() + 3
    while len(asked) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(asked) >= 2  # Retry: asked again after another wait
    rb.emit_marker(rb.MARKER_READY)  # the first page is up
    thread.join(3)
    assert not thread.is_alive()


def test_a_quick_start_never_asks(watchdog_state):
    thread = rb.start_startup_watchdog(0.3, ask=lambda text: pytest.fail("asked"), quit_app=lambda: pytest.fail("q"))
    rb.startup_reached()
    thread.join(3)
    assert not thread.is_alive()


def test_the_watchdog_runs_in_built_desktop_apps_only(watchdog_state, monkeypatch):
    monkeypatch.setattr(rb, "get_paths", lambda: None)
    assert rb.start_startup_watchdog(0.01) is None  # flet run / host: nothing started
    for platform, source, dev in (("android", "bundle", False), ("desktop", "repo", False),
                                  ("desktop", "bundle", True)):
        paths = types.SimpleNamespace(platform=platform, backend_source=source, dev_storage=dev, logs=Path("."))
        monkeypatch.setattr(rb, "get_paths", lambda p=paths: p)
        assert rb.start_startup_watchdog(0.01) is None


def test_main_starts_the_watchdog_right_after_the_bootstrap():
    text = (APP_DIR / "main.py").read_text(encoding="utf-8")
    assert text.index("runtime_bootstrap.bootstrap(") < text.index("start_startup_watchdog()") < text.index(
        "import flet as ft")


class _Signal:
    def __init__(self, value=None):
        self.value = value

    def set(self, value):
        self.value = value


def test_a_warm_import_that_never_ends_becomes_a_visible_failure():
    from glossarion_mobile.app import GlossarionApp
    from glossarion_mobile.state.app_state import BLOCK_ENGINE_FAILED

    app = types.SimpleNamespace(state=types.SimpleNamespace(backend=_Signal()), BACKEND_STALL_SECS=240.0)
    GlossarionApp._backend_stalled(app)
    result = app.state.backend.value
    assert result["ok"] is False and result["stalled"] is True and "240 s" in result["failed"]["warm import"]
    from glossarion_mobile.state.app_state import AppState

    state = AppState()
    state.backend.set(result)
    assert state.send_block() == BLOCK_ENGINE_FAILED
    GlossarionApp._on_backend_ready(types.SimpleNamespace(state=state, paths=None), {"ok": True, "modules": 3})
    assert state.engine_ready  # a late result still replaces the failure
    done = types.SimpleNamespace(state=types.SimpleNamespace(backend=_Signal({"ok": True})))
    GlossarionApp._backend_stalled(done)
    assert done.state.backend.value == {"ok": True}  # finished in time: untouched


# ---------------------------------------------------------------- problems 1 and 2: the window


SCREENS = [  # a 150 % 4K-ish left monitor (primary) and a 100 % monitor on its right
    {"rect": (0, 0, 2880, 1800), "work": (0, 0, 2880, 1752), "dpi": 144, "primary": True},
    {"rect": (2880, 0, 4800, 1080), "work": (2880, 0, 4800, 1040), "dpi": 96, "primary": False},
]


def test_first_start_is_centred_on_the_monitor_it_opened_on_at_its_scale():
    target = desktop_window.native_target(None, SCREENS, opened_on=[2900, 10, 4180, 730])
    assert target["dpi"] == 96 and not target["maximized"]
    left, top, right, bottom = target["rect"]
    assert (right - left, bottom - top) == desktop_window.DEFAULT_SIZE  # 1280 x 800 at 100 %
    assert SCREENS[1]["work"][0] <= left and right <= SCREENS[1]["work"][2]
    primary = desktop_window.native_target(None, SCREENS)
    assert primary["dpi"] == 144 and primary["rect"][2] - primary["rect"][0] == 1920  # 1280 logical at 150 %


def test_a_saved_spot_comes_back_on_its_own_monitor():
    saved = {"rect": [3000, 100, 4200, 900], "dpi": 96, "maximized": True}
    assert desktop_window.native_target(saved, SCREENS) == {"rect": [3000, 100, 4200, 900], "dpi": 96,
                                                           "maximized": True}


def test_a_monitor_whose_scale_changed_rescales_the_window():
    saved = {"rect": [100, 100, 1380, 900], "dpi": 96, "maximized": False}  # saved while the left one was 100 %
    target = desktop_window.native_target(saved, SCREENS)
    left, top, right, bottom = target["rect"]
    assert target["dpi"] == 144 and (right - left, bottom - top) == (1920, 1200)
    assert right <= SCREENS[0]["work"][2] and bottom <= SCREENS[0]["work"][3]


def test_a_spot_on_an_unplugged_monitor_falls_back_to_a_present_one():
    saved = {"rect": [-2000, 100, -800, 900], "dpi": 120, "maximized": True}  # a left monitor that is gone
    target = desktop_window.native_target(saved, SCREENS)
    assert target["dpi"] == 144 and target["maximized"] is False
    left, top, right, bottom = target["rect"]
    assert 0 <= left and right <= 2880 and 0 <= top and bottom <= 1752


def test_saved_native_records_are_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop_window, "_LAST_WRITE", [0.0, None])
    monkeypatch.setattr(desktop_window, "_PENDING", [None, None])
    native = {"rect": [10, 20, 1290, 820], "dpi": 144, "maximized": False}
    assert desktop_window.remember(tmp_path, 1280, 800, native=native, clock=lambda: 10.0)
    assert desktop_window.saved_state(tmp_path)["win"] == native
    for junk in ({"rect": [0, 0, 0, 0], "dpi": 96}, {"rect": "x"}, {"rect": [0, 0, 100, 100], "dpi": 5}, None):
        assert desktop_window._valid_native(junk) is None


def test_a_held_back_write_is_flushed_so_the_last_spot_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop_window, "_LAST_WRITE", [0.0, None])
    monkeypatch.setattr(desktop_window, "_PENDING", [None, None])
    assert desktop_window.remember(tmp_path, 1300, 800, left=5, top=5, clock=lambda: 100.0)
    assert not desktop_window.remember(tmp_path, 1400, 800, left=50, top=60, clock=lambda: 100.4)
    assert desktop_window.has_pending()
    assert desktop_window.flush_pending(clock=lambda: 101.5)
    data = json.loads((tmp_path / desktop_window.STATE_FILE).read_text(encoding="utf-8"))
    assert (data["width"], data["left"], data["top"]) == (1400, 50, 60) and not desktop_window.has_pending()


def test_every_built_window_plan_says_visible(tmp_path, monkeypatch):
    """Flet's first window snapshot can say visible: false (taken before the runner showed the window); its
    first window update then hid the window for good ("it did not launch the first time")."""
    monkeypatch.setenv("FLET_PLATFORM", "windows")
    native = desktop_window.window_plan(_page("windows"), tmp_path, native=True)
    assert native == {"min_width": 380, "min_height": 560, "resizable": True, "visible": True}  # no logical spot
    monkeypatch.setenv("FLET_PLATFORM", "linux")
    assert desktop_window.window_plan(_page("linux"), tmp_path, screen=None)["visible"] is True
    monkeypatch.delenv("FLET_PLATFORM")
    assert "visible" not in desktop_window.window_plan(_page("windows"))  # flet run: Flet's own window


def test_window_events_before_the_placement_are_not_remembered(tmp_path, monkeypatch):
    from glossarion_mobile import app as app_mod

    monkeypatch.setenv("FLET_PLATFORM", "linux")
    monkeypatch.setattr(desktop_window, "_LAST_WRITE", [0.0, None])
    monkeypatch.setattr(desktop_window, "_PENDING", [None, None])
    window = types.SimpleNamespace(width=1280, height=720, left=10, top=10, maximized=False)
    page = types.SimpleNamespace(platform=types.SimpleNamespace(value="linux"), web=False, window=window)
    app = types.SimpleNamespace(page=page, is_mobile=False, paths=types.SimpleNamespace(data=tmp_path),
                                window_placed=False)
    app_mod._remember_window_size(app, force=True)
    assert not (tmp_path / desktop_window.STATE_FILE).exists()  # the template's 1280 x 720 at (10, 10)
    app.window_placed = True
    app_mod._remember_window_size(app, force=True)
    assert desktop_window.saved_state(tmp_path)["width"] == 1280


def test_placement_moves_first_then_sizes_when_the_scale_differs(tmp_path):
    calls: list = []

    class User32:
        def GetDpiForWindow(self, hwnd):
            return 96

        def GetWindowRect(self, hwnd, rect):
            return 0

        def SetWindowPos(self, *args):
            calls.append(("pos", args[2:7]))

        def ShowWindowAsync(self, hwnd, cmd):
            calls.append(("show", cmd))

    pytest.importorskip("ctypes.wintypes")  # _window_rect builds a RECT

    target = desktop_window.place_native_window(tmp_path, hwnd=1, user32=User32(), screens=SCREENS[:1])
    assert target["dpi"] == 144
    left, top, right, bottom = target["rect"]
    flags = desktop_window._SWP_NOZORDER | desktop_window._SWP_NOACTIVATE | desktop_window._SWP_ASYNCWINDOWPOS
    assert calls == [("pos", (left, top, 0, 0, flags | desktop_window._SWP_NOSIZE)),
                     ("pos", (left, top, right - left, bottom - top, flags))]
