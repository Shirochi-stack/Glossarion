"""Flet Mini (the built Windows / macOS / Linux app): the phone's notifications and updater on the desktop, and
the NPU there.

* the desktop routing: ``create_native`` gives the built desktop app the real ``GlossarionNative`` (notification
  methods only, ``flet_glossarion_native.DESKTOP_METHODS``), ``NativeBridge`` keeps every phone service on its
  stand-in (``is_stub``) and passes the toast identity; a ``flet run`` window keeps ``NativeStub``;
* every notification the app posts (``JobNotifications``' sites, the cloud sync's, the updater's) reaches the
  extension's desktop path, seen at the Dart channel boundary (a fake ``_invoke_method``);
* ``BackgroundExecution`` on the desktop: the job notification with its progress bar, Stop / Open, the
  notification state per OS, the system settings; a click brings the window forward;
* the updater: the automatic check and its re-check, one announcement per release, the download notification
  (progress, downloaded with Install and restart, failed with Retry) and the notification actions, the install
  plan per platform;
* the NPU: one capability table, a phone's saved NPU choices fall back on the desktop, nothing NPU is imported.
"""

from __future__ import annotations

import asyncio
import os
import sys
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
# this checkout's extension first (the venv may hold an editable install of another checkout)
for _entry in (str(MOBILE_DIR / "extensions" / "flet_glossarion_native" / "src"), str(APP_DIR),
               str(MOBILE_DIR.parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

ft = pytest.importorskip("flet")

import flet_glossarion_native as gn  # noqa: E402
from glossarion_mobile.services import native as native_mod  # noqa: E402
from glossarion_mobile.services import notifications as notes_mod  # noqa: E402
from glossarion_mobile.services.background import BackgroundExecution  # noqa: E402
from glossarion_mobile.services.jobs import JobSnapshot, JobSpec, JobState, Progress  # noqa: E402
from glossarion_mobile.services.notifications import JobNotifications  # noqa: E402

DESKTOP = ("windows", "macos", "linux")


def run(coro):
    return asyncio.run(coro)


def _page(platform: str, web: bool = False):
    return types.SimpleNamespace(platform=types.SimpleNamespace(value=platform), web=web)


class Recorder:
    """The Dart side of the channel: every forwarded call, with canned answers."""

    def __init__(self, results=None):
        self.calls: list = []
        self.results = {"init_notifications": True, "show_notification": True, "start_job_service": True,
                        "is_job_service_running": False, **(results or {})}

    async def __call__(self, method, arguments=None, timeout=None):
        self.calls.append((method, arguments))
        return self.results.get(method)

    def names(self):
        return [name for name, _args in self.calls]

    def of(self, method):
        return [args for name, args in self.calls if name == method]


def desktop_bridge(platform="windows", monkeypatch=None, results=None):
    """The built Flet Mini app's bridge: the real extension class on a desktop page with ``FLET_PLATFORM``."""
    monkeypatch.setenv("FLET_PLATFORM", platform)
    page = _page(platform)
    native = gn.GlossarionNative()
    native._page_or_none = lambda: page
    recorder = Recorder(results)
    native._invoke_method = recorder
    bridge = native_mod.NativeBridge(page, native=native)
    return bridge, recorder


def _snap(**kwargs):
    base = dict(id="abc123abc123", spec=JobSpec("translate", "Book.epub", ("a",), origin={"type": "chat", "cid": "7"}),
                state=JobState.RUNNING, created=0.0, started=100.0)
    base.update(kwargs)
    return JobSnapshot(**base)


# ---------------------------------------------------------------- desktop routing


@pytest.mark.parametrize("platform", DESKTOP)
def test_built_desktop_app_gets_the_extension_and_flet_run_the_stub(platform, monkeypatch):
    monkeypatch.delenv("GLOSSARION_FORCE_NATIVE_STUB", raising=False)
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    assert isinstance(native_mod.create_native(_page(platform)), native_mod.NativeStub)  # flet run
    monkeypatch.setenv("FLET_PLATFORM", platform)
    created = native_mod.create_native(_page(platform), {"on_notification": None, "on_foreground": None})
    assert isinstance(created, gn.GlossarionNative)
    assert isinstance(native_mod.create_native(_page(platform, web=True)), native_mod.NativeStub)
    monkeypatch.setenv("GLOSSARION_FORCE_NATIVE_STUB", "1")
    assert isinstance(native_mod.create_native(_page(platform)), native_mod.NativeStub)


def test_bridge_desktop_flags_and_identity(monkeypatch):
    bridge, recorder = desktop_bridge("windows", monkeypatch)
    # phone services keep their stand-in, notifications reach the OS
    assert bridge.desktop is True and bridge.is_stub is True and bridge.notifications_native is True
    assert bridge.desktop_platform == "windows"
    bridge.notification_identity = {"app_name": "Glossarion", "icon_path": "C:/Glossarion/assets/icon.png", "x": 1}
    assert run(bridge.init_notifications()) is True
    assert recorder.of("init_notifications") == [{
        "channels": [c.to_map() for c in gn.DEFAULT_NOTIFICATION_CHANNELS], "request_permission": True,
        "app_name": "Glossarion", "icon_path": "C:/Glossarion/assets/icon.png"}]
    # the phone-only calls never reach the channel
    assert run(bridge.take_photo())["error"] == "unavailable"
    assert run(bridge.move_task_to_back()) is False
    assert run(bridge.install_package("x.apk"))["ok"] is False
    assert recorder.names() == ["init_notifications"]

    stub = native_mod.NativeBridge(native=native_mod.NativeStub("host"))
    assert stub.desktop is False and stub.is_stub is True and stub.notifications_native is False
    assert stub.desktop_platform == ""


def test_phone_bridge_sends_no_desktop_identity(monkeypatch):
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    page = _page("android")
    native = gn.GlossarionNative()
    native._page_or_none = lambda: page
    recorder = Recorder()
    native._invoke_method = recorder
    bridge = native_mod.NativeBridge(page, native=native)
    bridge.notification_identity = {"app_name": "Glossarion", "icon_path": "/x.png"}
    assert bridge.desktop is False and bridge.is_stub is False and bridge.notifications_native is True
    run(bridge.init_notifications())
    assert set(recorder.of("init_notifications")[0]) == {"channels", "request_permission"}


# ------------------------------------------------- every notification site reaches the desktop path


def test_every_app_notification_reaches_the_desktop_extension(monkeypatch):
    from glossarion_mobile.services.cloud_sync import CloudNotifier

    bridge, recorder = desktop_bridge("macos", monkeypatch)
    notifications = JobNotifications(bridge, platform="desktop")
    done = _snap(state=JobState.DONE, progress=Progress(total=2, completed=2), outputs=("/out/Book.epub",))
    waiting = _snap(question={"kind": "glossary_review", "id": "q1"})

    async def scenario():
        sites = [
            ("test_notification", notifications.test_notification()),
            ("job_finished", notifications.job_finished(done)),
            ("glossary_review_needed", notifications.glossary_review_needed(waiting)),
            ("answer_needed", notifications.answer_needed(waiting, "Pick a style")),
            ("paused", notifications.paused(waiting)),
            ("finishing", notifications.finishing(waiting)),
            ("sign_in_required", notifications.sign_in_required("ChatGPT")),
            ("update_available", notifications.update_available("Glossarion v9.16.0 is available.",
                                                                 can_download=True)),
            ("update_progress", notifications.update_progress("X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg", 40, 80, 200)),
            ("update_downloaded", notifications.update_downloaded("X.dmg", install_action=True)),
            ("update_failed", notifications.update_failed("SHA-256 mismatch")),
            ("cloud", CloudNotifier(notifications, bridge).show("upload-failed", "Cloud save failed", "Retry later",
                                                                "/settings/cloud")),
        ]
        results = {}
        for name, coro in sites:
            results[name] = await coro
        await notifications.cancel_action(waiting.id)
        await notifications.cancel_resumed(done.id)
        await notifications.cancel_update_available()
        await notifications.cancel_update_download()
        return results

    results = run(scenario())
    assert all(results.values()), results
    shown = recorder.of("show_notification")
    assert len(shown) == 12
    assert recorder.names()[0] == "init_notifications"  # set up once, before the first post
    assert recorder.names().count("init_notifications") == 1
    assert all(str(n["payload"]).startswith("glossarion://app/") for n in shown)
    by_title = {n["title"]: n for n in shown}
    assert [a["id"] for a in by_title["Glossary ready: review needed"]["actions"]] == ["accept", "open"]
    assert [a["id"] for a in by_title["Done: Book.epub"]["actions"]] == ["open", "share"]
    progress = by_title["Downloading X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg"]
    assert progress["progress"] == [40, 100] and progress["silent"] is True and progress["ongoing"] is True
    assert progress["channel_id"] == "jobs.progress"
    assert [a["id"] for a in by_title["Update downloaded"]["actions"]] == ["install"]
    assert [a["id"] for a in by_title["Update failed"]["actions"]] == ["update"]
    assert [a["id"] for a in by_title["Glossarion update available"]["actions"]] == ["update", "open"]
    cancelled = [args["id"] for args in recorder.of("cancel_notification")]
    assert notes_mod.UPDATE_AVAILABLE_ID in cancelled and notes_mod.UPDATE_DOWNLOAD_ID in cancelled
    assert notes_mod.action_notification_id(waiting.id) in cancelled
    assert notes_mod.done_notification_id(done.id) in cancelled
    # the update ids stay clear of the job service's and the job ranges
    ids = {notes_mod.UPDATE_AVAILABLE_ID, notes_mod.UPDATE_DOWNLOAD_ID}
    assert gn.JOB_SERVICE_NOTIFICATION_ID not in ids and all(i < 41200 for i in ids)


def test_update_actions_parse_and_route(monkeypatch):
    tap = JobNotifications.parse_event({"payload": "glossarion://app/settings/updates", "action_id": "install",
                                        "notification_id": notes_mod.UPDATE_DOWNLOAD_ID})
    assert tap.action == notes_mod.ACTION_INSTALL and tap.route == notes_mod.UPDATES_ROUTE
    assert JobNotifications.parse_event({"payload": "glossarion://app/settings/updates",
                                         "action_id": "update"}).action == notes_mod.ACTION_UPDATE

    from glossarion_mobile.ui.screens.jobs import JobsFeature

    actions: list = []
    navigated: list = []

    async def navigate(route):
        navigated.append(route)

    feature = JobsFeature.__new__(JobsFeature)
    feature.app = types.SimpleNamespace(updates_feature=types.SimpleNamespace(on_notification_action=actions.append),
                                        navigate=navigate)
    feature.service = types.SimpleNamespace(snapshot=lambda *a: None)
    run(feature._on_notification({"payload": "glossarion://app/settings/updates", "action_id": "update"}))
    run(feature._on_notification({"payload": "glossarion://app/settings/updates", "action_id": "install"}))
    run(feature._on_notification({"payload": "glossarion://app/settings/updates"}))  # a tap: the screen
    assert actions == ["update", "install"] and navigated == ["/settings/updates"]


# ---------------------------------------------------------------- BackgroundExecution on the desktop


class FakeJobs:
    def __init__(self, snap=None):
        self.snap = snap
        self.stops: list = []

    def snapshot(self, job_id=None):
        return self.snap

    def request_stop(self, job_id=None, *, force=False, escalate=True, reason=""):
        self.stops.append(reason)
        return "graceful"


class FakePrefs(dict):
    def set(self, key, value):
        self[key] = value


def _background(bridge, **kwargs):
    jobs = kwargs.pop("jobs", FakeJobs())
    clock = types.SimpleNamespace(now=1000.0)
    background = BackgroundExecution(bridge, platform="desktop", jobs=jobs,
                                     notifications=JobNotifications(bridge, platform="desktop"),
                                     prefs=FakePrefs(), clock=lambda: clock.now, **kwargs)
    return background, jobs, clock


def test_desktop_job_notification_lifecycle(monkeypatch):
    bridge, recorder = desktop_bridge("linux", monkeypatch)
    navigated: list = []
    background, jobs, clock = _background(bridge, navigate_route=navigated.append)
    assert background.is_desktop and background.desktop_platform == "linux" and not background.is_android

    async def scenario():
        await background.prepare_for_run(JobSpec("translate", "Book.epub", ("a",)))
        snap = _snap(state=JobState.STARTING, progress=Progress(total=10, completed=0))
        jobs.snap = snap
        await background.on_transition(snap, JobState.QUEUED)
        assert background.service_running
        running = _snap(progress=Progress(total=10, completed=4))
        jobs.snap = running
        clock.now += 2
        assert await background.job_progress(running)
        await background.on_foreground_event({"type": "tap"})
        await background.on_foreground_event({"type": "button", "button_id": "open"})
        await background.on_foreground_event({"type": "button", "button_id": "stop"})
        finished = _snap(state=JobState.DONE, progress=Progress(total=10, completed=10))
        jobs.snap = None
        await background.on_transition(finished, JobState.RUNNING)
        await background.on_foreground_event({"type": "destroyed", "is_timeout": False})

    run(scenario())
    start = recorder.of("start_job_service")[0]
    assert [b["id"] for b in start["buttons"]] == ["stop", "open"] and start["progress"] == [0, 10]
    assert start["service_id"] == gn.JOB_SERVICE_NOTIFICATION_ID
    update = recorder.of("update_job_service")[-1]
    assert update["progress"] == [4, 10] and update["title"]
    assert "stop_job_service" in recorder.names() and not background.service_running
    assert navigated == ["/job/abc123abc123", "/job/abc123abc123"]
    assert jobs.stops == ["Stop pressed in the notification"]
    finished_titles = [n["title"] for n in recorder.of("show_notification")]
    assert finished_titles == ["Done: Book.epub"]
    # no Android extras: no battery prompt, no re-post of a closed notification
    assert not any(c.startswith("permission:") for c in background.calls)
    assert run(background.repost_job_notification(None)) is False


@pytest.mark.parametrize("platform,info,state,status", [
    ("windows", {"notifications_enabled": True, "notifications_initialized": True}, "on", "granted"),
    ("linux", {"notifications_enabled": False, "notifications_initialized": True}, "blocked", ""),
    ("windows", {"notifications_enabled": False, "notifications_initialized": False}, "unknown", ""),
    ("macos", {"notifications_enabled": True, "notification_status": "authorized"}, "on", "granted"),
    ("macos", {"notifications_enabled": False, "notification_status": "denied"}, "blocked", "permanentlyDenied"),
    ("macos", {"notifications_enabled": False, "notification_status": "not_determined"}, "off", "not_determined"),
])
def test_desktop_notification_state(platform, info, state, status, monkeypatch):
    bridge, _recorder = desktop_bridge(platform, monkeypatch, {"get_platform_info": info})
    background, _jobs, _clock = _background(bridge)
    result = run(background.notification_status())
    assert result["state"] == state and result["status"] == status


def test_desktop_permission_request_and_system_settings(monkeypatch):
    from glossarion_mobile.services import background as bg

    bridge, recorder = desktop_bridge("macos", monkeypatch, {
        "get_platform_info": {"notifications_enabled": True, "notification_status": "authorized"}})
    background, _jobs, _clock = _background(bridge)
    assert run(background.request_notification_permission()) == "granted"
    assert recorder.of("init_notifications")[0]["request_permission"] is True  # macOS asks like iOS
    assert background.prefs[bg.PREF_NOTIFICATION_ASKED] is True
    opened: list = []
    real_open = bg.open_desktop_notification_settings
    monkeypatch.setattr(bg, "open_desktop_notification_settings", lambda platform: opened.append(platform) or True)
    assert run(background.open_notification_settings()) is True and opened == ["macos"]
    assert bg.DESKTOP_NOTIFICATION_SETTINGS["windows"] == "ms-settings:notifications"
    assert real_open("linux") is False  # no common page


def test_flet_run_and_host_tests_keep_the_phone_only_answers(monkeypatch):
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    bridge = native_mod.NativeBridge(_page("windows"), native=native_mod.NativeStub("flet run"))
    background, _jobs, _clock = _background(bridge)
    assert not background.is_desktop
    assert run(background.notification_status())["state"] == "unavailable"
    assert run(background.request_notification_permission()) == "unavailable (desktop)"


def test_notifications_screen_offers_the_desktop_controls(monkeypatch):
    from glossarion_mobile.ui.screens.notifications import NotificationsScreen

    bridge, _recorder = desktop_bridge("windows", monkeypatch)
    background, _jobs, _clock = _background(bridge)
    screen = NotificationsScreen.__new__(NotificationsScreen)
    screen.background = background
    assert screen.is_desktop and screen.native and not screen.is_android


def test_a_notification_click_brings_the_window_forward():
    from glossarion_mobile.app import GlossarionApp

    calls: list = []

    class Window:
        minimized = True

        async def to_front(self):
            calls.append("front")

    page = types.SimpleNamespace(window=Window(), update=lambda: calls.append("update"))
    app = types.SimpleNamespace(page=page)
    run(GlossarionApp._bring_window_forward(app, {"event": "notification", "payload": "glossarion://app/jobs"}))
    assert calls == ["update", "front"] and page.window.minimized is False
    calls.clear()
    run(GlossarionApp._bring_window_forward(app, {"event": "foreground", "type": "button", "button_id": "stop"}))
    run(GlossarionApp._bring_window_forward(app, {"event": "foreground", "type": "destroyed"}))
    assert calls == []
    run(GlossarionApp._bring_window_forward(app, {"event": "foreground", "type": "tap"}))
    assert calls == ["front"]


def test_the_notification_icon_is_the_app_icon(tmp_path):
    from glossarion_mobile.app import GlossarionApp

    app = types.SimpleNamespace(paths=types.SimpleNamespace(assets_dir=tmp_path))
    assert GlossarionApp._notification_icon(app) is None
    (tmp_path / "icon.png").write_bytes(b"png")
    assert GlossarionApp._notification_icon(app) == os.path.abspath(str(tmp_path / "icon.png"))
    assert (APP_DIR / "assets" / "icon.png").is_file()


# ---------------------------------------------------------------- the updater


class FakeService:
    def __init__(self, results, *, startup=True):
        self.current_version = "9.15.0"
        self.platform = "windows"
        self.results = list(results)
        self.last = None
        self.checks: list = []
        self._startup = startup

    def startup_enabled(self):
        return self._startup

    def last_checked(self):
        return 0.0

    def check(self, *, manual):
        self.checks.append(manual)
        result = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        self.last = result
        return result


class FakeNotifications:
    def __init__(self):
        self.calls: list = []

    def __getattr__(self, name):
        async def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return True

        return record


def _asset(name="X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip"):
    return types.SimpleNamespace(name=name, size_mb=200.0)


def _update(tag="v9.16.0", asset=None):
    asset = asset or _asset()
    return types.SimpleNamespace(status="update", message=f"Glossarion {tag} is available.", tag=tag,
                                 downloads=types.SimpleNamespace(available=True), download_asset=asset,
                                 install_asset=asset)


def _feature(results, *, installer=None, recheck=0.0, startup=True):
    from glossarion_mobile.ui.screens.updates import UpdatesFeature

    notes: list = []
    notifications = FakeNotifications()
    app = types.SimpleNamespace(
        page=_page("windows"), paths=types.SimpleNamespace(platform="windows"), is_mobile=False, config_store=None,
        state=types.SimpleNamespace(selftest_running=types.SimpleNamespace(value=False)),
        notify=lambda *a: notes.append(a), navigate_to=lambda *a, **k: notes.append(("nav",) + a),
        dispatcher=None, jobs=types.SimpleNamespace(notifications=notifications))
    clock = types.SimpleNamespace(now=0.0)
    feature = UpdatesFeature(app, service=FakeService(results, startup=startup), startup_delay=0,
                             installer=installer, recheck_interval=recheck, clock=lambda: clock.now)
    return feature, notes, notifications, clock


def test_automatic_check_rechecks_and_announces_each_release_once():
    async def scenario():
        same, newer = _update(), _update("v9.16.1", _asset("X_Glossarion_Flet_Mini_v9.16.1_Windows_x64.zip"))
        feature, notes, notifications, _clock = _feature([same, same, newer], recheck=0.01)
        await feature.startup_check()
        assert feature.recheck_task is not None
        for _ in range(200):
            if len(feature.service.checks) >= 3:
                break
            await asyncio.sleep(0.01)
        feature.recheck_task.cancel()
        assert feature.service.checks[:3] == [False, False, False]  # automatic: the cache and skips count
        announced = [c for c in notifications.calls if c[0] == "update_available"]
        assert [c[1][0] for c in announced] == ["Glossarion v9.16.0 is available.", "Glossarion v9.16.1 is available."]
        assert announced[0][2] == {"can_download": False}
        assert [n[0] for n in notes if n[0] != "nav"] == [c[1][0] for c in announced]  # the snackbar, once each

        off, notes, notifications, _clock = _feature([same], startup=False, recheck=0.01)
        assert await off.startup_check() is None
        await asyncio.sleep(0.05)
        off.recheck_task.cancel()
        assert off.service.checks == [] and notifications.calls == []

    run(scenario())


def test_the_download_follows_in_one_notification(monkeypatch):
    from glossarion_mobile.services import updates as up
    from glossarion_mobile.services.notifications import ACTION_INSTALL, ACTION_UPDATE

    async def scenario():
        installer = up.DesktopInstaller(None, "windows", folder="C:/cache/updates", app_root="C:/Glossarion")
        feature, notes, notifications, clock = _feature([_update()], installer=installer)
        assert feature.installer is installer and feature._watched is installer
        installer.asset = _asset()
        installer.percent, installer.done_mb, installer.total_mb = 0, 0.0, 200.0
        installer._set("downloading")
        for percent, step in ((1, 0.1), (3, 0.1), (7, 0.1), (8, 3.0), (100, 0.1)):
            clock.now += step
            installer.percent, installer.done_mb = percent, percent * 2.0
            installer._emit(progress_only=True)
        installer._set("ready")
        await asyncio.sleep(0)
        installer._set("error", "SHA-256 mismatch")
        installer._set("idle")
        for _ in range(5):
            await asyncio.sleep(0)
        names = [c[0] for c in notifications.calls]
        progress = [c[1][1] for c in notifications.calls if c[0] == "update_progress"]
        assert progress == [0, 7, 8, 100]  # every 5 % or 2 s, and the end
        assert "update_downloaded" in names and "update_failed" in names
        downloaded = next(c for c in notifications.calls if c[0] == "update_downloaded")
        assert downloaded[2] == {"install_action": True}  # Flet Mini: Install and restart
        assert names[-1] == "cancel_update_download"

        # the actions: Install and restart installs (unless a job runs), Update / Retry downloads
        installs, downloads = [], []

        async def install():
            installs.append(True)

        async def download(asset):
            downloads.append(asset.name)

        monkeypatch.setattr(installer, "install", install)
        monkeypatch.setattr(installer, "download", download)
        installer.state = "ready"
        await feature.on_notification_action(ACTION_INSTALL)
        installer.jobs_busy = lambda: True
        assert feature.on_notification_action(ACTION_INSTALL) is None  # the screen asks first
        installer.state = "error"
        feature.service.last = _update()
        await feature.on_notification_action(ACTION_UPDATE)
        assert installs == [True] and downloads == [_asset().name]
        assert notes.count(("nav", "settings.updates")) == 3

    run(scenario())


def test_an_android_download_has_no_install_button():
    from glossarion_mobile.services import updates as up

    async def scenario():
        bridge = native_mod.NativeBridge(native=native_mod.NativeStub("host"))
        installer = up.ApkInstaller(None, bridge, folder="/cache/updates")
        feature, _notes, notifications, _clock = _feature([_update()], installer=installer)
        assert feature.installer is installer
        installer.asset = _asset("X_Glossarion_v9.16.0_Android_arm64-v8a.apk")
        installer._set("permission")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        downloaded = next(c for c in notifications.calls if c[0] == "update_downloaded")
        assert downloaded[2] == {"install_action": False}

    run(scenario())


@pytest.mark.parametrize("platform", DESKTOP)
def test_install_plan_per_platform(platform, monkeypatch, tmp_path):
    from glossarion_mobile.services import updates as up

    written: list = []
    core = types.SimpleNamespace(
        write_handoff_script=lambda *args, **kwargs: written.append((args, kwargs)) or str(tmp_path / "handoff"),
        handoff_command=lambda plat, script: [plat, script])
    monkeypatch.setattr(up, "_core", lambda: core)
    staged: list = []
    monkeypatch.setattr(up, "stage_flet_mini", lambda package, plat, workdir, name: staged.append(
        (package, plat, name)) or os.path.join(workdir, "new"))
    root = {"windows": str(tmp_path / "Glossarion"), "linux": str(tmp_path / "Glossarion"),
            "macos": str(tmp_path / "Glossarion.app")}[platform]
    executable = {"windows": os.path.join(root, "glossarion.exe"), "linux": os.path.join(root, "glossarion"),
                  "macos": os.path.join(root, "Contents", "MacOS", "Glossarion")}[platform]
    monkeypatch.setattr(up, "running_executable", lambda: executable)
    installer = up.DesktopInstaller(None, platform, folder=str(tmp_path / "cache"), app_root=root)
    installer.path = str(tmp_path / "cache" / "package")
    assert installer.prepare() == [platform, str(tmp_path / "handoff")]
    (plat, folder, pid, swaps, launch), kwargs = written[0]
    assert plat == platform and pid == os.getpid() and swaps == [(os.path.join(tmp_path, up.STAGING_DIR, "new"), root)]
    if platform == "macos":
        assert launch == ["open", root] and staged[0][2] == ""
    else:
        assert launch == [executable] and staged[0][2] == os.path.basename(executable)
    assert installer.path in kwargs["remove"]
    assert kwargs["log_path"] == os.path.join(str(tmp_path / "cache"), up.HANDOFF_LOG)


def test_the_handoff_and_the_restarted_app_never_inherit_the_flet_bridge_ports(monkeypatch, tmp_path):
    """Flet's app host sets FLET_DART_BRIDGE_PORT / _EXIT_PORT on its own process only when they are absent: a
    restarted app that inherited this process's values handed its Python dead ports and never started."""
    from glossarion_mobile.services import updates as up

    env = up.handoff_env({"FLET_DART_BRIDGE_PORT": "123", "FLET_DART_BRIDGE_EXIT_PORT": "456", "PATH": "/bin",
                          "FLET_APP_STORAGE_DATA": "/data", "GLOSSARION_UPDATE_SELFTEST_PHASE": "relaunched"})
    assert env == {"PATH": "/bin", "FLET_APP_STORAGE_DATA": "/data", "GLOSSARION_UPDATE_SELFTEST_PHASE": "relaunched"}
    for name in up.FLET_PROCESS_ENV:
        monkeypatch.setenv(name, "789")
    monkeypatch.setenv("GLOSSARION_KEEP_ME", "1")
    started: list = []
    monkeypatch.setattr(up.subprocess, "Popen", lambda command, **kwargs: started.append((command, kwargs)))
    script = str(tmp_path / "update_glossarion.sh")
    up._launch_detached(["/bin/sh", script])
    (command, kwargs), = started
    assert command == ["/bin/sh", script] and kwargs["cwd"] == str(tmp_path)
    assert not set(up.FLET_PROCESS_ENV) & set(kwargs["env"]) and kwargs["env"]["GLOSSARION_KEEP_ME"] == "1"
    assert os.environ["FLET_DART_BRIDGE_PORT"] == "789"  # this process keeps its own


def test_the_windows_handoff_gets_a_hidden_console_of_its_own(monkeypatch, tmp_path):
    """DETACHED_PROCESS (no console at all) left the batch's `tasklist | find` wait hanging in find for good, so
    the hand-off never got past its first line (CI update end-to-end, reproduced on Windows 11)."""
    from glossarion_mobile.services import updates as up

    assert up.WINDOWS_HANDOFF_FLAGS == 0x00000200 | 0x08000000 and not up.WINDOWS_HANDOFF_FLAGS & 0x00000008
    monkeypatch.setattr(up.sys, "platform", "win32")
    started: list = []
    monkeypatch.setattr(up.subprocess, "Popen", lambda command, **kwargs: started.append(kwargs))
    up._launch_detached(["cmd.exe", "/c", str(tmp_path / "update_glossarion.bat")])
    assert started[0]["creationflags"] == up.WINDOWS_HANDOFF_FLAGS and "start_new_session" not in started[0]


# ---------------------------------------------------------------- NPU on the desktop


def test_one_capability_table_decides_the_npu():
    from glossarion_mobile.services.local_llm import engine as eng

    assert set(eng.NPU_BACKENDS) == {"android", "ios"}
    assert eng.npu_backend("android", "aarch64")["backend"] == eng.NPU_BACKEND
    assert eng.npu_backend("ios", "arm64")["backend"] == eng.ANE_BACKEND     # the Apple Neural Engine
    assert eng.npu_backend("ios") is None                                    # not this host's interpreter
    for platform in ("windows", "macos", "linux", "desktop"):
        assert eng.npu_backend(platform, "arm64") is None and not eng.npu_platform(platform, "arm64")
    assert eng.npu_unavailable_reason() == "this build has no NPU (Android arm64 / iOS only)"


def test_a_future_desktop_npu_is_one_table_entry(monkeypatch):
    from glossarion_mobile.services.local_llm import engine as eng

    monkeypatch.setitem(eng.NPU_BACKENDS, "windows", {"machines": ("amd64",), "backend": "NPU0", "label": "Windows x64"})
    assert eng.npu_platform("windows", "AMD64") and not eng.npu_platform("windows", "arm64")
    assert eng.npu_unavailable_reason() == "this build has no NPU (Android arm64 / iOS / Windows x64 only)"


def test_saved_npu_choices_fall_back_on_the_desktop(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import local_llm_fakes as fakes
    from glossarion_mobile.services.local_llm import selfcheck
    from glossarion_mobile.services.local_llm import service as svc
    from test_local_llm_server import make_service

    stem = "fake-echo"
    entry = {"reason": "boom", "file": f"{stem}.gguf", "backend": None, "version": "9.15.0", "at": 1}
    prefs = fakes.FakePrefs({svc.RUN_MODE_KEY: "npu_gpu",  # synced from a phone
                             svc.NPU_FALLBACK_KEY: {stem: dict(entry)},
                             svc.SPLIT_FALLBACK_KEYS["layer"]: {stem: {**entry, "split": "layer"}}})
    imported: list = []
    real_import = selfcheck.importlib.import_module
    monkeypatch.setattr(selfcheck.importlib, "import_module",
                        lambda name, *a: imported.append(name) or real_import(name, *a))
    service, _engine = make_service(tmp_path, prefs=prefs, app_version="9.15.0")
    assert service.npu_possible() is False and service.npu_offered() is False
    assert service.npu_failure() == ("shipped", "this build has no NPU (Android arm64 / iOS only)")
    assert service.npu_fallback(stem) is None and service.split_fallback(stem) is None
    assert service.npu_note(stem) is None and service.npu_files_note(stem) is None
    assert "npu" not in service.run_mode_options() and "npu_gpu" not in service.run_mode_options()
    assert service.run_mode_shown() in ("cpu", "cpu_gpu") and service.auto_mode() == "cpu"
    assert service.prefs.get(svc.RUN_MODE_KEY) == "npu_gpu"  # the phone's choice is kept for the phone
    check = selfcheck.npu_backend_check()
    assert check["platform"] is False and check["functions"] is False
    assert not any("llama_cpp" in name for name in imported)  # nothing NPU is imported or probed
    assert service._npu_probe is None and service._npu_precheck is None
