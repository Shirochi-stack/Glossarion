"""Flet Mini's part of the update end-to-end test (src/mobile/ci/updater_e2e.py drives the built apps in CI).

* ``services.updates`` takes a release file URL only when it is HTTPS or under update_core's test feed;
* ``UpdatesFeature.update_selftest``: with the feed and GLOSSARION_UPDATE_SELFTEST=1 the installing app runs the
  real check, download (size + SHA-256), staging and hand-off (launch and exit faked here) without a prompt, and
  leaves the relaunch record; the restarted app finds the record, writes the marker and exits;
* without the switches nothing of this runs.

Run from src/mobile with the 3.12 venv:

    python -m pytest -p no:cacheprovider tests_host/test_update_e2e_flet.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
for path in (APP_DIR, MOBILE_DIR / "ci"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")
pytest.importorskip("requests")

import flet_mini  # noqa: E402
import update_core  # noqa: E402
import updater_e2e  # noqa: E402
from glossarion_mobile.services import updates as up  # noqa: E402
from glossarion_mobile.ui.screens.updates import UpdatesFeature  # noqa: E402

FEED_VARS = (update_core.TEST_FEED_ENV, update_core.TEST_VERSION_ENV, update_core.SELFTEST_ENV,
             update_core.SELFTEST_MARKER_ENV, update_core.SELFTEST_PHASE_ENV)
NAME = "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"


@pytest.fixture(autouse=True)
def no_feed(monkeypatch):
    for name in FEED_VARS:
        monkeypatch.delenv(name, raising=False)


def test_release_files_need_https_or_the_test_feed(monkeypatch, tmp_path):
    raw = {"name": NAME, "size": 70_000_000, "browser_download_url": "http://127.0.0.1:8123/files/" + NAME}
    assert up._asset(raw) is None
    assert up._asset(dict(raw, browser_download_url="https://github.com/x/releases/download/v9.16.0/" + NAME))
    monkeypatch.setenv(update_core.TEST_FEED_ENV, "http://127.0.0.1:8123/")
    assert up._asset(raw).platform == "linux"
    assert up._asset(dict(raw, browser_download_url="http://127.0.0.1:9999/files/" + NAME)) is None
    assert up._asset(dict(raw, browser_download_url="http://example.com/files/" + NAME)) is None


def _app(tmp_path, version="9.15.26"):
    paths = types.SimpleNamespace(platform="linux", data=tmp_path / "data", cache=tmp_path / "cache")
    paths.data.mkdir(parents=True, exist_ok=True)
    page = types.SimpleNamespace(platform=types.SimpleNamespace(value="linux"), test=False, web=False)
    return types.SimpleNamespace(page=page, paths=paths, is_mobile=False, config_store=None, dispatcher=None,
                                 state=types.SimpleNamespace(selftest_running=types.SimpleNamespace(value=False)),
                                 boot=types.SimpleNamespace(version={"version": version}), jobs=None)


def test_nothing_runs_without_the_switches(tmp_path, monkeypatch):
    feature = UpdatesFeature(_app(tmp_path), service=object())
    assert feature._update_selftest() is None
    monkeypatch.setenv(update_core.SELFTEST_ENV, "1")
    monkeypatch.setenv(update_core.SELFTEST_MARKER_ENV, str(tmp_path / "marker.json"))
    assert feature._update_selftest() is None  # no feed
    monkeypatch.setenv(update_core.TEST_FEED_ENV, "https://api.github.com/")
    assert feature._update_selftest() is None  # not a loopback / local feed


def _feed(tmp_path):
    """A local folder feed whose release v9.16.0 holds a Flet Mini Linux zip (with the sentinel) and decoys."""
    feed = tmp_path / "feed"
    (feed / "files").mkdir(parents=True)
    new = tmp_path / "new_build"
    new.mkdir()
    (new / "glossarion").write_text("new build", encoding="utf-8")
    (new / updater_e2e.SENTINEL).write_text("v9.16.0", encoding="utf-8")
    package = flet_mini.zip_dir(new, feed / "files" / NAME, flet_mini.TOP_FOLDER)
    release = updater_e2e.release_json("9.16.0", package, feed.resolve().as_uri() + "/",
                                       updater_e2e.decoys(NAME, "9.16.0", "linux", "flet"))
    updater_e2e.write_feed(feed, release)
    return feed


def test_the_installing_app_takes_the_real_path_and_the_restart_writes_the_marker(tmp_path, monkeypatch):
    feed = _feed(tmp_path)
    app_root = tmp_path / "installed" / flet_mini.TOP_FOLDER
    app_root.mkdir(parents=True)
    (app_root / "glossarion").write_text("old build", encoding="utf-8")
    marker = tmp_path / "marker.json"
    for name, value in ((update_core.TEST_FEED_ENV, str(feed)), (update_core.TEST_VERSION_ENV, "1.0.0"),
                        (update_core.SELFTEST_ENV, "1"), (update_core.SELFTEST_MARKER_ENV, str(marker))):
        monkeypatch.setenv(name, value)
    # releases before the 60 MB floor was removed (runtime packages) still had it
    monkeypatch.setattr(update_core.UpdateCoreMixin, "MIN_UPDATE_SIZE", 10, raising=False)
    monkeypatch.setattr(up, "running_executable", lambda: str(app_root / "glossarion"))
    app = _app(tmp_path)
    service = up.UpdateService(None, "9.15.26", platform="linux", arch="x64",
                               installed_record_dir=str(app.paths.data))
    events = []
    installer = up.DesktopInstaller(service, "linux", folder=str(app.paths.cache / "updates"), app_root=str(app_root),
                                    launch=lambda command: events.append(("launch", command)),
                                    exit_app=lambda: events.append("exit"), exit_delay=0.01,
                                    before_exit=lambda: events.append("flush"), record_dir=str(app.paths.data))
    feature = UpdatesFeature(app, service=service, installer=installer)
    monkeypatch.setattr(feature, "_selftest_exit", lambda code: events.append(("selftest_exit", code)))

    async def installing():
        coro = feature._update_selftest()
        assert coro is not None and coro.__name__ == "update_selftest"
        await coro
        await asyncio.sleep(0.1)

    asyncio.run(installing())
    steps = json.loads(Path(str(marker) + ".first.json").read_text(encoding="utf-8"))["steps"]
    assert [s["step"] for s in steps] == ["start", "picked", "downloaded", "install"], steps
    assert steps[0]["version"] == "1.0.0" and steps[1]["asset"] == NAME and steps[1]["tag"] == "v9.16.0"
    launch = [e for e in events if isinstance(e, tuple) and e[0] == "launch"]
    assert len(launch) == 1 and launch[0][1][0] == "/bin/sh" and events[-2:] == ["flush", "exit"]
    staged = tmp_path / "installed" / up.STAGING_DIR / "staged" / flet_mini.TOP_FOLDER
    assert (staged / updater_e2e.SENTINEL).is_file() and (staged / "glossarion").read_text(encoding="utf-8") == "new build"
    script = Path(launch[0][1][1]).read_text(encoding="utf-8")
    assert str(staged) in script and str(app_root / "glossarion") in script
    # the hand-off writes its log beside the marker (the driver prints it when no restarted app reports)
    handoff_log = str(marker) + ".handoff.log"
    assert installer.handoff_log == handoff_log == steps[-1]["handoff_log"] and handoff_log in script
    assert os.environ[update_core.SELFTEST_PHASE_ENV] == "relaunched"
    record_path = app.paths.data / update_core.RELAUNCH_RECORD
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["updated_from"] == "1.0.0" and record["asset"] == NAME and record["marker"] == str(marker)

    # the restarted app (another process: the record's pid is not ours) writes the marker once the backend is up
    record["pid"] = os.getpid() + 1
    record_path.write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.delenv(update_core.TEST_FEED_ENV)  # a macOS app restarted through `open` inherits nothing
    restarted = UpdatesFeature(_app(tmp_path, version="9.16.0"), service=object())
    monkeypatch.setattr(restarted, "_selftest_exit", lambda code: events.append(("restart_exit", code)))
    asyncio.run(restarted._update_selftest())
    saved = json.loads(marker.read_text(encoding="utf-8"))
    assert saved["launched_by_updater"] and saved["updated_from"] == "1.0.0" and saved["tag"] == "v9.16.0"
    assert saved["version"] == "9.16.0" and saved["platform"] == "linux" and events[-1] == ("restart_exit", 0)
    assert not record_path.exists()


def test_a_failed_step_is_reported_and_ends_the_app(tmp_path, monkeypatch):
    feed = _feed(tmp_path)
    marker = tmp_path / "marker.json"
    for name, value in ((update_core.TEST_FEED_ENV, str(feed)), (update_core.SELFTEST_ENV, "1"),
                        (update_core.SELFTEST_MARKER_ENV, str(marker))):
        monkeypatch.setenv(name, value)
    app = _app(tmp_path, version="9.16.0")  # already the feed's version: nothing to install
    service = up.UpdateService(None, "9.16.0", platform="linux", arch="x64")
    feature = UpdatesFeature(app, service=service, installer=None)
    codes = []
    monkeypatch.setattr(feature, "_selftest_exit", codes.append)
    asyncio.run(feature._update_selftest())
    steps = json.loads(Path(str(marker) + ".first.json").read_text(encoding="utf-8"))["steps"]
    assert steps[-1]["step"] == "failed" and "no Flet Mini file" in steps[-1]["error"] and codes == [1]
    assert not (app.paths.data / update_core.RELAUNCH_RECORD).exists() and not marker.exists()


def test_restarted_without_the_record_says_so(tmp_path, monkeypatch):
    marker = tmp_path / "marker.json"
    for name, value in ((update_core.TEST_FEED_ENV, str(tmp_path)), (update_core.SELFTEST_ENV, "1"),
                        (update_core.SELFTEST_MARKER_ENV, str(marker)), (update_core.SELFTEST_PHASE_ENV, "relaunched")):
        monkeypatch.setenv(name, value)
    feature = UpdatesFeature(_app(tmp_path), service=object())
    codes = []
    monkeypatch.setattr(feature, "_selftest_exit", codes.append)
    asyncio.run(feature._update_selftest())
    assert json.loads(marker.read_text(encoding="utf-8"))["launched_by_updater"] is False and codes == [0]


def test_the_flet_mini_build_action_runs_the_driver():
    action = (MOBILE_DIR.parents[1] / ".github" / "actions" / "flet-mini-build" / "action.yml").read_text(encoding="utf-8")
    assert "src/mobile/ci/updater_e2e.py flet" in action
    step = action[action.index("- name: Update end-to-end"):action.index("- name: Upload the smoke logs")]
    assert "updater_e2e.py flet" in step and "sh src/mobile/ci/linux_desktop_session.sh" in step
    assert action.index("Upload the release file") < action.index("- name: Update end-to-end")
    upload = action[action.index("- name: Upload the update end-to-end records"):]
    assert "update-e2e/*.log" in upload  # the hand-off log


def test_a_missing_restart_prints_the_handoff_log_and_the_app_logs(tmp_path, monkeypatch, capsys):
    """No marker (run() raised, so no result): the report still shows the hand-off script's log and the logs of
    both app runs, which is where a restarted app that never came up says why."""
    package = tmp_path / "X_Glossarion_Flet_Mini_v9.15.26_Linux.zip"
    package.write_bytes(b"zip")
    case = updater_e2e.Case("flet", "linux", package, tmp_path / "work")
    case.workdir.mkdir()
    case.flet_mini, case.started = flet_mini, 0.0
    Path(str(case.marker) + ".handoff.log").write_text("process 42 has exited\nstart failed\n", encoding="utf-8")
    logs = tmp_path / "share" / "com.glossarion.app"
    logs.mkdir(parents=True)
    (logs / "console.log").write_text("restarted app: bridge error\n", encoding="utf-8")
    monkeypatch.setattr(flet_mini, "log_dirs", lambda platform: [tmp_path / "share"])
    updater_e2e.report_failure(case, None, "no marker from a restarted app within 600 s")
    out = capsys.readouterr().out
    assert "--- hand-off script log" in out and "start failed" in out
    assert "restarted app: bridge error" in out
