"""Glossarion's own browser (chrome_for_testing) and the wider browser lookup (cdp_browser).

No network: Google's version list and the download are faked; the zip is built here.
"""
from __future__ import annotations

import os
import stat
import sys
import zipfile
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cdp_browser  # noqa: E402
import chrome_for_testing as cft  # noqa: E402
import koboldpull  # noqa: E402


class _Err(RuntimeError):
    pass


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setattr(cft, "root_dir", lambda: tmp_path / "chrome_for_testing")
    monkeypatch.setattr(cft, "_declined", [False])
    monkeypatch.setattr(cft, "_confirm", [None])
    for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA", "GLOSSARION_BROWSER_BINARY", "X_BIN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cdp_browser.shutil, "which", lambda name: None)
    # only what each test sets up: never this computer's own browsers or registry
    monkeypatch.setattr(cdp_browser, "_registry_browsers", lambda: [])
    monkeypatch.setattr(cdp_browser, "_windows_roots", lambda: [v for v in (
        os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"), os.environ.get("LOCALAPPDATA")) if v])
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    yield


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def test_finds_brave_vivaldi_and_chromium_not_only_chrome_and_edge(monkeypatch, tmp_path):
    root = tmp_path / "pf"
    monkeypatch.setenv("PROGRAMFILES", str(root))
    assert cdp_browser.installed_browser_binary() is None
    brave = _touch(root / "BraveSoftware/Brave-Browser/Application/brave.exe")
    assert cdp_browser.installed_browser_binary() == str(brave)
    _touch(root / "Google/Chrome/Application/chrome.exe")  # Chrome still comes first
    assert cdp_browser.installed_browser_binary().endswith("chrome.exe")


def test_edge_is_found_through_the_registry_when_the_folders_say_nothing(monkeypatch, tmp_path):
    """Windows 11 with Edge but no PROGRAMFILES variables in the process (Flet Mini): App Paths still finds it."""
    edge = _touch(tmp_path / "Edge/msedge.exe")
    monkeypatch.setattr(cdp_browser, "_registry_browsers", lambda: [str(tmp_path / "gone.exe"), str(edge)])
    assert cdp_browser.installed_browser_binary() == str(edge)


@pytest.mark.skipif(os.name != "nt", reason="Windows registry and folders")
def test_windows_roots_fall_back_to_the_standard_folders(monkeypatch):
    monkeypatch.undo()
    for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "ProgramW6432", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    roots = [r.lower() for r in cdp_browser._windows_roots()]
    assert any(r.endswith("program files (x86)") for r in roots) and any(r.endswith("appdata\\local") for r in roots)
    assert isinstance(cdp_browser._registry_browsers(), list)


def test_finds_apps_in_the_users_own_applications_folder(tmp_path):
    vivaldi = _touch(tmp_path / "home/Applications/Vivaldi.app/Contents/MacOS/Vivaldi")
    assert Path(cdp_browser.installed_browser_binary()) == vivaldi


def test_linux_names_on_path(monkeypatch):
    seen = []

    def which(name):
        seen.append(name)
        return "/usr/bin/brave-browser" if name == "brave-browser" else None

    monkeypatch.setattr(cdp_browser.shutil, "which", which)
    assert cdp_browser.installed_browser_binary() == "/usr/bin/brave-browser"
    assert seen[:2] == ["google-chrome", "google-chrome-stable"]


def test_the_downloaded_browser_is_the_last_fallback_and_never_downloaded_by_the_lookup(monkeypatch, tmp_path):
    monkeypatch.setattr(cft, "platform_key", lambda: "linux64")
    assert cdp_browser.find_browser_binary("X_BIN", _Err) is None
    exe = _touch(tmp_path / "chrome_for_testing/131.0/chrome-linux64/chrome")
    _touch(tmp_path / "chrome_for_testing/132.0.part/chrome-linux64/chrome")  # an unfinished unpack is ignored
    assert Path(cdp_browser.find_browser_binary("X_BIN", _Err)) == exe
    monkeypatch.setenv("X_BIN", str(tmp_path / "missing"))
    with pytest.raises(_Err):
        cdp_browser.find_browser_binary("X_BIN", _Err)


def _zip(path: Path, key: str) -> Path:
    exe = cft._EXECUTABLES[key]
    with zipfile.ZipFile(path, "w") as bundle:
        info = zipfile.ZipInfo(exe)
        info.external_attr = (stat.S_IFREG | 0o755) << 16
        bundle.writestr(info, b"#!/bin/sh\n")
        link = zipfile.ZipInfo(exe.rsplit("/", 1)[0] + "/link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(link, "chrome")
    return path


def _fake_download(zip_path):
    def download(item, progress, should_stop, **kwargs):
        assert kwargs["who"] == cft.WHO and kwargs["error"] is cft.BrowserDownloadError
        Path(item["target"]).parent.mkdir(parents=True, exist_ok=True)
        Path(item["target"]).write_bytes(Path(zip_path).read_bytes())
    return download


def test_install_asks_once_downloads_and_unpacks_with_the_executable_bit(monkeypatch, tmp_path):
    monkeypatch.setattr(cft, "platform_key", lambda: "linux64")
    monkeypatch.setattr(cft, "supported", lambda: True)
    monkeypatch.setattr(cft, "_latest", lambda: {"version": "131.0.1", "url": "https://x/c.zip", "size": 160_000_000})
    monkeypatch.setattr(koboldpull, "_download", _fake_download(_zip(tmp_path / "src.zip", "linux64")))
    asked = []

    def confirm(title, text):
        asked.append((title, text))
        return True

    cft.set_confirm(confirm)
    found = cdp_browser.ensure_browser_binary("X_BIN", _Err, "DeepSeek (authds/)", progress=lambda line: None)
    assert Path(found) == tmp_path / "chrome_for_testing/131.0.1/chrome-linux64/chrome"
    title, text = asked[0]
    assert title == "Browser download" and "DeepSeek (authds/)" in text and "160 MB" in text
    assert "Brave" in text and str(tmp_path / "chrome_for_testing") in text
    if os.name != "nt":
        assert os.access(found, os.X_OK) and os.path.islink(Path(found).parent / "link")
    assert not list((tmp_path / "chrome_for_testing").glob("*.zip"))  # the archive is removed
    assert cdp_browser.ensure_browser_binary("X_BIN", _Err) == found and len(asked) == 1  # not asked again


def test_a_no_is_remembered_and_raised_as_the_routes_error(monkeypatch):
    monkeypatch.setattr(cft, "platform_key", lambda: "win64")
    monkeypatch.setattr(cft, "supported", lambda: True)
    monkeypatch.setattr(cft, "_latest", lambda: {"version": "131", "url": "https://x/c.zip", "size": 0})
    asked = []
    cft.set_confirm(lambda title, text: asked.append(text) or False)
    with pytest.raises(_Err, match="declined"):
        cdp_browser.ensure_browser_binary("X_BIN", _Err)
    with pytest.raises(_Err, match="declined"):
        cdp_browser.ensure_browser_binary("X_BIN", _Err)
    assert len(asked) == 1 and "about 200 MB" in asked[0]


def test_unsupported_computers_get_none_and_no_question(monkeypatch):
    monkeypatch.setattr(cft, "platform_key", lambda: "")
    cft.set_confirm(lambda title, text: pytest.fail("asked"))
    assert cdp_browser.ensure_browser_binary("X_BIN", _Err) is None
    assert cdp_browser.browser_obtainable() is False
    monkeypatch.setattr(cft, "platform_key", lambda: "mac-arm64")
    assert cdp_browser.browser_obtainable() is True


def test_a_zip_path_outside_the_folder_is_refused(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../evil.txt", b"x")
    with pytest.raises(cft.BrowserDownloadError):
        cft._extract(archive, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


@pytest.mark.parametrize("plat, machine, key", [
    ("win32", "AMD64", "win64"), ("win32", "ARM64", "win64"), ("darwin", "arm64", "mac-arm64"),
    ("darwin", "x86_64", "mac-x64"), ("linux", "x86_64", "linux64"), ("linux", "aarch64", ""),
])
def test_platform_keys(monkeypatch, plat, machine, key):
    monkeypatch.setattr(cft.sys, "platform", plat)
    monkeypatch.setattr(cft.platform, "machine", lambda: machine)
    assert cft.platform_key() == key


def test_routes_use_the_asking_lookup():
    for module in ("authds_auth", "authchatgpt_auth", "gemini_free"):
        text = (SRC / f"{module}.py").read_text(encoding="utf-8")
        assert "cdp_browser.ensure_browser_binary(" in text, module
