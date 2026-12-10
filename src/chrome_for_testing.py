"""Glossarion's own browser for the browser-backed routes, for computers with no Chromium-based browser.

``authds/``, ``authchatgpt/``, ``authgem/``'s Google sign-in, and (in Flet Mini) ``authnd/`` and ``search/gemini``
open a web page in a Chromium-based browser over the DevTools protocol (``cdp_browser``). When none is installed
(``cdp_browser.installed_browser_binary`` finds Chrome, Edge, Brave, Vivaldi and Chromium), this module downloads
Google's **Chrome for Testing** (googlechromelabs.github.io/chrome-for-testing: the official build Google publishes
for automation, for Windows, macOS and Linux x64) into ``<models>/chrome_for_testing/<version>/``, next to
KoboldCpp. It is never bundled: the size of the builds stays the same.

* asks before downloading, naming the version, its size and the folder (:func:`set_confirm`, the same
  ``callback(title, text) -> bool`` the desktop app and Flet Mini register for ``koboldpull``); a "No" stands for
  this run;
* :func:`installed_binary` finds a finished download; :func:`install` asks, downloads and unpacks one.
"""
from __future__ import annotations

import os
import platform
import shutil
import stat
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

#: Google's list of the current Stable build and its download per platform
VERSIONS_URL = ("https://googlechromelabs.github.io/chrome-for-testing/"
                "last-known-good-versions-with-downloads.json")
SOURCE = "Google, Chrome for Testing"
TITLE = "Browser download"
WHO = "Chrome for Testing"

#: the executable inside each platform's zip
_EXECUTABLES = {
    "win64": "chrome-win64/chrome.exe",
    "linux64": "chrome-linux64/chrome",
    "mac-arm64": "chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
    "mac-x64": "chrome-mac-x64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing",
}

_confirm: list = [None]
_declined: list = [False]
_lock = threading.Lock()


class BrowserDownloadError(RuntimeError):
    """The browser could not be downloaded, or its download was declined."""


class BrowserDownloadCancelled(BrowserDownloadError):
    """The download was stopped or declined."""


def set_confirm(callback: Optional[Callable[[str, str], bool]]) -> None:
    """``callback(title, text) -> bool`` asks the user before the download. Without one (command line) the
    download goes ahead and its size is printed first."""
    _confirm[0] = callback


def platform_key() -> str:
    """Chrome for Testing's platform name for this computer, or "" where it publishes none (Linux ARM)."""
    machine = (platform.machine() or "").lower()
    if sys.platform.startswith("win"):
        return "win64"  # also Windows on ARM, which runs x64 programs
    if sys.platform == "darwin":
        return "mac-arm64" if machine == "arm64" else "mac-x64"
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux64"
    return ""


def supported() -> bool:
    """True where a download exists for this computer and it can start programs (a desktop)."""
    try:
        import mobile_runtime
        if not mobile_runtime.subprocesses_available():
            return False
    except Exception:
        pass
    return bool(platform_key())


def root_dir() -> Path:
    """``<models>/chrome_for_testing``, beside ``<models>/koboldcpp``."""
    import koboldpull
    return koboldpull.root_dir().parent / "chrome_for_testing"


def installed_binary() -> Optional[Path]:
    """The newest finished download for this computer, or None (never downloads)."""
    key = platform_key()
    if not key:
        return None
    try:
        found = [path for path in root_dir().glob(f"*/{_EXECUTABLES[key]}") if path.is_file()
                 and not path.parts[len(root_dir().parts)].endswith(".part")]
    except OSError:
        return None
    found.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return found[0] if found else None


def _latest() -> dict[str, Any]:
    """``{'version', 'url', 'size'}`` of the current Stable build for this computer."""
    import koboldpull
    key = platform_key()
    data = koboldpull._http(VERSIONS_URL, timeout=30, who=WHO, error=BrowserDownloadError).json()
    stable = (data.get("channels") or {}).get("Stable") or {}
    version = str(stable.get("version") or "")
    for entry in (stable.get("downloads") or {}).get("chrome") or ():
        if entry.get("platform") == key and entry.get("url"):
            size = 0
            try:
                import requests
                head = requests.head(entry["url"], headers={"User-Agent": "Glossarion"}, timeout=30,
                                     allow_redirects=True)
                size = int(head.headers.get("Content-Length") or 0)
            except Exception:
                size = 0
            return {"version": version, "url": entry["url"], "size": size}
    raise BrowserDownloadError(f"{WHO} has no download for {key or sys.platform} right now.")


def _question(what: str, latest: dict[str, Any]) -> str:
    import cdp_browser
    import koboldpull
    size = koboldpull._size(latest["size"]) if latest["size"] else "about 200 MB"
    return (f"{what} opens a web page in a browser, and no {cdp_browser.BROWSER_NAMES} was found on this "
            f"computer.\n\nGlossarion can download its own browser instead: Google's Chrome for Testing "
            f"{latest['version']} ({size}, from Google). Only Glossarion uses it.\n\n"
            f"Into: {root_dir()}\n\nDownload now?")


def _extract(archive: Path, target: Path) -> None:
    """Unpack ``archive`` into ``target``, keeping the executable bits and the symbolic links a macOS app needs
    (``zipfile.extractall`` drops both)."""
    root = target.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            path = (target / info.filename).resolve()
            if root != path and root not in path.parents:
                raise BrowserDownloadError(f"{WHO}: the download holds an unexpected path ({info.filename}).")
            mode = info.external_attr >> 16
            if info.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if stat.S_ISLNK(mode) and os.name != "nt":
                link = bundle.read(info).decode("utf-8")
                if path.is_symlink() or path.exists():
                    path.unlink()
                os.symlink(link, path)
                continue
            with bundle.open(info) as source, open(path, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            if mode and os.name != "nt":
                os.chmod(path, stat.S_IMODE(mode) | stat.S_IRUSR | stat.S_IWUSR)


def install(what: str = "This route", progress: Optional[Callable[[str], None]] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> Path:
    """The executable of Glossarion's Chrome for Testing: the one already here, else asked for and downloaded."""
    progress = progress or (lambda line: print(line, flush=True))
    with _lock:
        found = installed_binary()
        if found is not None:
            return found
        if not supported():
            raise BrowserDownloadError(f"{WHO} has no download for this computer.")
        if _declined[0]:
            raise BrowserDownloadCancelled(f"The browser download was declined (restart Glossarion to be asked "
                                           f"again, or install {_browser_names()}).")
        latest = _latest()
        text = _question(what, latest)
        callback = _confirm[0]
        if callback is None:
            progress(f"⬇️ {text}")
        elif not callback(TITLE, text):
            _declined[0] = True
            raise BrowserDownloadCancelled(f"The browser download was declined. Install {_browser_names()}, or "
                                           f"allow the download the next time you are asked.")
        import koboldpull
        root = root_dir()
        version = "".join(ch for ch in latest["version"] if ch.isalnum() or ch in "._-") or "latest"
        archive = root / f"chrome-{platform_key()}-{version}.zip"
        koboldpull._download({"label": f"Chrome for Testing {latest['version']}", "url": latest["url"],
                              "size": latest["size"], "source": SOURCE, "target": str(archive)},
                             progress, should_stop, who=WHO, error=BrowserDownloadError,
                             cancelled=BrowserDownloadCancelled)
        staging = root / f"{version}.part"
        final = root / version
        shutil.rmtree(staging, ignore_errors=True)
        progress(f"Unpacking Chrome for Testing {latest['version']}...")
        try:
            _extract(archive, staging)
            shutil.rmtree(final, ignore_errors=True)
            os.replace(staging, final)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            archive.unlink(missing_ok=True)
        found = installed_binary()
        if found is None:
            raise BrowserDownloadError(f"{WHO}: the download did not contain the browser; try again.")
        progress(f"✅ Chrome for Testing {latest['version']} is ready: {found}")
        return found


def _browser_names() -> str:
    import cdp_browser
    return cdp_browser.BROWSER_NAMES
