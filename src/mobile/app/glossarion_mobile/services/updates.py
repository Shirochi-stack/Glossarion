"""Update checks for About › Updates (UI_SPEC §4.16 "Updates"; FEATURE_MAP "Update checker").

The release check is the desktop's GitHub-primary/GitLab-fallback checker:
``update_core.HeadlessUpdateChecker`` runs the shared
``UpdateManager`` logic (``_check_for_updates_core``: 30-minute cache, ``skipped_versions``,
``/releases/latest`` + history, version compare; ``_skip_latest_version``) against the mobile
``config.json`` through :class:`StoreConfigHost`, so desktop and mobile share
``auto_update_check``, ``last_update_check_time`` and ``skipped_versions``.

What is mobile-only is the asset choice. Mobile builds are never published (owner's rule,
2026-10-09): ``build-mobile.yml`` only keeps the APK/IPA as run artifacts, so GitHub releases
are desktop-only and "no file for this phone" is the ordinary answer, never an error. A release
asset is offered only when it carries a name the build jobs write:

    [X_]<prefix>_Android_<abi>[_debugsigned].apk   Android, one per ABI (arm64-v8a, x86_64)
    <prefix>_Android.aab                       Play bundle (never offered in the app)
    [X_]<prefix>_iOS_unsigned.ipa              unsigned IPA (sideloading)
    [X_]<prefix>_iOS.ipa                       signed IPA (devices in the provisioning profile)

A mobile hotfix (owner's process) adds ``X_Glossarion_v<release>_hotfixN_<platform>`` files to the
release it fixes: for this device the newest hotfix of that release is the file to install. The
installed build is recognised by its bytes: Android keeps the installed APK as ``base.apk`` (its
path is in ``/proc/self/maps``), and when its size and SHA-256 equal one of the release's APKs
(GitHub publishes each asset's ``digest``), the app knows which file it runs and offers a newer
hotfix of the same release.

Android installs in the app (:class:`ApkInstaller`): the APK is downloaded with the desktop's
verified downloader (``update_core._download_verified_update``: exact published size and SHA-256)
into ``<cache>/updates``, then handed to the system installer through the extension
(``install_package``: a FileProvider ``content://`` URI and ``ACTION_VIEW``). A sideloaded app can
never update itself silently: Android shows its own "Do you want to update this app?" screen, and the
first time it asks the user to allow installs from Glossarion (``open_install_settings``). iOS keeps
the download links: only the App Store, TestFlight or the sideloading tool can replace an iOS app.

Flet Mini (the same app built for Windows, macOS and Linux by ``build-flet-mini.yml``; "Glossarion Mobile for
Windows / macOS / Linux") updates from the release files

    X_Glossarion_Flet_Mini_v<ver>[_hotfixN]_Windows_x64.zip   one top folder: glossarion.exe + its files
    X_Glossarion_Flet_Mini_v<ver>[_hotfixN]_MAC.dmg           Glossarion.app (Apple silicon)
    X_Glossarion_Flet_Mini_v<ver>[_hotfixN]_Linux.zip          one top folder: the Linux bundle (x64)

and never picks an Android, iOS or PySide file (the PySide updater skips these the same way:
``update_core._is_flet_mini_asset``). :class:`DesktopInstaller` downloads the file with the same verified
downloader, stages the new app (zip: ``update_core.safe_extract_zip``, which keeps the executable bits and the
bundle's symlinks; dmg: ``hdiutil attach`` + ``ditto``), writes ``update_core``'s hand-off script and starts
it detached, then exits the app: the script waits for this process to end, swaps the app folder (Windows,
Linux) or the ``.app`` bundle (macOS, quarantine cleared) and starts the new version. It installs only in a
built Flet Mini app (``flet run`` keeps the browser link).
Importing this module imports no backend module.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

__all__ = [
    "ApkInstaller", "DESKTOP_PLATFORMS", "DesktopInstaller", "INSTALLED_RECORD", "MobileAsset",
    "blocked_install_reason", "desktop_app_root", "flet_mini_arch_ok", "flet_mini_platform", "read_installed_record",
    "running_executable", "stage_flet_mini", "write_installed_record", "MobileDownloads", "StoreConfigHost", "UPDATE_CONFIG_KEYS", "UPDATES_SUBDIR",
    "UpdateResult", "UpdateService", "classify_asset", "hotfix_number", "own_apk_path", "releases_page",
    "select_downloads",
]

log = logging.getLogger("glossarion.updates")

#: config.json keys the moved desktop methods read and write (shared with the desktop).
UPDATE_CONFIG_KEYS = ("auto_update_check", "last_update_check_time", "skipped_versions")
#: Under the app's cache folder; the extension's FileProvider shares only this folder
#: (``res/xml/glossarion_native_update_paths.xml``) and installs only APKs from it.
UPDATES_SUBDIR = "updates"
#: Next to a downloaded APK: what it was verified against (a later visit installs it without a new download).
VERIFIED_SUFFIX = ".verified.json"

_APK = re.compile(r"_android_(?P<abi>arm64-v8a|x86_64|armeabi-v7a|x86)(?P<debug>_debugsigned)?\.apk$", re.I)
_HOTFIX = re.compile(r"_hotfix(?P<n>\d+)_", re.I)
_DIGEST = re.compile(r"sha256:(?P<hex>[0-9a-f]{64})", re.I)
#: Flet Mini release files (build-flet-mini.yml): platform part -> (platform, arch)
_FLET_MINI = re.compile(r"_flet_mini_v\d[^/]*?_(?P<target>windows_x64\.zip|mac\.dmg|mac\.zip|linux\.zip)$", re.I)
_FLET_MINI_TARGETS = {"windows_x64.zip": ("windows", "x64"), "mac.dmg": ("macos", "arm64"),
                      "mac.zip": ("macos", "arm64"), "linux.zip": ("linux", "x64")}
#: The desktop platforms of Flet Mini (Flet's ``page.platform`` values)
DESKTOP_PLATFORMS = ("windows", "macos", "linux")
#: Flet Mini: the folder beside the installed app that a desktop update is unpacked into before the swap
STAGING_DIR = ".glossarion-update"
#: Flet Mini: the hand-off script's log, beside the downloads (written afresh by each update)
HANDOFF_LOG = "update_handoff.log"
#: Set by Flet's app host (flet build template, lib/main.dart initBridges) on its own process for the embedded
#: Python, only when absent: the in-process bridge ports, valid in this process alone.
FLET_PROCESS_ENV = ("FLET_DART_BRIDGE_PORT", "FLET_DART_BRIDGE_EXIT_PORT")
#: How Windows starts the hand-off script: CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW (see _launch_detached)
WINDOWS_HANDOFF_FLAGS = 0x00000200 | 0x08000000
#: Every platform this updater offers files for
UPDATE_PLATFORMS = ("android", "ios") + DESKTOP_PLATFORMS
#: The display names (window title, notes): "Glossarion Mobile for Windows" ...
PLATFORM_NAMES = {"android": "Android", "ios": "iOS", "windows": "Windows", "macos": "macOS", "linux": "Linux"}


def hotfix_number(name: str) -> int:
    """``N`` of a ``..._hotfixN_...`` file (the owner's mobile hotfixes), 0 for the release's own file."""
    match = _HOTFIX.search(os.path.basename(str(name or "")))
    return int(match.group("n")) if match else 0


def own_apk_path(maps: str = "/proc/self/maps") -> Optional[str]:
    """The installed APK this process runs from (Android maps ``/data/app/.../base.apk``), else None."""
    try:
        with open(maps, encoding="utf-8", errors="replace") as stream:
            for line in stream:
                parts = line.split(None, 5)
                path = parts[5].strip() if len(parts) == 6 else ""
                if path.startswith("/data/app/") and path.endswith("/base.apk"):
                    return path
    except OSError:
        return None
    return None


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _core() -> Any:
    import update_core  # shared GUI-free core (U9; moved from update_manager.UpdateManager)

    return update_core


def classify_asset(name: str) -> Optional[str]:
    """``apk`` / ``aab`` / ``ipa`` (unsigned) / ``ipa_signed`` for a mobile build file (the names
    the build-mobile.yml build jobs write), ``flet_mini`` for a Flet Mini desktop file (build-flet-mini.yml),
    else None (PySide desktop files and anything else)."""
    lower = os.path.basename(str(name or "")).lower()
    if "glossarion" not in lower:
        return None
    if _FLET_MINI.search(lower):
        return "flet_mini"
    if _APK.search(lower):
        return "apk"
    if lower.endswith("_android.aab"):
        return "aab"
    if lower.endswith("_ios_unsigned.ipa"):
        return "ipa"
    if lower.endswith("_ios.ipa"):
        return "ipa_signed"
    return None


@dataclass(frozen=True)
class MobileAsset:
    kind: str
    name: str
    url: str
    size: int = 0
    abi: str = ""  # Android ABI from the file name
    arch: str = "unknown"  # update_core naming: arm64 / x64 / unknown
    debug_signed: bool = False
    hotfix: int = 0  # N of an ``_hotfixN_`` file, 0 for the release's own file
    sha256: str = ""  # GitHub's published ``digest`` (lowercase hex), "" when the provider gave none
    platform: str = ""  # a Flet Mini file's desktop platform (windows / macos / linux)

    @property
    def size_mb(self) -> float:
        return self.size / (1024 * 1024) if self.size else 0.0


@dataclass
class MobileDownloads:
    """What a release offers this device (``platform``: android / ios / other)."""

    platform: str
    apk: Optional[MobileAsset] = None  # the APK for this device's ABI (release-signed preferred)
    other_apks: list = field(default_factory=list)
    ipa: Optional[MobileAsset] = None
    ipa_signed: Optional[MobileAsset] = None
    desktop: Optional[MobileAsset] = None  # Flet Mini: the file for this desktop platform and CPU

    @property
    def primary(self) -> Optional[MobileAsset]:
        """The file an in-app update installs: the Flet Mini file on a desktop, else this ABI's APK."""
        return self.desktop if self.platform in DESKTOP_PLATFORMS else self.apk

    @property
    def available(self) -> bool:
        if self.platform in DESKTOP_PLATFORMS:
            return self.desktop is not None
        if self.platform == "android":
            return self.apk is not None or bool(self.other_apks)
        if self.platform == "ios":
            return self.ipa is not None or self.ipa_signed is not None
        return False


def _asset(raw: dict) -> Optional[MobileAsset]:
    name = str(raw.get("name") or "")
    kind = classify_asset(name)
    url = str(raw.get("browser_download_url") or "")
    if kind is None or not _core().UpdateCoreMixin._download_url_allowed(url):  # HTTPS (or the CI test feed)
        return None
    try:
        size = int(raw.get("size") or 0)
    except (TypeError, ValueError):
        size = 0
    abi, debug, platform = "", False, ""
    match = _APK.search(name.lower())
    if match:
        abi, debug = match.group("abi"), bool(match.group("debug"))
    arch = _core().UpdateCoreMixin._asset_arch(name) if kind == "apk" else "unknown"
    if kind == "flet_mini":
        platform, arch = flet_mini_platform(name)
    digest = _DIGEST.fullmatch(str(raw.get("digest") or ""))
    return MobileAsset(kind=kind, name=name, url=url, size=size, abi=abi, arch=arch, debug_signed=debug,
                       hotfix=hotfix_number(name), sha256=digest.group("hex").lower() if digest else "",
                       platform=platform)


def flet_mini_arch_ok(platform: str, asset_arch: str, arch: str) -> bool:
    """A Flet Mini file for ``asset_arch`` runs on this ``arch``: same CPU, an unknown CPU, or the x64 build on
    Windows on Arm (its x64 emulation runs it; there is no Arm build)."""
    return arch == "unknown" or asset_arch == arch or (platform == "windows" and arch == "arm64" and asset_arch == "x64")


def flet_mini_platform(name: str) -> tuple:
    """``(platform, arch)`` of a Flet Mini release file (``("", "unknown")`` for any other file)."""
    match = _FLET_MINI.search(os.path.basename(str(name or "")).lower())
    return _FLET_MINI_TARGETS[match.group("target")] if match else ("", "unknown")


def select_downloads(release: Optional[dict], platform: str, arch: str) -> MobileDownloads:
    """The mobile files of ``release`` for this device. ``arch`` is ``update_core``'s
    ``_detect_arch()`` (arm64 / x64 / unknown); an APK for another ABI is listed, never picked.
    Of this ABI's APKs the release-signed newest hotfix wins (the release's own file is hotfix 0)."""
    platform = str(platform or "").lower()
    out = MobileDownloads(platform=platform if platform in UPDATE_PLATFORMS else "other")
    assets = [a for a in (_asset(raw) for raw in (release or {}).get("assets") or [] if isinstance(raw, dict)) if a]
    if out.platform in DESKTOP_PLATFORMS:
        # Flet Mini: this platform's file for this CPU (unknown CPU: still the one build there is), the newest
        # hotfix first, a dmg before a zipped .app on macOS
        mine = [a for a in assets if a.kind == "flet_mini" and a.platform == out.platform
                and flet_mini_arch_ok(out.platform, a.arch, arch)]
        mine.sort(key=lambda a: (-a.hotfix, not a.name.lower().endswith(".dmg"), a.name))
        out.desktop = mine[0] if mine else None
        return out
    apks = [a for a in assets if a.kind == "apk"] if out.platform == "android" else []
    matching = [a for a in apks if arch != "unknown" and a.arch == arch]
    if matching:
        matching.sort(key=lambda a: (a.debug_signed, -a.hotfix, a.name))  # release-signed, newest hotfix first
        out.apk = matching[0]
    out.other_apks = [a for a in apks if a is not out.apk]
    for asset in assets:
        if asset.kind == "ipa" and out.ipa is None:
            out.ipa = asset
        elif asset.kind == "ipa_signed" and out.ipa_signed is None:
            out.ipa_signed = asset
    return out


def releases_page(provider: str = 'github') -> str:
    """``https://github.com/<owner>/<repo>/releases`` from the desktop's API URL."""
    if provider == 'gitlab':
        return 'https://gitlab.com/shirochi-stack/Glossarion/-/releases'
    api = _core().UpdateCoreMixin.GITHUB_API_URL  # https://api.github.com/repos/<owner>/<repo>/releases
    repo = api.split("/repos/", 1)[-1].rsplit("/releases", 1)[0]
    return f"https://github.com/{repo}/releases"


_CHECKER_CLASS: Any = None


def _mobile_checker(host: Any, current_version: str, arch: str, platform: str) -> Any:
    """``update_core.HeadlessUpdateChecker`` whose downloader accepts this phone's APK (the desktop's
    ``_compatible_update_asset`` knows desktop installers only; the mobile check never calls it)."""
    global _CHECKER_CLASS
    if _CHECKER_CLASS is None:
        core = _core()

        class MobileUpdateChecker(core.HeadlessUpdateChecker):
            mobile_arch = "unknown"

            def _compatible_update_asset(self, asset: Any) -> bool:
                name = str((asset or {}).get("name") or "")
                if self.mobile_platform in DESKTOP_PLATFORMS:
                    platform, arch = flet_mini_platform(name)
                    return (classify_asset(name) == "flet_mini" and platform == self.mobile_platform
                            and flet_mini_arch_ok(platform, arch, self.mobile_arch))
                if self.mobile_platform == "ios":
                    return classify_asset(name) in ("ipa", "ipa_signed")
                return (classify_asset(name) == "apk" and self.mobile_arch != "unknown"
                        and core.UpdateCoreMixin._asset_arch(name) == self.mobile_arch)

        _CHECKER_CLASS = MobileUpdateChecker
    checker = _CHECKER_CLASS(host, current_version, build_variant="Mobile")
    checker.mobile_arch = arch
    checker.mobile_platform = platform
    return checker


class StoreConfigHost:
    """The ``main_gui`` the moved desktop methods use, over ``MobileConfigStore``: ``config`` holds
    the update keys present in config.json and ``save_config`` writes them back (debounced save;
    MobileConfigStore is thread-safe, the checks run on a worker thread)."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self.config: dict = {}
        self.reload()

    def reload(self) -> None:
        config = {}
        for key in UPDATE_CONFIG_KEYS:
            try:
                if self.store is not None and self.store.has(key):
                    config[key] = self.store.get(key)
            except Exception:
                continue
        self.config = config

    def save_config(self, show_message: bool = False) -> None:
        if self.store is None:
            return
        values = {key: self.config[key] for key in UPDATE_CONFIG_KEYS if key in self.config}
        if values:
            self.store.set_many(values)


@dataclass
class UpdateResult:
    status: str  # update / hotfix / current / skipped / cached / error
    message: str = ""
    tag: str = ""
    notes: str = ""
    html_url: str = ""
    published: str = ""
    downloads: Optional[MobileDownloads] = None
    checked_at: float = 0.0
    #: The release file this phone runs (recognised by size + SHA-256), "" when unknown.
    installed: str = ""

    @property
    def has_release(self) -> bool:
        return bool(self.tag)

    @property
    def install_asset(self) -> Optional[MobileAsset]:
        """The APK (Flet Mini: the desktop file) worth installing: a newer release, a newer hotfix, or a hotfix
        of this release when the installed build is not known to be one of the release's files (a CI build; a
        Flet Mini app that was not installed by its own updater); None otherwise."""
        downloads = self.downloads
        apk = downloads.primary if downloads is not None else None
        if apk is None or apk.name == self.installed:
            return None
        if self.status in ("update", "hotfix"):
            return apk
        return apk if apk.hotfix > 0 and not self.installed and self.status == "current" else None

    @property
    def download_asset(self) -> Optional[MobileAsset]:
        downloads = self.downloads
        if downloads is not None and downloads.platform == "ios" and self.status == "update":
            return downloads.ipa or downloads.ipa_signed
        return self.install_asset


class UpdateService:
    """One per app session: the desktop checker on the mobile config (blocking calls; run them
    on a worker thread)."""

    def __init__(self, store: Any, current_version: str, *, platform: str, arch: Optional[str] = None,
                 clock: Callable[[], float] = time.time,
                 installed_apk: Optional[Callable[[], Optional[str]]] = None,
                 installed_record_dir: Optional[str] = None) -> None:
        core = _core()
        self.host = StoreConfigHost(store)
        self.platform = str(platform or "").lower()
        self.arch = arch or core.UpdateCoreMixin._detect_arch()
        self.checker = _mobile_checker(self.host, current_version, self.arch, self.platform)
        self.clock = clock
        #: Where the installed APK is (``own_apk_path`` on Android); None skips the hotfix recognition.
        self.installed_apk = installed_apk if installed_apk is not None else (
            own_apk_path if self.platform == "android" else (lambda: None))
        self._digests: dict = {}  # (path, size, mtime_ns) -> sha256 of the installed APK
        #: Flet Mini: the data folder holding :data:`INSTALLED_RECORD` (which release file the app's own
        #: updater installed); None: the installed file is unknown
        self.installed_record_dir = installed_record_dir
        self.last: Optional[UpdateResult] = None

    @property
    def current_version(self) -> str:
        return self.checker.CURRENT_VERSION

    def startup_enabled(self) -> bool:
        self.host.reload()
        return bool(self.host.config.get("auto_update_check", True))  # the desktop default

    def set_startup(self, enabled: bool) -> None:
        self.host.config["auto_update_check"] = bool(enabled)
        self.host.save_config(show_message=False)

    def last_checked(self) -> float:
        self.host.reload()
        try:
            return float(self.host.config.get("last_update_check_time") or 0)
        except (TypeError, ValueError):
            return 0.0

    def skipped_versions(self) -> list:
        self.host.reload()
        return list(self.host.config.get("skipped_versions") or [])

    def check(self, *, manual: bool) -> UpdateResult:
        """Blocking. ``manual`` (Check now) ignores the 30-minute cache and the skipped versions,
        like the desktop's Help › Check for updates; the startup check honours both."""
        import requests

        self.host.reload()
        checker = self.checker
        checker._last_check_time = float(self.host.config.get("last_update_check_time") or 0)
        before = checker.latest_release
        checker.latest_release = None
        try:
            available, release = checker._check_for_updates_core(force_show=manual)
        except requests.Timeout:
            return self._remember(UpdateResult("error", "Connection timed out while checking for updates."))
        except requests.ConnectionError:
            return self._remember(UpdateResult("error", "Cannot reach update servers. Check the connection and try again."))
        except requests.HTTPError as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            text = ("Update API rate limit exceeded. Please try again later." if code == 403
                    else f"Update service returned error: {code}")
            return self._remember(UpdateResult("error", text))
        except ValueError as exc:
            return self._remember(UpdateResult("error", f"Invalid response from the update service: {exc}"))
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("update check failed")
            return self._remember(UpdateResult("error", f"An unexpected error occurred: {exc}"))
        latest = checker.latest_release
        if latest is None:  # inside the 30-minute window: no request was made
            checker.latest_release = before
            return self._remember(UpdateResult("cached", "Checked less than 30 minutes ago."), keep_last=True)
        if self.platform in UPDATE_PLATFORMS and not select_downloads(latest, self.platform, self.arch).available:
            current = checker._release_version(self.current_version)
            for candidate in checker.all_releases:
                tag = candidate["tag_name"]
                if checker._release_version(tag) > current and (manual or tag not in self.skipped_versions()):
                    if select_downloads(candidate, self.platform, self.arch).available:
                        latest = checker.latest_release = candidate
                        available = True
                        break
        result = self._describe(latest)
        if available:
            result.status = "update"
        elif str(latest.get("tag_name") or "") in self.skipped_versions() and not manual:
            result.status = "skipped"
        else:
            result.status = "current"
        if result.status == "current":
            self._match_hotfix(result)
        result.message = self._message(result)
        return self._remember(result)

    # ---- Android: hotfixes and the in-app download --------------------------------------------

    def _match_hotfix(self, result: UpdateResult) -> None:
        """This build's release: which of its APKs is installed, and is a newer hotfix out?"""
        downloads = result.downloads
        if downloads is not None and downloads.platform in DESKTOP_PLATFORMS:
            self._match_desktop_hotfix(result)
            return
        apk = downloads.apk if downloads is not None else None
        if apk is None or not self._same_version(result.tag):
            return
        installed = self.installed_asset([apk] + list(downloads.other_apks))
        if installed is not None:
            result.installed = installed.name
            if installed.hotfix < apk.hotfix:
                result.status = "hotfix"

    def _match_desktop_hotfix(self, result: UpdateResult) -> None:
        """Flet Mini: the release file this app's updater installed last (:func:`read_installed_record`, only
        when it is of the running version) against the release's newest hotfix file."""
        offer = result.downloads.desktop
        if offer is None or not self._same_version(result.tag):
            return
        name = read_installed_record(self.installed_record_dir)
        if not name or not self._same_version(_file_version(name)):
            return  # unknown: install_asset offers a hotfix like on a CI build
        result.installed = name
        if hotfix_number(name) < offer.hotfix:
            result.status = "hotfix"

    def _same_version(self, tag: str) -> bool:
        try:
            return self.checker._release_version(tag) == self.checker._release_version(self.current_version)
        except Exception:
            return False

    def installed_asset(self, apks: list) -> Optional[MobileAsset]:
        """The APK of ``apks`` whose bytes are the installed app's (blocking: hashes ~300 MB once)."""
        try:
            path = self.installed_apk()
            stat = os.stat(path) if path else None
        except OSError:
            stat = None
        if not path or stat is None:
            return None
        candidates = [a for a in apks if a.sha256 and a.size == stat.st_size]
        if not candidates:
            return None
        key = (path, stat.st_size, stat.st_mtime_ns)
        digest = self._digests.get(key)
        if digest is None:
            try:
                digest = _sha256_file(path)
            except OSError as exc:
                log.info("cannot read the installed APK: %s", exc)
                return None
            self._digests = {key: digest}
        return next((a for a in candidates if a.sha256 == digest), None)

    def ready_apk(self, asset: MobileAsset, folder: str) -> Optional[str]:
        """The verified download of ``asset`` already in ``folder`` (a visit before), else None."""
        path = os.path.join(folder, asset.name)
        try:
            with open(path + VERIFIED_SUFFIX, encoding="utf-8") as stream:
                marker = json.load(stream)
            if (os.path.getsize(path) == int(marker.get("size") or -1) and marker.get("name") == asset.name
                    and (not asset.sha256 or marker.get("sha256") == asset.sha256)):
                return path
        except (OSError, ValueError, TypeError, AttributeError):
            return None
        return None

    def prune_downloads(self, folder: str, keep: str = "") -> None:
        """Remove downloaded APKs (and partial files) other than ``keep`` from ``folder``."""
        try:
            names = os.listdir(folder)
        except OSError:
            return
        for name in names:
            if keep and name in (keep, keep + VERIFIED_SUFFIX):
                continue
            try:
                os.remove(os.path.join(folder, name))
            except OSError:
                pass

    def download_apk(self, asset: MobileAsset, folder: str, progress: Callable[[int, float, float], Any],
                     cancelled: Callable[[], bool]) -> str:
        """Blocking: download the checked APK or IPA into ``folder`` with the desktop's
        verified downloader (exact published size + SHA-256, never installed on a mismatch). The path."""
        release = self.checker.latest_release or {}
        raw = next((a for a in release.get("assets") or [] if isinstance(a, dict) and a.get("name") == asset.name), None)
        if raw is None:
            raise ValueError("Check for updates again: this file is not in the release Glossarion checked.")
        os.makedirs(folder, exist_ok=True)
        self.prune_downloads(folder)
        path = os.path.join(folder, asset.name)
        prepared = self.checker._download_verified_update(raw, release, path, progress, cancelled)
        with open(path + VERIFIED_SUFFIX, "w", encoding="utf-8") as stream:
            json.dump({"name": asset.name, "size": prepared["size"], "sha256": prepared["_sha256"],
                       "tag": prepared.get("_release_tag", "")}, stream)
        return path

    def skip(self) -> Optional[str]:
        """Skip the latest release (the desktop's Skip This Version); its tag, or None."""
        if not self.checker.latest_release:
            return None
        self.host.reload()
        return self.checker._skip_latest_version()

    # ---- helpers ----------------------------------------------------------------------------

    def _describe(self, release: dict) -> UpdateResult:
        html_url = str(release.get("html_url") or "")
        return UpdateResult(
            status="current",
            tag=str(release.get("tag_name") or ""),
            notes=str(release.get("body") or ""),
            html_url=html_url if html_url.startswith("https://") else releases_page(release.get('_provider', 'github')),
            published=str(release.get("published_at") or "")[:10],
            downloads=select_downloads(release, self.platform, self.arch),
        )

    def _message(self, result: UpdateResult) -> str:
        if result.status == "hotfix":
            return f"Hotfix {result.downloads.primary.hotfix} for Glossarion {result.tag} is available."
        if result.status == "current":
            offer = result.install_asset
            if offer is not None:
                return (f"You run {self.current_version}. Hotfix {offer.hotfix} for {result.tag} is out; "
                        "Glossarion cannot tell whether this build already has it.")
            return f"You are up to date ({self.current_version})."
        if result.status == "skipped":
            return f"{result.tag} is skipped. Check now to see it anyway."
        downloads = result.downloads
        if downloads is not None and downloads.available:
            return f"Glossarion {result.tag} is available."
        where = PLATFORM_NAMES.get(self.platform, "mobile")
        if self.platform in DESKTOP_PLATFORMS:
            return f"Glossarion {result.tag} is out, but it has no Flet Mini build for {where}. See the release page."
        return f"Glossarion {result.tag} is out, but it has no {where} build. See the release page."

    def _remember(self, result: UpdateResult, *, keep_last: bool = False) -> UpdateResult:
        result.checked_at = self.clock()
        if not keep_last or self.last is None:
            self.last = result
        return result


def _download_error(exc: BaseException) -> str:
    try:
        import requests
    except ImportError:  # pragma: no cover - requests ships with the app
        requests = None
    if requests is not None and isinstance(exc, requests.RequestException):
        return "The download stopped: the connection was lost. Try again."
    if isinstance(exc, OSError):
        return f"Could not save the update: {exc.strerror or exc}"
    return str(exc) or type(exc).__name__


class ApkInstaller:
    """Android's in-app update (one per app session, so a download goes on when the Updates screen
    closes). ``native`` is the app's ``NativeBridge``.

    States: ``idle``; ``downloading`` (``percent``, ``done_mb``, ``total_mb``); ``permission`` (the
    verified APK is ready but Android must first allow installs from Glossarion: ``allow_installs``
    opens that settings page, and ``resumed`` installs once the user comes back with it allowed);
    ``installing`` (the system installer is open: Android asks "update this app?", and the update
    restarts Glossarion; a user who backed out taps Install again); ``error`` (``error``)."""

    app_platform = "Android"

    def __init__(self, service: Any, native: Any, *, folder: Optional[str] = None,
                 run_io: Optional[Callable[..., Awaitable[Any]]] = None) -> None:
        self.service = service
        self.native = native
        self.run_io = run_io or (lambda fn, *args: asyncio.to_thread(fn, *args))
        self._folder = folder
        self.state = "idle"
        self.asset: Optional[MobileAsset] = None
        self.path: Optional[str] = None
        self.percent = 0
        self.done_mb = 0.0
        self.total_mb = 0.0
        self.error = ""
        self._cancelled = False
        self._listeners: list = []
        self._download_lock = asyncio.Lock()

    # ---- observers ----------------------------------------------------------------------------

    def subscribe(self, callback: Callable[[bool], Any]) -> Callable[[], None]:
        """``callback(progress_only)`` on every change; returns the unsubscribe function."""
        self._listeners.append(callback)

        def unsubscribe() -> None:
            if callback in self._listeners:
                self._listeners.remove(callback)

        return unsubscribe

    def _emit(self, progress_only: bool = False) -> None:
        for callback in list(self._listeners):
            try:
                callback(progress_only)
            except Exception:
                log.exception("update installer listener failed")

    def _set(self, state: str, error: str = "") -> None:
        self.state, self.error = state, error
        self._emit()

    def busy_with(self, asset: Optional[MobileAsset]) -> bool:
        return asset is not None and self.asset is not None and self.asset.name == asset.name and self.state != "idle"

    # ---- steps --------------------------------------------------------------------------------

    async def folder(self) -> Optional[str]:
        """``<app cache>/updates`` (the only folder the extension installs from), None off-device."""
        if self._folder is None:
            info = await self.native.platform_info()
            cache = info.get("cache_dir") if isinstance(info, dict) else None
            if cache:
                self._folder = os.path.join(str(cache), UPDATES_SUBDIR)
        return self._folder

    async def adopt(self, asset: Optional[MobileAsset]) -> None:
        """After a check: a verified download of ``asset`` from before is ready to install; the files
        of anything else are removed (an installed or outdated APK is ~300 MB of cache)."""
        if self.state in ("downloading", "installing"):
            return
        async with self._download_lock:
            await self._adopt(asset)

    async def _adopt(self, asset: Optional[MobileAsset]) -> None:
        folder = await self.folder()
        if folder is None:
            return
        ready = await self.run_io(self.service.ready_apk, asset, folder) if asset is not None else None
        await self.run_io(self.service.prune_downloads, folder, asset.name if ready else "")
        if ready and self.state not in ("downloading", "installing"):
            self.asset, self.path = asset, ready
            self._set(await self.ready_state())

    async def ready_state(self) -> str:
        return "ready" if await self.native.can_install_packages() else "permission"

    async def download(self, asset: MobileAsset) -> str:
        """Download, verify and install ``asset``: the outcome of :meth:`install`, or ``cancelled`` /
        ``error`` / ``busy``."""
        if self.state in ("downloading", "installing"):
            return "busy"
        async with self._download_lock:
            return await self._download(asset)

    async def _download(self, asset: MobileAsset) -> str:
        if self.state == "installing":
            return "busy"
        folder = await self.folder()
        if folder is None:
            self.asset = asset
            self._set("error", f"Downloading updates needs the Glossarion {self.app_platform} app. Use the browser link.")
            return "error"
        ready = await self.run_io(self.service.ready_apk, asset, folder)
        if ready:
            self.asset, self.path = asset, ready
            return await self._downloaded()
        self.asset, self.path, self._cancelled = asset, None, False
        self.percent, self.done_mb, self.total_mb = 0, 0.0, asset.size_mb
        self._set("downloading")
        loop = asyncio.get_running_loop()
        last = [0.0]

        def apply(percent: int, done: float, total: float) -> None:
            if self.state == "downloading":
                self.percent, self.done_mb, self.total_mb = int(percent), float(done), float(total)
                self._emit(progress_only=True)

        def progress(percent: int, done: float, total: float) -> None:  # worker thread
            now = time.monotonic()
            if now - last[0] < 0.25 and percent < 100:
                return
            last[0] = now
            try:
                loop.call_soon_threadsafe(apply, percent, done, total)
            except RuntimeError:  # the loop is gone (app closing)
                pass

        try:
            path = await self.run_io(self.service.download_apk, asset, folder, progress, lambda: self._cancelled)
        except Exception as exc:
            if self._cancelled or type(exc).__name__ == "UpdateCancelled":
                self._set("idle")
                return "cancelled"
            log.info("update download failed: %s", type(exc).__name__)
            self._set("error", _download_error(exc))
            return "error"
        self.path = path
        return await self._downloaded()

    async def _downloaded(self) -> str:
        """A verified file is ready: Android hands it to its installer at once (the system asks the user)."""
        return await self.install()

    def cancel(self) -> None:
        self._cancelled = True

    async def install(self) -> str:
        """Hand the verified APK to Android's installer: ``installer`` (its screen is open),
        ``permission`` (installs from Glossarion are not allowed yet), ``missing`` or ``error``."""
        if not self.path:
            self._set("error", "Download the update first.")
            return "missing"
        if not await self.native.can_install_packages():
            self._set("permission")
            return "permission"
        answer = await self.native.install_package(self.path)
        if answer.get("ok"):
            self._set("installing")
            return "installer"
        code = str(answer.get("error") or "error")
        if code == "permission":
            self._set("permission")
            return "permission"
        if code == "missing":
            self.path = None
            self._set("error", "The downloaded update is gone (Android cleared the cache). Download it again.")
            return "missing"
        self._set("error", str(answer.get("message") or "Android could not open its installer."))
        return "error"

    async def allow_installs(self) -> bool:
        """Open Android's "Install unknown apps" page for Glossarion (one switch)."""
        return await self.native.open_install_settings()

    async def resumed(self) -> Optional[str]:
        """The app is back (from the settings page): install when installs are allowed now."""
        if self.state == "permission" and self.path and await self.native.can_install_packages():
            return await self.install()
        return None


class IpaDownloader(ApkInstaller):
    """Download and verify an IPA. iOS hands the file to the share sheet or Files."""

    app_platform = "iOS"

    async def ready_state(self) -> str:
        return "ready"

    async def install(self) -> str:
        self._set("ready")
        return "ready"


# ---- Flet Mini (desktop builds of this app) -----------------------------------------------------------


#: Flet Mini: ``{"name": <release file>}`` in the app data folder, written when the app's updater installs a file
INSTALLED_RECORD = "flet_mini_installed.json"
_FILE_VERSION = re.compile(r"_v(?P<v>\d+(?:\.\d+)*)", re.I)


def _file_version(name: str) -> str:
    match = _FILE_VERSION.search(str(name or ""))
    return match.group("v") if match else ""


def read_installed_record(folder: Optional[str]) -> str:
    """The release file name in ``folder``/:data:`INSTALLED_RECORD`, "" when there is none."""
    if not folder:
        return ""
    try:
        with open(os.path.join(str(folder), INSTALLED_RECORD), encoding="utf-8") as stream:
            name = json.load(stream).get("name")
    except (OSError, ValueError, AttributeError):
        return ""
    return name if isinstance(name, str) and classify_asset(name) == "flet_mini" else ""


def write_installed_record(folder: Optional[str], name: str) -> bool:
    if not folder:
        return False
    path = os.path.join(str(folder), INSTALLED_RECORD)
    try:
        os.makedirs(str(folder), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as stream:
            json.dump({"name": name, "at": int(time.time())}, stream)
        os.replace(path + ".tmp", path)
    except OSError:
        return False
    return True


def blocked_install_reason(platform: str, app_root: Optional[str]) -> str:
    """Why the app cannot replace itself where it is ("" when it can): a macOS app run from the mounted dmg
    or quarantined (App Translocation runs it from a read-only copy), or a folder this user cannot write."""
    if not app_root:
        return "This is not an installed Glossarion app."
    shown = str(app_root).replace("\\", "/")
    if platform == "macos" and ("/AppTranslocation/" in shown or shown.startswith("/Volumes/")):
        return "Move Glossarion to the Applications folder first (it runs from a read-only location), then open it again."
    path = os.path.abspath(app_root)
    parent = os.path.dirname(path)
    if not (os.access(parent, os.W_OK) and os.access(path, os.W_OK)):
        return (f"Glossarion cannot write to {parent}. Move the app to a folder you own, or install the update "
                "from the release page.")
    return ""


def running_executable() -> str:
    """The executable of this process. Flet's desktop builds run Python inside the app's own process, so this
    is ``glossarion.exe`` / the Linux bundle's binary / ``Glossarion.app/Contents/MacOS/...`` there (under
    ``flet run`` it is the Flet client or python)."""
    try:
        if sys.platform == "win32":
            import ctypes

            buffer = ctypes.create_unicode_buffer(32768)
            if ctypes.windll.kernel32.GetModuleFileNameW(None, buffer, len(buffer)):
                return buffer.value
        elif sys.platform.startswith("linux"):
            return os.path.realpath("/proc/self/exe")
        elif sys.platform == "darwin":
            import ctypes

            libc = ctypes.CDLL(None)
            size = ctypes.c_uint32(4096)
            buffer = ctypes.create_string_buffer(size.value)
            if libc._NSGetExecutablePath(buffer, ctypes.byref(size)) == 0:
                return os.path.realpath(buffer.value.decode("utf-8", "replace"))
    except Exception:
        pass
    return os.path.realpath(sys.executable or "")


def desktop_app_root(platform: str, executable: Optional[str] = None) -> Optional[str]:
    """The installed Flet Mini app the update replaces: the folder of ``glossarion.exe`` (Windows), the Linux
    bundle folder, or the ``.app`` bundle (macOS). None when this is not a built Flet Mini app (``flet run``,
    host tests): the executable must carry the app's name."""
    executable = executable if executable is not None else running_executable()
    if not executable or "glossarion" not in os.path.basename(executable).lower():
        return None
    if platform == "macos":
        path = os.path.dirname(os.path.abspath(executable))
        while path and path != os.path.dirname(path):
            if path.lower().endswith(".app"):
                return path
            path = os.path.dirname(path)
        return None
    if platform in ("windows", "linux"):
        return os.path.dirname(os.path.abspath(executable))
    return None


def _find_app(staged: str, platform: str, executable_name: str) -> str:
    """The new app inside ``staged``: the ``.app`` bundle (macOS) or the folder holding the executable."""
    entries = sorted(os.listdir(staged))
    if platform == "macos":
        apps = [e for e in entries if e.lower().endswith(".app") and os.path.isdir(os.path.join(staged, e))]
        if len(apps) != 1:
            raise ValueError("The update holds no single Glossarion.app.")
        return os.path.join(staged, apps[0])
    root = staged
    if len(entries) == 1 and os.path.isdir(os.path.join(staged, entries[0])):
        root = os.path.join(staged, entries[0])  # the archive's one top folder
    if not os.path.isfile(os.path.join(root, executable_name)):
        raise ValueError(f"The update has no {executable_name}.")
    return root


def stage_flet_mini(package: str, platform: str, workdir: str, executable_name: str) -> str:
    """Unpack the verified Flet Mini ``package`` into ``workdir/staged`` and return the new app (folder or
    ``.app``). zip (Windows, Linux, or a zipped .app): ``update_core.safe_extract_zip``; dmg: mounted read-only
    with ``hdiutil`` and copied with ``ditto`` (keeps the bundle's signature, links and modes)."""
    import shutil

    staged = os.path.join(workdir, "staged")
    shutil.rmtree(staged, ignore_errors=True)
    os.makedirs(staged)
    if package.lower().endswith(".dmg"):
        mount = os.path.join(workdir, "mount")
        os.makedirs(mount, exist_ok=True)
        subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", mount, package],
                       check=True, capture_output=True, timeout=300)
        try:
            app = _find_app(mount, "macos", executable_name)
            subprocess.run(["ditto", app, os.path.join(staged, os.path.basename(app))], check=True,
                           capture_output=True, timeout=600)
        finally:
            subprocess.run(["hdiutil", "detach", mount, "-force"], capture_output=True, timeout=120)
    else:
        _core().safe_extract_zip(package, staged)
    return _find_app(staged, platform, executable_name)


class DesktopInstaller(ApkInstaller):
    """Flet Mini's in-app update (Windows, macOS, Linux): download and verify like the APK, then
    :meth:`install` stages the new app, starts ``update_core``'s hand-off script detached and exits; the script
    swaps the app once this process has ended and starts the new version. States as ``ApkInstaller``, without
    ``permission``: ``ready`` (verified, "Install and restart") and ``installing`` (the app is closing).

    A finished download stops at ``ready``: only the "Install and restart" button installs (the screen asks
    first while a job runs: :meth:`needs_confirmation`). Before the app exits, ``before_exit`` flushes the
    settings and logs, and the installed file is recorded in ``record_dir`` (hotfix recognition)."""

    app_platform = "Flet Mini"

    def __init__(self, service: Any, platform: str, *, folder: str, app_root: str,
                 run_io: Optional[Callable[..., Awaitable[Any]]] = None,
                 launch: Optional[Callable[..., Any]] = None, exit_app: Optional[Callable[[], Any]] = None,
                 exit_delay: float = 1.0, jobs_busy: Optional[Callable[[], bool]] = None,
                 before_exit: Optional[Callable[[], Any]] = None, record_dir: Optional[str] = None) -> None:
        super().__init__(service, None, folder=folder, run_io=run_io)
        self.platform = platform
        self.app_root = app_root
        self.launch = launch or _launch_detached
        self.exit_app = exit_app or (lambda: os._exit(0))
        self.exit_delay = exit_delay
        self.jobs_busy = jobs_busy
        self.before_exit = before_exit
        self.record_dir = record_dir
        #: What the hand-off script writes down (wait, swap, start): beside the downloads; the CI update test
        #: puts it beside its marker
        self.handoff_log: Optional[str] = os.path.join(folder, HANDOFF_LOG) if folder else None

    async def _downloaded(self) -> str:
        self._set("ready")  # never closes the app by itself: "Install and restart" does
        return "ready"

    def needs_confirmation(self) -> bool:
        """A job runs: installing closes the app and stops it, so the screen asks first."""
        try:
            return bool(self.jobs_busy is not None and self.jobs_busy())
        except Exception:
            return False

    async def folder(self) -> Optional[str]:
        return self._folder

    async def ready_state(self) -> str:
        return "ready"

    def prepare(self) -> list:
        """Blocking: stage the verified download and write the hand-off script; the argv that runs it."""
        core = _core()
        executable = running_executable()
        name = os.path.basename(executable) if self.platform != "macos" else ""
        target = self.app_root
        # Staged beside the app, so the swap is a rename on one volume (Windows cannot move a folder from the
        # app data drive to another drive); removed with the download once the swap worked.
        workdir = os.path.join(os.path.dirname(target), STAGING_DIR)
        new_app = stage_flet_mini(self.path, self.platform, workdir, name)
        if self.platform == "macos":
            launch = ["open", target]
        else:
            launch = [os.path.join(target, name)]
        script = core.write_handoff_script(self.platform, self._folder, os.getpid(), [(new_app, target)], launch,
                                           remove=[workdir, self.path, self.path + VERIFIED_SUFFIX],
                                           log_path=self.handoff_log)
        return core.handoff_command(self.platform, script)

    async def install(self) -> str:
        if not self.path or not os.path.isfile(self.path):
            self.path = None
            self._set("error", "Download the update first.")
            return "missing"
        reason = blocked_install_reason(self.platform, self.app_root)
        if reason:
            self._set("error", reason)
            return "error"
        try:
            command = await self.run_io(self.prepare)
            self.launch(command)
        except Exception as exc:
            log.info("update install failed: %s", exc)
            self._set("error", f"The update could not be installed: {exc}")
            return "error"
        if self.asset is not None:
            write_installed_record(self.record_dir, self.asset.name)
        self._set("installing")
        asyncio.get_running_loop().call_later(self.exit_delay, self._exit)
        return "installer"

    def _exit(self) -> None:
        """Flush the settings and logs (``before_exit``), then end the process for the hand-off script."""
        if self.before_exit is not None:
            try:
                self.before_exit()
            except Exception:
                log.exception("saving before the update restart failed")
        self.exit_app()

    async def allow_installs(self) -> bool:
        return True

    async def resumed(self) -> Optional[str]:
        return None


def handoff_env(environ: Optional[dict] = None) -> dict:
    """The environment of the hand-off script, and so of the restarted app: this process's without
    :data:`FLET_PROCESS_ENV`. Flet's app host only sets those when they are absent, so a restarted app that
    inherited them would hand its Python this process's dead bridge ports: its window never connects and the
    app never starts."""
    env = dict(os.environ if environ is None else environ)
    for name in FLET_PROCESS_ENV:
        env.pop(name, None)
    return env


def _launch_detached(command: list) -> Any:
    """Start the hand-off script so it outlives this process (no console window on Windows), with
    :func:`handoff_env`. It runs in its own folder: a working directory inside the app folder would keep Windows
    from moving that folder."""
    cwd = os.path.dirname(command[-1]) or None
    env = handoff_env()
    if sys.platform == "win32":
        # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW: the script gets a console of its own, hidden, which outlives
        # this process. Never DETACHED_PROCESS: without any console the `tasklist | find` wait never ends (find
        # waits on its pipe for good) and the script never gets past its first line.
        flags = WINDOWS_HANDOFF_FLAGS
        return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=flags, cwd=cwd, env=env)
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True, close_fds=True, cwd=cwd, env=env)
