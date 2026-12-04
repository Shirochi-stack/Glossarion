#!/usr/bin/env python3
"""End-to-end test of the desktop auto-updaters: a real built app updates itself from a feed served on 127.0.0.1.

Stdlib only, Python 3.10+. One driver for every desktop build that updates itself:

    pyside --platform linux|windows --package FILE    a PySide release file of build-linux.yml (the
                                                      Z_Glossarion[_NoCuda|_TurboLite]_v<ver>_Linux.zip) or
                                                      build-windows.yml (Glossarion v<ver>.exe, N_/L_ variants)
    flet   --platform windows|macos|linux --package FILE
                                                      a Flet Mini release file (flet_mini.py package:
                                                      X_Glossarion_Flet_Mini_v<ver>_{Windows_x64.zip|MAC.dmg|Linux.zip})

What it does, the same for both apps:
  1. installs the release file as the "old" app in ``<workdir>/installed`` (the zip unpacked with its modes and
     links, the exe copied, the dmg's ``Glossarion.app`` copied out with ``ditto``);
  2. writes a feed in ``<workdir>/feed``: ``latest.json`` / ``releases.json`` in GitHub's release shape whose
     release ``v<ver + 1>`` holds the same build renamed to that version (the binary inside a Linux zip too; a
     Flet Mini zip gains a sentinel file; the macOS .app is marked quarantined, as a browser download would be),
     its exact size and SHA-256 ``digest``, and decoy files listed first (the other variants, other platforms,
     Flet Mini / PySide files) whose URLs are not served;
  3. serves the feed with ``http.server`` on 127.0.0.1 and starts the installed app with update_core's test
     switches (GLOSSARION_UPDATE_TEST_FEED=http://127.0.0.1:<port>/, GLOSSARION_UPDATE_TEST_VERSION=1.0.0,
     GLOSSARION_UPDATE_SELFTEST=1, GLOSSARION_UPDATE_SELFTEST_MARKER): the app checks, picks its file,
     downloads and verifies it, starts its hand-off script and exits; the script swaps the app and starts the new
     one, which writes the marker and exits;
  4. checks: the installing app exited 0; the marker shows a restarted process (another pid) launched after the
     update, updated from 1.0.0 to the feed's tag and file, running from the installed location; only the right
     file was downloaded (no decoy request); the installed location holds the new build (Linux: the renamed
     binary, executable; Windows: the renamed exe; Flet Mini: the sentinel, a new folder / bundle, no quarantine
     attribute on macOS), the old binary is gone, and no staging folder, download, ``.new`` / ``.old`` copy or
     hand-off script is left.

Exit codes: 0 pass, 1 check failure, 2 usage error. On a failure the driver prints the installing app's steps
(``<marker>.first.json``), the app output, the Flet Mini logs and the installed folder listing.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import functools
import hashlib
import http.server
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from urllib.parse import quote, unquote

PLATFORMS = ("windows", "macos", "linux")
#: What the app pretends to run (update_core TEST_VERSION_ENV): any version below the feed's
PRETEND_VERSION = "1.0.0"
#: update_core's test switches (the app reads them; it never sets them itself)
FEED_ENV = "GLOSSARION_UPDATE_TEST_FEED"
VERSION_ENV = "GLOSSARION_UPDATE_TEST_VERSION"
SELFTEST_ENV = "GLOSSARION_UPDATE_SELFTEST"
MARKER_ENV = "GLOSSARION_UPDATE_SELFTEST_MARKER"
SELFTEST_FLAG = "--update-selftest"
#: Folder names / files an update leaves only while it runs (update_core, services/updates.py)
LEFTOVER_PATTERNS = (re.compile(r"^\.glossarion-update"), re.compile(r"\.(new|old|part)$"),
                     re.compile(r"^update_glossarion\.(sh|bat)$"), re.compile(r"^update_selftest_relaunch\.json$"))
SENTINEL = "update_e2e_sentinel.txt"
QUARANTINE = "com.apple.quarantine"
_VERSION = re.compile(r"v(?P<v>\d+(?:\.\d+)+)")

#: The PySide release files per variant (app_version.SPEC_APP_NAMES; build-linux.yml "Create Linux ZIP")
PYSIDE_LINUX = {"Standard": ("Z_Glossarion_v{v}_Linux.zip", "Glossarion_v{v}_Linux"),
                "NoCuda": ("Z_Glossarion_NoCuda_v{v}_Linux.zip", "N_Glossarion_NoCuda_v{v}_Linux"),
                "TurboLite": ("Z_Glossarion_TurboLite_v{v}_Linux.zip", "L_Glossarion_TurboLite_v{v}_Linux")}
PYSIDE_WINDOWS = {"Standard": "Glossarion v{v}.exe", "NoCuda": "N_Glossarion_NoCuda v{v}.exe",
                  "TurboLite": "L_Glossarion_TurboLite v{v}.exe", "Lite": "L_Glossarion_Lite v{v}.exe",
                  "Heavy": "H_Glossarion Heavy v{v}.exe"}
#: Files of other builds a feed lists as decoys (never served: a request for one fails the test)
OTHER_FILES = ("X_Glossarion_Flet_Mini_v{v}_Windows_x64.zip", "X_Glossarion_Flet_Mini_v{v}_MAC.dmg",
               "X_Glossarion_Flet_Mini_v{v}_Linux.zip", "Glossarion v{v}.exe", "Z_Glossarion_v{v}_Linux.zip",
               "Z_Glossarion_NoCuda_v{v}_Linux.zip", "L_Glossarion_Lite_v{v}_MAC.dmg",
               "X_Glossarion_v{v}_Android_arm64-v8a.apk", "X_Glossarion_v{v}_Android_x86_64.apk")


class CheckError(Exception):
    pass


# ---------------------------------------------------------------- names and versions


def package_version(name: str) -> str:
    match = _VERSION.search(os.path.basename(name))
    if not match:
        raise CheckError(f"no version in the release file name {name!r}")
    return match.group("v")


def bump(version: str) -> str:
    """The next version: the last number plus one (9.15.26 -> 9.15.27)."""
    parts = version.split(".")
    return ".".join(parts[:-1] + [str(int(parts[-1]) + 1)])


def pyside_variant(platform: str, name: str) -> str:
    """The variant whose file name ``name`` is (any version), else CheckError."""
    version = package_version(name)
    table = PYSIDE_LINUX if platform == "linux" else PYSIDE_WINDOWS
    for variant, names in table.items():
        pattern = names[0] if platform == "linux" else names
        if pattern.format(v=version) == os.path.basename(name):
            return variant
    raise CheckError(f"{name!r} is not a PySide {platform} release file name")


def pyside_names(platform: str, variant: str, version: str) -> tuple:
    """``(release file, binary inside)`` of a variant (Windows: the exe is both)."""
    if platform == "linux":
        package, binary = PYSIDE_LINUX[variant]
        return package.format(v=version), binary.format(v=version)
    name = PYSIDE_WINDOWS[variant].format(v=version)
    return name, name


def flet_name(name: str, old: str, new: str) -> str:
    return os.path.basename(name).replace(f"_v{old}", f"_v{new}", 1)


def decoys(real_name: str, version: str, platform: str, kind: str) -> list:
    """Names a feed lists before the real file: the other variants of this platform and builds of others."""
    names = [n.format(v=version) for n in OTHER_FILES]
    if kind == "pyside":
        table = PYSIDE_LINUX if platform == "linux" else PYSIDE_WINDOWS
        names += [(n[0] if platform == "linux" else n).format(v=version) for n in table.values()]
    return [n for n in dict.fromkeys(names) if n != real_name]


# ---------------------------------------------------------------- files


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unzip(package: Path, dest: Path) -> list:
    """Unpack keeping Unix modes and symlinks (as the release zips carry them); the top-level names."""
    dest.mkdir(parents=True, exist_ok=True)
    tops = []
    with zipfile.ZipFile(package) as archive:
        for info in archive.infolist():
            parts = [p for p in info.filename.replace("\\", "/").split("/") if p not in ("", ".")]
            if not parts or ".." in parts:
                raise CheckError(f"unsafe path in {package.name}: {info.filename!r}")
            if parts[0] not in tops:
                tops.append(parts[0])
            target = dest.joinpath(*parts)
            mode = (info.external_attr >> 16) & 0xFFFF
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if stat.S_ISLNK(mode) and os.name != "nt":
                os.symlink(archive.read(info).decode("utf-8"), target)
                continue
            with archive.open(info) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
            if os.name != "nt" and mode & 0o777:
                os.chmod(target, mode & 0o777)
    return tops


def rezip(package: Path, out: Path, rename=None, extra: dict | None = None) -> Path:
    """Copy ``package`` to ``out`` entry by entry (modes, links, compression kept), renaming entries with
    ``rename(name)`` and adding ``extra`` ``{name: text}`` files."""
    with zipfile.ZipFile(package) as source, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as target:
        for info in source.infolist():
            name = rename(info.filename) if rename else info.filename
            copy = zipfile.ZipInfo(name, date_time=info.date_time)
            copy.external_attr, copy.create_system = info.external_attr, info.create_system
            copy.compress_type = info.compress_type
            if info.is_dir():
                target.writestr(copy, b"")
                continue
            with source.open(info) as stream, target.open(copy, "w", force_zip64=True) as sink:
                shutil.copyfileobj(stream, sink, 1 << 20)
        for name, text in (extra or {}).items():
            info = zipfile.ZipInfo(name, date_time=time.localtime()[:6])
            info.create_system, info.external_attr = 3, (stat.S_IFREG | 0o644) << 16
            target.writestr(info, text)
    return out


def leftovers(folder: Path) -> list:
    """Paths an update leaves only while it runs (see :data:`LEFTOVER_PATTERNS`), directly in ``folder``."""
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    return sorted(str(folder / n) for n in names if any(p.search(n) for p in LEFTOVER_PATTERNS))


def listing(folder: Path, depth: int = 2) -> str:
    lines = []
    for root, dirs, files in os.walk(folder):
        level = len(Path(root).relative_to(folder).parts)
        if level >= depth:
            dirs[:] = []
        for name in sorted(dirs) + sorted(files):
            path = Path(root) / name
            try:
                st = os.lstat(path)
                lines.append(f"{stat.filemode(st.st_mode)} {st.st_size:>12} {path.relative_to(folder)}")
            except OSError:
                continue
    return "\n".join(lines[:200])


def has_quarantine(path: Path) -> bool:
    result = subprocess.run(["xattr", "-p", QUARANTINE, str(path)], capture_output=True)
    return result.returncode == 0


# ---------------------------------------------------------------- feed


def release_json(tag_version: str, real: Path, base_url: str, decoy_names: list) -> dict:
    """One release in GitHub's API shape: the decoys first (unserved URLs), the real file last."""
    size = real.stat().st_size
    assets = [{"name": n, "size": size, "browser_download_url": f"{base_url}missing/{quote(n)}",
               "digest": "sha256:" + hashlib.sha256(n.encode()).hexdigest(), "content_type": "application/octet-stream"}
              for n in decoy_names]
    assets.append({"name": real.name, "size": size, "browser_download_url": f"{base_url}files/{quote(real.name)}",
                   "digest": "sha256:" + sha256(real), "content_type": "application/octet-stream"})
    now = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return {"tag_name": f"v{tag_version}", "name": f"Glossarion v{tag_version} (update test)", "draft": False,
            "prerelease": False, "published_at": now, "body": "Update end-to-end test release.",
            "html_url": f"https://github.com/Shirochi-stack/Glossarion/releases/tag/v{tag_version}",
            "assets": assets}


def write_feed(feed: Path, release: dict) -> None:
    (feed / "latest.json").write_text(json.dumps(release, indent=1), encoding="utf-8")
    (feed / "releases.json").write_text(json.dumps([release], indent=1), encoding="utf-8")


class FeedServer:
    """``http.server`` on 127.0.0.1 (a free port) serving ``folder``; remembers every requested path."""

    def __init__(self, folder: Path):
        self.requests: list = []
        owner = self

        class Handler(http.server.SimpleHTTPRequestHandler):
            def log_message(self, fmt, *args):
                owner.requests.append(self.path)

        handler = functools.partial(Handler, directory=str(folder))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        return False


# ---------------------------------------------------------------- preparing each kind


class Case:
    """What one run installs, serves and expects."""

    def __init__(self, kind: str, platform: str, package: Path, workdir: Path):
        self.kind, self.platform, self.package = kind, platform, package.resolve()
        self.workdir = workdir.resolve()
        self.installed = self.workdir / "installed"
        self.feed = self.workdir / "feed"
        self.marker = self.workdir / "marker.json"
        self.old_version = package_version(package.name)
        self.new_version = bump(self.old_version)
        self.variant = ""
        self.exe: Path | None = None          # what the driver starts
        self.app_root: Path | None = None     # what an update replaces (the folder / .app; PySide: the binary)
        self.old_binary: Path | None = None   # must be gone afterwards (PySide)
        self.new_binary: Path | None = None   # must be there afterwards (PySide)
        self.new_package: Path | None = None
        self.root_inode = None
        self.started: float | None = None     # when the installing app was started

    def prepare(self) -> None:
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        (self.feed / "files").mkdir(parents=True)
        self.installed.mkdir(parents=True)
        (self.prepare_pyside if self.kind == "pyside" else self.prepare_flet)()

    def prepare_pyside(self) -> None:
        if self.platform not in ("linux", "windows"):
            raise CheckError("the PySide updater replaces itself on Linux and Windows only (macOS opens the dmg)")
        self.variant = pyside_variant(self.platform, self.package.name)
        old_package, old_binary = pyside_names(self.platform, self.variant, self.old_version)
        new_package, new_binary = pyside_names(self.platform, self.variant, self.new_version)
        self.new_package = self.feed / "files" / new_package
        if self.platform == "linux":
            tops = unzip(self.package, self.installed)
            if tops != [old_binary]:
                raise CheckError(f"{self.package.name} holds {tops}, expected only {old_binary}")
            rezip(self.package, self.new_package, rename=lambda n: n.replace(old_binary, new_binary))
        else:
            shutil.copy2(self.package, self.installed / old_binary)
            shutil.copy2(self.package, self.new_package)
        self.exe = self.old_binary = self.installed / old_binary
        self.new_binary = self.installed / new_binary
        self.app_root = self.installed

    def prepare_flet(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import flet_mini  # the build's own names and helpers (locate, executable, logs, dmg)

        self.flet_mini = flet_mini
        new_name = flet_name(self.package.name, self.old_version, self.new_version)
        self.new_package = self.feed / "files" / new_name
        if self.platform == "macos":
            mount = self.workdir / "mount"
            mount.mkdir()
            subprocess.run(["hdiutil", "attach", "-nobrowse", "-readonly", "-noautoopen", "-mountpoint", str(mount),
                            str(self.package)], check=True, capture_output=True, timeout=300)
            try:
                apps = [p for p in mount.iterdir() if p.suffix == ".app"]
                if len(apps) != 1:
                    raise CheckError(f"{self.package.name} holds {[p.name for p in apps]}, expected one .app")
                self.app_root = self.installed / apps[0].name
                subprocess.run(["ditto", str(apps[0]), str(self.app_root)], check=True, timeout=600)
            finally:
                subprocess.run(["hdiutil", "detach", str(mount), "-force"], capture_output=True, timeout=120)
            # The new release: the same .app, quarantined like a browser download (the hand-off must clear it)
            stage = self.workdir / "new-app" / self.app_root.name
            stage.parent.mkdir()
            subprocess.run(["ditto", str(self.app_root), str(stage)], check=True, timeout=600)
            subprocess.run(["xattr", "-w", QUARANTINE, "0081;00000000;Safari;", str(stage)], check=True)
            flet_mini.make_dmg(stage, self.new_package)
            shutil.rmtree(stage.parent)
        else:
            tops = unzip(self.package, self.installed)
            if tops != [flet_mini.TOP_FOLDER]:
                raise CheckError(f"{self.package.name} holds {tops}, expected one folder {flet_mini.TOP_FOLDER}")
            self.app_root = self.installed / flet_mini.TOP_FOLDER
            rezip(self.package, self.new_package,
                  extra={f"{flet_mini.TOP_FOLDER}/{SENTINEL}": f"v{self.new_version}\n"})
        self.exe = flet_mini.executable(self.platform, self.app_root)
        self.root_inode = os.stat(self.app_root).st_ino

    def env(self, feed_url: str) -> dict:
        env = dict(os.environ)
        env.update({FEED_ENV: feed_url, VERSION_ENV: PRETEND_VERSION, SELFTEST_ENV: "1",
                    MARKER_ENV: str(self.marker)})
        env.pop("GLOSSARION_CI_SELFTEST", None)  # the launch-environment smoke self-test is another run
        return env

    def argv(self) -> list:
        return [str(self.exe)] + ([SELFTEST_FLAG] if self.kind == "pyside" else [])


# ---------------------------------------------------------------- run and check


def run(case: Case, first_timeout: float, relaunch_timeout: float) -> dict:
    case.prepare()
    output = case.workdir / "app_output.txt"
    started = case.started = time.time()
    with FeedServer(case.feed) as server:
        write_feed(case.feed, release_json(case.new_version, case.new_package, server.url,
                                           decoys(case.new_package.name, case.new_version, case.platform, case.kind)))
        print(f"feed {server.url}: v{case.new_version} {case.new_package.name} "
              f"({case.new_package.stat().st_size / 1048576:.1f} MiB); installed {case.exe}")
        with open(output, "wb") as stream:
            kwargs = {"start_new_session": True} if os.name != "nt" else {}
            process = subprocess.Popen(case.argv(), cwd=str(case.workdir), env=case.env(server.url),
                                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, **kwargs)
            try:
                code = process.wait(timeout=first_timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                raise CheckError(f"the installing app did not exit within {first_timeout:.0f} s")
        print(f"installing app (pid {process.pid}) exited with {code} after {time.time() - started:.0f} s")
        if code != 0:
            raise CheckError(f"the installing app exited with code {code}")
        marker = wait_for_marker(case, relaunch_timeout)
        settle(case, 60)
        requests = list(server.requests)
    return {"marker": marker, "requests": requests, "first_pid": process.pid, "started": started}


def wait_for_marker(case: Case, timeout: float) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            return json.loads(case.marker.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            time.sleep(1)
    raise CheckError(f"no marker from a restarted app within {timeout:.0f} s ({case.marker})")


def settle(case: Case, timeout: float) -> None:
    """Wait until the hand-off script has removed itself and the staging copies (it runs a moment longer)."""
    deadline = time.time() + timeout
    while time.time() < deadline and leftovers(case.installed) + leftovers(case.app_root):
        time.sleep(1)


def check(case: Case, result: dict) -> list:
    """The failed checks (empty: the update worked end to end)."""
    marker, failures = result["marker"], []
    tag = f"v{case.new_version}"
    if not marker.get("launched_by_updater"):
        failures.append("the restarted app did not find the update's relaunch record (launched_by_updater false)")
    if marker.get("pid") in (None, result["first_pid"]):
        failures.append(f"the marker comes from the installing process (pid {marker.get('pid')})")
    if marker.get("updated_from") != PRETEND_VERSION:
        failures.append(f"updated_from {marker.get('updated_from')!r}, expected {PRETEND_VERSION} "
                        f"({VERSION_ENV} not honoured)")
    if marker.get("tag") != tag or marker.get("asset") != case.new_package.name:
        failures.append(f"installed {marker.get('asset')!r} of {marker.get('tag')!r}, expected "
                        f"{case.new_package.name} of {tag}")
    if str(marker.get("version")) != case.old_version:
        note = f"the restarted app reports version {marker.get('version')!r}, the build is {case.old_version}"
        (failures.append(note) if case.kind == "pyside" else print("note: " + note))
    executable = os.path.realpath(str(marker.get("executable") or ""))
    expected_root = os.path.realpath(str(case.app_root))
    if not (executable == expected_root or executable.startswith(expected_root + os.sep)):
        failures.append(f"the restarted app runs {executable}, not from {expected_root}")
    wanted = f"/files/{case.new_package.name}"
    served = [p for p in result["requests"] if unquote(p.split("?")[0]) == wanted]
    if not served:
        failures.append(f"the app never downloaded {case.new_package.name} (requests: {result['requests']})")
    wrong = [p for p in result["requests"] if p.startswith("/missing/")]
    if wrong:
        failures.append(f"the app requested decoy files: {wrong}")
    if case.kind == "pyside":
        failures += check_pyside(case, marker)
    else:
        failures += check_flet(case)
    left = leftovers(case.installed) + (leftovers(case.app_root) if case.app_root != case.installed else [])
    if left:
        failures.append(f"left behind after the update: {left}")
    return failures


def check_pyside(case: Case, marker: dict) -> list:
    failures = []
    if not case.new_binary.is_file():
        failures.append(f"the new binary {case.new_binary.name} is not installed")
    elif case.platform == "linux" and not os.stat(case.new_binary).st_mode & stat.S_IXUSR:
        failures.append(f"{case.new_binary.name} lost its executable bit")
    elif sha256(case.new_binary) != sha256_of_member(case):
        failures.append(f"{case.new_binary.name} differs from the release file's binary")
    if case.platform == "linux" and (case.installed / case.new_package.name).exists():
        failures.append(f"the downloaded {case.new_package.name} is left beside the binary")
    if case.old_binary != case.new_binary and case.old_binary.exists():
        failures.append(f"the old binary {case.old_binary.name} is still there")
    if os.path.realpath(str(marker.get("executable") or "")) != os.path.realpath(str(case.new_binary)):
        failures.append(f"the restarted app is {marker.get('executable')}, expected {case.new_binary}")
    if marker.get("variant") not in (None, case.variant):
        failures.append(f"the restarted app is variant {marker.get('variant')}, expected {case.variant}")
    return failures


def sha256_of_member(case: Case) -> str:
    if case.platform != "linux":
        return sha256(case.new_package)
    digest = hashlib.sha256()
    with zipfile.ZipFile(case.new_package) as archive, archive.open(case.new_binary.name) as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_flet(case: Case) -> list:
    failures = []
    if not case.app_root.exists():
        return [f"the app {case.app_root} is gone"]
    if case.platform == "macos":
        if os.stat(case.app_root).st_ino == case.root_inode:
            failures.append("Glossarion.app was not replaced (same bundle as before)")
        if has_quarantine(case.app_root):
            failures.append("the installed Glossarion.app still carries the quarantine attribute")
        old = Path(str(case.app_root) + ".old")
        if old.exists():
            failures.append(f"{old} is left")
    else:
        if not (case.app_root / SENTINEL).is_file():
            failures.append(f"the new app's {SENTINEL} is not in {case.app_root} (the folder was not swapped)")
        try:
            case.flet_mini.executable(case.platform, case.app_root)
        except Exception as exc:  # flet_mini.CheckError
            failures.append(f"the installed app has no executable: {exc}")
        if case.platform == "linux":
            exe = case.flet_mini.executable(case.platform, case.app_root)
            if not os.stat(exe).st_mode & stat.S_IXUSR:
                failures.append(f"{exe.name} lost its executable bit")
    for sibling in (Path(str(case.app_root) + ".old"), case.app_root.parent / ".glossarion-update"):
        if sibling.exists():
            failures.append(f"{sibling} is left")
    return failures


def report_failure(case: Case, result: dict | None, message: str) -> None:
    print(f"::error title=Update end-to-end ({case.kind} {case.platform})::{message}")
    first = Path(str(case.marker) + ".first.json")
    handoff = Path(str(case.marker) + ".handoff.log")  # Flet Mini's hand-off script (the self-test puts it here)
    for label, path in (("installing app steps", first), ("hand-off script log", handoff), ("marker", case.marker),
                        ("app output (last 6000 characters)", case.workdir / "app_output.txt")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = "(none)"
        print(f"--- {label}: {path}\n{text[-6000:]}")
    if case.kind == "flet" and hasattr(case, "flet_mini") and case.started is not None:
        fm = case.flet_mini  # the installing and the restarted app's logs (also when no marker came)
        for log in fm.recent_logs(fm.log_dirs(case.platform), case.started):
            print(f"--- {log}\n{fm._read(log)[-6000:]}")
    print(f"--- installed folder {case.installed}\n{listing(case.installed)}")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("pyside", "flet"))
    parser.add_argument("--platform", choices=PLATFORMS, required=True)
    parser.add_argument("--package", type=Path, required=True, help="the release file the build made")
    parser.add_argument("--workdir", type=Path, default=Path("update-e2e"))
    parser.add_argument("--first-timeout", type=float, default=900,
                        help="seconds for the installing app to download, verify, start the hand-off and exit")
    parser.add_argument("--relaunch-timeout", type=float, default=600,
                        help="seconds for the restarted app to write its marker")
    parser.add_argument("--keep", action="store_true", help="keep the installed app and the feed after a pass")
    args = parser.parse_args(argv)
    if not args.package.is_file():
        print(f"::error title=Update end-to-end::no release file {args.package}")
        return 2
    case = Case(args.kind, args.platform, args.package, args.workdir)
    result = None
    try:
        result = run(case, args.first_timeout, args.relaunch_timeout)
        failures = check(case, result)
    except (CheckError, OSError, subprocess.CalledProcessError) as exc:
        report_failure(case, result, str(exc))
        return 1
    if failures:
        report_failure(case, result, "; ".join(failures))
        return 1
    marker = result["marker"]
    print(f"OK: {case.kind} {case.platform} updated itself from {PRETEND_VERSION} to v{case.new_version} "
          f"({case.new_package.name}): pid {result['first_pid']} -> {marker.get('pid')} launched by the updater, "
          f"running {marker.get('executable')}; the new files are installed and nothing is left behind")
    if not args.keep:  # the records (*.json, app_output.txt) stay; the copies of the build go
        for folder in (case.installed, case.feed):
            shutil.rmtree(folder, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
