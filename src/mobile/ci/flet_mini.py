#!/usr/bin/env python3
"""Flet Mini (Glossarion Mobile for Windows / macOS / Linux) in CI: find the built app, smoke-run it, package it.

Stdlib only, Python 3.11+. Used by ``.github/actions/flet-mini-build`` (``build-flet-mini.yml``):

    locate   --platform P [--build-dir DIR]          the built app after ``flet build P``: the folder holding the
                                                      executable (Windows, Linux) or the ``.app`` (macOS)
    smoke    --platform P --app APP [--seconds N]    start the app, wait for the "UI ready" log line (fail on any
                                                      "Traceback" in its output or logs, or when it never comes)
    package  --platform P --app APP --version V --out DIR
                                                      the release file (asset_name): a zip with one top folder
                                                      (Windows, Linux; symlinks and modes kept) or a dmg (macOS)

The release names are what the in-app updater picks (``services/updates.py`` ``_FLET_MINI``):
``X_Glossarion_Flet_Mini_v<ver>_Windows_x64.zip``, ``X_Glossarion_Flet_Mini_v<ver>_MAC.dmg`` and
``X_Glossarion_Flet_Mini_v<ver>_Linux.zip``; the PySide updater never offers them (``update_core``).

Exit codes: 0 ok, 1 check failure, 2 usage error.
"""
from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

PLATFORMS = ("windows", "macos", "linux")
#: The release file per platform (``{version}`` filled in)
ASSET_NAMES = {"windows": "X_Glossarion_Flet_Mini_v{version}_Windows_x64.zip",
               "macos": "X_Glossarion_Flet_Mini_v{version}_MAC.dmg",
               "linux": "X_Glossarion_Flet_Mini_v{version}_Linux.zip"}
#: The workflow artifact per platform
ARTIFACT_NAMES = {"windows": "X_Glossarion-Flet-Mini-Windows", "macos": "X_Glossarion-Flet-Mini-MAC",
                  "linux": "X_Glossarion-Flet-Mini-Linux"}
#: The zip's one top folder (Windows, Linux) and the dmg's volume name
TOP_FOLDER = "Glossarion_Flet_Mini"
VOLUME_NAME = "Glossarion Mobile"
READY = "UI ready"
FAILURE = "Traceback"
#: Log files of the built app (runtime_bootstrap: <data>/logs/run.log, crash.log; Flet's <cache>/console.log)
LOG_NAMES = ("run.log", "crash.log", "console.log")


class CheckError(Exception):
    pass


def asset_name(platform: str, version: str) -> str:
    if platform not in ASSET_NAMES:
        raise CheckError(f"unknown platform {platform!r}")
    if not version or any(c in version for c in "/\\ "):
        raise CheckError(f"bad version {version!r}")
    return ASSET_NAMES[platform].format(version=version)


def _is_glossarion_exe(path: Path, platform: str) -> bool:
    name = path.name.lower()
    if "glossarion" not in name or not path.is_file():
        return False
    if platform == "windows":
        return name.endswith(".exe")
    return "." not in name or name.endswith((".bin", ".x86_64"))


def locate(platform: str, build_dir: Path) -> Path:
    """The built app under ``build_dir`` (src/mobile/build): ``build/<platform>`` first, then anywhere below."""
    roots = [build_dir / platform, build_dir]
    if platform == "macos":
        for root in roots:
            apps = sorted(p for p in root.rglob("*.app") if p.is_dir() and (p / "Contents" / "MacOS").is_dir()
                          and "flutter" not in p.relative_to(build_dir).parts[:1])
            apps = [a for a in apps if not any(parent.suffix == ".app" for parent in a.parents)]
            if apps:
                if len({a.name for a in apps}) != 1:
                    raise CheckError(f"several apps: {[str(a) for a in apps]}")
                return apps[0]
        raise CheckError(f"no .app under {build_dir}")
    for root in roots:
        if not root.is_dir():
            continue
        exes = sorted(p for p in root.rglob("*") if _is_glossarion_exe(p, platform)
                      and not {"flutter", "site-packages"} & set(p.relative_to(build_dir).parts))
        if exes:
            depth = min(len(e.parts) for e in exes)  # the bundle's own executable, not a file deeper inside it
            folders = {e.parent for e in exes if len(e.parts) == depth}
            if len(folders) != 1:
                raise CheckError(f"several app folders: {sorted(map(str, folders))}")
            return folders.pop()
    raise CheckError(f"no Glossarion executable under {build_dir}")


def executable(platform: str, app: Path) -> Path:
    if platform == "macos":
        binaries = [p for p in (app / "Contents" / "MacOS").iterdir() if p.is_file()]
        if len(binaries) != 1:
            raise CheckError(f"{app}: expected one binary in Contents/MacOS, found {[p.name for p in binaries]}")
        return binaries[0]
    exes = sorted(p for p in app.iterdir() if _is_glossarion_exe(p, platform))
    if len(exes) != 1:
        raise CheckError(f"{app}: expected one Glossarion executable, found {[p.name for p in exes]}")
    return exes[0]


def log_dirs(platform: str, home: Path | None = None, env: dict | None = None) -> list:
    """Where a built app's per-user data, cache and temp folders live (searched for the app's logs)."""
    env = os.environ if env is None else env
    home = home or Path.home()
    if platform == "windows":
        dirs = [env.get("APPDATA"), env.get("LOCALAPPDATA"), env.get("TEMP")]
    elif platform == "macos":
        dirs = [home / "Library" / "Application Support", home / "Library" / "Caches",
                home / "Library" / "Containers", env.get("TMPDIR")]
    else:
        dirs = [env.get("XDG_DATA_HOME") or home / ".local" / "share", env.get("XDG_CACHE_HOME") or home / ".cache",
                home / ".config", env.get("TMPDIR") or "/tmp"]
    return [Path(d) for d in dirs if d]


def recent_logs(dirs: list, since: float) -> list:
    """The app's log files (a path part names Glossarion) written since ``since``."""
    found = []
    for base in dirs:
        for folder in _app_folders(base):
            for name in LOG_NAMES:
                for path in folder.rglob(name):
                    try:
                        if path.stat().st_mtime >= since - 2:
                            found.append(path)
                    except OSError:
                        continue
    return sorted(set(found))


def _app_folders(base: Path, depth: int = 3) -> list:
    """Folders up to ``depth`` levels below ``base`` whose name carries "glossarion" (the app's data / cache
    folders), without walking the rest (a runner's ~/.cache holds whole package caches)."""
    found, level = [], [base]
    for _ in range(depth):
        nxt = []
        for folder in level:
            try:
                entries = [e for e in folder.iterdir() if e.is_dir() and not e.is_symlink()]
            except OSError:
                continue
            for entry in entries:
                (found if "glossarion" in entry.name.lower() else nxt).append(entry)
        level = nxt
    return found


def scan(texts: dict) -> tuple:
    """``(ready, failures)`` for ``{source: text}``: ready when any source has "UI ready"; every source that
    carries a Traceback is a failure."""
    ready = any(READY in text for text in texts.values())
    failures = [source for source, text in texts.items() if FAILURE in text]
    return ready, failures


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(process.pid, 15)
        except OSError:
            process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()


def smoke(platform: str, app: Path, seconds: float, out_dir: Path) -> None:
    exe = executable(platform, app)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "app_output.txt"
    started = time.time()
    with open(output, "wb") as stream:
        kwargs = {"start_new_session": True} if sys.platform != "win32" else {}
        process = subprocess.Popen([str(exe)], cwd=str(exe.parent), stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, **kwargs)
        texts: dict = {}
        ready = False
        try:
            deadline = started + seconds
            while time.time() < deadline:
                time.sleep(2)
                texts = {"app output": _read(output)}
                texts.update({str(p): _read(p) for p in recent_logs(log_dirs(platform), started)})
                ready, failures = scan(texts)
                if failures or process.poll() is not None:
                    break
                if ready:
                    time.sleep(8)  # a few more seconds: startup work after the first frame must not fail either
                    break
        finally:
            _stop(process)
    texts = {"app output": _read(output)}
    logs = recent_logs(log_dirs(platform), started)
    texts.update({str(p): _read(p) for p in logs})
    for path in logs:
        shutil.copy2(path, out_dir / f"{path.parent.name}_{path.name}")
    ready, failures = scan(texts)
    print(f"app: {exe}; logs: {[str(p) for p in logs] or 'none found'}; exit code: {process.returncode}")
    if failures:
        raise CheckError("Traceback in " + ", ".join(failures) + f" (copies in {out_dir})")
    if not ready:
        raise CheckError(f"no '{READY}' line within {seconds:.0f} s (output and logs in {out_dir})")
    print(f"OK '{READY}' after start, no Traceback")


def zip_dir(folder: Path, out: Path, top: str) -> Path:
    """Zip ``folder``'s content under ``top/``, keeping Unix modes and symlinks (as links, never followed)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for root, dirs, files in os.walk(folder, followlinks=False):
            root_path = Path(root)
            for name in sorted(dirs) + sorted(files):
                path = root_path / name
                arcname = f"{top}/{path.relative_to(folder).as_posix()}"
                st = os.lstat(path)
                if stat.S_ISLNK(st.st_mode):
                    info = zipfile.ZipInfo(arcname)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    archive.writestr(info, os.readlink(path))
                elif stat.S_ISDIR(st.st_mode):
                    if name in dirs and path.is_symlink():
                        continue
                    info = zipfile.ZipInfo(arcname + "/")
                    info.create_system = 3
                    info.external_attr = ((stat.S_IFDIR | (st.st_mode & 0o777 or 0o755)) << 16) | 0x10
                    archive.writestr(info, b"")
                else:
                    archive.write(path, arcname)
            dirs[:] = [d for d in dirs if not (root_path / d).is_symlink()]
    return out


def make_dmg(app: Path, out: Path) -> Path:
    """A compressed dmg holding the ``.app`` and an Applications link (``hdiutil``, macOS only)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "dmg"
        stage.mkdir()
        subprocess.run(["ditto", str(app), str(stage / app.name)], check=True)
        os.symlink("/Applications", stage / "Applications")
        if out.exists():
            out.unlink()
        subprocess.run(["hdiutil", "create", "-volname", VOLUME_NAME, "-srcfolder", str(stage), "-ov",
                        "-format", "UDZO", str(out)], check=True)
    return out


def package(platform: str, app: Path, version: str, out_dir: Path) -> Path:
    out = out_dir / asset_name(platform, version)
    if platform == "macos":
        return make_dmg(app, out)
    return zip_dir(app, out, TOP_FOLDER)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("locate")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p.add_argument("--build-dir", type=Path, default=Path(__file__).resolve().parents[1] / "build")
    p = sub.add_parser("smoke")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p.add_argument("--app", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=40)
    p.add_argument("--out", type=Path, default=Path("flet-mini-smoke"))
    p = sub.add_parser("package")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p.add_argument("--app", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "locate":
            print(locate(args.platform, args.build_dir))
        elif args.command == "smoke":
            smoke(args.platform, args.app, args.seconds, args.out)
        else:
            print(package(args.platform, args.app, args.version, args.out))
    except (CheckError, subprocess.CalledProcessError, OSError) as exc:
        print(f"::error title=Flet Mini ({getattr(args, 'platform', '')})::{exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
