#!/usr/bin/env python3
"""Flet Mini (Glossarion Mobile for Windows / macOS / Linux) in CI: find the built app, smoke-run it, package it.

Stdlib only, Python 3.11+. Used by ``.github/actions/flet-mini-build`` (``build-flet-mini.yml``):

    locate   --platform P [--build-dir DIR]          the built app after ``flet build P``: the folder holding the
                                                      executable (Windows, Linux) or the ``.app`` (macOS)
    smoke    --platform P --app APP [--seconds N]    start the app with the launch-environment self-test
                                                      (GLOSSARION_CI_SELFTEST=smoke, strict) and wait for "UI ready",
                                                      GLOSSARION_BACKEND_READY and GLOSSARION_SELFTEST PASS
                                                      {"suite":"smoke"; fail on a Traceback, "Fatal Python error",
                                                      a FAIL marker, an app that exits early, or a timeout
    package  --platform P --app APP --version V [--build-number B] --out DIR
                                                      the release file (asset_name): a zip with one top folder
                                                      (Windows, Linux; symlinks and modes kept) or a dmg (macOS);
                                                      B's last two digits are the rebuild counter (version_info)

The release names are what the in-app updater picks (``services/updates.py`` ``_FLET_MINI``):
``X_Glossarion_Flet_Mini_v<ver>_Windows_x64.zip``, ``X_Glossarion_Flet_Mini_v<ver>_MAC.dmg`` and
``X_Glossarion_Flet_Mini_v<ver>_Linux.zip``; the PySide updater never offers them (``update_core``).
A same-version rebuild N (1-99, build-flet-mini.yml's ``rebuild`` input, as build-mobile.yml's) inserts
``_hotfixN`` after the version: ``X_Glossarion_Flet_Mini_v<ver>_hotfixN_<platform>``, the owner's hotfix
convention for the mobile files, which the updater ranks above the release's own file.

Exit codes: 0 ok, 1 check failure, 2 usage error.
"""
from __future__ import annotations

import argparse
import os
import re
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
#: What a smoke run must see, in order (label, pattern): the first frame, the warm backend import (whole
#: marker: never GLOSSARION_BACKEND_FAIL), the strict self-test smoke suite (packages, engine libraries,
#: Library / Reader, glossary + QA, scan interpreters, encryption keys: diagnostics/selftest.py)
REQUIRED = (("UI ready", re.compile(re.escape(READY))),
            ("GLOSSARION_BACKEND_READY", re.compile(r"(?<![A-Z_])GLOSSARION_BACKEND_READY(?![A-Z_])")),
            ("self-test PASS", re.compile(r'GLOSSARION_SELFTEST PASS \{"suite":"smoke"')))
#: Any of these anywhere fails the run (faulthandler writes "Fatal Python error" without a Traceback)
FAILURES = ("Traceback", "Fatal Python error", "GLOSSARION_SELFTEST FAIL", "GLOSSARION_BACKEND_FAIL")
FAILURE = FAILURES[0]
#: The launch environment of a smoke run (app.py ``_run_launch_env_selftest``; selftest.py strict switch)
SMOKE_ENV = {"GLOSSARION_CI_SELFTEST": "smoke", "GLOSSARION_SELFTEST_STRICT": "1"}
#: After the self-test passed: the app must still be running this many seconds later
GRACE_SECONDS = 8
#: Log files of the built app (runtime_bootstrap: <data>/logs/run.log, crash.log; Flet's <cache>/console.log)
LOG_NAMES = ("run.log", "crash.log", "console.log")


class CheckError(Exception):
    pass


def rebuild_of(build_number: int | str | None) -> int:
    """The rebuild counter of a build number (``tools/version_info.py``: its last two digits), 0 for None."""
    if build_number in (None, ""):
        return 0
    text = str(build_number).strip()
    if not text.isdigit():
        raise CheckError(f"bad build number {build_number!r}")
    return int(text) % 100


def asset_name(platform: str, version: str, rebuild: int = 0) -> str:
    """The release file name; a rebuild N > 0 (a hotfix of the same version) adds ``_hotfixN``."""
    if platform not in ASSET_NAMES:
        raise CheckError(f"unknown platform {platform!r}")
    if not version or any(c in version for c in "/\\ "):
        raise CheckError(f"bad version {version!r}")
    if not 0 <= rebuild <= 99:
        raise CheckError(f"rebuild counter {rebuild} must be within 0..99")
    return ASSET_NAMES[platform].format(version=f"{version}_hotfix{rebuild}" if rebuild else version)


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
    """``(missing, failures)`` for ``{source: text}``: the labels of :data:`REQUIRED` no source shows yet, and
    ``"<source>: <marker>"`` for every :data:`FAILURES` marker found."""
    missing = [label for label, pattern in REQUIRED if not any(pattern.search(text) for text in texts.values())]
    failures = [f"{source}: {marker}" for source, text in texts.items() for marker in FAILURES if marker in text]
    return missing, failures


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


def smoke(platform: str, app: Path, seconds: float, out_dir: Path, grace: float = GRACE_SECONDS) -> None:
    exe = executable(platform, app).resolve()  # absolute: it is started with cwd=its own folder (POSIX)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "app_output.txt"
    started = time.time()
    exited_early = None
    with open(output, "wb") as stream:
        kwargs = {"start_new_session": True} if sys.platform != "win32" else {}
        env = dict(os.environ, **SMOKE_ENV)
        process = subprocess.Popen([str(exe)], cwd=str(exe.parent), stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, env=env, **kwargs)
        try:
            deadline = started + seconds
            while time.time() < deadline:
                time.sleep(2)
                texts = {"app output": _read(output)}
                texts.update({str(p): _read(p) for p in recent_logs(log_dirs(platform), started)})
                missing, failures = scan(texts)
                if failures:
                    break
                if process.poll() is not None:
                    exited_early = process.returncode
                    break
                if not missing:
                    time.sleep(grace)  # startup work after the self-test must not crash the app either
                    if process.poll() is not None:
                        exited_early = process.returncode
                    break
        finally:
            _stop(process)
    texts = {"app output": _read(output)}
    logs = recent_logs(log_dirs(platform), started)
    texts.update({str(p): _read(p) for p in logs})
    for path in logs:
        shutil.copy2(path, out_dir / f"{path.parent.name}_{path.name}")
    missing, failures = scan(texts)
    print(f"app: {exe}; logs: {[str(p) for p in logs] or 'none found'}; exit code: {process.returncode}")
    verdict(missing, failures, exited_early, seconds, out_dir)
    print("OK: UI ready, GLOSSARION_BACKEND_READY, self-test smoke PASS; still running after it; no Traceback")


def verdict(missing: list, failures: list, exited_early: object, seconds: float, out_dir: Path) -> None:
    """Raise :class:`CheckError` unless the run saw every :data:`REQUIRED` stage, no failure marker, and the
    app was still running when the smoke run stopped it (``exited_early``: its exit code, else None)."""
    if failures:
        raise CheckError("failure markers: " + ", ".join(failures) + f" (copies in {out_dir})")
    if exited_early is not None:
        raise CheckError(f"the app exited by itself (code {exited_early}); "
                         + (f"never reached {', '.join(missing)}" if missing else "after the self-test passed")
                         + f" (output and logs in {out_dir})")
    if missing:
        raise CheckError(f"no {', '.join(missing)} within {seconds:.0f} s (output and logs in {out_dir})")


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
        # The tools' messages go to stderr: `package` prints only the file's path on stdout (the action writes it
        # to $GITHUB_OUTPUT, and hdiutil's "created: ..." line there broke the step)
        subprocess.run(["ditto", str(app), str(stage / app.name)], check=True, stdout=sys.stderr)
        os.symlink("/Applications", stage / "Applications")
        if out.exists():
            out.unlink()
        subprocess.run(["hdiutil", "create", "-volname", VOLUME_NAME, "-srcfolder", str(stage), "-ov",
                        "-format", "UDZO", str(out)], check=True, stdout=sys.stderr)
    return out


def package(platform: str, app: Path, version: str, out_dir: Path, rebuild: int = 0) -> Path:
    out = out_dir / asset_name(platform, version, rebuild)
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
    p.add_argument("--seconds", type=float, default=300)
    p.add_argument("--out", type=Path, default=Path("flet-mini-smoke"))
    p = sub.add_parser("package")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p.add_argument("--app", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--build-number", default="", help="the build number; its last two digits name a _hotfixN file")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "locate":
            print(locate(args.platform, args.build_dir))
        elif args.command == "smoke":
            smoke(args.platform, args.app, args.seconds, args.out)
        else:
            print(package(args.platform, args.app, args.version, args.out, rebuild_of(args.build_number)))
    except (CheckError, subprocess.CalledProcessError, OSError) as exc:
        print(f"::error title=Flet Mini ({getattr(args, 'platform', '')})::{exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
