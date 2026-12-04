#!/usr/bin/env python3
"""Set up src/mobile/.venv for running Flet Mini from source (launch_Flet_Mini.bat / launch_Flet_Mini.sh).

Flet Mini is the Flet app in src/mobile run as a desktop window: an optional, minimalist alternative to the
main PySide6 GUI (translator_gui.py). The launchers create the virtual environment and run this script with
its Python; this script then:

1. installs ``[project].dependencies`` from src/mobile/pyproject.toml (the same pins the phones use), with
   ``flet[all]`` for the desktop window and the in-repo native extension as an editable install. It runs
   again only when pyproject.toml or this script changes (a stamp in the venv), so later launches start
   at once;
2. generates the build-time assets (``tools/prepare_assets.py``: tiktoken files and the self-test EPUB)
   when they are missing.

Usage: ``<venv python> tools/flet_mini_setup.py [--force]`` from anywhere. Exit code 0 when ready.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

MOBILE = Path(__file__).resolve().parents[1]
PYPROJECT = MOBILE / "pyproject.toml"
EXTENSION = MOBILE / "extensions" / "flet_glossarion_native"
STAMP = Path(sys.prefix) / "flet_mini_setup.stamp"
# Installed from its folder instead of PyPI
IN_REPO = {"flet-glossarion-native"}


def _name(requirement: str) -> str:
    for sep in "=<>!~;[ ":
        requirement = requirement.split(sep, 1)[0]
    return requirement.strip().lower()


def requirements() -> list[str]:
    import tomllib

    data = tomllib.loads(PYPROJECT.read_text("utf-8"))
    flet_pin = next(r for r in data["project"]["dependencies"] if _name(r) == "flet")
    version = flet_pin.split("==", 1)[1] if "==" in flet_pin else ""
    reqs = [r for r in data["project"]["dependencies"] if _name(r) not in IN_REPO]
    reqs.append(f"flet[all]=={version}" if version else "flet[all]")
    return reqs


def fingerprint() -> str:
    digest = hashlib.sha256(PYPROJECT.read_bytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


def install(force: bool = False) -> None:
    wanted = fingerprint()
    if not force and STAMP.is_file() and STAMP.read_text("utf-8").strip() == wanted:
        return
    print("Flet Mini: installing packages (first launch or updated dependencies; this takes a few minutes)...")
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.check_call(pip + ["--upgrade", "pip"])
    subprocess.check_call(pip + requirements())
    subprocess.check_call(pip + ["-e", str(EXTENSION)])
    STAMP.write_text(wanted, "utf-8")


def prepare_assets() -> None:
    assets = MOBILE / "app" / "assets"
    if (assets / "tiktoken" / "MANIFEST.toml").is_file() and (assets / "selftest" / "MANIFEST.toml").is_file():
        return
    print("Flet Mini: generating the app's assets (tiktoken files, self-test book)...")
    result = subprocess.call([sys.executable, str(MOBILE / "tools" / "prepare_assets.py")], cwd=str(MOBILE))
    if result:
        # The app still starts; tiktoken downloads its files on first use instead
        print("Flet Mini: asset generation failed; continuing without them.", file=sys.stderr)


def main(argv: list[str]) -> int:
    if sys.version_info < (3, 12):
        print(f"Flet Mini needs Python 3.12 or newer (this is {sys.version.split()[0]}).", file=sys.stderr)
        return 1
    if sys.prefix == sys.base_prefix and not os.environ.get("FLET_MINI_ALLOW_SYSTEM_PYTHON"):
        print("Run this with the Python of src/mobile/.venv (the launchers do).", file=sys.stderr)
        return 1
    try:
        install(force="--force" in argv)
    except subprocess.CalledProcessError as exc:
        print(f"Flet Mini: package install failed ({exc}).", file=sys.stderr)
        return 1
    prepare_assets()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
