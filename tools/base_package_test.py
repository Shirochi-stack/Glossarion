"""The runtime packages test of a built Glossarion folder build (translatoronefileoff.spec, the PySide6 base), and the
base pins of a site folder.

    python tools/base_package_test.py run --app src/dist/Glossarion_v9.15.35 --manifest M.json \\
        --packages manga pytorch huggingface qa_truncation argos --records records/
    python tools/base_package_test.py pins src/mobile/build/site-packages --out base.txt

``run`` drives the frozen exe through its ``--package-*`` flags (runtime_packages.handle_package_flags; a windowed
build has no stdout, so every step writes its JSON to ``--package-out``):

1. ``--package-list``: the app is there and none of the tested packages is built in (the base bundles none of them).
2. ``--package-install``: downloads the packages from the manifest into the app's own packages folder.
3. ``--package-list``: each tested package is now installed.
4. ``--package-selftest``: each one imports and runs its smoke test inside the frozen app.

Exit 0 when every step passed. ``pins`` writes ``name==version`` of every distribution in a site-packages folder
(the Flet Mini build's), the ``--base`` file of build_packages_manifest.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence


def find_exe(app: str) -> Path:
    """The Glossarion exe of a folder build (or ``app`` itself when it is the exe)."""
    path = Path(app)
    if path.is_file():
        return path
    found = sorted(p for p in path.glob("*.exe") if "glossarion" in p.name.lower())
    if len(found) != 1:
        raise SystemExit(f"expected one Glossarion exe in {path}, found {[p.name for p in found]}")
    return found[0]


def run_step(exe: Path, flag_args: Sequence[str], out: Path, timeout: float) -> dict:
    """Run the exe with ``flag_args --package-out out``; return ``{"code", "data", "seconds"}``."""
    if out.exists():
        out.unlink()
    command = [str(exe)] + list(flag_args) + ["--package-out", str(out)]
    print("$ " + " ".join(command), flush=True)
    started = time.monotonic()
    try:
        completed = subprocess.run(command, cwd=str(exe.parent), timeout=timeout, capture_output=True, text=True,
                                   errors="replace")
        code = completed.returncode
        for stream in (completed.stdout, completed.stderr):
            if stream and stream.strip():
                print(stream.strip()[-4000:], flush=True)
    except subprocess.TimeoutExpired:
        code = "timeout"
    seconds = round(time.monotonic() - started, 1)
    data = None
    if out.is_file():
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
        except ValueError:
            data = None
    print(f"  exit {code} after {seconds} s", flush=True)
    return {"code": code, "data": data, "seconds": seconds}


def states(listing: Optional[dict]) -> dict:
    return {p.get("id"): p.get("state") for p in (listing or {}).get("packages") or []}


def check_run(exe: Path, packages: List[str], manifest: Optional[str], records: Path, timeout: float) -> List[str]:
    """The four steps; returns the failures (empty = passed)."""
    records.mkdir(parents=True, exist_ok=True)
    failures: List[str] = []
    extra = ["--package-manifest", manifest] if manifest else []

    before = run_step(exe, ["--package-list"], records / "list_before.json", 600)
    found = states(before["data"])
    if before["code"] != 0 or found.get("app") != "built_in":
        failures.append(f"--package-list failed before the install (exit {before['code']})")
    for package_id in packages:
        if found.get(package_id) == "built_in":
            failures.append(f"{package_id} is built into the base build; it must come from the packages folder")
        elif found.get(package_id) not in ("missing", "installed"):
            failures.append(f"{package_id}: unexpected state {found.get(package_id)!r} before the install")
    if failures:
        return failures

    install = run_step(exe, ["--package-install"] + packages + extra, records / "install.json", timeout)
    installed = set((install["data"] or {}).get("installed") or [])
    if install["code"] != 0:
        failures.append(f"--package-install failed (exit {install['code']}): {(install['data'] or {}).get('error')}")
    missing = [p for p in packages if p not in installed and found.get(p) != "installed"]
    if missing and not failures:
        failures.append(f"--package-install did not install {missing}")

    after = run_step(exe, ["--package-list"], records / "list_after.json", 600)
    found = states(after["data"])
    for package_id in packages:
        if found.get(package_id) != "installed":
            failures.append(f"{package_id}: {found.get(package_id)!r} after the install, not 'installed'")

    selftest = run_step(exe, ["--package-selftest"] + packages, records / "selftest.json", 1800)
    results = (selftest["data"] or {}).get("packages") or {}
    for package_id in packages:
        result = results.get(package_id) or {}
        status = "ok" if result.get("ok") else "FAILED"
        print(f"  self-test {package_id}: {status} - {result.get('detail', 'no result')}", flush=True)
        if not result.get("ok"):
            failures.append(f"self-test {package_id}: {result.get('detail', 'no result')}")
    if selftest["code"] != 0 and not failures:
        failures.append(f"--package-selftest exited {selftest['code']}")
    return failures


def site_pins(folder: str) -> List[str]:
    """``name==version`` of every distribution in a site-packages folder, sorted by name."""
    from importlib import metadata
    pins = {}
    for dist in metadata.distributions(path=[folder]):
        name = re.sub(r"[-_.]+", "-", str(dist.metadata["Name"] or "")).lower()
        if name and name not in pins:
            pins[name] = str(dist.version)
    return [f"{name}=={version}" for name, version in sorted(pins.items())]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="install and self-test packages in a built Base app")
    run.add_argument("--app", required=True, help="the built app folder (or its exe)")
    run.add_argument("--packages", nargs="+", required=True, metavar="ID")
    run.add_argument("--manifest", help="the package manifest (default: the one beside the app)")
    run.add_argument("--records", default="package-test-records", help="folder for the JSON of each step")
    run.add_argument("--timeout-min", type=float, default=60, help="install time limit in minutes")
    pins = sub.add_parser("pins", help="name==version lines of a site-packages folder")
    pins.add_argument("folder")
    pins.add_argument("--out", help="file (default: stdout)")
    args = parser.parse_args(argv)
    if args.command == "pins":
        if not os.path.isdir(args.folder):
            raise SystemExit(f"no folder {args.folder}")
        lines = site_pins(args.folder)
        if not lines:
            raise SystemExit(f"no distributions in {args.folder}")
        text = "".join(line + "\n" for line in lines)
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"{len(lines)} pins -> {args.out}")
        else:
            sys.stdout.write(text)
        return 0
    manifest = os.path.abspath(args.manifest) if args.manifest else None
    # absolute: each step runs the exe in the app's own folder
    failures = check_run(find_exe(args.app), list(args.packages), manifest, Path(args.records).resolve(),
                         args.timeout_min * 60)
    if failures:
        print("\nRuntime packages test FAILED:", flush=True)
        for failure in failures:
            print("  - " + failure, flush=True)
        return 1
    print(f"\nRuntime packages test passed: {', '.join(args.packages)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
