#!/usr/bin/env python3
"""Flet Mini (the desktop builds of the app): the engine wheels and the bundle check.

Stdlib only, Python 3.11+. Used by ``.github/workflows/mobile-wheels.yml`` (platform windows / macos /
linux), ``.github/actions/mobile-wheelhouse`` and ``.github/workflows/build-flet-mini.yml``.

Desktop pip installs natively (serious_python passes no ``--platform``), so PyPI's desktop wheels cover
every pin except llama-cpp-python (an sdist only). This script builds that one from the SAME sdist (url and
sha256 from ``wheelhouse.toml``) with the SAME ``recipes/llama-cpp-python/patches/mobile.patch`` as the
phones, so the app's engine code (CPU / GPU registration helpers, DRY sampler) is the same:

    sdist         download + sha256-check the llama-cpp-python sdist (prints the path); ``--extract DIR``
                  unpacks it there without its top folder (Python's tarfile: GNU tar on the Windows runner
                  reads a drive-letter path as host:path)
    cmake-args    the CMake arguments of a platform's build (CPU, GGML_NATIVE=OFF, libmtmd; Metal on macOS;
                  never the Hexagon NPU backend, which is Android hardware and its SDK licence forbids shipping
                  its files)
    verify        the built wheelhouse: exactly one llama-cpp-python wheel of the pinned version for the
                  platform, with its libraries (llama, ggml, ggml-base, ggml-cpu, mtmd), our patch and no NPU
                  file; ``--sums`` then writes SHA256SUMS and provenance.json beside it
    verify-bundle after ``flet build``: every dependency of [project] + [tool.flet.<platform>] is installed in
                  build/site-packages at its pinned version, the engine's libraries are there, no NPU file, and
                  the Windows WebView extension only on Windows

Exit codes: 0 ok, 1 check failure, 2 usage error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import tomllib
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOBILE = HERE.parents[1]
MANIFEST = HERE / "wheelhouse.toml"
PYPROJECT = MOBILE / "pyproject.toml"
ENGINE = "llama-cpp-python"
PLATFORMS = ("windows", "macos", "linux")
#: The engine wheel's platform tag per desktop platform (the build runners: windows-latest x64,
#: macos-26 arm64, ubuntu-24.04 x64)
WHEEL_TAGS = {"windows": re.compile(r"-win_amd64\.whl$"),
              "macos": re.compile(r"-macosx_\d+_\d+_arm64\.whl$"),
              "linux": re.compile(r"-(?:linux|manylinux_\d+_\d+)_x86_64\.whl$")}
#: The engine's shared libraries (file stem without prefix) every build carries
ENGINE_LIBS = ("llama", "ggml", "ggml-base", "ggml-cpu", "mtmd")
LIB_SUFFIX = {"windows": ".dll", "macos": ".dylib", "linux": ".so"}
#: Qualcomm NPU files: the Hexagon backend and its DSP skeletons never ship on a desktop
NPU_FILE = re.compile(r"(?:^|/)(?:lib)?ggml-(?:hexagon|htp)|\.so\.dsp$|npu-backend\.txt$", re.I)
#: A marker of our patch (mobile.patch 8.: the on-demand GPU registration)
PATCH_MARKER = "def register_gpu_backend"
#: Only the Windows build carries the in-repo WebView2 control
WINDOWS_ONLY = ("flet-glossarion-webview-windows",)

COMMON_CMAKE = (
    "-DLLAVA_BUILD=ON", "-DMTMD_VIDEO=OFF", "-DGGML_NATIVE=OFF", "-DGGML_OPENMP=OFF", "-DGGML_BLAS=OFF",
    "-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF", "-DGGML_RPC=OFF", "-DGGML_OPENCL=OFF", "-DGGML_HEXAGON=OFF",
    "-DCMAKE_INSTALL_LIBDIR=llama_cpp/lib", "-DCMAKE_INSTALL_BINDIR=llama_cpp/lib",
)
#: x86-64-v3 (AVX2 + FMA + F16C: every Intel CPU since Haswell 2013, AMD since Excavator 2015). The patched
#: runtime CPU-variant loader knows only Linux sonames, so the desktop builds link one CPU backend.
X64_CMAKE = ("-DGGML_AVX=ON", "-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON", "-DGGML_AVX512=OFF")
CMAKE = {
    "windows": COMMON_CMAKE + X64_CMAKE + ("-DGGML_METAL=OFF",),
    "linux": COMMON_CMAKE + X64_CMAKE + ("-DGGML_METAL=OFF",),
    "macos": COMMON_CMAKE + ("-DGGML_METAL=ON", "-DGGML_METAL_EMBED_LIBRARY=ON", "-DCMAKE_OSX_ARCHITECTURES=arm64"),
}
#: macOS: the wheel's deployment target (MACOSX_DEPLOYMENT_TARGET; ggml-metal needs macOS 13 APIs)
MACOS_DEPLOYMENT_TARGET = "13.0"


class CheckError(Exception):
    pass


def engine_entry(manifest: Path = MANIFEST) -> dict:
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    for wheel in data.get("wheel", []):
        if wheel.get("name") == ENGINE:
            return wheel
    raise CheckError(f"{manifest.name}: no [[wheel]] {ENGINE}")


def cmake_args(platform: str) -> str:
    if platform not in CMAKE:
        raise CheckError(f"unknown desktop platform {platform!r}")
    return " ".join(CMAKE[platform])


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def requirements(platform: str, pyproject: Path = PYPROJECT) -> dict:
    """``{normalised name: pinned version or ""}`` of [project].dependencies + [tool.flet.<platform>].dependencies."""
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    flet = data.get("tool", {}).get("flet", {})
    deps = list(data.get("project", {}).get("dependencies", [])) + list(flet.get(platform, {}).get("dependencies", []))
    out = {}
    for spec in deps:
        spec = spec.split(";")[0].strip()
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*(.*)$", spec)
        if not match:
            raise CheckError(f"cannot read requirement {spec!r}")
        pinned = re.fullmatch(r"==\s*([^,\s]+)", match.group(2).strip())
        out[_norm(match.group(1))] = pinned.group(1) if pinned else ""
    return out


def fetch_sdist(dest: Path, manifest: Path = MANIFEST) -> Path:
    entry = engine_entry(manifest)
    url, sha = entry["sdist_url"], entry["sdist_sha256"]
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / url.rsplit("/", 1)[-1]
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 (pinned https URL)
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha:
        raise CheckError(f"{path.name}: sha256 {digest} != {sha} (wheelhouse.toml)")
    return path


def extract_sdist(sdist: Path, dest: Path) -> Path:
    """Unpack ``sdist`` into ``dest`` without its top folder (members that leave ``dest`` are refused)."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(sdist, "r:gz") as archive:
        members = []
        for member in archive.getmembers():
            parts = member.name.split("/", 1)
            if len(parts) < 2 or not parts[1]:
                continue
            member.name = parts[1]
            members.append(member)
        archive.extractall(dest, members=members, filter="data")
    return dest


def verify_wheel_members(names: list, platform: str) -> list:
    """Problems with an engine wheel's member list (empty when it is fine)."""
    problems = []
    suffix = LIB_SUFFIX[platform]
    libs = {Path(n).name for n in names if n.startswith("llama_cpp/lib/")}
    for stem in ENGINE_LIBS:
        if not any(lib in (f"lib{stem}{suffix}", f"{stem}{suffix}") for lib in libs):
            problems.append(f"no {stem}{suffix} in llama_cpp/lib")
    npu = [n for n in names if NPU_FILE.search(n)]
    if npu:
        problems.append("Qualcomm NPU files must not ship: " + ", ".join(npu))
    return problems


def verify_wheelhouse(folder: Path, platform: str, manifest: Path = MANIFEST) -> Path:
    version = engine_entry(manifest)["version"]
    wheels = sorted(folder.glob("*.whl"))
    mine = [w for w in wheels if w.name.lower().startswith("llama_cpp_python-")]
    if len(mine) != 1 or len(wheels) != 1:
        raise CheckError(f"{folder}: expected exactly one {ENGINE} wheel, found {[w.name for w in wheels]}")
    wheel = mine[0]
    if not wheel.name.startswith(f"llama_cpp_python-{version}-"):
        raise CheckError(f"{wheel.name}: not version {version} (wheelhouse.toml)")
    if not WHEEL_TAGS[platform].search(wheel.name):
        raise CheckError(f"{wheel.name}: wrong platform tag for {platform}")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        problems = verify_wheel_members(names, platform)
        try:
            source = archive.read("llama_cpp/_ctypes_extensions.py").decode("utf-8", "replace")
        except KeyError:
            source = ""
    if PATCH_MARKER not in source:
        problems.append("llama_cpp/_ctypes_extensions.py lacks Glossarion's patch (mobile.patch)")
    if problems:
        raise CheckError(f"{wheel.name}: " + "; ".join(problems))
    return wheel


def write_sums(wheel: Path, platform: str, manifest: Path = MANIFEST) -> None:
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    (wheel.parent / "SHA256SUMS").write_text(f"{digest}  {wheel.name}\n", encoding="utf-8")
    entry = engine_entry(manifest)
    provenance = {"platform": platform, "wheel": wheel.name, "sha256": digest, "sdist_url": entry["sdist_url"],
                  "sdist_sha256": entry["sdist_sha256"], "patch": "recipes/llama-cpp-python/patches/mobile.patch",
                  "cmake_args": list(CMAKE[platform])}
    (wheel.parent / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def site_root(site_packages: Path) -> Path:
    """build/site-packages, or its one arch folder (macOS installs per arch before merging)."""
    if any(site_packages.glob("*.dist-info")):
        return site_packages
    for arch in ("arm64", "x86_64"):
        if any((site_packages / arch).glob("*.dist-info")):
            return site_packages / arch
    return site_packages


def installed(site: Path) -> dict:
    out = {}
    for info in site.glob("*.dist-info"):
        match = re.match(r"^(.+?)-([^-]+)\.dist-info$", info.name)
        if match:
            out[_norm(match.group(1))] = match.group(2)
    return out


def engine_patched(package: Path) -> bool:
    """Whether ``llama_cpp`` is Glossarion's patched build: its ``_ctypes_extensions`` source, or the .pyc that
    ``flet build`` leaves in its place (``[tool.flet.compile] packages = true`` removes the .py sources; the
    marker function's name is kept in the compiled code object)."""
    source = package / "_ctypes_extensions.py"
    if source.is_file():
        return PATCH_MARKER in source.read_text(encoding="utf-8", errors="replace")
    name = PATCH_MARKER.split()[-1].encode()
    compiled = [package / "_ctypes_extensions.pyc", *package.glob("__pycache__/_ctypes_extensions.*.pyc")]
    return any(path.is_file() and name in path.read_bytes() for path in compiled)


def verify_bundle(site_packages: Path, platform: str, pyproject: Path = PYPROJECT) -> list:
    """Problems with a finished desktop build's site-packages (empty when it is fine)."""
    site = site_root(site_packages)
    have = installed(site)
    problems = []
    for name, pin in requirements(platform, pyproject).items():
        if name not in have:
            problems.append(f"{name} is not installed")
        elif pin and have[name] != pin:
            problems.append(f"{name} {have[name]} installed, {pin} pinned")
    for name in WINDOWS_ONLY:
        if platform != "windows" and _norm(name) in have:
            problems.append(f"{name} is Windows-only")
    files = [p.relative_to(site).as_posix() for p in site.rglob("*") if p.is_file()]
    problems += verify_wheel_members([f for f in files if f.startswith("llama_cpp/")], platform)
    npu = [f for f in files if NPU_FILE.search(f) and not f.startswith("llama_cpp/")]
    if npu:
        problems.append("Qualcomm NPU files must not ship: " + ", ".join(npu[:10]))
    if not engine_patched(site / "llama_cpp"):
        problems.append("llama_cpp is not Glossarion's patched build")
    return problems


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sdist")
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--extract", type=Path, help="unpack the sdist into this folder too")
    p = sub.add_parser("cmake-args")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p = sub.add_parser("verify")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p.add_argument("--sums", action="store_true", help="write SHA256SUMS + provenance.json into the wheelhouse")
    p.add_argument("wheelhouse", type=Path)
    p = sub.add_parser("verify-bundle")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p.add_argument("--pyproject", type=Path, default=PYPROJECT)
    p.add_argument("site_packages", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "sdist":
            sdist = fetch_sdist(args.dest)
            if args.extract:
                extract_sdist(sdist, args.extract)
            print(sdist)
        elif args.command == "cmake-args":
            print(cmake_args(args.platform))
        elif args.command == "verify":
            wheel = verify_wheelhouse(args.wheelhouse, args.platform)
            if args.sums:
                write_sums(wheel, args.platform)
            print(f"OK {wheel.name}")
        else:
            problems = verify_bundle(args.site_packages, args.platform, args.pyproject)
            if problems:
                for problem in problems:
                    print(f"::error title=Flet Mini bundle ({args.platform})::{problem}")
                return 1
            print(f"OK every [project] + [tool.flet.{args.platform}] package is in {args.site_packages}")
    except CheckError as exc:
        print(f"::error::{exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
