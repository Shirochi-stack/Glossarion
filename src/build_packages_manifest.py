"""Build the runtime packages manifest (``Glossarion_packages_manifest_<target>.json``) for one target.

Run in CI (or by hand) before a release; the file is published as a release asset and may be bundled with the
build (runtime_packages looks for it beside the app). Each catalog package of ``runtime_packages`` is resolved with
pip's own resolver for the target interpreter without installing anything::

    py -3.12 build_packages_manifest.py --target cp312-win_amd64 --base base_constraints.txt
    py -3.12 build_packages_manifest.py --target cp313-win_amd64 --packages manga --out dist/

``--base``: ``name==version`` lines of what the base app bundles (``pip freeze`` of the build environment). They
constrain every resolution and their wheels are left out (a bundled copy is never downloaded again). Packages are
resolved in :data:`ORDER`; every version picked is pinned for the later ones, so two packages that share a
dependency (numpy, filelock...) carry the same version of it. A package that needs PyTorch (``needs_any`` in the
catalog) is resolved together with the CPU PyTorch pin and leaves out what both PyTorch packages bring.

Sizes come from the download server (HEAD ``Content-Length``; a ``file://`` URL from the disk); sha256 from pip's
report, or, for a wheel its index publishes no hash for (download.pytorch.org's copies of jinja2 and others), from
the downloaded file.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Callable, Dict, Iterable, List, Optional, Sequence
from urllib.parse import unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import runtime_packages  # noqa: E402

TORCH_VERSION = "2.13.0"
TORCHVISION_VERSION = "0.28.0"
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
CUDA_INDEX = "https://download.pytorch.org/whl/cu130"
#: what ultralytics (the PyTorch bubble detector) imports; it is fetched without its own requirements, which would
#: pull opencv-python beside the manga package's opencv-python-headless (both are ``cv2``)
_ULTRALYTICS_DEPS = ["pyyaml", "psutil", "matplotlib", "scipy", "requests", "pillow"]

#: per package id: ``requirements`` (resolved with their dependencies), ``no_deps`` (fetched alone), ``index`` (an
#: extra package index). The ids are runtime_packages.CATALOG's.
PACKAGE_REQUIREMENTS: Dict[str, dict] = {
    # rapidocr-onnxruntime's own requirements pull opencv-python beside opencv-python-headless (both are cv2)
    "manga": {"requirements": ["onnxruntime", "opencv-python-headless", "pyclipper", "shapely", "six", "pyyaml",
                               "pillow"], "no_deps": ["rapidocr-onnxruntime"]},
    "pytorch": {"requirements": [f"torch=={TORCH_VERSION}+cpu", f"torchvision=={TORCHVISION_VERSION}+cpu"]
                + _ULTRALYTICS_DEPS, "no_deps": ["ultralytics", "ultralytics-thop"], "index": CPU_INDEX},
    "gpu": {"requirements": [f"torch=={TORCH_VERSION}+cu130", f"torchvision=={TORCHVISION_VERSION}+cu130",
                             "onnxruntime-gpu"] + _ULTRALYTICS_DEPS,
            "no_deps": ["ultralytics", "ultralytics-thop"], "index": CUDA_INDEX},
    "huggingface": {"requirements": ["transformers", "diffusers>=0.36.0", "accelerate", "safetensors", "tokenizers"]},
    "qa_truncation": {"requirements": ["sentence-transformers", "scikit-learn", "deep-translator"]},
    "argos": {"requirements": ["argostranslate"]},
}
ORDER = ("manga", "pytorch", "gpu", "huggingface", "qa_truncation", "argos")
#: the PyTorch packages a ``needs_any`` package is resolved against (the first one's pin is used)
TORCH_PROVIDERS = ("pytorch", "gpu")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def requirement_name(requirement: str) -> str:
    return canonical(re.split(r"[\s<>=!~;\[@]", requirement.strip(), maxsplit=1)[0])


def parse_target(target: str) -> dict:
    """``cp312-win_amd64`` -> python 3.12, abi cp312, platform win_amd64."""
    match = re.fullmatch(r"cp(\d)(\d+)-(.+)", target)
    if not match:
        raise ValueError(f"target must look like cp312-win_amd64, not {target!r}")
    return {"python": f"{match.group(1)}.{match.group(2)}", "abi": f"cp{match.group(1)}{match.group(2)}",
            "platform": match.group(3)}


def read_constraints(path: Optional[str]) -> Dict[str, str]:
    """``{canonical name: version}`` from ``name==version`` lines (comments, options and other specs skipped)."""
    pins: Dict[str, str] = {}
    if not path:
        return pins
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.split("#", 1)[0].split(";", 1)[0].strip()   # comments and environment markers
            match = re.fullmatch(r"([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*==\s*([^\s;]+)", line)
            if match:
                pins[canonical(match.group(1))] = match.group(3)
    return pins


def pip_command(target: str, requirements: Sequence[str], report: str, constraints: Optional[str] = None,
                index: Optional[str] = None, no_deps: bool = False, pip_args: Sequence[str] = (),
                python: Optional[str] = None) -> List[str]:
    """pip's resolver for ``target`` without installing: ``install --dry-run --ignore-installed --report``."""
    parts = parse_target(target)
    command = [python or sys.executable, "-m", "pip", "install", "--dry-run", "--ignore-installed",
               "--only-binary=:all:", "--platform", parts["platform"], "--python-version", parts["python"],
               "--implementation", "cp", "--abi", parts["abi"], "--report", report, "--quiet",
               "--disable-pip-version-check"]
    if no_deps:
        command.append("--no-deps")
    if constraints:
        command += ["-c", constraints]
    if index:
        command += ["--extra-index-url", index]
    return command + list(pip_args) + list(requirements)


def _sha256_of(item: dict) -> str:
    archive = (item.get("download_info") or {}).get("archive_info") or {}
    digest = (archive.get("hashes") or {}).get("sha256") or ""
    if not digest and str(archive.get("hash", "")).startswith("sha256="):
        digest = archive["hash"].split("=", 1)[1]
    return digest.lower()


def wheels_from_report(report: dict) -> List[dict]:
    """``[{name, version, filename, url, sha256}]`` of a pip ``--report`` (wheels only)."""
    wheels = []
    for item in report.get("install") or []:
        info = item.get("download_info") or {}
        url = str(info.get("url") or "").split("#", 1)[0]
        filename = unquote(url.rsplit("/", 1)[-1])
        if not filename.endswith(".whl"):
            raise ValueError(f"{filename or url} is not a wheel")
        sha256 = _sha256_of(item)
        if sha256 and not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError(f"{filename} has a damaged sha256 in pip's report")
        # "": the index publishes none (download.pytorch.org's copy of jinja2...); build_manifest hashes the file
        metadata = item.get("metadata") or {}
        wheels.append({"name": canonical(metadata.get("name", "")), "version": str(metadata.get("version", "")),
                       "filename": filename, "url": url, "sha256": sha256})
    return wheels


_SIZES: Dict[str, int] = {}


def url_size(url: str) -> int:
    """The file's size: a ``file://`` URL from the disk, else the server's ``Content-Length`` (HEAD)."""
    if url in _SIZES:
        return _SIZES[url]
    parts = urlparse(url)
    if parts.scheme == "file":
        size = os.path.getsize(urllib.request.url2pathname(parts.path))
    else:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Glossarion"})
        with urllib.request.urlopen(request, timeout=60) as response:
            size = int(response.headers.get("Content-Length") or 0)
    if size <= 0:
        raise ValueError(f"no size for {url}")
    _SIZES[url] = size
    return size


def url_sha256(url: str) -> tuple:
    """``(sha256, size)`` of a wheel whose index publishes no hash: the file is downloaded and hashed (https only,
    or ``file://``)."""
    import hashlib
    digest, size = hashlib.sha256(), 0
    parts = urlparse(url)
    if parts.scheme == "file":
        stream = open(urllib.request.url2pathname(parts.path), "rb")
    elif parts.scheme == "https":
        stream = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Glossarion"}),
                                        timeout=120)
    else:
        raise ValueError(f"{url} is not https")
    with stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
            size += len(chunk)
    if size <= 0:
        raise ValueError(f"{url} is empty")
    _SIZES[url] = size
    return digest.hexdigest(), size


def run_resolver(command: List[str], report: str) -> dict:
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"pip could not resolve: {' '.join(command[-6:])}\n{completed.stderr.strip()}")
    with open(report, encoding="utf-8") as stream:
        return json.load(stream)


def resolve(target: str, requirements: Sequence[str], pins: Dict[str, str], index: Optional[str] = None,
            no_deps: bool = False, pip_args: Sequence[str] = (), python: Optional[str] = None,
            runner: Callable[[List[str], str], dict] = run_resolver) -> List[dict]:
    """The wheels pip picks for ``requirements`` with ``pins`` as constraints (pins of the requirements' own names
    are left out, so a package may choose another build of them: CUDA PyTorch after CPU PyTorch)."""
    if not requirements:
        return []
    own = {requirement_name(r) for r in requirements}
    with tempfile.TemporaryDirectory(prefix="glossarion-manifest-") as scratch:
        constraints = os.path.join(scratch, "constraints.txt")
        with open(constraints, "w", encoding="utf-8") as stream:
            stream.write("".join(f"{name}=={version}\n" for name, version in sorted(pins.items())
                                 if name not in own))
        report = os.path.join(scratch, "report.json")
        command = pip_command(target, requirements, report, constraints, index, no_deps, pip_args, python)
        return wheels_from_report(runner(command, report))


def build_manifest(target: str, package_ids: Optional[Iterable[str]] = None, base: Optional[Dict[str, str]] = None,
                   app_version: Optional[str] = None, pip_args: Sequence[str] = (), python: Optional[str] = None,
                   requirements: Optional[Dict[str, dict]] = None,
                   runner: Callable[[List[str], str], dict] = run_resolver,
                   size_of: Callable[[str], int] = url_size, log: Callable[[str], None] = print,
                   hash_of: Callable[[str], tuple] = url_sha256) -> dict:
    """The manifest dict (see runtime_packages.parse_manifest). ``requirements`` replaces
    :data:`PACKAGE_REQUIREMENTS` (tests). ``hash_of(url) -> (sha256, size)`` for a wheel pip's report has no hash
    for."""
    base = {canonical(k): v for k, v in (base or {}).items()}
    table = requirements or PACKAGE_REQUIREMENTS
    wanted = list(package_ids) if package_ids else [i for i in ORDER if i in table]
    order = [i for i in ORDER if i in wanted] + [i for i in wanted if i not in ORDER]
    pins = dict(base)
    closures: Dict[str, List[dict]] = {}
    packages: Dict[str, dict] = {}
    for package_id in order:
        spec = table.get(package_id)
        if spec is None:
            raise ValueError(f"no requirements for {package_id}")
        try:
            needs = runtime_packages.get_package(package_id).needs_any
        except runtime_packages.PackageError:
            needs = ()
        reqs = list(spec.get("requirements") or [])
        index = spec.get("index")
        providers = [p for p in TORCH_PROVIDERS if p in needs and p in table]
        if providers:
            provider_spec = table[providers[0]]
            torch_reqs = [r for r in provider_spec.get("requirements") or [] if requirement_name(r) == "torch"]
            reqs = torch_reqs + reqs
            index = index or provider_spec.get("index")
        log(f"{package_id}: resolving {', '.join(reqs)}")
        wheels = resolve(target, reqs, pins, index, False, pip_args, python, runner)
        if spec.get("no_deps"):
            wheels += resolve(target, spec["no_deps"], pins, index, True, pip_args, python, runner)
        closures[package_id] = list(wheels)
        drop = set(base)
        provider_closures = [{w["name"] for w in closures[p]} for p in needs if p in closures]
        if provider_closures:
            drop |= set.intersection(*provider_closures)
        kept = []
        seen = set()
        for wheel in wheels:
            if wheel["name"] in drop or wheel["name"] in seen:
                continue
            seen.add(wheel["name"])
            if wheel["sha256"]:
                wheel = dict(wheel, size=size_of(wheel["url"]))
            else:
                digest, size = hash_of(wheel["url"])
                wheel = dict(wheel, sha256=digest, size=size)
            kept.append(wheel)
            if not wheel["version"].count("+"):
                pins.setdefault(wheel["name"], wheel["version"])
        packages[package_id] = {"wheels": kept, "total_size": sum(w["size"] for w in kept),
                                "requirements": list(spec.get("requirements") or []) + list(spec.get("no_deps") or [])}
        log(f"{package_id}: {len(kept)} wheels, {runtime_packages.format_size(packages[package_id]['total_size'])}")
    parts = parse_target(target)
    return {"schema_version": runtime_packages.SCHEMA_VERSION, "app_version": app_version or _app_version(),
            "target": target, "python": parts["python"], "platform": parts["platform"],
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "base": base,
            "packages": packages}


def _app_version() -> str:
    from app_version import APP_VERSION
    return APP_VERSION


def write_manifest(manifest: dict, out: Optional[str]) -> str:
    name = runtime_packages.manifest_asset_name(manifest["target"])
    path = out or name
    if os.path.isdir(path) or path.endswith(("/", "\\")):
        os.makedirs(path, exist_ok=True)
        path = os.path.join(path, name)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, indent=1, sort_keys=True)
        stream.write("\n")
    runtime_packages.parse_manifest(manifest, manifest["target"])   # what the app will accept
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", default=runtime_packages.current_target(),
                        help="cp312-win_amd64 (PySide6), cp313-win_amd64 (Flet)")
    parser.add_argument("--packages", nargs="+", metavar="ID", help=f"default: {' '.join(ORDER)}")
    parser.add_argument("--base", help="name==version lines of what the base app bundles")
    parser.add_argument("--version", help="the app version (default: app_version.APP_VERSION)")
    parser.add_argument("--out", help="file or folder (default: the asset name in the current folder)")
    parser.add_argument("--python", help="the interpreter whose pip resolves (default: this one)")
    parser.add_argument("--pip-arg", action="append", default=[], help="extra pip argument (repeatable)")
    args = parser.parse_args(argv)
    manifest = build_manifest(args.target, args.packages, read_constraints(args.base), args.version,
                              args.pip_arg, args.python)
    print(write_manifest(manifest, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
