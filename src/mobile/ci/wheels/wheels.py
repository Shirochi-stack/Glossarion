#!/usr/bin/env python3
"""Helpers for the mobile wheelhouse (cryptography 50.0.2, Pillow 13.0.0, llama-cpp-python, PyAV with FFmpeg,
pywhispercpp) in CI.

Stdlib only, Python 3.11+. Every pinned value comes from ``wheelhouse.toml`` (next to this
file); ``assert-selftest`` also reads the pins in ``src/mobile/pyproject.toml``. The manifest
model is shared with ``tools/check_mobile_wheels.py``.

Used by ``build_wheels.sh`` and ``.github/workflows/mobile-wheels.yml``:

    packages         the packages the manifest builds for a platform (--retagged: the packages it
                     takes from PyPI's official wheels instead, see retag)
    recipe           the recipe directory of a package (checked against the manifest)
    env              shell exports / GitHub outputs: forge + crossenv revs, python-build release,
                     CPython, ABIs, Rust, NDK; writes the PIP_CONSTRAINT file
    fetch            download + sha256-check the support tarball, BeeWare OpenSSL and the sdists
                     (url + hash from uv.lock) into forge's downloads/ under forge's file names
    stage-openssl    swap the support tree's OpenSSL 3.0.x for BeeWare's static 3.5.9, delete every
                     other static OpenSSL in the support tree (it shadows the staged one on forge's
                     link line) and rebuild forge's openssl dependency wheel (forge's make_dep_wheels)
    stage-opencl     Android: the Khronos OpenCL headers and a link-time libOpenCL.so (ICD loader
                     built with the NDK) into the NDK sysroot, for the engine's optional OpenCL backend
    stage-hexagon    Android: the Hexagon SDK (sha256-checked, extracted once) and the CMake initial
                     cache the llama-cpp-python arm64 recipe loads (-C): GGML_HEXAGON=ON with the SDK
                     paths, or OFF when wheelhouse.toml [hexagon] enabled = false (the NPU backend)
    stage-ane        iOS: the CMake initial cache the llama-cpp-python iOS recipe loads (-C) from each
                     Python.xcframework slice: GGML_ANE ON, or OFF when wheelhouse.toml [ane] enabled =
                     false (the iOS NPU backend, recipes/llama-cpp-python/patches/ane-backend.patch)
    collect          copy only the promised wheels from forge's dist/ into <cache>/<package>/
    retag            the manifest's [wheel.retag] targets (iOS Pillow): download PyPI's official
                     wheel (url + sha256 from the manifest), rewrite only its file name, the WHEEL
                     "Build:" line and RECORD's WHEEL row to build_tag, into <cache>/<package>/
    assemble         copy a platform's cached wheels into the wheelhouse, write SHA256SUMS
    provenance       write provenance.json into the wheelhouse
    verify-native    static checks of every native binary in the wheelhouse (ELF / Mach-O),
                     including its undefined symbols: what the device's dynamic linker must
                     resolve (Android: against the NDK's API-level stub libraries); a retagged
                     wheel must equal its official original (--official) member for member
    verify-site-packages
                     after `flet build`: an index-installed native package (llama-cpp-python, the
                     built-in engine) in build/site-packages/<arch> is the pinned build with the
                     expected libraries, alignment, NEEDED / dylibs and resolvable imports
    assert-selftest  check the device self-test for the shipped versions: a report (selftest-*.json)
                     or a device log with the smoke suite's GLOSSARION_WHEELS line (logcat)

Exit codes: 0 ok, 1 check or build failure, 2 usage error.
"""
from __future__ import annotations

import argparse
import ast
import base64
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MOBILE_DIR = HERE.parent.parent
sys.path.insert(0, str(MOBILE_DIR / "tools"))
import check_mobile_wheels as cmw  # noqa: E402  (stdlib only: manifest model, requirement parsing, targets)

DEFAULT_MANIFEST = HERE / "wheelhouse.toml"
DEFAULT_PYPROJECT = MOBILE_DIR / "pyproject.toml"
USER_AGENT = "glossarion-mobile-wheels/1 (+https://github.com/Shirochi-stack/Glossarion)"
PYTHON_BUILD_URL = "https://github.com/flet-dev/python-build/releases/download/{release}/{file}"
GITHUB_ASSET_URL = "https://github.com/{repo}/releases/download/{tag}/{file}"

PLATFORMS = ("android", "ios")
FORGE_HOST = {"android": "android", "ios": "iOS"}           # forge <host> and setup.sh <platform>
SUPPORT_OS = {"android": "android", "ios": "iOS"}           # directory names inside the support tree
RUST_TARGETS = {
    "arm64-v8a": "aarch64-linux-android",
    "x86_64": "x86_64-linux-android",
    "iphoneos.arm64": "aarch64-apple-ios",
    "iphonesimulator.arm64": "aarch64-apple-ios-sim",
    "iphonesimulator.x86_64": "x86_64-apple-ios",            # Rust has no x86_64-apple-ios-sim
}
# Android: ELF machine per ABI. iOS: (Mach-O cputype, platform) per slice.
ELF_MACHINE = {"arm64-v8a": 183, "x86_64": 62}               # EM_AARCH64, EM_X86_64
CPU_TYPE_ARM64, CPU_TYPE_X86_64 = 0x0100000C, 0x01000007
MACHO_EXPECT = {
    "iphoneos.arm64": (CPU_TYPE_ARM64, 2),                   # PLATFORM_IOS
    "iphonesimulator.arm64": (CPU_TYPE_ARM64, 7),            # PLATFORM_IOSSIMULATOR
    "iphonesimulator.x86_64": (CPU_TYPE_X86_64, 7),
}
MACHO_PLATFORMS = {1: "MACOS", 2: "IOS", 3: "TVOS", 4: "WATCHOS", 7: "IOSSIMULATOR"}
LC_BUILD_VERSION = 0x32
# The older per-OS commands ld writes instead of LC_BUILD_VERSION for deployment targets below
# iOS 12; rustc's default iOS target (10.0) gets LC_VERSION_MIN_IPHONEOS.
LC_VERSION_MIN = {0x24: "MACOSX", 0x25: "IPHONEOS", 0x2F: "TVOS", 0x30: "WATCHOS"}
LC_VERSION_MIN_PLATFORM = {0x24: 1, 0x2F: 3, 0x30: 4}       # IPHONEOS depends on the CPU, see below
# LLVM / rustc never target an arm64 simulator below iOS 14.0 (PyPI's ios_13_0 arm64 simulator
# wheels, Pillow's included, carry minos 14.0 too).
IOS_ARM64_SIMULATOR_FLOOR = (14, 0)
ANDROID_PAGE = 0x4000                                         # Google Play: 16 KB LOAD alignment
ANDROID_FORBIDDEN_NEEDED = re.compile(r"^(libpython3\.so|libcrypto.*|libssl.*|libc\+\+_shared\.so)$")
ANDROID_LIBPYTHON = "libpython3.13.so"
CRYPTOGRAPHY_ANDROID_NEEDED = {ANDROID_LIBPYTHON, "libc.so", "libdl.so", "libm.so", "liblog.so"}
# The NDK sysroot directory of each ABI's stub libraries: sysroot/usr/lib/<triple>/<API level>/.
NDK_TRIPLE = {"arm64-v8a": "aarch64-linux-android", "x86_64": "x86_64-linux-android"}
PILLOW_MODULES = ("_imaging", "_imagingft", "_webp")
# iOS ships PyPI's official wheel (retagged): it also has AVIF and ImageCms (LittleCMS), which
# pypi.flet.dev's reduced pillow-13.0.0-1 lacks. Checked in the wheel and, by PIL.features name
# (PILLOW_IOS_FEATURES), in the device self-test.
PILLOW_IOS_MODULES = PILLOW_MODULES + ("_avif", "_imagingcms")
PILLOW_IOS_FEATURES = ("avif", "littlecms2")
PYTHON_FRAMEWORK = "@rpath/Python.framework/Python"
IOS_ALLOWED_DYLIB = re.compile(r"^(@rpath/Python\.framework/Python|/usr/lib/.+|/System/Library/.+)$")
# PyAV's extension modules also link the FFmpeg dylibs of flet-libffmpeg (av/__init__.py loads those first).
AV_DYLIB = re.compile(r"^@rpath/lib(av|sw)[a-z]+\.dylib$")
# pywhispercpp: the module every CPU runs, and on arm64 devices the dotprod + fp16 one (recipes/pywhispercpp).
WHISPER_MODULE, WHISPER_FAST_MODULE = "_pywhispercpp", "_pywhispercpp_fast"
WHISPER_FAST_TARGETS = ("arm64-v8a", "iphoneos.arm64")
# Static OpenSSL archives (stage-openssl keeps exactly the staged pair in the support tree).
OPENSSL_ARCHIVES = ("libcrypto.a", "libssl.a")
# C names of OpenSSL's API (libcrypto + libssl). A native module that imports one of these is
# missing (part of) its OpenSSL: no wheel we build may take OpenSSL from the device.
OPENSSL_SYMBOL = re.compile(
    r"^(OSSL_|OPENSSL_|OpenSSL_|EVP_|SSL_|SSL3_|TLS_|TLSv1|DTLS_|DTLSv1|ERR_|X509|PEM_|BIO_|BN_|RSA_|DSA_|DH_|"
    r"EC_|ECDSA_|ECDH_|ECX_|ED25519|ED448|X25519|X448|CRYPTO_|RAND_|ASN1_|OBJ_|PKCS\d|PKCS_|HMAC|CMAC_|"
    r"d2i_|i2d_|OCSP_|CMS_|CONF_|NCONF_|ENGINE_)")
PYTHON_SYMBOL = re.compile(r"^_?Py")           # the C API (PyObject_*, _Py_*, PyExc_*, ...)
OPENSSL_VERSION_TEXT = re.compile(rb"OpenSSL (\d+\.\d+\.\d+)(?![0-9])")
# ELF symbol bindings / section types.
STB_LOCAL, STB_GLOBAL, STB_WEAK, STB_GNU_UNIQUE = 0, 1, 2, 10
SHT_DYNSYM = 11
SHT_PROGBITS, SHF_EXECINSTR = 1, 0x4
# Optional AArch64 extensions by their A64 encodings, (mask, value) per instruction class (Arm ARM
# C4.1). Only the runtime-selected CPU variants of the llama.cpp engine may contain them.
AARCH64_FEATURE_ENCODINGS = {
    "dotprod": ((0x9FE0FC00, 0x0E809400),    # SDOT / UDOT (vector)
                (0x9FC0F400, 0x0F80E000)),   # SDOT / UDOT (by element)
    "i8mm": ((0xDFE0F400, 0x4E80A400),       # SMMLA / UMMLA / USMMLA
             (0xBFE0FC00, 0x0E809C00),       # USDOT (vector)
             (0xBF40F400, 0x0F00F000)),      # SUDOT / USDOT (by element)
    "sve": ((0x1E000000, 0x04000000),),      # the whole SVE / SVE2 encoding space (op0 = 0010)
    "sme": ((0x9E000000, 0x80000000),),      # the SME encoding space (op0 = 0000, bit 31 set)
}
# Mach-O: header flag, LC_SYMTAB, nlist types and the special library ordinals of n_desc.
MH_TWOLEVEL = 0x80
LC_SYMTAB = 0x2
N_STAB, N_TYPE, N_EXT, N_UNDF, N_PBUD = 0xE0, 0x0E, 0x01, 0x0, 0xC
N_SECT = 0xE
MACHO_SPECIAL_ORDINALS = {0x00: "SELF_LIBRARY_ORDINAL", 0xFE: "DYNAMIC_LOOKUP_ORDINAL", 0xFF: "EXECUTABLE_ORDINAL"}
PILLOW_FEATURES = ("jpg", "zlib", "webp", "freetype2")
PILLOW_ROUNDTRIP = ("JPEG", "PNG", "WEBP")
# The smoke self-test (app/glossarion_mobile/diagnostics/selftest.py) prints the fernet and pillow
# checks on one device-log line: GLOSSARION_WHEELS {"suite":"smoke",...,"checks":[...]}.
WHEELS_MARKER = "GLOSSARION_WHEELS"
WHEELS_LINE = re.compile(r"(?:^|[^A-Z_])" + WHEELS_MARKER + r" (\{.*)$")


class WheelsError(RuntimeError):
    """A build or check failure (exit code 1)."""


def log(msg: str) -> None:
    print(f"[wheels] {msg}", flush=True)


# ============================================================================ manifest helpers
class Ctx:
    def __init__(self, manifest_path, platform: str | None, pyproject=None):
        self.manifest_path = Path(manifest_path)
        self.manifest = cmw.load_wheelhouse_manifest(self.manifest_path)
        self.platform = platform
        self.pyproject = Path(pyproject) if pyproject else DEFAULT_PYPROJECT

    @property
    def data(self) -> dict:
        return self.manifest.data

    @property
    def toolchain(self) -> dict:
        return self.data.get("toolchain") or {}

    @property
    def py_full(self) -> str:
        return str(self.toolchain["python_version"])

    @property
    def py_short(self) -> str:
        return ".".join(self.py_full.split(".")[:2])

    @property
    def ios_deployment_target_text(self) -> str:
        return str(self.toolchain.get("ios_deployment_target", "13.0"))

    @property
    def ios_deployment_target(self) -> tuple:
        return tuple(int(x) for x in self.ios_deployment_target_text.split(".")[:2])

    def wheels(self, packages=None) -> list:
        """The promised wheels forge builds on this platform (all, or the named packages); targets
        retagged from PyPI's official wheels ([wheel.retag]) are not built (see retagged())."""
        on = [w for w in self.manifest.wheels if any(cmw.on_platform(t, self.platform) for t in w.built_targets)]
        if not packages:
            return on
        wanted = [cmw.canonical(p) for p in packages]
        unknown = [p for p in wanted if p not in {w.name for w in on}]
        if unknown:
            raise WheelsError(f"{', '.join(unknown)}: not built for {self.platform} by {self.manifest_path.name} "
                              f"(it builds: {' '.join(w.name for w in on) or 'nothing'})")
        return [w for w in on if w.name in wanted]

    def retagged(self) -> list:
        """[(PromisedWheel, target)] of this platform taken from PyPI's official wheels ([wheel.retag])."""
        return [(w, t) for w, t in self.manifest.promised(self.platform) if w.retag_source(t)]

    def targets(self, packages=None) -> list:
        """Target keys of this platform forge builds the wheels for, in TARGETS order."""
        need = {t for w in self.wheels(packages) for t in w.built_targets if cmw.on_platform(t, self.platform)}
        return [t for t in cmw.TARGETS if t in need]

    def recipe_dir(self, wheel) -> Path:
        path = (self.manifest_path.parent / wheel.recipe).resolve()
        meta = recipe_meta(path / "meta.yaml")
        if cmw.parse_version(meta.get("version", "")) != cmw.parse_version(wheel.version):
            raise WheelsError(f"{path}/meta.yaml builds version {meta.get('version')!r}, "
                              f"{self.manifest_path.name} promises {wheel.name} {wheel.version}")
        if meta.get("number") != str(self.manifest.build_tag):
            raise WheelsError(f"{path}/meta.yaml has build number {meta.get('number')!r}, "
                              f"{self.manifest_path.name} has build_tag {self.manifest.build_tag}")
        if cmw.canonical(meta.get("name", "")) != wheel.name:
            raise WheelsError(f"{path}/meta.yaml builds {meta.get('name')!r}, not {wheel.name}")
        if any(cmw.platform_of(t) == "ios" for t in wheel.built_targets) and \
                meta.get("ios_deployment_target") != self.ios_deployment_target_text:
            # forge's compile_env() starts from an empty environment, so an exported
            # IPHONEOS_DEPLOYMENT_TARGET never reaches rustc and the slices would need iOS 10.0.
            raise WheelsError(f"{path}/meta.yaml: build.script_env sets IPHONEOS_DEPLOYMENT_TARGET "
                              f"{meta.get('ios_deployment_target')!r}, {self.manifest_path.name} has "
                              f"ios_deployment_target {self.ios_deployment_target_text!r} (set it in the "
                              f"recipe's iOS branch: forge passes no outer environment to the build)")
        if meta.get("url", wheel.sdist_url) != wheel.sdist_url:
            raise WheelsError(f"{path}/meta.yaml builds {meta['url']}, {self.manifest_path.name} has sdist_url "
                              f"{wheel.sdist_url} (forge would download it itself, unchecked)")
        return path

    def needs_openssl(self, packages=None) -> bool:
        return any(recipe_meta(self.recipe_dir(w) / "meta.yaml").get("openssl") for w in self.wheels(packages))


def recipe_meta(path: Path) -> dict:
    """package.name, package.version, build.number, source.url, whether requirements.host lists openssl
    and build.script_env's IPHONEOS_DEPLOYMENT_TARGET (``ios_deployment_target``).

    A line-based read of our own forge recipes (no YAML parser in the stdlib). Lines that are
    comments (including the ``# {% if %}`` Jinja branches) are skipped, so a value set in any
    branch counts.
    """
    out, section, sub = {}, "", ""
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            section, sub = line.split(":", 1)[0].strip(), ""
            continue
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))
        if indent == 2 and stripped.endswith(":"):
            sub = stripped[:-1]
            continue
        m = re.match(r"^(\w+):\s*['\"]?([^'\"#\s]+)['\"]?", stripped)
        if section == "package" and indent == 2 and m and m.group(1) in ("name", "version"):
            out[m.group(1)] = m.group(2)
        elif section == "build" and indent == 2 and m and m.group(1) == "number":
            out["number"] = m.group(2)
        elif section == "source" and indent == 2 and m and m.group(1) == "url":
            out["url"] = m.group(2)
        elif section == "build" and sub == "script_env" and indent == 4 and m \
                and m.group(1) == "IPHONEOS_DEPLOYMENT_TARGET":
            out["ios_deployment_target"] = m.group(2)
        elif section == "requirements" and sub == "host" and re.match(r"^-\s*openssl(\s|$)", stripped):
            out["openssl"] = stripped[1:].strip()
    return out


file_sha256 = cmw.file_sha256


def pinned_version(pyproject: Path, name: str) -> str | None:
    """The ``==`` pin of ``name`` in pyproject (dependencies or [tool.flet.<os>].dependencies)."""
    project = cmw.load_project(pyproject)
    for req in project.common + project.android + project.ios:
        if req.key == cmw.canonical(name):
            specs = req.spec.specs
            if len(specs) == 1 and specs[0].op == "==" and not specs[0].wild:
                return specs[0].ver
    return None


def openssl_spec(ctx: Ctx) -> tuple:
    """(version, platform table) of [openssl]."""
    o = ctx.data.get("openssl") or {}
    spec = o.get(ctx.platform)
    if not o.get("version") or not isinstance(spec, dict):
        raise WheelsError(f"{ctx.manifest_path.name}: no [openssl] / [openssl.{ctx.platform}]")
    return str(o["version"]), spec


def openssl_targets(ctx: Ctx) -> list:
    """The targets forge's make_dep_wheels walks: ANDROID_ABIS (setup.sh exports it) or all iOS slices."""
    if ctx.platform == "android":
        abis = os.environ.get("ANDROID_ABIS", "").split()
        return abis or ctx.targets()
    return list(cmw.IOS_DEFAULT_ARCHS)


# ============================================================================ downloads
def download_verified(url: str, dest: Path, sha256: str, attempts: int = 4) -> None:
    """Download ``url`` to ``dest`` unless an identical file is there; fail unless sha256 matches."""
    dest = Path(dest)
    if dest.is_file():
        if file_sha256(dest) == sha256:
            log(f"ok (already present) {dest.name}")
            return
        log(f"{dest.name}: present but its sha256 differs; downloading again")
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h, last = hashlib.sha256(), None
    for attempt in range(attempts):
        h, last = hashlib.sha256(), None
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as out:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                    out.write(chunk)
            break
        except urllib.error.HTTPError as e:
            last = e
            if 400 <= e.code < 500 and e.code != 429:
                break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
        if attempt + 1 < attempts:
            time.sleep(2 * (attempt + 1))
    if last is not None:
        part.unlink(missing_ok=True)
        raise WheelsError(f"GET {url} failed: {last}")
    got = h.hexdigest()
    if got != sha256:
        part.unlink(missing_ok=True)
        raise WheelsError(f"{url}: sha256 {got} does not match the pinned {sha256}")
    os.replace(part, dest)
    log(f"ok {dest.name} sha256 {got}")


def fetch_plan(ctx: Ctx, packages, dest: Path, hexagon_dest: Path | None = None) -> list:
    """[(url, path, sha256)] for the support tarball, OpenSSL (when a recipe needs it), the OpenCL sources and
    the Hexagon SDK (the Android engine; the SDK into ``hexagon_dest``, default ``dest``) and the sdists."""
    tc = ctx.toolchain
    tarball = f"python-{ctx.platform}-mobile-forge-{ctx.py_full}.tar.gz"
    support_sha = (tc.get("support_sha256") or {}).get(ctx.platform)
    if not support_sha:
        raise WheelsError(f"{ctx.manifest_path.name}: no toolchain.support_sha256.{ctx.platform}")
    items = [(PYTHON_BUILD_URL.format(release=tc["python_build_release"], file=tarball), dest / tarball, support_sha)]
    if ctx.needs_openssl(packages):
        _version, spec = openssl_spec(ctx)
        for target in openssl_targets(ctx):
            asset = (spec.get("assets") or {}).get(target)
            if not asset:
                raise WheelsError(f"{ctx.manifest_path.name}: no OpenSSL asset for {target}")
            url = GITHUB_ASSET_URL.format(repo=spec["repo"], tag=spec["tag"], file=asset["file"])
            items.append((url, dest / asset["file"], asset["sha256"]))
    if needs_opencl(ctx, packages):
        for source in opencl_sources(ctx).values():
            items.append((source["url"], dest / source["file"], source["sha256"]))
    if needs_hexagon_sdk(ctx, packages):
        sdk = hexagon_spec(ctx.data, ctx.manifest_path.name)["sdk"]
        items.append((sdk["url"], Path(hexagon_dest or dest) / sdk["file"], sdk["sha256"]))
    lock_path = ctx.pyproject.parent / "uv.lock"
    lock = cmw.load_uv_lock_sdists(lock_path)
    for w in ctx.wheels(packages):
        entry = lock.get((w.name, w.version))
        if (entry is None or not entry[0]) and w.sdist_url:
            # a device-only pin (llama-cpp-python) is in no uv.lock; check_manifest_pins allows that
            entry = (w.sdist_url, w.sdist_sha256)
        if entry is None or not entry[0]:
            raise WheelsError(f"{lock_path}: no sdist for {w.name} {w.version}")
        url, locked = entry
        if locked != w.sdist_sha256:
            raise WheelsError(f"{w.name} {w.version}: uv.lock sdist sha256 {locked} != wheelhouse.toml {w.sdist_sha256}")
        # forge's PythonPackageBuilder reads downloads/<recipe package.name>-<version>.tar.gz, a recipe with a
        # source.url (flet-libffmpeg) downloads/<the url's file name>
        meta = recipe_meta(ctx.recipe_dir(w) / "meta.yaml")
        name = meta["url"].rsplit("/", 1)[-1] if meta.get("url") else f"{meta['name']}-{w.version}.tar.gz"
        items.append((url, dest / name, w.sdist_sha256))
    return items


# ============================================================================ OpenSSL staging
def _tar_rel(name: str) -> str:
    return name[2:] if name.startswith("./") else name


def extract_static_openssl(tarball: Path, dest: Path, version: str) -> None:
    """Unpack only include/ and lib/lib{crypto,ssl}.a, so openssl-sys can only link statically."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    keep_libs = {"lib/libcrypto.a", "lib/libssl.a"}
    with tarfile.open(tarball, "r:gz") as tf:
        members = []
        for m in tf.getmembers():
            rel = _tar_rel(m.name)
            if not (rel.startswith("include/") or rel in keep_libs):
                continue
            if cmw.unsafe_member_name(rel):
                raise WheelsError(f"{tarball.name}: unsafe member {m.name}")
            if m.isfile() or m.isdir():
                members.append(m)
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tf.extractall(dest, members=members, **kwargs)
    missing = [p for p in sorted(keep_libs) if not (dest / p).is_file()]
    header = dest / "include" / "openssl" / "opensslv.h"
    if missing or not header.is_file():
        raise WheelsError(f"{tarball.name}: missing {missing or [str(header.relative_to(dest))]}")
    if f'OPENSSL_VERSION_STR "{version}"' not in re.sub(r"\s+", " ", header.read_text(encoding="utf-8")):
        raise WheelsError(f"{tarball.name}: opensslv.h is not OpenSSL {version}")
    files = [p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file() or p.is_symlink()]
    leftovers = sorted(f for f in files if not f.startswith("include/") and f not in keep_libs)
    if leftovers:
        raise WheelsError(f"{tarball.name}: unexpected files after extraction: {leftovers[:5]}")


def rewrite_versions(versions: Path, version: str, build: str) -> None:
    """Point the support tree's VERSIONS openssl line (``openssl:`` / ``OpenSSL:``) at version-build."""
    text = versions.read_text(encoding="utf-8")
    new, n = re.subn(r"(?im)^(openssl):[ \t]*\S+[ \t]*$", lambda m: f"{m.group(1)}: {version}-{build}", text)
    if n != 1:
        raise WheelsError(f"{versions}: expected one openssl line, found {n}")
    versions.write_text(new, encoding="utf-8")


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.relative_to(directory)
    except ValueError:
        return False
    return True


def shadow_openssl_archives(support: Path, staged) -> list:
    """Every lib{crypto,ssl}.a in the support tree outside the ``staged`` OpenSSL directories."""
    keep = [Path(d).resolve() for d in staged]
    found = []
    for path in sorted(Path(support).rglob("lib*.a")):
        if path.name in OPENSSL_ARCHIVES and not any(_is_within(path.parent.resolve() / path.name, k) for k in keep):
            found.append(path)
    return found


def remove_shadow_openssl(support: Path, staged) -> list:
    """Delete the static OpenSSL archives the support tree ships outside the staged directories.

    forge links Rust with ``CARGO_TARGET_<triple>_RUSTFLAGS=" -L{prefix}/lib ..."`` and cargo puts
    RUSTFLAGS before the build scripts' ``-L native=$OPENSSL_DIR/lib``, so openssl-sys's
    ``-l static=crypto`` / ``static=ssl`` take the first libcrypto.a / libssl.a on that path. On
    Android {prefix}/lib is install/android/<abi>/python-3.13.x/lib, which holds CPython's own
    static OpenSSL 3.0.x: cryptography got compiled against the staged 3.5.9 headers but linked
    3.0.21, the 3.2+ symbols (OSSL_get_max_threads, ...) stayed undefined and dlopen failed on the
    device. The old openssl-3.0.x-*/lib archives go too, so exactly the staged pair is left. Shared
    libraries (libcrypto_python.so for CPython's _ssl / _hashlib) are kept.
    """
    removed = []
    for path in shadow_openssl_archives(support, staged):
        path.unlink()
        removed.append(path)
    return removed


def check_openssl_wheel(path: Path) -> None:
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
    payload = [n for n in names if ".dist-info/" not in n]
    bad = [n for n in payload if not (n.startswith("opt/include/") or n in ("opt/lib/libcrypto.a", "opt/lib/libssl.a"))]
    if bad or "opt/lib/libcrypto.a" not in payload or "opt/lib/libssl.a" not in payload:
        raise WheelsError(f"{path.name}: unexpected contents {bad[:5] or payload[:5]}")


def cmd_stage_openssl(ctx: Ctx, args) -> None:
    if not ctx.needs_openssl(args.packages):
        log("no recipe of these packages needs openssl; nothing to stage")
        return
    version, spec = openssl_spec(ctx)
    build = str(spec["build"])
    env_var = "MOBILE_FORGE_ANDROID_SUPPORT_PATH" if ctx.platform == "android" else "MOBILE_FORGE_IOS_SUPPORT_PATH"
    support = Path(os.environ.get(env_var) or "")
    if not str(support) or not (support / "support").is_dir():
        raise WheelsError(f"{env_var} does not point at an extracted support tree (source setup.sh first)")
    os_name = SUPPORT_OS[ctx.platform]
    downloads = Path(args.downloads)
    staged = []
    for target in openssl_targets(ctx):
        asset = spec["assets"][target]
        tarball = downloads / asset["file"]
        if not tarball.is_file() or file_sha256(tarball) != asset["sha256"]:
            raise WheelsError(f"{tarball}: missing or its sha256 differs from the manifest (run fetch)")
        dest = support / "install" / os_name / target / f"openssl-{version}-{build}"
        extract_static_openssl(tarball, dest, version)
        staged.append(dest)
        log(f"staged static OpenSSL {version} for {target} in {dest}")
    for path in remove_shadow_openssl(support, staged):
        log(f"removed {path.relative_to(support).as_posix()}: a static OpenSSL other than the staged {version} "
            f"(forge's cargo -L {{prefix}}/lib comes before OPENSSL_DIR/lib, so it would be linked instead)")
    left = shadow_openssl_archives(support, staged)
    if left:
        raise WheelsError(f"static OpenSSL archives other than the staged {version} remain in {support}: "
                          f"{[p.relative_to(support).as_posix() for p in left]}")
    rewrite_versions(support / "support" / ctx.py_short / os_name / "VERSIONS", version, build)
    forge = Path(args.forge)
    dist = forge / "dist"
    for old in sorted(dist.glob("openssl-*.whl")):
        log(f"removing {old.name}")
        old.unlink()
    subprocess.run([sys.executable, "-m", "make_dep_wheels", os_name], cwd=forge, check=True)
    for target in openssl_targets(ctx):
        whl = dist / f"openssl-{version}-{build}-py3-none-{cmw.TARGETS[target].label}.whl"
        if not whl.is_file():
            raise WheelsError(f"make_dep_wheels did not produce {whl.name}")
        check_openssl_wheel(whl)
        log(f"ok {whl.name}")


# ============================================================================ OpenCL staging (Android)
#: The package whose Android arm64 build links the optional OpenCL backend (libggml-opencl).
OPENCL_PACKAGE = "llama-cpp-python"
OPENCL_SONAME = "libOpenCL.so"


def opencl_sources(ctx: Ctx) -> dict:
    """{"headers": {...}, "icd_loader": {...}} of [opencl] (url, sha256, file)."""
    spec = ctx.data.get("opencl") or {}
    out = {}
    for key in ("headers", "icd_loader"):
        item = spec.get(key)
        if not isinstance(item, dict) or not all(item.get(k) for k in ("url", "sha256", "file")):
            raise WheelsError(f"{ctx.manifest_path.name}: [opencl] needs {key} = {{url, sha256, file}}")
        out[key] = item
    return out


def opencl_abis(ctx: Ctx) -> list:
    return [str(a) for a in (ctx.data.get("opencl") or {}).get("abis") or []]


def needs_opencl(ctx: Ctx, packages=None) -> bool:
    """Android builds of OPENCL_PACKAGE link the OpenCL backend for [opencl] abis."""
    if ctx.platform != "android" or not opencl_abis(ctx):
        return False
    return OPENCL_PACKAGE in {w.name for w in ctx.wheels(packages)}


def _ndk_sysroot(ndk: Path) -> Path:
    found = sorted((Path(ndk) / "toolchains" / "llvm" / "prebuilt").glob("*/sysroot"))
    if len(found) != 1:
        raise WheelsError(f"{ndk}: expected one toolchains/llvm/prebuilt/<host>/sysroot, found {found}")
    return found[0]


def _extract_tree(tarball: Path, dest: Path) -> Path:
    """Unpack a GitHub tag archive into ``dest``; returns its single top-level directory."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with tarfile.open(tarball, "r:gz") as tf:
        for m in tf.getmembers():
            if cmw.unsafe_member_name(_tar_rel(m.name)) or not (m.isfile() or m.isdir()):
                raise WheelsError(f"{tarball.name}: unexpected member {m.name}")
        kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tf.extractall(dest, **kwargs)
    tops = [p for p in dest.iterdir() if p.is_dir()]
    if len(tops) != 1:
        raise WheelsError(f"{tarball.name}: expected one top-level directory, found {[p.name for p in tops]}")
    return tops[0]


def check_opencl_stub(path: Path, target: str) -> None:
    """The link-time libOpenCL.so: the target's ELF machine and SONAME libOpenCL.so (a NEEDED the
    vendor's /vendor/lib64/libOpenCL.so satisfies; libOpenCL.so.1 would never be found there)."""
    elf = parse_elf(Path(path).read_bytes())
    if elf["machine"] != ELF_MACHINE[target]:
        raise WheelsError(f"{path}: ELF machine {elf['machine']} is not {target}")
    if elf["soname"] != OPENCL_SONAME:
        raise WheelsError(f"{path}: SONAME {elf['soname']!r}, expected {OPENCL_SONAME!r}")


def cmd_stage_opencl(ctx: Ctx, args) -> None:
    """Put the OpenCL headers into the NDK sysroot and a libOpenCL.so built from the Khronos ICD
    loader into sysroot/usr/lib/<triple>/ for each [opencl] ABI, so ggml-opencl's
    find_package(OpenCL) finds both inside forge's NDK cross build. Link-time only: the loader
    never ships (verify-native checks the wheel holds exactly the profile's libraries)."""
    if not needs_opencl(ctx, args.packages):
        log("no Android OpenCL backend in these packages; nothing to stage")
        return
    sources = opencl_sources(ctx)
    downloads, work = Path(args.downloads), Path(args.work)
    for key, source in sources.items():
        tarball = downloads / source["file"]
        if not tarball.is_file() or file_sha256(tarball) != source["sha256"]:
            raise WheelsError(f"{tarball}: missing or its sha256 differs from the manifest (run fetch)")
    headers = _extract_tree(downloads / sources["headers"]["file"], work / "headers")
    loader = _extract_tree(downloads / sources["icd_loader"]["file"], work / "icd-loader")
    if not (headers / "CL" / "cl.h").is_file():
        raise WheelsError(f"{headers}: no CL/cl.h")
    ndk = Path(args.ndk)
    sysroot = _ndk_sysroot(ndk)
    include = sysroot / "usr" / "include" / "CL"
    if include.exists():
        shutil.rmtree(include)
    shutil.copytree(headers / "CL", include)
    log(f"OpenCL headers -> {include}")
    toolchain = ndk / "build" / "cmake" / "android.toolchain.cmake"
    for target in opencl_abis(ctx):
        if target not in NDK_TRIPLE:
            raise WheelsError(f"[opencl] abis: {target} is not an Android ABI")
        api = cmw.TARGETS[target].max_version[0]
        build = work / f"icd-loader-build-{target}"
        if build.exists():
            shutil.rmtree(build)
        subprocess.run(["cmake", "-S", str(loader), "-B", str(build), f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
                        f"-DANDROID_ABI={target}", f"-DANDROID_PLATFORM=android-{api}", "-DCMAKE_BUILD_TYPE=Release",
                        f"-DOPENCL_ICD_LOADER_HEADERS_DIR={headers}", "-DBUILD_TESTING=OFF",
                        "-DENABLE_OPENCL_LAYERINFO=OFF", "-DCMAKE_PLATFORM_NO_VERSIONED_SONAME=ON"], check=True)
        subprocess.run(["cmake", "--build", str(build), "--target", "OpenCL", "--parallel"], check=True)
        built = sorted(p for p in build.rglob("libOpenCL.so") if p.is_file() and not p.is_symlink())
        if len(built) != 1:
            raise WheelsError(f"{build}: expected one libOpenCL.so, found {[str(p) for p in built]}")
        check_opencl_stub(built[0], target)
        dest = sysroot / "usr" / "lib" / NDK_TRIPLE[target] / OPENCL_SONAME
        shutil.copy2(built[0], dest)
        log(f"ok {dest} (Khronos ICD loader, SONAME {OPENCL_SONAME}, link-time only)")


# ============================================================================ Hexagon SDK staging (Android)
#: The package whose Android arm64 build carries the optional NPU backend (libggml-hexagon).
HEXAGON_PACKAGE = "llama-cpp-python"
#: The only ABI the recipe builds it for (the arm64 branch of recipes/llama-cpp-python/meta.yaml).
HEXAGON_ABIS = ("arm64-v8a",)
#: The CMake initial cache stage-hexagon writes under the NDK and the arm64 recipe loads with
#: -C{NDK_ROOT}/<this>: GGML_HEXAGON ON + the SDK paths, or OFF (wheelhouse.toml [hexagon] enabled = false).
HEXAGON_INIT_CACHE = "glossarion/hexagon-init.cmake"
#: The package data file a build with libggml-hexagon installs (mobile.patch 10.; npu_backend_shipped() reads it).
NPU_MARKER = "llama_cpp/npu-backend.txt"
#: The HTP skeletons (Hexagon DSP ELF files, EM_QDSP6) may not ship (the Hexagon SDK licence): the app downloads
#: them from llama.cpp's release ([hexagon] skeleton_*). Any file that looks like one fails the checks.
HTP_NAME = re.compile(r"^libggml-htp|\.so\.dsp$")
EM_QDSP6 = 164


def hexagon_spec(data: dict, where: str = "wheelhouse.toml") -> dict | None:
    """[hexagon] of the manifest when enabled ({abis, version, tools, htp_archs, sdk: {url, sha256, file},
    skeletons: hexagon_skeleton_pins()}),
    None when it is switched off (enabled = false, or no table). Raises WheelsError on a bad table."""
    spec = data.get("hexagon")
    if spec is None:
        return None
    if not isinstance(spec, dict) or not isinstance(spec.get("enabled"), bool):
        raise WheelsError(f"{where}: [hexagon] needs enabled = true or false")
    if not spec["enabled"]:
        return None
    abis = spec.get("abis")
    if not isinstance(abis, list) or tuple(abis) != HEXAGON_ABIS:
        raise WheelsError(f"{where}: [hexagon] abis must be {list(HEXAGON_ABIS)} (only the recipe's arm64 branch "
                          f"loads the Hexagon initial cache), got {abis!r}")
    archs = spec.get("htp_archs")
    if not isinstance(archs, list) or not archs or len(set(archs)) != len(archs) or \
            not all(isinstance(a, str) and re.fullmatch(r"v\d+", a) for a in archs):
        raise WheelsError(f"{where}: [hexagon] htp_archs must be distinct HTP arch names like \"v79\", got {archs!r}")
    for key in ("version", "tools"):
        if not isinstance(spec.get(key), str) or not re.fullmatch(r"[0-9][0-9.]*", spec[key]):
            raise WheelsError(f"{where}: [hexagon] {key} must be a version string, got {spec.get(key)!r}")
    sdk = spec.get("sdk")
    if not isinstance(sdk, dict) or not all(isinstance(sdk.get(k), str) and sdk[k] for k in ("url", "sha256", "file")):
        raise WheelsError(f"{where}: [hexagon] needs sdk = {{url, sha256, file}}")
    if not re.fullmatch(r"[0-9a-f]{64}", sdk["sha256"]) or not sdk["url"].startswith("https://") or \
            "/" in sdk["file"] or not sdk["file"].endswith(".tar.xz"):
        raise WheelsError(f"{where}: [hexagon] sdk: an https url, 64 lowercase hex digits and a .tar.xz file name")
    return {"abis": tuple(abis), "version": spec["version"], "tools": spec["tools"], "htp_archs": tuple(archs),
            "sdk": dict(sdk), "skeletons": hexagon_skeleton_pins(data, where)}


def hexagon_skeleton_pins(data: dict, where: str = "wheelhouse.toml") -> dict:
    """[hexagon]'s pins of the HTP skeletons the app downloads (read whether or not the backend is enabled), in
    the shape of the patched loader's npu_skeleton_source(): {release, commit, url, size, sha256, files: {arch:
    {name, member, size, sha256}}} with one file per htp_archs entry. Raises WheelsError on a bad table."""
    spec = data.get("hexagon") or {}
    archive, files = spec.get("skeleton_archive"), spec.get("skeleton_files")
    sha = re.compile(r"[0-9a-f]{64}")

    def sized(entry) -> bool:
        return isinstance(entry.get("size"), int) and not isinstance(entry["size"], bool) and entry["size"] > 0 \
            and isinstance(entry.get("sha256"), str) and bool(sha.fullmatch(entry["sha256"]))

    release, commit = spec.get("skeleton_release"), spec.get("skeleton_commit")
    if not (isinstance(release, str) and re.fullmatch(r"b\d+", release)) or \
            not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise WheelsError(f"{where}: [hexagon] needs skeleton_release (a llama.cpp tag like \"b12387\") and "
                          f"skeleton_commit (its 40-digit commit)")
    if not isinstance(archive, dict) or not sized(archive) or not isinstance(archive.get("url"), str) or \
            not archive["url"].startswith(f"https://github.com/ggml-org/llama.cpp/releases/download/{release}/"):
        raise WheelsError(f"{where}: [hexagon] skeleton_archive needs a url of llama.cpp's {release} release, "
                          f"a size and a sha256")
    if not isinstance(files, dict) or sorted(files) != sorted(spec.get("htp_archs") or ()):
        raise WheelsError(f"{where}: [hexagon.skeleton_files] must name exactly the htp_archs "
                          f"{spec.get('htp_archs')}, got {sorted(files) if isinstance(files, dict) else files!r}")
    out = {}
    for arch, entry in sorted(files.items()):
        name = f"libggml-htp-{arch}.so"
        if not isinstance(entry, dict) or entry.get("name") != name or not sized(entry) or \
                not (isinstance(entry.get("member"), str) and entry["member"].endswith(f"/lib/{name}")):
            raise WheelsError(f"{where}: [hexagon.skeleton_files] {arch} needs name = \"{name}\", a member "
                              f"ending in /lib/{name}, a size and a sha256")
        out[arch] = {k: entry[k] for k in ("name", "member", "size", "sha256")}
    return {"release": release, "commit": commit, "url": archive["url"], "size": archive["size"],
            "sha256": archive["sha256"], "files": out}


def hexagon_targets(ctx: Ctx) -> dict:
    """{target: HTP archs} of the targets whose llama-cpp-python wheel carries the NPU backend ({} when off)."""
    spec = hexagon_spec(ctx.data, ctx.manifest_path.name)
    if spec is None:
        return {}
    built = {t for w in ctx.manifest.wheels if w.name == HEXAGON_PACKAGE for t in w.built_targets}
    return {t: spec["htp_archs"] for t in spec["abis"] if t in built}


def builds_hexagon_recipe(ctx: Ctx, packages=None) -> bool:
    """This Android run builds the llama-cpp-python arm64 wheel, whose recipe loads the Hexagon initial cache
    (written whether the backend is on or off)."""
    if ctx.platform != "android" or HEXAGON_PACKAGE not in {w.name for w in ctx.wheels(packages)}:
        return False
    return any("arm64-v8a" in w.built_targets for w in ctx.wheels(packages) if w.name == HEXAGON_PACKAGE)


def needs_hexagon_sdk(ctx: Ctx, packages=None) -> bool:
    return builds_hexagon_recipe(ctx, packages) and hexagon_spec(ctx.data, ctx.manifest_path.name) is not None


def hexagon_init_cache(spec: dict | None, sdk_root: Path | None = None, tools_root: Path | None = None) -> str:
    """The CMake initial cache (cmake -C) of the arm64 llama-cpp-python build: what ggml-hexagon's CMakeLists
    and llama.cpp's snapdragon preset (docs/backend/snapdragon/CMakeUserPresets.json) set, or GGML_HEXAGON OFF."""
    head = "# Written by src/mobile/ci/wheels/wheels.py stage-hexagon (wheelhouse.toml [hexagon]); loaded with -C\n"
    if spec is None:
        return head + 'set(GGML_HEXAGON OFF CACHE BOOL "" FORCE)\n'
    return (head + 'set(GGML_HEXAGON ON CACHE BOOL "" FORCE)\n'
            f'set(HEXAGON_SDK_ROOT "{Path(sdk_root).as_posix()}" CACHE PATH "" FORCE)\n'
            f'set(HEXAGON_TOOLS_ROOT "{Path(tools_root).as_posix()}" CACHE PATH "" FORCE)\n'
            'set(PREBUILT_LIB_DIR "android_aarch64" CACHE STRING "" FORCE)\n')


def extract_hexagon_sdk(tarball: Path, dest: Path, sha256: str) -> Path:
    """Unpack the SDK tarball into ``dest`` once per tarball (a marker holds its sha256); returns the SDK root
    (the single top-level directory, else ``dest``). Links are allowed only inside the tree (tarfile's data
    filter), so a crafted archive cannot write outside ``dest``."""
    marker = dest / ".glossarion-sdk-sha256"
    if not (marker.is_file() and marker.read_text(encoding="utf-8").strip() == sha256):
        if not hasattr(tarfile, "data_filter"):
            raise WheelsError("this Python's tarfile has no data filter (need 3.11.4+ / 3.12+) to unpack the SDK safely")
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        try:
            with tarfile.open(tarball, "r:xz") as tf:
                for m in tf.getmembers():
                    if cmw.unsafe_member_name(_tar_rel(m.name)):
                        raise WheelsError(f"{tarball.name}: unsafe member {m.name}")
                tf.extractall(dest, filter="data")
        except tarfile.TarError as e:  # the data filter's refusals (links out of the tree, ...) and bad archives
            raise WheelsError(f"{tarball.name}: {type(e).__name__}: {e}") from e
        marker.write_text(sha256 + "\n", encoding="utf-8")
    tops = [p for p in dest.iterdir() if not p.name.startswith(".glossarion")]
    return tops[0] if len(tops) == 1 and tops[0].is_dir() else dest


def cmd_stage_hexagon(ctx: Ctx, args) -> None:
    """Write the arm64 llama-cpp-python build's CMake initial cache under the NDK (--ndk): with [hexagon]
    enabled, after checking and unpacking the SDK tarball (--downloads, fetched by `fetch`) into --work;
    switched off, GGML_HEXAGON OFF without downloading anything."""
    if not builds_hexagon_recipe(ctx, args.packages):
        log("no Android arm64 llama-cpp-python build in these packages; nothing to stage")
        return
    spec = hexagon_spec(ctx.data, ctx.manifest_path.name)
    init = Path(args.ndk) / HEXAGON_INIT_CACHE
    init.parent.mkdir(parents=True, exist_ok=True)
    if spec is None:
        init.write_text(hexagon_init_cache(None), encoding="utf-8")
        log(f"[hexagon] is switched off: {init} sets GGML_HEXAGON OFF (no SDK, no NPU backend)")
        return
    sdk = spec["sdk"]
    tarball = Path(args.downloads) / sdk["file"]
    if not tarball.is_file() or file_sha256(tarball) != sdk["sha256"]:
        raise WheelsError(f"{tarball}: missing or its sha256 differs from the manifest (run fetch)")
    root = extract_hexagon_sdk(tarball, Path(args.work) / f"hexagon-sdk-{spec['version']}", sdk["sha256"])
    tools = root / "tools" / "HEXAGON_Tools" / spec["tools"]
    for need in (root / "build" / "cmake" / "hexagon_fun.cmake", tools):
        if not need.exists():
            raise WheelsError(f"{tarball.name}: no {need.relative_to(root.parent).as_posix()} after extraction "
                              f"(is it Hexagon SDK {spec['version']} with tools {spec['tools']}?)")
    init.write_text(hexagon_init_cache(spec, root, tools), encoding="utf-8")
    log(f"ok Hexagon SDK {spec['version']} in {root} (tools {spec['tools']}); {init}: GGML_HEXAGON ON "
        f"(no HTP skeletons are built; the app downloads llama.cpp {spec['skeletons']['release']}'s)")


# ============================================================================ ANE (iOS NPU backend)
#: The package whose iOS build carries the optional NPU backend (libggml-ane, patches/ane-backend.patch).
ANE_PACKAGE = "llama-cpp-python"
#: [ane] targets must be exactly these (the recipe's iOS branch loads the initial cache in every slice).
ANE_TARGETS = ("iphoneos.arm64", "iphonesimulator.arm64", "iphonesimulator.x86_64")
#: The CMake initial cache stage-ane writes into each Python.xcframework slice; the iOS recipe loads it with
#: -C{HOST_PYTHON_HOME}/<this> (forge's HOST_PYTHON_HOME is the slice of the sdk/arch being built).
ANE_INIT_CACHE = "glossarion/ane-init.cmake"
#: The Python.xcframework slices forge's HOST_PYTHON_HOME points at (forge cross.py XCFRAMEWORK_SLICES).
ANE_XCFRAMEWORK_SLICES = ("ios-arm64", "ios-arm64_x86_64-simulator")
ANE_LIB = "libggml-ane"
#: The symbols the loader looks up in libggml-ane (mobile.patch 14.); verify-native checks they are exported.
ANE_EXPORTS = ("ggml_backend_ane_reg", "ggml_backend_ane_collect_shapes", "ggml_backend_ane_set_kv_buckets",
               "glossarion_ane_probe", "glossarion_ane_selftest", "glossarion_ane_freeze",
               "glossarion_ane_set_cpu_threads", "glossarion_ane_get_stats", "glossarion_ane_reset_stats")
#: The only sibling libraries libggml-ane may link.
ANE_SIBLINGS = ("libggml-base", "libggml-cpu")
#: Apple's private frameworks may only be dlopened at run time (the ANE's AppleNeuralEngine): no load command.
PRIVATE_FRAMEWORKS = "/System/Library/PrivateFrameworks/"
#: What llama_cpp/npu-backend.txt says on each platform (the loader's npu_backend_name() reads it).
NPU_MARKER_TEXT = {"android": "libggml-hexagon.so", "ios": "libggml-ane.dylib"}


def ane_spec(data: dict, where: str = "wheelhouse.toml") -> dict | None:
    """[ane] of the manifest when enabled ({targets, pr, commit}), None when it is switched off (enabled = false,
    or no table). Raises WheelsError on a bad table."""
    spec = data.get("ane")
    if spec is None:
        return None
    if not isinstance(spec, dict) or not isinstance(spec.get("enabled"), bool):
        raise WheelsError(f"{where}: [ane] needs enabled = true or false")
    if not spec["enabled"]:
        return None
    targets = spec.get("targets")
    if not isinstance(targets, list) or tuple(targets) != ANE_TARGETS:
        raise WheelsError(f"{where}: [ane] targets must be {list(ANE_TARGETS)} (the recipe's iOS branch loads the "
                          f"ANE initial cache in every slice), got {targets!r}")
    pr, commit = spec.get("pr"), spec.get("commit")
    if not (isinstance(pr, int) and not isinstance(pr, bool) and pr > 0) or \
            not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{7,40}", commit)):
        raise WheelsError(f"{where}: [ane] needs pr (llama.cpp's pull request number) and commit (its hex commit)")
    return {"targets": tuple(targets), "pr": pr, "commit": commit}


def ane_targets(ctx: Ctx) -> tuple:
    """The iOS targets whose llama-cpp-python wheel carries libggml-ane (() when [ane] is switched off)."""
    spec = ane_spec(ctx.data, ctx.manifest_path.name)
    if spec is None:
        return ()
    built = {t for w in ctx.manifest.wheels if w.name == ANE_PACKAGE for t in w.built_targets}
    return tuple(t for t in spec["targets"] if t in built)


def builds_ane_recipe(ctx: Ctx, packages=None) -> bool:
    """This iOS run builds the llama-cpp-python wheel, whose recipe loads the ANE initial cache (written whether the
    backend is on or off)."""
    if ctx.platform != "ios" or ANE_PACKAGE not in {w.name for w in ctx.wheels(packages)}:
        return False
    return any(cmw.platform_of(t) == "ios" for w in ctx.wheels(packages) if w.name == ANE_PACKAGE
               for t in w.built_targets)


def ane_init_cache(enabled: bool) -> str:
    """The CMake initial cache (cmake -C) of the iOS llama-cpp-python build: GGML_ANE ON or OFF."""
    return ("# Written by src/mobile/ci/wheels/wheels.py stage-ane (wheelhouse.toml [ane]); loaded with -C\n"
            f'set(GGML_ANE {"ON" if enabled else "OFF"} CACHE BOOL "" FORCE)\n')


def forge_ane_errors(forge_dir: Path) -> list:
    """What the recipe's -C{HOST_PYTHON_HOME}/glossarion/ane-init.cmake relies on in the mobile-forge checkout: build.py
    formats script_env with a "HOST_PYTHON_HOME" key, and cross.py's XCFRAMEWORK_SLICES maps every [ane] target to
    one of ANE_XCFRAMEWORK_SLICES (where stage-ane writes) and uses them all. [] when it holds."""
    src = Path(forge_dir) / "src" / "forge"
    errors = []
    try:
        build = (src / "build.py").read_text(encoding="utf-8")
        cross = (src / "cross.py").read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{src}: cannot read forge's build.py / cross.py ({exc})"]
    if not re.search(r'''["']HOST_PYTHON_HOME["']\s*:''', build) or ".format(**script_vars)" not in build:
        errors.append(f"{src / 'build.py'}: script_env is no longer formatted with a HOST_PYTHON_HOME key (the recipe's "
                      f"-C{{HOST_PYTHON_HOME}}/{ANE_INIT_CACHE} needs it)")
    slices = {}
    try:
        for node in ast.walk(ast.parse(cross)):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "XCFRAMEWORK_SLICES"
                                                    for t in node.targets):
                slices = ast.literal_eval(node.value)
    except (SyntaxError, ValueError) as exc:
        errors.append(f"{src / 'cross.py'}: XCFRAMEWORK_SLICES is not readable ({exc})")
    wanted = {tuple(t.split(".", 1)): None for t in ANE_TARGETS}
    got = {target: slices.get(target) for target in wanted} if isinstance(slices, dict) else {}
    if not got or any(v not in ANE_XCFRAMEWORK_SLICES for v in got.values()) or \
            set(got.values()) != set(ANE_XCFRAMEWORK_SLICES):
        errors.append(f"{src / 'cross.py'}: XCFRAMEWORK_SLICES gives {got or slices!r} for the [ane] targets; stage-ane "
                      f"writes into {list(ANE_XCFRAMEWORK_SLICES)}")
    return errors


def cmd_stage_ane(ctx: Ctx, args) -> None:
    """Write the iOS llama-cpp-python build's CMake initial cache into both slices of the support tree's
    Python.xcframework (--xcframework): GGML_ANE ON with [ane] enabled, OFF when it is switched off. With --forge,
    first check that this forge still resolves {HOST_PYTHON_HOME} to those slices (forge_ane_errors)."""
    if not builds_ane_recipe(ctx, args.packages):
        log("no iOS llama-cpp-python build in these packages; nothing to stage")
        return
    if getattr(args, "forge", None):
        problems = forge_ane_errors(Path(args.forge))
        if problems:
            raise WheelsError("; ".join(problems))
        log(f"ok {args.forge}: forge formats script_env with HOST_PYTHON_HOME = the slices {list(ANE_XCFRAMEWORK_SLICES)}")
    enabled = ane_spec(ctx.data, ctx.manifest_path.name) is not None
    xcf = Path(args.xcframework)
    for slice_name in ANE_XCFRAMEWORK_SLICES:
        if not (xcf / slice_name).is_dir():
            raise WheelsError(f"{xcf}: no slice {slice_name} (is it the support tree's Python.xcframework?)")
    for slice_name in ANE_XCFRAMEWORK_SLICES:
        init = xcf / slice_name / ANE_INIT_CACHE
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_text(ane_init_cache(enabled), encoding="utf-8")
        log(f"ok {init}: GGML_ANE {'ON (the iOS NPU backend, libggml-ane)' if enabled else 'OFF ([ane] is switched off)'}")


# ============================================================================ collect / assemble / provenance
def _wheel_identity(filename: str):
    parts = filename[:-4].split("-") if filename.endswith(".whl") else []
    if len(parts) != 6:
        return None
    name, ver, build, py, abi, plat = parts
    v = cmw.parse_version(ver)
    if v is None:
        return None
    return cmw.canonical(name), v, build, (py, abi, plat)


def find_wheel(directory: Path, expected: str) -> list:
    want = _wheel_identity(expected)
    return sorted(p for p in Path(directory).glob("*.whl") if _wheel_identity(p.name) == want)


def _run_text(cmd) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (out.stdout or out.stderr or "").strip()
    return " ".join(text.split()) or None


def toolchain_info(ctx: Ctx, logs: Path | None) -> dict:
    tc = ctx.toolchain
    info = {
        "mobile_forge": (tc.get("mobile_forge") or {}).get("rev"),
        "crossenv": (tc.get("crossenv") or {}).get("rev"),
        "python_build_release": tc.get("python_build_release"),
        "python_version": tc.get("python_version"),
        "image": " ".join(x for x in (os.environ.get("ImageOS"), os.environ.get("ImageVersion")) if x) or None,
        "runner": " ".join(x for x in (os.environ.get("RUNNER_OS"), os.environ.get("RUNNER_ARCH")) if x) or None,
        "rustc": _run_text(["rustc", "-V"]),
    }
    if ctx.platform == "android":
        ndk = os.environ.get("NDK_HOME")
        props = Path(ndk) / "source.properties" if ndk else None
        if props is not None and props.is_file():
            m = re.search(r"Pkg\.Revision\s*=\s*(\S+)", props.read_text(encoding="utf-8", errors="replace"))
            info["ndk"] = m.group(1) if m else ndk
        else:
            info["ndk"] = ndk
    else:
        info["xcode"] = _run_text(["xcodebuild", "-version"])
    found = set()
    if logs is not None and Path(logs).is_dir():
        for p in sorted(Path(logs).glob("*.log")):
            text = p.read_text(encoding="utf-8", errors="replace")
            found.update(re.findall(r"\bmaturin-(\d+\.\d+\.\d+)\b", text))
    info["maturin"] = sorted(found) or None
    return info


def check_openssl_source(log_text: str, version: str, build: str, label: str) -> str | None:
    """None when forge's pip took ``openssl==<version>`` from dist/ (the staged static OpenSSL).

    forge installs host requirements with ``--find-links dist`` next to PyPI and pypi.flet.dev, and
    no project named ``openssl`` exists on PyPI today; a later upload there could otherwise win.
    """
    if re.search(r"Downloading\s+\S*openssl-", log_text, re.IGNORECASE):
        return "pip downloaded an openssl distribution from an index instead of using the staged dist/ wheel"
    wanted = rf"Processing\s+\S*/dist/openssl-{re.escape(version)}-{re.escape(build)}-py3-none-{re.escape(label)}\.whl"
    if not re.search(wanted, log_text):
        return f"the forge log does not show pip installing dist/openssl-{version}-{build}-py3-none-{label}.whl"
    return None


def cmd_collect(ctx: Ctx, args) -> None:
    dist, cache = Path(args.dist), Path(args.cache)
    info = toolchain_info(ctx, Path(args.logs) if args.logs else None)
    for w in ctx.wheels(args.packages):
        if args.logs and ctx.needs_openssl([w.name]):
            version, spec = openssl_spec(ctx)
            forge_name = recipe_meta(ctx.recipe_dir(w) / "meta.yaml")["name"]
            for target in w.built_targets:
                if not cmw.on_platform(target, ctx.platform):
                    continue
                label = cmw.TARGETS[target].label
                log_path = Path(args.logs) / f"{forge_name}-{w.version}-cp{ctx.py_short.replace('.', '')}-{label}.log"
                text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
                problem = check_openssl_source(text, version, str(spec["build"]), label) if text else \
                    f"no forge log {log_path.name}"
                if problem:
                    raise WheelsError(f"{w.name} for {target}: {problem}")
                log(f"{w.name} for {target}: built against dist/openssl-{version}-{spec['build']} (static)")
        out_dir = cache / w.name
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        hashes = {}
        for target in w.built_targets:
            if not cmw.on_platform(target, ctx.platform):
                continue
            expected = w.filename(target, ctx.manifest.build_tag)
            matches = find_wheel(dist, expected)
            if len(matches) != 1:
                raise WheelsError(f"{dist}: expected one {expected}, found {[p.name for p in matches]}")
            shutil.copy2(matches[0], out_dir / matches[0].name)
            hashes[matches[0].name] = file_sha256(out_dir / matches[0].name)
            log(f"collected {matches[0].name}")
        build_info = {
            "package": w.name, "version": w.version, "platform": ctx.platform,
            "built_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "workflow_run": _run_env(), "toolchain": info, "sha256": hashes,
        }
        (out_dir / "build-info.json").write_text(json.dumps(build_info, indent=1) + "\n", encoding="utf-8")


def _run_env() -> dict:
    keys = ("GITHUB_REPOSITORY", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA", "GITHUB_REF", "GITHUB_WORKFLOW",
            "GITHUB_EVENT_NAME", "GITHUB_ACTOR")
    return {k.lower(): os.environ.get(k) for k in keys if os.environ.get(k)}


# ============================================================================ retagged official wheels
def _dist_info_dir(names) -> str:
    tops = sorted({n.split("/", 1)[0] for n in names if "/" in n and n.split("/", 1)[0].endswith(".dist-info")})
    if len(tops) != 1:
        raise WheelsError(f"expected one .dist-info directory, found {tops}")
    return tops[0]


def _record_digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def retag_wheel_metadata(text: bytes, build_tag: int) -> bytes:
    """The WHEEL file with ``Build: <build_tag>``: an existing Build line is dropped and the new one
    goes after the last Tag line; every other line keeps its bytes, order and line ending."""
    lines = text.decode("utf-8").splitlines(keepends=True)
    eol = next((ln[len(ln.rstrip("\r\n")):] for ln in lines if ln.endswith(("\n", "\r"))), "\n")
    kept = [ln for ln in lines if not re.match(r"(?i)^build\s*:", ln)]
    header_end = next((i for i, ln in enumerate(kept) if not ln.strip()), len(kept))
    tags = [i for i, ln in enumerate(kept[:header_end]) if re.match(r"(?i)^tag\s*:", ln)]
    if not tags:
        raise WheelsError("WHEEL has no Tag line")
    if not kept[tags[-1]].endswith(("\n", "\r")):
        kept[tags[-1]] += eol
    kept.insert(tags[-1] + 1, f"Build: {build_tag}{eol}")
    return "".join(kept).encode("utf-8")


def retag_record(record: bytes, wheel_member: str, wheel_data: bytes) -> bytes:
    """RECORD with only the row of ``wheel_member`` (the WHEEL file) rehashed for ``wheel_data``."""
    lines = record.decode("utf-8").splitlines(keepends=True)
    hits = [i for i, ln in enumerate(lines) if ln.startswith(wheel_member + ",")]
    if len(hits) != 1:
        raise WheelsError(f"RECORD has {len(hits)} rows for {wheel_member} (expected one)")
    line = lines[hits[0]]
    eol = line[len(line.rstrip("\r\n")):]
    lines[hits[0]] = f"{wheel_member},{_record_digest(wheel_data)},{len(wheel_data)}{eol}"
    return "".join(lines).encode("utf-8")


def _retagged_members(zf: zipfile.ZipFile, build_tag: int) -> dict:
    """{member: new bytes} for the two members a retag rewrites (WHEEL, RECORD)."""
    names = [i.filename for i in zf.infolist()]
    if len(set(names)) != len(names):
        raise WheelsError("duplicate member names")
    di = _dist_info_dir(names)
    wheel_name, record_name = f"{di}/WHEEL", f"{di}/RECORD"
    new_wheel = retag_wheel_metadata(zf.read(wheel_name), build_tag)
    return {wheel_name: new_wheel, record_name: retag_record(zf.read(record_name), wheel_name, new_wheel)}


def retag_wheel(src: Path, dest: Path, build_tag: int) -> None:
    """Write ``dest``: the wheel ``src`` with only its WHEEL "Build:" line and RECORD's WHEEL row
    changed. Every member keeps its name, order, timestamp, permissions and compression method, and
    every other member's bytes are copied unchanged (deterministic for a given input)."""
    src, dest = Path(src), Path(dest)
    with zipfile.ZipFile(src) as zin:
        changed = _retagged_members(zin, build_tag)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with zipfile.ZipFile(part, "w") as zout:
            for info in zin.infolist():
                data = changed.get(info.filename)
                out = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                out.compress_type, out.external_attr, out.create_system = (
                    info.compress_type, info.external_attr, info.create_system)
                zout.writestr(out, data if data is not None else zin.read(info))
    os.replace(part, dest)


def compare_retag(original: Path, retagged: Path, build_tag: int) -> list:
    """Errors unless ``retagged`` is exactly retag_wheel(``original``): the same members in the same
    order with the same timestamps and permissions, every member byte-identical except WHEEL and
    RECORD, and those two exactly the retag of the original's."""
    original, retagged = Path(original), Path(retagged)
    errors = []
    try:
        with zipfile.ZipFile(original) as a, zipfile.ZipFile(retagged) as b:
            ia, ib = a.infolist(), b.infolist()
            if [i.filename for i in ia] != [i.filename for i in ib]:
                return [f"{retagged.name}: its members are not {original.name}'s (names or order differ)"]
            expected = _retagged_members(a, build_tag)
            for x, y in zip(ia, ib):
                want = expected.get(x.filename)
                if (want if want is not None else a.read(x)) != b.read(y):
                    errors.append(f"{retagged.name}: {x.filename} differs from {original.name}"
                                  + (" beyond the build tag" if want is not None else ""))
                if (x.date_time, x.external_attr) != (y.date_time, y.external_attr):
                    errors.append(f"{retagged.name}: {x.filename} timestamp or permissions differ from {original.name}")
    except (zipfile.BadZipFile, OSError, KeyError, UnicodeDecodeError, WheelsError) as e:
        errors.append(f"{retagged.name}: cannot compare with {original.name} ({type(e).__name__}: {e})")
    return errors


def cmd_retag(ctx: Ctx, args) -> None:
    """Fetch and retag the platform's [wheel.retag] targets into <cache>/<package>/ (after collect,
    which empties the cache directory of a package it builds)."""
    items = ctx.retagged()
    if not items:
        log(f"no official wheels to retag for {ctx.platform}")
        return
    downloads, cache, tag = Path(args.downloads), Path(args.cache), ctx.manifest.build_tag
    origins = {}
    for w, target in items:
        url, sha = w.retag_source(target)
        original = downloads / w.official_filename(target)
        download_verified(url, original, sha)
        dest = cache / w.name / w.filename(target, tag)
        retag_wheel(original, dest, tag)
        errors = compare_retag(original, dest, tag)
        if errors:
            raise WheelsError("; ".join(errors))
        digest = file_sha256(dest)
        origins.setdefault(w, {})[dest.name] = {"url": url, "sha256": sha, "file": original.name,
                                                "retagged_sha256": digest}
        log(f"retagged {original.name} (sha256 {sha}) -> {dest.name} (sha256 {digest}, build {tag})")
    for w, files in origins.items():
        info_path = cache / w.name / "build-info.json"
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else \
            {"package": w.name, "version": w.version, "platform": ctx.platform}
        info["retagged"] = {
            "source": "PyPI's official wheels, sha256 from wheelhouse.toml; only the file name, WHEEL Build "
                      "and RECORD's WHEEL row changed",
            "build_tag": tag,
            "retagged_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "workflow_run": _run_env(), "wheels": files,
        }
        info_path.write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")


def wheel_origins(ctx: Ctx) -> dict:
    """{wheelhouse file name: where it comes from} for the platform's promised wheels."""
    out = {}
    for w, target in ctx.manifest.promised(ctx.platform):
        source = w.retag_source(target)
        out[w.filename(target, ctx.manifest.build_tag)] = (
            f"PyPI {w.official_filename(target)} (sha256 {source[1]}), retagged" if source else "mobile-forge build")
    return out


def cmd_assemble(ctx: Ctx, args) -> None:
    cache, out = Path(args.cache), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = []
    for w, target in ctx.manifest.promised(ctx.platform):
        expected = w.filename(target, ctx.manifest.build_tag)
        matches = find_wheel(cache / w.name, expected)
        if len(matches) != 1:
            raise WheelsError(f"{cache / w.name}: expected one {expected}, found {[p.name for p in matches]}")
        shutil.copy2(matches[0], out / matches[0].name)
    origins = wheel_origins(ctx)
    lines = []
    for whl in sorted(out.glob("*.whl")):
        digest = file_sha256(whl)
        lines.append(f"{digest}  {whl.name}")
        rows.append(f"| `{whl.name}` | {whl.stat().st_size:,} | `{digest}` | {origins.get(whl.name, '?')} |")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wheelhouse {out}: {len(lines)} wheels")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(f"## Mobile wheelhouse ({ctx.platform})\n\n| wheel | bytes | sha256 | from |\n|---|---|---|---|\n")
            f.write("\n".join(rows) + "\n\n")


def cmd_provenance(ctx: Ctx, args) -> None:
    wheelhouse, cache = Path(args.wheelhouse), Path(args.cache) if args.cache else None
    built = {cmw.canonical(p) for p in (args.built or "").split()}
    version, spec = openssl_spec(ctx)
    origins = wheel_origins(ctx)
    entries = []
    for whl in sorted(wheelhouse.glob("*.whl")):
        ident = _wheel_identity(whl.name)
        pkg = ident[0] if ident else ""
        info_path = cache / pkg / "build-info.json" if cache is not None and pkg else None
        retagged = origins.get(whl.name, "").startswith("PyPI ")
        entries.append({
            "file": whl.name, "sha256": file_sha256(whl), "size": whl.stat().st_size, "package": pkg,
            "origin": origins.get(whl.name),
            # a retagged official wheel is fetched and retagged in every run (wheels.py retag)
            "built_in_this_run": pkg in built and not retagged,
            "retagged_in_this_run": retagged,
            "build": json.loads(info_path.read_text(encoding="utf-8")) if info_path and info_path.is_file() else None,
        })
    doc = {
        "schema": 1,
        "platform": ctx.platform,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest": {"path": "src/mobile/ci/wheels/wheelhouse.toml", "sha256": file_sha256(ctx.manifest_path),
                     "build_tag": ctx.manifest.build_tag, "toolchain": ctx.toolchain,
                     "openssl": {"version": version, **spec}},
        "workflow_run": _run_env(),
        "image": " ".join(x for x in (os.environ.get("ImageOS"), os.environ.get("ImageVersion")) if x) or None,
        "wheels": entries,
    }
    (wheelhouse / "provenance.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    log(f"wrote {wheelhouse / 'provenance.json'} ({len(entries)} wheels)")


# ============================================================================ native binaries
def parse_elf(data: bytes) -> dict:
    """machine, class, LOAD alignments and DT_NEEDED of an ELF shared object."""
    if data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    ei_class, ei_data = data[4], data[5]
    end = "<" if ei_data == 1 else ">"
    if ei_class == 2:
        (e_machine,) = struct.unpack_from(end + "H", data, 18)
        (e_phoff,) = struct.unpack_from(end + "Q", data, 32)
        e_phentsize, e_phnum = struct.unpack_from(end + "HH", data, 54)
        ph_fmt, dyn_fmt = end + "IIQQQQQQ", end + "qQ"
    elif ei_class == 1:
        (e_machine,) = struct.unpack_from(end + "H", data, 18)
        (e_phoff,) = struct.unpack_from(end + "I", data, 28)
        e_phentsize, e_phnum = struct.unpack_from(end + "HH", data, 42)
        ph_fmt, dyn_fmt = end + "IIIIIIII", end + "iI"
    else:
        raise ValueError(f"unknown ELF class {ei_class}")
    loads, dynamic = [], None
    for i in range(e_phnum):
        fields = struct.unpack_from(ph_fmt, data, e_phoff + i * e_phentsize)
        if ei_class == 2:
            p_type, _flags, p_offset, p_vaddr, _paddr, p_filesz, _memsz, p_align = fields
        else:
            p_type, p_offset, p_vaddr, _paddr, p_filesz, _memsz, _flags, p_align = fields
        if p_type == 1:      # PT_LOAD
            loads.append((p_vaddr, p_offset, p_filesz, p_align))
        elif p_type == 2:    # PT_DYNAMIC
            dynamic = (p_offset, p_filesz)

    def vaddr_to_offset(addr: int) -> int:
        for vaddr, offset, filesz, _align in loads:
            if vaddr <= addr < vaddr + filesz:
                return offset + (addr - vaddr)
        raise ValueError(f"address {addr:#x} is outside every LOAD segment")

    needed_offsets, strtab, soname_offset = [], None, None
    if dynamic is not None:
        size = struct.calcsize(dyn_fmt)
        for i in range(dynamic[1] // size):
            tag, val = struct.unpack_from(dyn_fmt, data, dynamic[0] + i * size)
            if tag == 0:
                break
            if tag == 1:     # DT_NEEDED
                needed_offsets.append(val)
            elif tag == 5:   # DT_STRTAB
                strtab = val
            elif tag == 14:  # DT_SONAME
                soname_offset = val
    needed, soname = [], None
    if needed_offsets or soname_offset is not None:
        if strtab is None:
            raise ValueError("DT_NEEDED / DT_SONAME without DT_STRTAB")
        base = vaddr_to_offset(strtab)

        def string_at(off: int) -> str:
            endpos = data.index(b"\0", base + off)
            return data[base + off:endpos].decode("utf-8", "replace")

        needed = [string_at(off) for off in needed_offsets]
        soname = string_at(soname_offset) if soname_offset is not None else None
    return {"class": 64 if ei_class == 2 else 32, "machine": e_machine,
            "load_aligns": [a for _v, _o, _s, a in loads], "needed": needed, "soname": soname}


def elf_dynsym(data: bytes) -> list:
    """[(name, binding, defined)] of the ELF's .dynsym, the table the dynamic linker binds.

    Read through the section headers (SHT_DYNSYM and its sh_link string table). Raises ValueError
    when there is none, so the undefined-symbol checks fail closed on an unreadable file.
    """
    if data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    ei_class, ei_data = data[4], data[5]
    end = "<" if ei_data == 1 else ">"
    if ei_class == 2:
        (e_shoff,) = struct.unpack_from(end + "Q", data, 40)
        e_shentsize, e_shnum = struct.unpack_from(end + "HH", data, 58)
        sh_fmt, sym_fmt = end + "IIQQQQIIQQ", end + "IBBHQQ"
    elif ei_class == 1:
        (e_shoff,) = struct.unpack_from(end + "I", data, 32)
        e_shentsize, e_shnum = struct.unpack_from(end + "HH", data, 46)
        sh_fmt, sym_fmt = end + "IIIIIIIIII", end + "IIIBBH"
    else:
        raise ValueError(f"unknown ELF class {ei_class}")
    if not e_shoff or not e_shnum:
        raise ValueError("no section headers, so no .dynsym to read")
    sections = []   # (type, offset, size, link, entsize); 32- and 64-bit headers share the field order
    for i in range(e_shnum):
        f = struct.unpack_from(sh_fmt, data, e_shoff + i * e_shentsize)
        sections.append((f[1], f[4], f[5], f[6], f[9]))
    dynsyms = [s for s in sections if s[0] == SHT_DYNSYM]
    if len(dynsyms) != 1:
        raise ValueError(f"{len(dynsyms)} SHT_DYNSYM sections (expected one)")
    _type, sym_off, sym_size, link, entsize = dynsyms[0]
    if link >= len(sections):
        raise ValueError(".dynsym names no string table")
    _st, str_off, str_size, _l, _e = sections[link]
    entsize = entsize or struct.calcsize(sym_fmt)
    if sym_off + sym_size > len(data) or str_off + str_size > len(data) or entsize < struct.calcsize(sym_fmt):
        raise ValueError(".dynsym or its string table lies outside the file")
    out = []
    for i in range(sym_size // entsize):
        f = struct.unpack_from(sym_fmt, data, sym_off + i * entsize)
        if ei_class == 2:
            st_name, st_info, _other, st_shndx = f[0], f[1], f[2], f[3]
        else:
            st_name, st_info, _other, st_shndx = f[0], f[3], f[4], f[5]
        if not st_name:
            continue
        if st_name >= str_size:
            raise ValueError(f"symbol name offset {st_name} is outside .dynstr")
        endpos = data.index(b"\0", str_off + st_name)
        out.append((data[str_off + st_name:endpos].decode("utf-8", "replace"), st_info >> 4, st_shndx != 0))
    return out


def elf_exec_sections(data: bytes) -> list:
    """[(offset, size)] of the 64-bit little-endian ELF's executable SHT_PROGBITS sections (.text,
    .plt, ...). Raises ValueError without section headers."""
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise ValueError("not a 64-bit little-endian ELF file")
    (e_shoff,) = struct.unpack_from("<Q", data, 40)
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
    if not e_shoff or not e_shnum:
        raise ValueError("no section headers, so no code sections to read")
    out = []
    for i in range(e_shnum):
        f = struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        sh_type, sh_flags, sh_offset, sh_size = f[1], f[2], f[4], f[5]
        if sh_type == SHT_PROGBITS and sh_flags & SHF_EXECINSTR:
            if sh_offset + sh_size > len(data):
                raise ValueError("a code section lies outside the file")
            out.append((sh_offset, sh_size))
    return out


def aarch64_code_features(data: bytes) -> dict:
    """{feature: instruction count} of the optional AArch64 extensions (AARCH64_FEATURE_ENCODINGS)
    in the ELF's code sections: what a CPU without that extension cannot run (SIGILL)."""
    counts = dict.fromkeys(AARCH64_FEATURE_ENCODINGS, 0)
    for offset, size in elf_exec_sections(data):
        for (word,) in struct.iter_unpack("<I", data[offset:offset + size - size % 4]):
            for feature, encodings in AARCH64_FEATURE_ENCODINGS.items():
                if any(word & mask == value for mask, value in encodings):
                    counts[feature] += 1
    return counts


def _check_aarch64_features(label: str, data: bytes, variant) -> tuple:
    """(errors, note): an arm64 library uses only the optional instructions of its runtime-selected
    CPU variant (``variant``: the features it may and must use; None: not a variant, armv8.0 only)."""
    try:
        counts = aarch64_code_features(data)
    except (ValueError, struct.error) as e:
        return [f"{label}: cannot read the code sections ({e})"], None
    allowed = set(variant or ())
    used = {f for f, n in counts.items() if n}
    errors = []
    beyond = sorted(used - allowed)
    if beyond:
        errors.append(f"{label}: uses {', '.join(f'{f} ({counts[f]} instructions)' for f in beyond)} "
                      f"outside a runtime-selected CPU variant: SIGILL on cores without "
                      f"{'it' if len(beyond) == 1 else 'them'}")
    missing = sorted(allowed - used)
    if variant is not None and missing:
        errors.append(f"{label}: CPU variant without any {', '.join(missing)} instruction (were its -march "
                      f"flags applied?)")
    shown = ", ".join(f"{f} {n}" for f, n in counts.items() if n) or "none"
    kind = f"CPU variant [{', '.join(sorted(allowed)) or 'armv8.0'}]" if variant is not None else "armv8.0 only"
    return errors, f"{label} {kind}: optional instructions {shown}"


def default_ndk(ctx: Ctx) -> Path | None:
    """$NDK_HOME, else the manifest's NDK under $ANDROID_HOME / $ANDROID_SDK_ROOT (CI runners have it)."""
    if os.environ.get("NDK_HOME"):
        return Path(os.environ["NDK_HOME"])
    version = ctx.toolchain.get("android_ndk")
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        root = os.environ.get(var)
        if root and version and (Path(root) / "ndk" / str(version)).is_dir():
            return Path(root) / "ndk" / str(version)
    return None


class NdkStubs:
    """Exported symbols of the NDK's stub libraries (sysroot/usr/lib/<triple>/<API>/lib*.so).

    The stubs list what bionic exports at the wheel's API level (24): an import none of a module's
    NEEDED system libraries exports there makes dlopen fail (the module is linked BIND_NOW).
    """

    def __init__(self, ndk):
        self.ndk = Path(ndk) if ndk else None
        self._exports = {}

    def lib_dir(self, target: str) -> tuple:
        """(stub directory or None, why not)."""
        if self.ndk is None:
            return None, "no NDK (pass --ndk, or set NDK_HOME or ANDROID_HOME)"
        triple, api = NDK_TRIPLE.get(target), cmw.TARGETS[target].max_version[0]
        if triple is None:
            return None, f"no NDK triple known for {target}"
        dirs = sorted(self.ndk.glob(f"toolchains/llvm/prebuilt/*/sysroot/usr/lib/{triple}/{api}"))
        if not dirs:
            return None, f"no sysroot/usr/lib/{triple}/{api} stub libraries under {self.ndk}"
        return dirs[0], None

    def exports(self, target: str, libs) -> tuple:
        """(the symbols the libraries ``libs`` export at the target's API level, or None; why not)."""
        directory, problem = self.lib_dir(target)
        if directory is None:
            return None, problem
        out = set()
        for lib in libs:
            path = directory / lib
            if path not in self._exports:
                if not path.is_file():
                    return None, f"{path} not found"
                self._exports[path] = {n for n, bind, defined in elf_dynsym(path.read_bytes())
                                       if defined and bind in (STB_GLOBAL, STB_WEAK, STB_GNU_UNIQUE)}
            out |= self._exports[path]
        return out, None

    def libcxx(self, target: str) -> tuple:
        """(the NDK's libc++_shared.so for ``target`` or None, why not): what flet-libcpp-shared ships
        (built from this NDK release line), for the import checks of a wheel that needs it."""
        if self.ndk is None:
            return None, "no NDK (pass --ndk, or set NDK_HOME or ANDROID_HOME)"
        triple = NDK_TRIPLE.get(target)
        found = sorted(self.ndk.glob(f"toolchains/llvm/prebuilt/*/sysroot/usr/lib/{triple}/libc++_shared.so"))
        if not found:
            return None, f"no sysroot/usr/lib/{triple}/libc++_shared.so under {self.ndk}"
        return found[0], None


def parse_macho(data: bytes) -> dict:
    """cputype, header flags, LC_BUILD_VERSION / LC_VERSION_MIN_* versions, dylib dependencies and
    undefined external symbols (with their two-level library ordinal) of a thin 64-bit Mach-O.

    ``dylibs`` are in load-command order, which is the order library ordinals count (1 = first).
    ``undefined`` is None without an LC_SYMTAB.
    """
    if len(data) < 32:
        raise ValueError("too short for Mach-O")
    (magic_be,) = struct.unpack_from(">I", data, 0)
    if magic_be in (0xCAFEBABE, 0xCAFEBABF):
        raise ValueError("universal (fat) binary; each wheel must hold one slice")
    (magic,) = struct.unpack_from("<I", data, 0)
    if magic != 0xFEEDFACF:
        raise ValueError("not a 64-bit little-endian Mach-O file")
    _magic, cputype, _sub, filetype, ncmds, _sizeofcmds, flags, _res = struct.unpack_from("<IiiIIIII", data, 0)
    off = 32
    dylibs, builds, version_mins, symtab = [], [], [], None
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        if cmdsize < 8:
            raise ValueError("corrupt load command")
        if cmd in (0xC, 0x80000018, 0x8000001F, 0x20, 0x80000023):   # LOAD / WEAK / REEXPORT / LAZY / UPWARD_DYLIB
            (name_off,) = struct.unpack_from("<I", data, off + 8)
            raw = data[off + name_off:off + cmdsize]
            dylibs.append(raw.split(b"\0", 1)[0].decode("utf-8", "replace"))
        elif cmd == LC_BUILD_VERSION:
            platform, minos = struct.unpack_from("<II", data, off + 8)
            builds.append((platform, _macho_version(minos)))
        elif cmd in LC_VERSION_MIN:
            (v,) = struct.unpack_from("<I", data, off + 8)
            version_mins.append((cmd, _macho_version(v)))
        elif cmd == LC_SYMTAB:
            symtab = struct.unpack_from("<IIII", data, off + 8)      # symoff, nsyms, stroff, strsize
        off += cmdsize
    undefined = defined = None
    if symtab is not None:
        symoff, nsyms, stroff, strsize = symtab
        if symoff + nsyms * 16 > len(data) or stroff + strsize > len(data):
            raise ValueError("LC_SYMTAB points outside the file")
        strings = data[stroff:stroff + strsize]
        undefined, defined = [], []
        for n_strx, n_type, _sect, n_desc, _value in struct.iter_unpack("<IBBHQ", data[symoff:symoff + nsyms * 16]):
            kind = n_type & N_TYPE
            if n_type & N_STAB or not n_type & N_EXT or kind not in (N_UNDF, N_PBUD, N_SECT):
                continue
            if n_strx >= strsize:
                raise ValueError(f"symbol name offset {n_strx} is outside the string table")
            name = strings[n_strx:strings.index(b"\0", n_strx)].decode("utf-8", "replace")
            if kind == N_SECT:
                defined.append(name)
            else:
                undefined.append((name, (n_desc >> 8) & 0xFF))
    return {"cputype": cputype & 0xFFFFFFFF, "filetype": filetype, "flags": flags, "dylibs": dylibs,
            "builds": builds, "version_mins": version_mins, "undefined": undefined, "defined": defined}


def _macho_version(v: int) -> tuple:
    return v >> 16, (v >> 8) & 0xFF, v & 0xFF


def macho_platforms(macho: dict) -> list:
    """[(platform, minos, load command)] from LC_BUILD_VERSION and the older LC_VERSION_MIN_* commands.

    LC_VERSION_MIN_IPHONEOS names no platform: an arm64 binary is a device one, an x86_64 binary a
    simulator one (arm64 simulators did not exist before LC_BUILD_VERSION).
    """
    out = [(plat, version, "LC_BUILD_VERSION") for plat, version in macho["builds"]]
    for cmd, version in macho["version_mins"]:
        if cmd == 0x25:
            plat = 7 if macho["cputype"] == CPU_TYPE_X86_64 else 2
        else:
            plat = LC_VERSION_MIN_PLATFORM[cmd]
        out.append((plat, version, f"LC_VERSION_MIN_{LC_VERSION_MIN[cmd]}"))
    return out


def describe_macho(macho: dict) -> str:
    plats = ", ".join(f"{MACHO_PLATFORMS.get(p, p)} {'.'.join(map(str, v))} ({cmd})" for p, v, cmd in macho_platforms(macho))
    imports = macho.get("undefined") or []
    python = sum(1 for _s, o in imports if 1 <= o <= len(macho["dylibs"]) and macho["dylibs"][o - 1] == PYTHON_FRAMEWORK)
    return f"{plats or 'no platform'} {macho['dylibs']}; {len(imports)} imports ({python} from Python.framework)"


def openssl_versions(data: bytes) -> set:
    """The x.y.z of every 'OpenSSL x.y.z' string in a binary.

    A statically linked libcrypto carries its own OPENSSL_VERSION_TEXT; cryptography's cffi module
    also compiles in the text of the headers it was built against. So a module built against the
    3.5.9 headers but linked with a 3.0.x libcrypto carries both, and presence alone proves nothing.
    """
    return {m.decode() for m in OPENSSL_VERSION_TEXT.findall(data)}


def _openssl_version_errors(name: str, data: bytes, openssl: str) -> list:
    versions = openssl_versions(data)
    errors = []
    if openssl not in versions:
        errors.append(f"{name}: no 'OpenSSL {openssl}' version string (static OpenSSL {openssl} not linked)")
    others = sorted(versions - {openssl})
    if others:
        errors.append(f"{name}: OpenSSL version strings {others} besides {openssl}: another libcrypto/libssl "
                      f"was linked in (the {openssl} text alone can come from the headers)")
    return errors


def _brief(names, limit: int = 12) -> str:
    names = sorted(names)
    return str(names[:limit])[:-1] + (f", ... +{len(names) - limit}]" if len(names) > limit else "]")


def check_android_binary(name: str, data: bytes, target: str, package: str, openssl: str, stubs=None) -> list:
    """Static checks of one Android module.

    Every module: ELF machine, 16 KB LOAD alignment, no forbidden NEEDED, and no undefined OpenSSL
    symbol (Android links modules BIND_NOW; dlopen fails on any import nothing provides). The
    cryptography ``_rust`` module also: NEEDED only libpython + bionic, every strong import either
    the Python C API (libpython in NEEDED) or exported by the ``stubs`` of its NEEDED system
    libraries at the wheel's API level, and exactly one OpenSSL version text (the pinned one).
    """
    errors = []
    try:
        elf = parse_elf(data)
    except (ValueError, struct.error) as e:
        return [f"{name}: {e}"]
    if elf["machine"] != ELF_MACHINE[target]:
        errors.append(f"{name}: ELF machine {elf['machine']} is not {target} ({ELF_MACHINE[target]})")
    small = [a for a in elf["load_aligns"] if a < ANDROID_PAGE]
    if not elf["load_aligns"] or small:
        errors.append(f"{name}: LOAD alignment {[hex(a) for a in elf['load_aligns']]} (need >= {ANDROID_PAGE:#x})")
    bad = [n for n in elf["needed"] if ANDROID_FORBIDDEN_NEEDED.match(n)]
    if bad:
        errors.append(f"{name}: NEEDED {bad} (libpython3.so, libcrypto/libssl and libc++_shared.so are not allowed)")
    try:
        symbols = elf_dynsym(data)
    except (ValueError, struct.error) as e:
        return errors + [f"{name}: cannot read the dynamic symbols ({e})"]
    undefined = [(n, bind) for n, bind, defined in symbols if not defined]
    ossl = [n for n, _b in undefined if OPENSSL_SYMBOL.match(n)]
    if ossl:
        errors.append(f"{name}: {len(ossl)} undefined OpenSSL symbols {_brief(ossl)}: OpenSSL is not (fully) "
                      f"linked in, and dlopen fails on them on the device")
    base = name.rsplit("/", 1)[-1]
    if package == "cryptography" and base.startswith("_rust."):
        extra = sorted(set(elf["needed"]) - CRYPTOGRAPHY_ANDROID_NEEDED)
        if extra:
            errors.append(f"{name}: NEEDED {extra} beyond {sorted(CRYPTOGRAPHY_ANDROID_NEEDED)}")
        strong = [n for n, bind in undefined if bind != STB_WEAK and not OPENSSL_SYMBOL.match(n)]
        python = [n for n in strong if PYTHON_SYMBOL.match(n)]
        if python and ANDROID_LIBPYTHON not in elf["needed"]:
            errors.append(f"{name}: imports {len(python)} Python C API symbols but does not need {ANDROID_LIBPYTHON}")
        rest = [n for n in strong if not PYTHON_SYMBOL.match(n)]
        system = [lib for lib in elf["needed"] if lib in CRYPTOGRAPHY_ANDROID_NEEDED and lib != ANDROID_LIBPYTHON]
        if rest:
            api = cmw.TARGETS[target].max_version[0]
            exports, problem = stubs.exports(target, system) if stubs is not None else (None, "no NDK given")
            if exports is None:
                errors.append(f"{name}: cannot resolve {len(rest)} undefined symbols against the NDK API {api} "
                              f"stubs of {system}: {problem}")
            else:
                missing = [n for n in rest if n not in exports]
                if missing:
                    errors.append(f"{name}: {len(missing)} undefined symbols {_brief(missing)} are exported by none "
                                  f"of its NEEDED {system} at API {api}: dlopen fails on them")
        errors += _openssl_version_errors(name, data, openssl)
    if package == "pillow" and base.startswith("_imaging.") and not any(n.startswith("libjpeg.so") for n in elf["needed"]):
        errors.append(f"{name}: does not need libjpeg.so (NEEDED {elf['needed']})")
    return errors


def describe_elf(data: bytes) -> str:
    elf, symbols = parse_elf(data), elf_dynsym(data)
    undefined = [(n, bind) for n, bind, defined in symbols if not defined]
    python = sum(1 for n, _b in undefined if PYTHON_SYMBOL.match(n))
    weak = sum(1 for _n, bind in undefined if bind == STB_WEAK)
    return f"NEEDED {elf['needed']}; {len(undefined)} imports ({python} Python C API, {weak} weak)"


def ios_minos_limit(target: str, minos: tuple) -> tuple:
    """The highest minos a slice may carry: the deployment target, or 14.0 for arm64 simulators."""
    return max(minos, IOS_ARM64_SIMULATOR_FLOOR) if target == "iphonesimulator.arm64" else minos


def check_ios_binary(name: str, data: bytes, target: str, package: str, openssl: str, minos: tuple) -> list:
    """Static checks of one iOS slice.

    The platform comes from LC_BUILD_VERSION or, for deployment targets below iOS 12, from
    LC_VERSION_MIN_IPHONEOS (what forge's Rust builds carry without IPHONEOS_DEPLOYMENT_TARGET:
    rustc's default 10.0). The arm64 simulator slice may carry 14.0 (LLVM's floor) under the
    ios_13_0 tag; the other two must not need a newer iOS than ``minos``.

    Imports: the image must use the two-level namespace, and every undefined symbol must be bound
    to one of its dylibs by library ordinal. ld64 checks those binds at link time; what forge's
    ``-undefined dynamic_lookup`` lets through unresolved gets DYNAMIC_LOOKUP_ORDINAL instead and
    is only looked for at run time. Python.framework may only provide Python C API symbols, and
    the cryptography ``_rust`` module carries exactly one OpenSSL version text (the pinned one).
    """
    errors = []
    try:
        macho = parse_macho(data)
    except (ValueError, struct.error) as e:
        return [f"{name}: {e}"]
    if not macho["flags"] & MH_TWOLEVEL:
        errors.append(f"{name}: flat namespace (MH_TWOLEVEL not set): imports are looked up by name at run time")
    if macho["undefined"] is None:
        errors.append(f"{name}: no LC_SYMTAB, so its imports cannot be checked")
    unbound, not_python, ossl = [], [], []
    dylibs = macho["dylibs"]
    for sym, ordinal in macho["undefined"] or []:
        plain = sym[1:] if sym.startswith("_") else sym          # Mach-O prefixes C names with "_"
        if OPENSSL_SYMBOL.match(plain):
            ossl.append(sym)
        if not 1 <= ordinal <= len(dylibs):
            unbound.append(f"{sym} ({MACHO_SPECIAL_ORDINALS.get(ordinal, f'ordinal {ordinal}')})")
        elif dylibs[ordinal - 1] == PYTHON_FRAMEWORK and not PYTHON_SYMBOL.match(plain):
            not_python.append(sym)
    if unbound:
        errors.append(f"{name}: {len(unbound)} undefined symbols bound to none of its dylibs {_brief(unbound)} "
                      f"(left unresolved at link time; dyld fails on them)")
    if not_python:
        errors.append(f"{name}: {len(not_python)} non-Python symbols {_brief(not_python)} bound to {PYTHON_FRAMEWORK}")
    if ossl:
        errors.append(f"{name}: {len(ossl)} undefined OpenSSL symbols {_brief(ossl)}: OpenSSL is not (fully) "
                      f"linked in")
    cputype, platform = MACHO_EXPECT[target]
    if macho["cputype"] != cputype:
        errors.append(f"{name}: cputype {macho['cputype']:#x} is not {target}")
    plats = macho_platforms(macho)
    if len(plats) != 1:
        errors.append(f"{name}: {len(plats)} platform load commands {[cmd for _p, _v, cmd in plats]} "
                      f"(expected one LC_BUILD_VERSION or LC_VERSION_MIN_IPHONEOS)")
    limit = ios_minos_limit(target, minos)
    for plat, version, cmd in plats:
        if plat != platform:
            errors.append(f"{name}: platform {MACHO_PLATFORMS.get(plat, plat)} ({cmd}) is not "
                          f"{MACHO_PLATFORMS[platform]}")
        if version[:2] > limit:
            errors.append(f"{name}: minos {'.'.join(map(str, version))} ({cmd}) is above "
                          f"{'.'.join(map(str, limit))}")
    bad = [d for d in macho["dylibs"] if not (IOS_ALLOWED_DYLIB.match(d) or (package == "av" and AV_DYLIB.match(d)))
           or "clang_rt" in d]
    if bad:
        errors.append(f"{name}: links {bad} (only @rpath/Python.framework/Python and system libraries)")
    if package == "cryptography" and name.rsplit("/", 1)[-1].startswith("_rust."):
        errors += _openssl_version_errors(name, data, openssl)
        if b"clang_rt.osx" in data:
            errors.append(f"{name}: references clang_rt.osx")
    return errors


def verify_native_wheel(path: Path, package: str, target: str, openssl: str, minos: tuple, stubs=None,
                        hexagon=None, ane=None) -> tuple:
    """(errors, notes) for one wheel. ``stubs``: NdkStubs for the Android import checks; ``hexagon``:
    hexagon_targets() (the NPU backend expected in the llama-cpp-python wheel of those targets); ``ane``:
    ane_targets() (the iOS NPU backend expected there)."""
    if package in SITE_PROFILES:
        return verify_profile_wheel(path, package, target, minos, stubs, hexagon, ane)
    errors, notes = [], []
    with zipfile.ZipFile(path) as zf:
        sos = sorted(n for n in zf.namelist() if n.endswith(".so"))
        if not sos:
            return [f"{path.name}: no native modules"], notes
        for name in sos:
            data = zf.read(name)
            if cmw.platform_of(target) == "android":
                errs = check_android_binary(name, data, target, package, openssl, stubs)
                if not errs:
                    notes.append(f"{path.name}: {name} {describe_elf(data)}")
            else:
                errs = check_ios_binary(name, data, target, package, openssl, minos)
                if not errs:
                    notes.append(f"{path.name}: {name} {describe_macho(parse_macho(data))}")
            errors += [f"{path.name}: {e}" for e in errs]
        if package == "pywhispercpp":
            wanted = (WHISPER_MODULE,) + ((WHISPER_FAST_MODULE,) if target in WHISPER_FAST_TARGETS else ())
            if sorted(n.split(".", 1)[0] for n in sos) != sorted(wanted):
                errors.append(f"{path.name}: holds {sos}, expected exactly the modules {list(wanted)}")
            for name in sos if target == "arm64-v8a" else ():
                errs, note = _check_aarch64_features(f"{path.name}: {name}", zf.read(name),
                                                     ("dotprod",) if WHISPER_FAST_MODULE in name else None)
                errors += errs
                notes += [note] if note else []
        if package == "pillow":
            # iOS: PyPI's official wheel; a build without AVIF / ImageCms is a reduced one (pypi.flet.dev's)
            for module in PILLOW_MODULES if cmw.platform_of(target) == "android" else PILLOW_IOS_MODULES:
                if not any(n.rsplit("/", 1)[-1].startswith(module + ".") and n.startswith("PIL/") for n in sos):
                    errors.append(f"{path.name}: no PIL/{module}*.so")
    return errors, notes


def verify_retagged(path: Path, w, target: str, official, build_tag: int) -> list:
    """A retagged wheel is its official original (``official``/<PyPI file name>, sha256 as in the
    manifest) with only the build tag changed (compare_retag)."""
    url, sha = w.retag_source(target)
    name = w.official_filename(target)
    if not official:
        return [f"{path.name}: retagged from {name}; pass --official DIR (wheels.py retag's --downloads) to "
                f"prove it is that wheel"]
    original = Path(official) / name
    if not original.is_file():
        return [f"{original}: missing, so {path.name} cannot be proven to be {url}"]
    got = file_sha256(original)
    if got != sha:
        return [f"{original.name}: sha256 {got} is not the manifest's {sha}"]
    return compare_retag(original, path, build_tag)


def cmd_verify_native(ctx: Ctx, args) -> int:
    wheelhouse = Path(args.wheelhouse)
    openssl, _spec = openssl_spec(ctx)
    minos = ctx.ios_deployment_target
    stubs = None
    if ctx.platform == "android":
        ndk = Path(args.ndk) if args.ndk else default_ndk(ctx)
        stubs = NdkStubs(ndk)
        print(f"NDK for the import checks: {ndk or 'none (pass --ndk, or set NDK_HOME or ANDROID_HOME)'}")
    errors, notes = [], []
    hexagon = hexagon_targets(ctx) if ctx.platform == "android" else {}
    ane = ane_targets(ctx) if ctx.platform == "ios" else ()
    if ctx.platform == "android":
        print(f"NPU backend (wheelhouse.toml [hexagon]): "
              f"{', '.join(f'{t} {list(a)}' for t, a in hexagon.items()) or 'switched off (none expected)'}")
    else:
        print(f"NPU backend (wheelhouse.toml [ane]): {', '.join(ane) or 'switched off (none expected)'}")
    for w, target in ctx.manifest.promised(ctx.platform):
        matches = find_wheel(wheelhouse, w.filename(target, ctx.manifest.build_tag))
        if len(matches) != 1:
            errors.append(f"{wheelhouse}: expected one {w.filename(target, ctx.manifest.build_tag)}")
            continue
        errs, ns = verify_native_wheel(matches[0], w.name, target, openssl, minos, stubs, hexagon, ane)
        if w.retag_source(target):
            retag_errs = verify_retagged(matches[0], w, target, args.official, ctx.manifest.build_tag)
            errs += retag_errs
            if not retag_errs:
                ns.append(f"{matches[0].name}: PyPI's {w.official_filename(target)} (sha256 "
                          f"{w.retag_source(target)[1]}), every member identical except WHEEL Build and RECORD")
        errors += errs
        notes += ns
    for n in notes:
        print(f"ok      {n}")
    for e in errors:
        print(f"ERROR   {e}")
    print(f"verify-native ({ctx.platform}): {len(errors)} errors")
    return 1 if errors else 0


# ============================================================================ installed index packages
# Native packages `flet build` installs from pypi.flet.dev (not from our wheelhouse) whose libraries we
# check after every build: what pip put into build/site-packages/<arch> is what the app loads.
FFMPEG_LIBS = ("libavutil", "libswresample", "libswscale", "libavcodec", "libavformat", "libavfilter", "libavdevice")
IOS_LLAMA_LIBS = ("libggml-base", "libggml-cpu", "libggml-metal", "libggml", "libllama", "libmtmd")
SITE_PROFILES = {
    # The built-in llama.cpp engine: pure ctypes over five shared libraries (our own build of forge's
    # recipes/llama-cpp-python with LLAVA_BUILD=ON, wheelhouse.toml build_tag 1000: the four of
    # pypi.flet.dev's build 2 plus libmtmd for vision models; on Android arm64 four CPU-variant
    # libraries replace libggml-cpu, see target_libs). Android also needs libc++_shared.so,
    # which flet-libcpp-shared installs (one copy only: Gradle merges jniLibs). verify-native checks
    # the wheels against the same profile (libc++_shared.so from the NDK there).
    "llama-cpp-python": {
        "lib_dir": "llama_cpp/lib",
        "libs": ("libggml-base", "libggml-cpu", "libggml", "libllama", "libmtmd"),
        # Android arm64 is built with GGML_BACKEND_DL + GGML_CPU_ALL_VARIANTS: four CPU backends
        # instead of libggml-cpu, one picked at run time (recipe meta.yaml and mobile.patch, 7.).
        # The optional GPU backends (mobile.patch 8.): libggml-opencl next to the arm64 CPU variants,
        # libggml-metal (linked into libggml) in every iOS slice.
        "target_libs": {
            "arm64-v8a": ("libggml-base", "libggml", "libllama", "libmtmd", "libggml-cpu-android_armv8.0_1",
                          "libggml-cpu-android_armv8.2_1", "libggml-cpu-android_armv8.2_2",
                          "libggml-cpu-android_armv8.6_1", "libggml-opencl"),
            "iphoneos.arm64": IOS_LLAMA_LIBS,
            "iphonesimulator.arm64": IOS_LLAMA_LIBS,
            "iphonesimulator.x86_64": IOS_LLAMA_LIBS,
        },
        # Libraries that may need a device library outside the wheel: only the GPU backend needs
        # libOpenCL.so (the vendor's, Android 12+ via uses-native-library), and nothing may need the
        # GPU backend itself, so a phone without OpenCL loads everything else. Its cl* imports
        # resolve against that library (``imports``) and are not checked against the NDK.
        "android_optional": {"libggml-opencl": {"needed": "libOpenCL.so", "imports": r"^cl[A-Z]\w*$"}},
        # The optional NPU backend (mobile.patch 10.), on the targets wheelhouse.toml [hexagon] names
        # (hexagon_targets; none when it is switched off): libggml-hexagon next to libggml-opencl, an
        # ordinary arm64 library that dlopens the vendor's libcdsprpc.so itself (so it NEEDs only its
        # siblings and bionic, and nothing may need it), plus its ``marker`` file. No HTP skeleton may ship
        # (npu_skeleton_files), whether the backend is on or off.
        "hexagon": {"lib": "libggml-hexagon", "marker": NPU_MARKER},
        # The optional iOS NPU backend (mobile.patch 14., patches/ane-backend.patch), on the targets wheelhouse.toml
        # [ane] names (ane_targets; none when it is switched off): libggml-ane, linked into libggml like
        # libggml-metal (libggml must LC_LOAD_DYLIB it, which is why the loader preloads it), plus the same marker
        # file. It links only libggml-base / libggml-cpu, /usr/lib and the public frameworks below, exports what the
        # loader looks up (ANE_EXPORTS), and nothing may link a private framework (it dlopens AppleNeuralEngine).
        "ane": {"lib": ANE_LIB, "marker": NPU_MARKER},
        # System frameworks an iOS library may link besides /usr/lib (Metal is in every iOS 13+).
        "ios_frameworks": {"libggml-metal": ("Foundation", "Metal", "MetalKit", "CoreFoundation", "CoreGraphics"),
                           ANE_LIB: ("Foundation", "IOSurface", "CoreFoundation")},
        # The optional AArch64 instructions each arm64 library may use (aarch64_code_features); every
        # other library must run on an armv8.0 core. A variant must also contain the instructions its
        # feature set promises (proof that its -march flags took effect).
        "aarch64_variants": {
            "libggml-cpu-android_armv8.0_1": (),
            "libggml-cpu-android_armv8.2_1": ("dotprod",),
            "libggml-cpu-android_armv8.2_2": ("dotprod",),
            "libggml-cpu-android_armv8.6_1": ("dotprod", "i8mm"),
        },
        "min_build": 1000,
        "android_system": ("libc.so", "libm.so", "libdl.so", "liblog.so"),
        "android_cxx": "libc++_shared.so",
    },
    # FFmpeg for PyAV (recipes/flet-libffmpeg): plain C, seven shared libraries PyAV's modules link.
    "flet-libffmpeg": {
        "lib_dir": "opt/lib",
        "libs": FFMPEG_LIBS,
        "min_build": 1000,
        "android_system": ("libc.so", "libm.so", "libdl.so", "libz.so", "liblog.so", "libandroid.so"),
        "android_cxx": "libc++_shared.so",
        # FFmpeg's configure links these to every library on Apple systems; all three are in iOS 13
        "ios_frameworks": dict.fromkeys(FFMPEG_LIBS, ("CoreFoundation", "CoreVideo", "CoreMedia")),
        # every library says how it was built (avutil_configuration()) and under which licence
        "lgpl": True,
    },
}


def profile_libs(profile: dict, target: str, hexagon=None, ane=None) -> tuple:
    """The library stems a SITE_PROFILES entry expects for ``target``; ``hexagon``: hexagon_targets() (the NPU
    backend's library on the targets it names); ``ane``: ane_targets() (the iOS NPU backend's library)."""
    libs = tuple(profile.get("target_libs", {}).get(target, profile["libs"]))
    if (hexagon or {}).get(target) and "hexagon" in profile:
        libs += (profile["hexagon"]["lib"],)
    if target in (ane or ()) and "ane" in profile:
        libs += (profile["ane"]["lib"],)
    return libs


def elf_machine(data: bytes) -> int:
    """e_machine of an ELF file of either class and byte order (raises ValueError when it is not one)."""
    if data[:4] != b"\x7fELF" or len(data) < 20 or data[5] not in (1, 2):
        raise ValueError("not an ELF file")
    return struct.unpack_from("<H" if data[5] == 1 else ">H", data, 18)[0]


def npu_skeleton_files(names, head) -> list:
    """The paths among ``names`` (relative POSIX paths) that are HTP skeletons, which may not ship: a
    libggml-htp* or *.so.dsp file name, or an ELF file for the Hexagon DSP (e_machine EM_QDSP6), whatever its
    name. ``head``: path -> the file's first bytes (20 are enough), or None when it cannot be read."""
    out = []
    for name in names:
        if HTP_NAME.search(name.rsplit("/", 1)[-1]):
            out.append(name)
            continue
        data = head(name)
        try:
            if data and elf_machine(data) == EM_QDSP6:
                out.append(name)
        except ValueError:
            pass
    return sorted(out)


def _npu_expected(target: str, hexagon=None, ane=None) -> bool:
    """``target`` carries an NPU backend: hexagon_targets() names it (Android) or ane_targets() does (iOS)."""
    return bool((hexagon or {}).get(target)) or target in (ane or ())


def check_npu_files(label: str, names, head, enabled: bool, platform: str = "android") -> tuple:
    """(errors, notes) of the NPU backend's package data (``names``: every file of the wheel / site-packages,
    relative POSIX paths; ``head``: see npu_skeleton_files): no HTP skeleton anywhere, and the marker
    NPU_MARKER exactly when the backend is expected (``enabled``), saying the ``platform``'s backend library
    (NPU_MARKER_TEXT: libggml-hexagon.so on Android, libggml-ane.dylib on iOS)."""
    names = list(names)
    errors, notes = [], []
    switch, source = ("[ane]", "patches/ane-backend.patch") if platform == "ios" else ("[hexagon]", "mobile.patch 10.")
    skeletons = npu_skeleton_files(names, head)
    if skeletons:
        errors.append(f"{label}: HTP skeleton files {skeletons}: they may not ship (Hexagon SDK licence); the app "
                      f"downloads them from llama.cpp's release (wheelhouse.toml [hexagon] skeleton_*)")
    if enabled and NPU_MARKER not in names:
        errors.append(f"{label}: no {NPU_MARKER} (the NPU backend's marker, {source})")
    elif not enabled and NPU_MARKER in names:
        errors.append(f"{label}: {NPU_MARKER} is there, but no NPU backend is expected ({switch} is switched off)")
    elif enabled:
        raw = head(NPU_MARKER) or b""
        text = raw.decode("utf-8", "replace").strip()
        if text != NPU_MARKER_TEXT[platform]:
            errors.append(f"{label}: {NPU_MARKER} says {text!r}, expected {NPU_MARKER_TEXT[platform]!r} (the "
                          f"loader's npu_backend_name() reads it)")
        elif not skeletons:
            notes.append(f"{label}: {NPU_MARKER} marks the NPU backend; no HTP skeleton ships")
    return errors, notes


def _file_head(path: Path, size: int = 20) -> bytes | None:
    try:
        with open(path, "rb") as stream:
            return stream.read(size)
    except OSError:
        return None


def _any_ndk(ctx: Ctx) -> Path | None:
    """default_ndk, else the newest NDK under $ANDROID_HOME/ndk (the API-24 stubs barely change)."""
    found = default_ndk(ctx)
    if found is not None:
        return found
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        root = os.environ.get(var)
        if root and (Path(root) / "ndk").is_dir():
            ndks = sorted((p for p in (Path(root) / "ndk").iterdir() if p.is_dir()),
                          key=lambda p: [int(x) if x.isdigit() else 0 for x in p.name.split(".")])
            if ndks:
                return ndks[-1]
    return None


def lgpl_errors(name: str, data: bytes) -> list:
    """FFmpeg's libraries must be the LGPL 2.1 build: no GPL, version 3 or non-free part switched on. Each carries its
    licence and configure line as text."""
    errors = [f"{name}: built with {flag.decode()}" for flag in (b"--enable-gpl", b"--enable-nonfree", b"--enable-version3")
              if flag in data]
    if b"LGPL version 2.1 or later" not in data:
        errors.append(f"{name}: does not say \"LGPL version 2.1 or later\"")
    return errors


def _shared_libs(lib_dir: Path, platform: str) -> dict:
    """{stem: path} of the shared libraries directly in ``lib_dir`` (libfoo.so / libfoo.dylib)."""
    suffix = ".so" if platform == "android" else ".dylib"
    return {p.name[:-len(suffix)]: p for p in sorted(lib_dir.iterdir()) if p.is_file() and p.name.endswith(suffix)}


def _check_android_site_libs(target: str, arch_dir: Path, libs: dict, profile: dict, stubs, cxx=None) -> tuple:
    """``cxx``: the libc++_shared.so to resolve against (verify-native: the NDK's); None: the one copy
    in ``arch_dir`` (verify-site-packages: what flet-libcpp-shared installed)."""
    errors, notes = [], []
    siblings = {f"{stem}.so" for stem in libs}
    cxx_name = profile["android_cxx"]
    allowed = siblings | {cxx_name} | set(profile["android_system"])
    cxx = sorted(arch_dir.rglob(cxx_name)) if cxx is None else list(cxx)
    exports, system_needed = set(), set()
    if len(cxx) != 1:
        errors.append(f"{target}: {len(cxx)} copies of {cxx_name} in {arch_dir} "
                      f"{[str(p.relative_to(arch_dir)) if _is_within(p, arch_dir) else str(p) for p in cxx]} "
                      f"(expected exactly one, from flet-libcpp-shared)")
    else:
        try:
            exports |= {n for n, bind, defined in elf_dynsym(cxx[0].read_bytes())
                        if defined and bind in (STB_GLOBAL, STB_WEAK, STB_GNU_UNIQUE)}
        except (ValueError, struct.error) as e:
            errors.append(f"{target}: {cxx[0].name}: cannot read the dynamic symbols ({e})")
    imports = {}
    optional = profile.get("android_optional", {})
    # the backends only loaded on demand (GPU, NPU): nothing may NEED them
    gpu_backends = {f"{stem}.so" for stem in optional} | (
        {f"{profile['hexagon']['lib']}.so"} if "hexagon" in profile else set())
    for stem, path in libs.items():
        name = f"{path.parent.name}/{path.name}"
        data = path.read_bytes()
        try:
            elf, symbols = parse_elf(data), elf_dynsym(data)
        except (ValueError, struct.error) as e:
            errors.append(f"{target}: {name}: {e}")
            continue
        if elf["machine"] != ELF_MACHINE[target]:
            errors.append(f"{target}: {name}: ELF machine {elf['machine']} is not {target} ({ELF_MACHINE[target]})")
        if not elf["load_aligns"] or any(a < ANDROID_PAGE for a in elf["load_aligns"]):
            errors.append(f"{target}: {name}: LOAD alignment {[hex(a) for a in elf['load_aligns']]} "
                          f"(need >= {ANDROID_PAGE:#x} for 16 KB page devices)")
        device_lib = (optional.get(stem) or {}).get("needed")
        own_allowed = (allowed - gpu_backends) | ({device_lib} if device_lib else set())
        extra = sorted(set(elf["needed"]) - own_allowed)
        if extra:
            loads_gpu = sorted(set(extra) & gpu_backends)
            errors.append(f"{target}: {name}: NEEDED {extra} beyond {sorted(own_allowed)}"
                          + (f" ({', '.join(loads_gpu)} is an optional GPU / NPU backend: only loaded on demand, "
                             f"never NEEDED)" if loads_gpu else ""))
        if device_lib and device_lib not in elf["needed"]:
            errors.append(f"{target}: {name}: does not need {device_lib} (was the GPU backend built?)")
        system_needed |= set(elf["needed"]) & set(profile["android_system"])
        exports |= {n for n, bind, defined in symbols if defined and bind in (STB_GLOBAL, STB_WEAK, STB_GNU_UNIQUE)}
        strong = [n for n, bind, defined in symbols if not defined and bind != STB_WEAK]
        if device_lib:
            from_device = re.compile(optional[stem]["imports"])
            strong = [n for n in strong if not from_device.match(n)]
            notes.append(f"{target}: {name} optional GPU backend: NEEDED {device_lib} (the device's; loaded only "
                         f"when the GPU is switched on)")
        imports[name] = strong
        notes.append(f"{target}: {name} NEEDED {elf['needed']}; {len(imports[name])} strong imports; "
                     f"{len(data) / 1e6:.2f} MB")
        if target == "arm64-v8a" and "aarch64_variants" in profile:
            errs, note = _check_aarch64_features(f"{target}: {name}", data, profile["aarch64_variants"].get(stem))
            errors += errs
            if note:
                notes.append(note)
    api = cmw.TARGETS[target].max_version[0]
    system, problem = stubs.exports(target, sorted(system_needed)) if stubs is not None else (None, "no NDK given")
    if system is None:
        errors.append(f"{target}: cannot resolve the imports against the NDK API {api} stubs of "
                      f"{sorted(system_needed)}: {problem}")
    else:
        for name, wanted in imports.items():
            missing = [n for n in wanted if n not in exports and n not in system]
            if missing:
                errors.append(f"{target}: {name}: {len(missing)} undefined symbols {_brief(missing)} are exported by "
                              f"none of its siblings, {cxx_name} or {sorted(system_needed)} at API {api}: "
                              f"dlopen fails on them")
    return errors, notes


def _check_ane_libs(target: str, libs: dict, machos: dict, expected: bool) -> list:
    """The iOS NPU backend's link rules (``machos``: {stem: parse_macho()} of the libraries that parsed). Always: no
    library has a load command for a private framework (the ANE's AppleNeuralEngine is dlopened at run time).
    ``expected`` (the target carries libggml-ane): libggml links @rpath/libggml-ane.dylib (the loader preloads it
    for that reason), libggml-ane links no sibling but ANE_SIBLINGS, and it exports ANE_EXPORTS."""
    errors = []
    for stem, macho in machos.items():
        private = [d for d in macho["dylibs"] if d.startswith(PRIVATE_FRAMEWORKS)]
        if private:
            errors.append(f"{target}: lib/{stem}.dylib: links {private}: a private framework may only be loaded at "
                          f"run time (dlopen), never linked")
    if not expected:
        return errors
    libggml, ane = machos.get("libggml"), machos.get(ANE_LIB)
    if libggml is not None and f"@rpath/{ANE_LIB}.dylib" not in libggml["dylibs"]:
        errors.append(f"{target}: lib/libggml.dylib does not link @rpath/{ANE_LIB}.dylib (was the ANE backend "
                      f"built and linked into libggml? wheelhouse.toml [ane] is enabled)")
    if ane is not None:
        siblings = [d for d in ane["dylibs"] if d.startswith("@rpath/")
                    and d[len("@rpath/"):-len(".dylib")] not in ANE_SIBLINGS]
        if siblings:
            errors.append(f"{target}: lib/{ANE_LIB}.dylib: links {siblings} (only {', '.join(ANE_SIBLINGS)} of its "
                          f"siblings)")
        exported = set(ane["defined"] or ())
        missing = [s for s in ANE_EXPORTS if f"_{s}" not in exported]
        if missing:
            errors.append(f"{target}: lib/{ANE_LIB}.dylib: does not export {missing} (the loader looks them up; "
                          f"is it patches/ane-backend.patch's build?)")
    return errors


def _check_ios_site_libs(target: str, libs: dict, minos: tuple, frameworks=None, ane: bool = False) -> tuple:
    """``frameworks``: {stem: (framework names)} a library may link from /System/Library/Frameworks; ``ane``: this
    target carries the iOS NPU backend (libggml-ane, _check_ane_libs)."""
    errors, notes = [], []
    machos = {}
    siblings = r"@rpath/(" + "|".join(re.escape(s) for s in libs) + r")\.dylib|/usr/lib/.+"
    cputype, platform = MACHO_EXPECT[target]
    limit = ios_minos_limit(target, minos)
    for stem, path in libs.items():
        name = f"{path.parent.name}/{path.name}"
        own = (frameworks or {}).get(stem) or ()
        allowed = re.compile(r"^(" + siblings + "".join(
            f"|/System/Library/Frameworks/{re.escape(f)}\\.framework/{re.escape(f)}" for f in own) + r")$")
        try:
            data = path.read_bytes()
            macho = parse_macho(data)
        except (ValueError, struct.error) as e:
            errors.append(f"{target}: {name}: {e}")
            continue
        machos[stem] = macho
        if macho["cputype"] != cputype:
            errors.append(f"{target}: {name}: cputype {macho['cputype']:#x} is not {target}")
        plats = macho_platforms(macho)
        if len(plats) != 1:
            errors.append(f"{target}: {name}: {len(plats)} platform load commands (expected one)")
        for plat, version, cmd in plats:
            if plat != platform:
                errors.append(f"{target}: {name}: platform {MACHO_PLATFORMS.get(plat, plat)} ({cmd}) is not "
                              f"{MACHO_PLATFORMS[platform]}")
            if version[:2] > limit:
                errors.append(f"{target}: {name}: minos {'.'.join(map(str, version))} ({cmd}) is above "
                              f"{'.'.join(map(str, limit))}")
        bad = [d for d in macho["dylibs"] if not allowed.match(d)]
        if bad:
            errors.append(f"{target}: {name}: links {bad} (only its siblings, /usr/lib"
                          f"{' and the ' + ', '.join(own) + ' frameworks' if own else ''})")
        if not macho["flags"] & MH_TWOLEVEL:
            errors.append(f"{target}: {name}: flat namespace (MH_TWOLEVEL not set)")
        if macho["undefined"] is None:
            errors.append(f"{target}: {name}: no LC_SYMTAB, so its imports cannot be checked")
        unbound = [f"{s} ({MACHO_SPECIAL_ORDINALS.get(o, f'ordinal {o}')})" for s, o in macho["undefined"] or []
                   if not 1 <= o <= len(macho["dylibs"])]
        if unbound:
            errors.append(f"{target}: {name}: {len(unbound)} undefined symbols bound to none of its dylibs "
                          f"{_brief(unbound)} (DYNAMIC_LOOKUP: dyld fails on them at run time)")
        notes.append(f"{target}: {name} {describe_macho(macho)}; {len(data) / 1e6:.2f} MB")
    errors += _check_ane_libs(target, libs, machos, ane)
    if ane and not any(e.startswith(f"{target}: lib/libggml") for e in errors) and ANE_LIB in machos:
        notes.append(f"{target}: lib/{ANE_LIB}.dylib iOS NPU backend: linked into libggml, exports "
                     f"{len(ANE_EXPORTS)} loader symbols, no private framework linked")
    return errors, notes


def verify_profile_wheel(path: Path, package: str, target: str, minos: tuple, stubs=None, hexagon=None,
                         ane=None) -> tuple:
    """verify-native for a ctypes package with a SITE_PROFILES entry (llama-cpp-python): the wheel holds
    exactly the profile's libraries (``hexagon``: hexagon_targets(), the NPU backend's library and marker; no
    HTP skeleton ever; ``ane``: ane_targets(), the iOS NPU backend's), checked like verify-site-packages checks the
    installed copy (on Android against the NDK's libc++_shared.so, which flet-libcpp-shared ships on the device)."""
    import tempfile

    profile = SITE_PROFILES[package]
    platform = cmw.platform_of(target)
    errors, notes = [], []
    with tempfile.TemporaryDirectory(prefix="verify-native-") as tmp:
        root = Path(tmp)
        prefix = profile["lib_dir"].rstrip("/") + "/"
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            members = [n for n in names if n.startswith(prefix) and "/" not in n[len(prefix):]
                       and n.endswith(".so" if platform == "android" else ".dylib")]
            for name in members:
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(name))
            if "hexagon" in profile:
                def head(name):
                    with zf.open(name) as stream:
                        return stream.read(20)

                errs, ns = check_npu_files(path.name, names, head, _npu_expected(target, hexagon, ane), platform)
                errors += errs
                notes += ns
        lib_dir = root / profile["lib_dir"]
        libs = _shared_libs(lib_dir, platform) if lib_dir.is_dir() else {}
        expected = profile_libs(profile, target, hexagon, ane)
        if sorted(libs) != sorted(expected):
            errors.append(f"{path.name}: {profile['lib_dir']} holds {sorted(libs)}, expected exactly "
                          f"{sorted(expected)}")
            libs = {k: v for k, v in libs.items() if k in expected}
        if profile.get("lgpl"):
            errors += [f"{path.name}: {e}" for lib in libs.values() for e in lgpl_errors(lib.name, lib.read_bytes())]
        if platform == "android":
            cxx, problem = stubs.libcxx(target) if stubs is not None else (None, "no NDK given")
            if cxx is None:
                errors.append(f"{path.name}: cannot check the imports against {profile['android_cxx']}: {problem}")
            errs, ns = _check_android_site_libs(target, root, libs, profile, stubs, cxx=[cxx] if cxx else [])
        else:
            errs, ns = _check_ios_site_libs(target, libs, minos, profile.get("ios_frameworks"),
                                            target in (ane or ()) and "ane" in profile)
    errors += [f"{path.name}: {e}" for e in errs if not (platform == "android" and cxx is None and "copies of" in e)]
    notes += [f"{path.name}: {n}" for n in ns]
    return errors, notes


def verify_site_packages(site_packages, platform: str, package: str, version: str, stubs=None,
                         minos: tuple = (13, 0), targets=None, hexagon=None, ane=None) -> tuple:
    """(errors, notes): the index-installed native ``package`` in each arch directory of a flet build's
    site-packages (build/site-packages/<target>) is the pinned build with the expected libraries
    (``hexagon``: hexagon_targets(), the NPU backend's library and marker per target; no HTP skeleton ever;
    ``ane``: ane_targets(), the iOS NPU backend's library and marker)."""
    name = cmw.canonical(package)
    profile = SITE_PROFILES.get(name)
    if profile is None:
        raise WheelsError(f"verify-site-packages knows no profile for {package} (known: {', '.join(SITE_PROFILES)})")
    site_packages = Path(site_packages)
    errors, notes, seen = [], [], False
    for target in cmw.TARGETS:
        if not cmw.on_platform(target, platform) or (targets is not None and target not in targets):
            continue
        arch_dir = site_packages / target
        if not arch_dir.is_dir():
            notes.append(f"{target}: no {arch_dir} (not built for this arch)")
            continue
        seen = True
        found = cmw._installed_dist_info(arch_dir, name)
        if len(found) != 1:
            errors.append(f"{target}: {len(found)} {name} dist-info directories in {arch_dir} (expected one)")
            continue
        dist_info, installed = found[0]
        if cmw.parse_version(installed) != cmw.parse_version(version):
            errors.append(f"{target}: {name} {installed} is installed, pyproject pins {version}")
        try:
            wheel = cmw.HeaderParser().parsestr((dist_info / "WHEEL").read_text(encoding="utf-8"))
        except OSError as e:
            errors.append(f"{target}: cannot read {dist_info.name}/WHEEL ({e})")
            continue
        build = (wheel.get("Build") or "").strip()
        tags = sorted(t.strip() for t in wheel.get_all("Tag") or [])
        parsed = cmw.parse_build_tag(build)
        if not parsed or parsed[0] < profile["min_build"]:
            errors.append(f"{target}: {name} {installed} has WHEEL Build {build or '(none)'}; need build "
                          f">= {profile['min_build']} (the mobile loader fixes)")
        lib_dir = arch_dir / profile["lib_dir"]
        if not lib_dir.is_dir():
            errors.append(f"{target}: no {profile['lib_dir']}/ in {arch_dir}")
            continue
        libs = _shared_libs(lib_dir, platform)
        expected = profile_libs(profile, target, hexagon, ane)
        if sorted(libs) != sorted(expected):
            others = sorted(p.name for p in lib_dir.iterdir())
            errors.append(f"{target}: {profile['lib_dir']} holds {sorted(libs)}, expected exactly "
                          f"{sorted(expected)} (directory: {others})")
            libs = {k: v for k, v in libs.items() if k in expected}
        notes.append(f"{target}: {name} {installed} build {build} {', '.join(tags)}")
        if "hexagon" in profile:
            # the whole site-packages of this arch: a skeleton may not ship in any package
            names = [p.relative_to(arch_dir).as_posix() for p in sorted(arch_dir.rglob("*")) if p.is_file()]
            errs, ns = check_npu_files(target, names, lambda n: _file_head(arch_dir / n),
                                       _npu_expected(target, hexagon, ane), platform)
            errors += errs
            notes += ns
        if platform == "android":
            errs, ns = _check_android_site_libs(target, arch_dir, libs, profile, stubs)
        else:
            errs, ns = _check_ios_site_libs(target, libs, minos, profile.get("ios_frameworks"),
                                            target in (ane or ()) and "ane" in profile)
        errors += errs
        notes += ns
    if not seen:
        errors.append(f"{site_packages}: no arch directory of the {platform} targets")
    return errors, notes


def cmd_verify_site_packages(ctx: Ctx, args) -> int:
    version = pinned_version(ctx.pyproject, args.package)
    if version is None:
        raise WheelsError(f"{ctx.pyproject}: no == pin of {args.package}")
    stubs = None
    if ctx.platform == "android":
        ndk = Path(args.ndk) if args.ndk else _any_ndk(ctx)
        stubs = NdkStubs(ndk)
        print(f"NDK for the import checks: {ndk or 'none (pass --ndk, or set NDK_HOME or ANDROID_HOME)'}")
    project = cmw.load_project(ctx.pyproject)
    ane = ane_targets(ctx) if ctx.platform == "ios" else ()
    if ctx.platform == "ios":
        print(f"NPU backend (wheelhouse.toml [ane]): {', '.join(ane) or 'switched off (none expected)'}")
    errors, notes = verify_site_packages(args.site_packages, ctx.platform, args.package, version, stubs,
                                         ctx.ios_deployment_target, project.android_archs + project.ios_archs,
                                         hexagon_targets(ctx), ane)
    for n in notes:
        print(f"ok      {n}")
    for e in errors:
        print(f"ERROR   {e}")
    print(f"verify-site-packages ({ctx.platform}, {cmw.canonical(args.package)} {version}): {len(errors)} errors")
    return 1 if errors else 0


# ============================================================================ device self-test report
def check_selftest_report(report: dict, platform: str, crypto_version: str, openssl: str,
                          pillow_version: str) -> list:
    """The smoke suite must show the self-built cryptography (with OpenSSL ``openssl``) and Pillow."""
    errors = []
    if report.get("suite") != "smoke":
        errors.append(f"suite is {report.get('suite')!r}, expected 'smoke' (the smoke suite's report or "
                      f"{WHEELS_MARKER} line)")
    if report.get("platform") != platform:
        errors.append(f"platform is {report.get('platform')!r}, expected {platform!r}")
    if not report.get("strict"):
        errors.append("the report is not from a strict (device) run")
    checks = {c.get("name"): c for c in report.get("checks") or [] if isinstance(c, dict)}

    def passed(name: str) -> dict | None:
        c = checks.get(name)
        if c is None:
            errors.append(f"check {name!r} is missing from the report")
            return None
        if c.get("status") != "pass":
            errors.append(f"check {name!r} is {c.get('status')}: {c.get('error') or c.get('reason')}")
            return None
        return c.get("detail") or {}

    fernet = passed("fernet")
    if fernet is not None:
        if fernet.get("version") != crypto_version:
            errors.append(f"cryptography {fernet.get('version')!r} on the device, expected {crypto_version}")
        text = fernet.get("openssl") or ""
        if not re.match(r"^OpenSSL " + re.escape(openssl) + r"(\s|$)", text):
            errors.append(f"cryptography's OpenSSL is {text!r}, expected OpenSSL {openssl}")
    pillow = passed("pillow")
    if pillow is not None:
        if pillow.get("version") != pillow_version:
            errors.append(f"Pillow {pillow.get('version')!r} on the device, expected {pillow_version}")
        features = pillow.get("features") or {}
        missing = [f for f in PILLOW_FEATURES if features.get(f) is not True]
        if missing:
            errors.append(f"Pillow features missing: {missing} (reported {features})")
        roundtrip = pillow.get("roundtrip") or {}
        bad = [f for f in PILLOW_ROUNDTRIP if not roundtrip.get(f)]
        if bad:
            errors.append(f"Pillow round-trip failed for {bad} (reported {roundtrip})")
        if pillow.get("font") != "FreeTypeFont":
            errors.append(f"ImageFont.load_default(size=24) gave {pillow.get('font')!r}, expected FreeTypeFont")
        if platform == "ios":
            modules = pillow.get("modules") or {}
            lacking = [m for m in PILLOW_IOS_FEATURES if modules.get(m) is not True]
            if lacking:
                errors.append(f"Pillow on iOS lacks {lacking} (reported {modules}): a reduced build, not PyPI's "
                              f"official wheel from the wheelhouse")
    return errors


def check_ane_selftest(report: dict, enabled: bool) -> list:
    """The iOS simulator smoke run and the NPU backend ([ane]): the ``llama_engine`` check passed (libggml loaded
    with libggml-ane linked in), its ``npu`` entry has the loader's NPU functions, ``shipped`` equals [ane] enabled,
    and with [ane] enabled its ``precheck`` (npu_precheck(), steps shipped, device, framework) shows "shipped" ok
    and "device" failed: a simulator stops there, before the private framework is touched; and its ``registered``
    (the NPU backends ggml has registered) is []."""
    checks = {c.get("name"): c for c in report.get("checks") or [] if isinstance(c, dict)}
    engine = checks.get("llama_engine")
    if engine is None:
        return ["check 'llama_engine' is missing from the report (the engine and its NPU entry)"]
    if engine.get("status") != "pass":
        return [f"check 'llama_engine' is {engine.get('status')}: {engine.get('error') or engine.get('reason')}"]
    npu = (engine.get("detail") or {}).get("npu")
    if not isinstance(npu, dict):
        return [f"llama_engine has no npu entry (got {npu!r})"]
    errors = []
    if npu.get("functions") is not True:
        errors.append(f"llama_engine npu: the loader's NPU functions are missing (functions = {npu.get('functions')!r})")
    if npu.get("shipped") is not enabled:
        errors.append(f"llama_engine npu: shipped = {npu.get('shipped')!r}, but wheelhouse.toml [ane] is "
                      f"{'enabled' if enabled else 'switched off'}")
    if enabled:
        pre = npu.get("precheck")
        steps = {s.get("name"): s for s in (pre or {}).get("steps") or [] if isinstance(s, dict)} \
            if isinstance(pre, dict) else {}
        if not steps:
            errors.append(f"llama_engine npu: no precheck steps (got {pre!r})")
        else:
            if (steps.get("shipped") or {}).get("ok") is not True:
                errors.append(f"llama_engine npu precheck: step 'shipped' is not ok: {steps.get('shipped')}")
            if (steps.get("device") or {}).get("ok") is not False:
                errors.append(f"llama_engine npu precheck: step 'device' should fail on the simulator (no Neural "
                              f"Engine), got {steps.get('device')}")
            if (steps.get("framework") or {}).get("ok"):
                errors.append(f"llama_engine npu precheck: step 'framework' ran on the simulator: {steps.get('framework')}")
        # at run time, not only in the patch text: neither the import nor ggml's registry start registered the ANE
        if npu.get("registered") != []:
            errors.append(f"llama_engine npu: registered = {npu.get('registered')!r}, expected [] on the simulator "
                          f"(nothing may register the NPU backend before the app starts it)")
    return errors


def ane_selftest_errors(report: dict, source, enabled: bool) -> tuple:
    """(errors, warning or None) of check_ane_selftest for the evidence load_selftest_evidence found: a
    GLOSSARION_WHEELS line carries only the wheel checks, so without a llama_engine check there it is a warning (the
    JSON report was not found), never an error."""
    has_engine = any(isinstance(c, dict) and c.get("name") == "llama_engine" for c in report.get("checks") or [])
    if WHEELS_MARKER in str(source) and not has_engine:
        return [], f"NPU backend not checked: {source} has no llama_engine check (selftest-smoke.json was not found)"
    return check_ane_selftest(report, enabled), None


def _wheels_payloads(text: str) -> list:
    """The JSON payloads of the GLOSSARION_WHEELS lines in a device log, oldest first."""
    found = []
    for line in text.splitlines():
        m = WHEELS_LINE.search(line)
        if m:
            found.append(m.group(1).rstrip())
    return found


def load_selftest_evidence(paths) -> tuple:
    """(report or None, where it came from or the reasons each input gave nothing).

    Each input is either a self-test report (``selftest-smoke.json``, the iOS simulator's app
    container) or a device log holding the smoke suite's ``GLOSSARION_WHEELS {json}`` marker line
    (logcat on Android: ``flet build apk`` makes release-mode APKs, debug-signed or not, so
    ``run-as`` cannot read the app's files). The first input that yields a report wins; in a log,
    the last marker of the smoke suite does.
    """
    tried = []
    for p in paths:
        path = Path(p)
        if not path.is_file():
            tried.append(f"{p}: not found")
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        body = text.lstrip("﻿ \t\r\n")
        if body.startswith("{"):
            try:
                data = json.loads(body)
            except ValueError as e:
                tried.append(f"{p}: not a valid JSON report ({e})")
                continue
            if isinstance(data, dict):
                return data, f"{p} (self-test report)"
            tried.append(f"{p}: not a JSON object")
            continue
        payloads = _wheels_payloads(text)
        if not payloads:
            tried.append(f"{p}: no {WHEELS_MARKER} line")
            continue
        parsed = []
        for raw in payloads:
            try:
                data = json.loads(raw)
            except ValueError:
                continue
            if isinstance(data, dict):
                parsed.append(data)
        if not parsed:
            tried.append(f"{p}: {len(payloads)} {WHEELS_MARKER} line(s), none valid JSON (cut off by the log?)")
            continue
        smoke = [d for d in parsed if d.get("suite") == "smoke"]
        return (smoke or parsed)[-1], f"{p} ({WHEELS_MARKER} line, {len(payloads)} found)"
    return None, tried


def cmd_assert_selftest(ctx: Ctx, args) -> int:
    report, source = load_selftest_evidence(args.report)
    if report is None:
        for reason in source:
            print(f"::error title=Mobile wheels on device::{reason}" if os.environ.get("GITHUB_ACTIONS")
                  else f"ERROR   {reason}")
        print(f"assert-selftest ({ctx.platform}): no self-test report or {WHEELS_MARKER} line: FAIL")
        return 1
    crypto = ctx.manifest.wheel("cryptography")
    if crypto is None:
        raise WheelsError(f"{ctx.manifest_path.name} does not build cryptography")
    pins = {name: pinned_version(ctx.pyproject, name) for name in ("cryptography", "pillow")}
    if pins["cryptography"] != crypto.version:
        raise WheelsError(f"pyproject pins cryptography {pins['cryptography']}, the manifest builds {crypto.version}")
    if pins["pillow"] is None:
        raise WheelsError("pyproject does not pin pillow with ==")
    pillow = ctx.manifest.wheel("pillow")
    if pillow is not None and pillow.version != pins["pillow"]:
        raise WheelsError(f"pyproject pins pillow {pins['pillow']}, the manifest builds {pillow.version}")
    openssl, _spec = openssl_spec(ctx)
    errors = check_selftest_report(report, ctx.platform, crypto.version, openssl, pins["pillow"])
    if ctx.platform == "ios":
        ane_errors, warning = ane_selftest_errors(report, source, bool(ane_targets(ctx)))
        errors += ane_errors
        if warning:
            print(f"::warning title=Mobile wheels on device::{warning}" if os.environ.get("GITHUB_ACTIONS")
                  else f"WARNING {warning}")
    for e in errors:
        print(f"::error title=Mobile wheels on device::{e}" if os.environ.get("GITHUB_ACTIONS") else f"ERROR   {e}")
    print(f"assert-selftest ({ctx.platform}, {source}): cryptography {crypto.version} with OpenSSL {openssl}, "
          f"pillow {pins['pillow']}: {'FAIL' if errors else 'PASS'}")
    return 1 if errors else 0


# ============================================================================ CLI
def cmd_env(ctx: Ctx, args) -> None:
    tc = ctx.toolchain
    targets = ctx.targets()
    values = {
        "PACKAGES": " ".join(w.name for w in ctx.wheels()),
        "FORGE_REPO": tc["mobile_forge"]["repo"],
        "FORGE_REV": tc["mobile_forge"]["rev"],
        "CROSSENV_REPO": tc["crossenv"]["repo"],
        "CROSSENV_REV": tc["crossenv"]["rev"],
        "PYTHON_BUILD_RELEASE": str(tc["python_build_release"]),
        "PY_FULL": ctx.py_full,
        "PY_SHORT": ctx.py_short,
        "FORGE_HOST": FORGE_HOST[ctx.platform],
        "RUST_VERSION": str(tc["rust"]),
        "RUST_TARGETS": ",".join(RUST_TARGETS[t] for t in targets),
        "WHEEL_BUILD_TAG": str(ctx.manifest.build_tag),
    }
    if ctx.platform == "android":
        values["ANDROID_ABIS"] = " ".join(targets)
        values["ANDROID_NDK_VERSION"] = str(tc["android_ndk"])
        # the NPU backend's SDK download (the workflow caches it under this sha256); empty when switched off
        spec = hexagon_spec(ctx.data, ctx.manifest_path.name)
        values["HEXAGON_SDK_FILE"] = spec["sdk"]["file"] if spec else ""
        values["HEXAGON_SDK_SHA256"] = spec["sdk"]["sha256"] if spec else ""
    else:
        # the iOS NPU backend's switch (the workflow logs it; stage-ane writes the CMake initial cache from it)
        values["ANE_ENABLED"] = "true" if ane_spec(ctx.data, ctx.manifest_path.name) is not None else "false"
    # No IPHONEOS_DEPLOYMENT_TARGET / OPENSSL_STATIC here: forge's compile_env() never passes the
    # outer environment to the build, so those live in the recipes' script_env (checked below).
    for w in ctx.wheels():
        ctx.recipe_dir(w)            # recipe version / build number / iOS deployment target match the manifest
    if args.constraints_out:
        constraints = tc.get("pip_constraints") or {}
        path = Path(args.constraints_out).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(f"{k}=={v}\n" for k, v in constraints.items()), encoding="utf-8")
        values["PIP_CONSTRAINT"] = str(path)
    if args.format == "github":
        for k, v in values.items():
            print(f"{k.lower()}={v}")
    else:
        for k, v in values.items():
            print(f"export {k}={shlex.quote(v)}")


def cmd_fetch(ctx: Ctx, args) -> None:
    hexagon_dest = Path(args.hexagon_dest) if getattr(args, "hexagon_dest", None) else None
    for url, path, sha in fetch_plan(ctx, args.packages, Path(args.dest), hexagon_dest):
        download_verified(url, path, sha)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Self-built mobile wheels: build helpers and checks (see docstring).")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="wheelhouse.toml")
    ap.add_argument("--pyproject", default=str(DEFAULT_PYPROJECT), help="the mobile pyproject.toml (pins, uv.lock)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, help_text, packages=False):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--platform", required=True, choices=PLATFORMS)
        if packages:
            p.add_argument("packages", nargs="*", help="packages (default: all the manifest builds for the platform)")
        return p

    p = add("packages", "print the packages built for the platform")
    p.add_argument("--retagged", action="store_true",
                   help="print the packages taken from PyPI's official wheels instead ([wheel.retag])")
    p = add("recipe", "print a package's recipe directory")
    p.add_argument("package")
    p = add("env", "print the pinned build inputs")
    p.add_argument("--format", choices=("shell", "github"), default="shell")
    p.add_argument("--constraints-out", help="write the pip constraints file here and export PIP_CONSTRAINT")
    p = add("fetch", "download and sha256-check the build inputs", packages=True)
    p.add_argument("--dest", required=True, help="forge's downloads/ directory")
    p.add_argument("--hexagon-dest", help="where the Hexagon SDK tarball goes (default: --dest; CI caches it)")
    p = add("stage-openssl", "swap in the static BeeWare OpenSSL", packages=True)
    p.add_argument("--downloads", required=True)
    p.add_argument("--forge", required=True, help="the mobile-forge checkout (cwd of setup.sh)")
    p = add("stage-opencl", "Android: OpenCL headers + a link-time libOpenCL.so into the NDK sysroot",
            packages=True)
    p.add_argument("--downloads", required=True)
    p.add_argument("--ndk", required=True, help="the NDK forge builds with ($NDK_HOME)")
    p.add_argument("--work", required=True, help="scratch directory for the sources and the loader build")
    p = add("stage-hexagon", "Android: the Hexagon SDK + the arm64 llama-cpp-python build's CMake initial cache",
            packages=True)
    p.add_argument("--downloads", required=True, help="where fetch put the SDK tarball (fetch --hexagon-dest)")
    p.add_argument("--ndk", required=True, help="the NDK forge builds with ($NDK_HOME): the initial cache goes there")
    p.add_argument("--work", required=True, help="where the SDK is unpacked (reused while its sha256 matches)")
    p = add("stage-ane", "iOS: the llama-cpp-python iOS build's CMake initial cache (GGML_ANE ON / OFF from [ane])",
            packages=True)
    p.add_argument("--xcframework", required=True,
                   help="the support tree's Python.xcframework ($MOBILE_FORGE_IOS_SUPPORT_PATH/support/<py>/iOS/"
                        "Python.xcframework): the cache goes into each slice, where {HOST_PYTHON_HOME} points")
    p.add_argument("--forge", help="the mobile-forge checkout: checks that its build.py and cross.py still point "
                                   "{HOST_PYTHON_HOME} at those slices before anything is written")
    p = add("collect", "copy the promised wheels from forge's dist/ into the wheel cache", packages=True)
    p.add_argument("--dist", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--logs", help="forge's logs/ directory (maturin version for build-info.json)")
    p = add("retag", "fetch PyPI's official wheels of the [wheel.retag] targets and retag them into the cache")
    p.add_argument("--downloads", required=True, help="where the official wheels are downloaded (kept for "
                                                      "verify-native --official)")
    p.add_argument("--cache", required=True)
    p = add("assemble", "copy the cached wheels into the wheelhouse and write SHA256SUMS")
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p = add("provenance", "write provenance.json into the wheelhouse")
    p.add_argument("--wheelhouse", required=True)
    p.add_argument("--cache")
    p.add_argument("--built", default="", help="packages built in this run (the rest came from the cache)")
    p = add("verify-native", "static checks of the native binaries")
    p.add_argument("--ndk", help="Android NDK whose API-level stub libraries resolve the imports "
                                 "(default: $NDK_HOME, else $ANDROID_HOME/ndk/<toolchain.android_ndk>)")
    p.add_argument("--official", help="the official wheels retag downloaded (required when the platform has "
                                      "[wheel.retag] targets)")
    p.add_argument("wheelhouse")
    p = add("verify-site-packages", "static checks of an index-installed native package after flet build")
    p.add_argument("--package", required=True, choices=sorted(SITE_PROFILES))
    p.add_argument("--ndk", help="Android NDK for the import checks (default: $NDK_HOME, else an NDK under "
                                 "$ANDROID_HOME/ndk)")
    p.add_argument("site_packages", help="build/site-packages (holds one directory per target arch)")
    p = add("assert-selftest", "check the device self-test (a report, or a log with the GLOSSARION_WHEELS line)")
    p.add_argument("report", nargs="+",
                   help="selftest-smoke.json or a device log (logcat); the first that yields a report is used")
    args = ap.parse_args(argv)

    try:
        ctx = Ctx(args.manifest, args.platform, args.pyproject)
        if args.cmd == "packages":
            if args.retagged:
                print(" ".join(dict.fromkeys(w.name for w, _t in ctx.retagged())))
            else:
                print(" ".join(w.name for w in ctx.wheels()))
        elif args.cmd == "recipe":
            print(ctx.recipe_dir(ctx.wheels([args.package])[0]))
        elif args.cmd == "env":
            cmd_env(ctx, args)
        elif args.cmd == "fetch":
            cmd_fetch(ctx, args)
        elif args.cmd == "stage-openssl":
            cmd_stage_openssl(ctx, args)
        elif args.cmd == "stage-opencl":
            cmd_stage_opencl(ctx, args)
        elif args.cmd == "stage-hexagon":
            cmd_stage_hexagon(ctx, args)
        elif args.cmd == "stage-ane":
            cmd_stage_ane(ctx, args)
        elif args.cmd == "collect":
            cmd_collect(ctx, args)
        elif args.cmd == "retag":
            cmd_retag(ctx, args)
        elif args.cmd == "assemble":
            cmd_assemble(ctx, args)
        elif args.cmd == "provenance":
            cmd_provenance(ctx, args)
        elif args.cmd == "verify-site-packages":
            return cmd_verify_site_packages(ctx, args)
        elif args.cmd == "verify-native":
            return cmd_verify_native(ctx, args)
        elif args.cmd == "assert-selftest":
            return cmd_assert_selftest(ctx, args)
    except (WheelsError, cmw.ManifestError, OSError, KeyError, ValueError, subprocess.CalledProcessError) as e:
        print(f"wheels.py {args.cmd}: error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
