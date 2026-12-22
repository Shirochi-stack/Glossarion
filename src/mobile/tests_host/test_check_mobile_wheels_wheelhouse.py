"""Offline tests for the self-built mobile wheels.

* tools/check_mobile_wheels.py: --wheelhouse / --wheelhouse-plan / --verify-wheelhouse /
  --verify-installed / --platform, pip's ranking, the manifest checks, and that without the
  new flags nothing changes (the pins keep failing while no index has their mobile wheels).
* ci/wheels/wheels.py: ELF / Mach-O checks (including the load commands forge's Rust builds
  really carry, and the imports: undefined OpenSSL symbols, NDK-stub resolution, Mach-O library
  ordinals, the shape of run 37697523575's broken Android module), the self-test assertion (JSON
  report or the logcat GLOSSARION_WHEELS line), OpenSSL staging (only the staged static OpenSSL
  may remain in the support tree), collect / assemble, the pinned inputs.
* ci/wheels/build_wheels.sh: run end to end with git, uv, setup.sh and forge stubbed (needs bash),
  asserting every wheels.py and forge call's exact arguments.
* The committed ci/wheels files agree with pyproject.toml, uv.lock and mobile-forge upstream.

Everything runs on synthetic wheels in tmp_path and a fake index (Fetcher._get is replaced),
so no network is used.

Run: python -m pytest -p no:cacheprovider -W ignore tests_host/test_check_mobile_wheels_wheelhouse.py
"""
from __future__ import annotations

import base64
import hashlib
import importlib
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import types
import tarfile
import zipfile
from pathlib import Path

import pytest

MOBILE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MOBILE / "tools"))
cmw = importlib.import_module("check_mobile_wheels")
_spec = importlib.util.spec_from_file_location("mobile_ci_wheels", MOBILE / "ci" / "wheels" / "wheels.py")
wh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wh)

CRYPTO_SHA = "7b46165bb56eb4704e2eaaf86f3c940d19154535d9b0ca7d6d590b04060e00d5"
PILLOW_SHA = "cdcd1ba258178f7356d74170c9a81ba4eab6a5d55748bc402a5a2a6fe6be3510"
CRYPTO_REQS = ['cffi>=2.0.0; platform_python_implementation != "PyPy"',
               'typing-extensions>=4.13.2; python_full_version < "3.11"']
PILLOW_REQS = ["flet-libjpeg==3.0.90", "flet-libfreetype==2.13.3", "flet-libwebp==1.6.0"]
ANDROID = ["arm64-v8a", "x86_64"]
IOS = ["iphoneos.arm64", "iphonesimulator.arm64", "iphonesimulator.x86_64"]
LABEL = {k: t.label for k, t in cmw.TARGETS.items()}

MANIFEST = f"""
schema = 1
build_tag = 1000

[toolchain]
python_build_release = "20260921"
python_version = "3.13.15"
android_ndk = "27.3.13750724"
rust = "1.98.1"
ios_deployment_target = "13.0"
mobile_forge = {{ repo = "https://github.com/flet-dev/mobile-forge", rev = "{'a' * 40}" }}
crossenv = {{ repo = "https://github.com/flet-dev/crossenv", rev = "{'b' * 40}" }}
support_sha256 = {{ android = "{'1' * 64}", ios = "{'2' * 64}" }}
pip_constraints = {{ cffi = "2.0.0", maturin = "1.15.0" }}

[openssl]
version = "3.5.9"
[openssl.android]
repo = "beeware/cpython-android-source-deps"
tag = "openssl-3.5.9-0"
build = "0"
[openssl.android.assets]
"arm64-v8a" = {{ file = "openssl-3.5.9-0-aarch64-linux-android.tar.gz", sha256 = "{'3' * 64}" }}
"x86_64" = {{ file = "openssl-3.5.9-0-x86_64-linux-android.tar.gz", sha256 = "{'4' * 64}" }}
[openssl.ios]
repo = "beeware/cpython-apple-source-deps"
tag = "OpenSSL-3.5.9-1"
build = "1"
[openssl.ios.assets]
"iphoneos.arm64" = {{ file = "openssl-3.5.9-1-iphoneos.arm64.tar.gz", sha256 = "{'5' * 64}" }}
"iphonesimulator.arm64" = {{ file = "openssl-3.5.9-1-iphonesimulator.arm64.tar.gz", sha256 = "{'6' * 64}" }}
"iphonesimulator.x86_64" = {{ file = "openssl-3.5.9-1-iphonesimulator.x86_64.tar.gz", sha256 = "{'7' * 64}" }}

[[wheel]]
name = "cryptography"
version = "50.0.2"
recipe = "recipes/cryptography"
sdist_sha256 = "{CRYPTO_SHA}"
targets = {json.dumps(ANDROID + IOS)}
requires_dist = {json.dumps(CRYPTO_REQS)}

[[wheel]]
name = "pillow"
version = "13.0.0"
recipe = "recipes/pillow"
sdist_sha256 = "{PILLOW_SHA}"
targets = {json.dumps(ANDROID)}
requires_dist = {json.dumps(PILLOW_REQS)}
"""

PYPROJECT = """
[project]
name = "fixture"
version = "1.0"
dependencies = [
  "cryptography==50.0.2",
  "pillow==13.0.0",
  "app-pure==1.0",
]

[tool.flet.android]
target_arch = ["arm64-v8a", "x86_64"]
"""

UV_LOCK = f"""
version = 1

[[package]]
name = "cryptography"
version = "50.0.2"
sdist = {{ url = "https://files.pythonhosted.org/x/cryptography-50.0.2.tar.gz", hash = "sha256:{CRYPTO_SHA}" }}

[[package]]
name = "pillow"
version = "13.0.0"
sdist = {{ url = "https://files.pythonhosted.org/x/pillow-13.0.0.tar.gz", hash = "sha256:{PILLOW_SHA}" }}
"""


# --------------------------------------------------------------------------- fixtures / builders
def _record_line(path: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{path},sha256={digest},{len(data)}"


def make_wheel(directory: Path, name: str, version: str, tag: str, build: str = "1000", requires=(),
               files: dict | None = None, wheel_build: str | None = "same", wheel_tags=None,
               meta_name: str | None = None) -> Path:
    """A minimal valid wheel; the keyword arguments break it in specific ways."""
    dist = name.replace("-", "_")
    filename = f"{dist}-{version}-{build}-{tag}.whl" if build else f"{dist}-{version}-{tag}.whl"
    dist_info = f"{dist}-{version}.dist-info"
    members = dict(files if files is not None else {f"{dist}/__init__.py": b"x = 1\n"})
    meta = f"Metadata-Version: 2.1\nName: {meta_name or name}\nVersion: {version}\n"
    meta += "".join(f"Requires-Dist: {r}\n" for r in requires) + "\nlong description\n"
    members[f"{dist_info}/METADATA"] = meta.encode()
    build_line = build if wheel_build == "same" else wheel_build
    wheel = "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\n"
    wheel += f"Build: {build_line}\n" if build_line else ""
    wheel += "".join(f"Tag: {t}\n" for t in (wheel_tags or [tag]))
    members[f"{dist_info}/WHEEL"] = wheel.encode()
    record = [_record_line(p, d) for p, d in members.items()] + [f"{dist_info}/RECORD,,"]
    members[f"{dist_info}/RECORD"] = ("\n".join(record) + "\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p, d in members.items():
            zf.writestr(p, d)
    return path


def full_wheelhouse(directory: Path, targets_crypto=None, targets_pillow=None) -> Path:
    for t in targets_crypto if targets_crypto is not None else ANDROID + IOS:
        make_wheel(directory, "cryptography", "50.0.2", f"cp313-cp313-{LABEL[t]}",
                   requires=CRYPTO_REQS + ['bcrypt>=3.1.5; extra == "ssh"'])
    for t in targets_pillow if targets_pillow is not None else ANDROID:
        make_wheel(directory, "pillow", "13.0.0", f"cp313-cp313-{LABEL[t]}",
                   requires=["flet-libjpeg (==3.0.90)", "flet-libfreetype (==2.13.3)", "flet-libwebp (==1.6.0)",
                             'furo; extra == "docs"'])
    return directory


def _serve_range(blob: bytes, byte_range: str) -> bytes:
    """The body of a 206 for ``bytes=-N`` / ``bytes=A-B`` / ``bytes=A-``."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range)
    if m.group(1) == "":
        return blob[-int(m.group(2)):]
    return blob[int(m.group(1)):int(m.group(2)) + 1 if m.group(2) else None]


class FakeIndex:
    """PyPI simple/JSON + pypi.flet.dev served from memory (stands in for Fetcher._get)."""

    def __init__(self):
        self.pypi: dict[str, list] = {}
        self.flet: dict[str, list] = {}
        self.meta: dict[tuple, list] = {}
        self.blobs: dict[str, bytes] = {}       # flet file URL -> wheel bytes (served with Range support)
        self.ranges: list[str] = []

    def add(self, source: str, name: str, *filenames: str, requires=None, version=None):
        getattr(self, source).setdefault(name, []).extend(filenames)
        if requires is not None:
            self.meta[(name, version)] = list(requires)

    def get(self, fetcher, url: str, accept=None, byte_range=None):
        fetcher.requests += 1
        if byte_range is not None:
            self.ranges.append(byte_range)
            blob = self.blobs.get(url)
            if blob is None:
                return 404, b""
            return 206, _serve_range(blob, byte_range)
        if url == f"{cmw.FLET_INDEX}/":
            links = "".join(f'<a href="{cmw.FLET_INDEX}/{n}/">{n}</a>\n' for n in self.flet)
            return 200, f"<html><body>{links}</body></html>".encode()
        m = re.fullmatch(re.escape(cmw.PYPI_SIMPLE) + r"/([^/]+)/", url)
        if m:
            files = self.pypi.get(m.group(1))
            if files is None:
                return 404, b""
            return 200, json.dumps({"files": [{"filename": f, "requires-python": ">=3.9", "yanked": False}
                                              for f in files]}).encode()
        m = re.fullmatch(re.escape(cmw.FLET_INDEX) + r"/([^/]+)/", url)
        if m:
            files = self.flet.get(m.group(1), [])
            return 200, "".join(f'<a href="{cmw.FLET_INDEX}/files/{f}#sha256=0">{f}</a>\n' for f in files).encode()
        m = re.fullmatch(re.escape(cmw.PYPI_JSON) + r"/([^/]+)/([^/]+)/json", url)
        if m:
            reqs = self.meta.get((m.group(1), m.group(2)))
            if reqs is None:
                return 404, b""
            return 200, json.dumps({"info": {"requires_dist": reqs}}).encode()
        return 404, b""


def default_index() -> FakeIndex:
    ix = FakeIndex()
    ix.add("pypi", "cryptography", "cryptography-50.0.2.tar.gz", "cryptography-50.0.2-cp311-abi3-manylinux_2_28_x86_64.whl",
           requires=CRYPTO_REQS + ['bcrypt>=3.1.5; extra == "ssh"'], version="50.0.2")
    ix.add("flet", "cryptography", *(f"cryptography-43.0.1-10-cp313-cp313-{LABEL[t]}.whl" for t in ANDROID + IOS))
    ix.add("pypi", "cffi", "cffi-2.1.1-cp313-cp313-manylinux_2_17_x86_64.whl", requires=["pycparser"], version="2.1.1")
    ix.add("flet", "cffi", *(f"cffi-2.0.0-1-cp313-cp313-{LABEL[t]}.whl" for t in ANDROID + IOS))
    ix.meta[("cffi", "2.0.0")] = ["pycparser; implementation_name != 'PyPy'"]
    ix.add("pypi", "pycparser", "pycparser-2.23-py3-none-any.whl", requires=[], version="2.23")
    ix.add("pypi", "pillow", "pillow-13.0.0.tar.gz", "pillow-13.0.0-cp313-cp313-manylinux_2_28_x86_64.whl",
           *(f"pillow-13.0.0-cp313-cp313-{LABEL[t]}.whl" for t in IOS),
           requires=['furo; extra == "docs"'], version="13.0.0")
    ix.add("flet", "pillow", *(f"pillow-12.2.0-2-cp313-cp313-{LABEL[t]}.whl" for t in ANDROID))
    for lib, ver, build in (("flet-libjpeg", "3.0.90", "1"), ("flet-libfreetype", "2.13.3", "10"),
                            ("flet-libwebp", "1.6.0", "1")):
        ix.add("flet", lib, *(f"{lib.replace('-', '_')}-{ver}-{build}-py3-none-{LABEL[t]}.whl" for t in ANDROID))
        ix.meta[(lib, ver)] = []
    ix.add("pypi", "app-pure", "app_pure-1.0-py3-none-any.whl", requires=[], version="1.0")
    return ix


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """pyproject + uv.lock + wheelhouse.toml in tmp_path, and the fake index behind Fetcher._get."""
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (root / "uv.lock").write_text(UV_LOCK, encoding="utf-8")
    (root / "wheelhouse.toml").write_text(MANIFEST, encoding="utf-8")
    index = default_index()
    monkeypatch.setattr(cmw.Fetcher, "_get",
                        lambda self, url, accept=None, byte_range=None: index.get(self, url, accept, byte_range))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return {"root": root, "index": index, "tmp": tmp_path}


def run_main(proj, *extra, platform=None):
    root = proj["root"]
    out = proj["tmp"] / f"result-{len(list(proj['tmp'].glob('result-*')))}.json"
    argv = ["--pyproject", str(root / "pyproject.toml"), "--wheelhouse-manifest", str(root / "wheelhouse.toml"),
            "--no-host", "--json", str(out), "-q"]
    if platform:
        argv += ["--platform", platform]
    rc = cmw.main(argv + list(extra))
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    return rc, data


def errors_text(data) -> str:
    return "\n".join(data.get("errors", []))


# --------------------------------------------------------------------------- unchanged default behaviour
def test_without_flags_the_pins_fail_closed(proj):
    rc, data = run_main(proj)
    assert rc == 1
    errs = errors_text(data)
    for target in ("android-arm64", "android-x86_64", "ios-device", "ios-sim-arm64", "ios-sim-x86_64"):
        assert f"[{target}] cryptography" in errs
    assert "[android-arm64] pillow" in errs and "[ios-device] pillow" not in errs
    assert "wheelhouse" not in data  # no new keys in the default JSON
    assert not any("[wheelhouse]" in e for e in data["errors"])


def test_without_flags_a_wheelhouse_on_disk_is_ignored(proj):
    full_wheelhouse(proj["tmp"] / "wh")
    rc, data = run_main(proj)
    assert rc == 1 and "[android-arm64] cryptography" in errors_text(data)


def test_legacy_ranking_still_prefers_flet_files():
    target = cmw.TARGETS["arm64-v8a"]

    class F:
        def files(self, name):
            return [cmw.parse_filename("lib-1.0-cp313-cp313-android_24_arm64_v8a.whl", "lib", "pypi"),
                    cmw.parse_filename("lib-1.0-1-cp313-cp313-android_24_arm64_v8a.whl", "lib", "flet")]

    legacy = cmw.Resolver(target, F(), set(), set()).pick("lib")
    assert legacy.file.source == "flet"


# --------------------------------------------------------------------------- pypi.flet.dev wheel METADATA
def _engine_index(proj, tmp_path, *, libcpp=True):
    """A pin like llama-cpp-python: PyPI's JSON lacks the Android-only flet-libcpp-shared that the
    flet wheels' METADATA declares."""
    index = proj["index"]
    pypi_reqs = ["typing-extensions>=4.5.0", "jinja2>=2.11.3"]
    index.add("pypi", "engine", "engine-0.3.32.tar.gz", requires=pypi_reqs, version="0.3.32")
    for t in ANDROID + IOS:
        reqs = pypi_reqs + (["flet-libcpp-shared>=27.2.12479018"] if t in ANDROID else [])
        w = make_wheel(tmp_path / "flet", "engine", "0.3.32", f"cp313-cp313-{LABEL[t]}", build="2", requires=reqs)
        index.add("flet", "engine", w.name)
        index.blobs[f"{cmw.FLET_INDEX}/files/{w.name}"] = w.read_bytes()
    index.add("pypi", "typing-extensions", "typing_extensions-4.16.0-py3-none-any.whl", requires=[], version="4.16.0")
    index.add("pypi", "jinja2", "jinja2-3.1.6-py3-none-any.whl", requires=["MarkupSafe>=2.0"], version="3.1.6")
    index.add("pypi", "markupsafe", "markupsafe-3.0.3-py3-none-any.whl", requires=[], version="3.0.3")
    if libcpp:
        index.add("flet", "flet-libcpp-shared",
                  *(f"flet_libcpp_shared-27.3.13750724-1-py3-none-{LABEL[t]}.whl" for t in ANDROID))
        index.meta[("flet-libcpp-shared", "27.3.13750724")] = []
    root = proj["root"]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    (root / "pyproject.toml").write_text(text.replace('"app-pure==1.0",', '"app-pure==1.0",\n  "engine==0.3.32",'),
                                         encoding="utf-8")
    return index


def test_flet_wheel_metadata_adds_dependencies_pypi_json_lacks(proj, tmp_path):
    _engine_index(proj, tmp_path)
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 0, errors_text(data)
    for key in ("android-arm64", "android-x86_64"):
        row = data["targets"][key]
        assert row["engine"]["source"] == "flet"
        assert row["flet-libcpp-shared"]["version"] == "27.3.13750724"
        assert "engine" in row["flet-libcpp-shared"]["parents"]
        assert row["markupsafe"]["version"] == "3.0.3"
    for key in ("ios-device", "ios-sim-arm64", "ios-sim-x86_64"):
        assert "flet-libcpp-shared" not in data["targets"][key] and "jinja2" in data["targets"][key]
    # one suffix read per wheel: the .dist-info members sit in the last 64 KiB
    assert proj["index"].ranges and set(proj["index"].ranges) == {"bytes=-65536"}


def test_flet_wheel_dependency_without_a_wheel_is_an_error(proj, tmp_path):
    _engine_index(proj, tmp_path, libcpp=False)
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 1
    errs = errors_text(data)
    assert "[android-arm64] flet-libcpp-shared" in errs and "needed by engine" in errs
    assert "[ios-device] flet-libcpp-shared" not in errs


def test_unreadable_flet_wheel_falls_back_to_pypi_json(proj, tmp_path):
    index = _engine_index(proj, tmp_path, libcpp=False)
    index.blobs.clear()                       # 404 on every ranged read
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 0, errors_text(data)
    assert "flet-libcpp-shared" not in data["targets"]["android-arm64"]
    assert "jinja2" in data["targets"]["android-arm64"]


def test_remote_metadata_before_the_tail_and_stored_members(tmp_path):
    """METADATA written first and a large incompressible member after it: the reader follows the
    central directory to ranged reads before the 64 KiB tail; stored (method 0) members work too."""
    path = tmp_path / "big-1.0-1-cp313-cp313-android_24_x86_64.whl"
    meta = (b"Metadata-Version: 2.1\nName: big\nVersion: 1.0\nRequires-Dist: flet-libcpp-shared>=27\n"
            b"Requires-Dist: numpy\n\nbody\n")
    f = cmw.parse_filename(path.name, "big", "flet")
    f.url = "https://pypi.flet.dev/-/x/" + path.name
    for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED):
        with zipfile.ZipFile(path, "w", method) as zf:
            zf.writestr("big-1.0.dist-info/METADATA", meta)
            zf.writestr("big/blob.bin", os.urandom(300_000))
            zf.writestr("big-1.0.dist-info/WHEEL", b"Wheel-Version: 1.0\n")
        blob = path.read_bytes()
        ranges = []

        class F(cmw.Fetcher):
            def _get(self, url, accept=None, byte_range=None):
                ranges.append(byte_range)
                return 206, _serve_range(blob, byte_range)

        assert F().wheel_requires_dist(f) == ["flet-libcpp-shared>=27", "numpy"]
        assert ranges[0] == "bytes=-65536" and len(ranges) >= 2

    class Junk(cmw.Fetcher):
        def _get(self, url, accept=None, byte_range=None):
            return 206, b"not a zip"

    assert Junk().wheel_requires_dist(f) is None   # the caller then falls back to PyPI JSON


def test_flet_index_links_keep_their_url():
    class F(cmw.Fetcher):
        def _get(self, url, accept=None, byte_range=None):
            if url == f"{cmw.FLET_INDEX}/":
                return 200, b'<a href="https://pypi.flet.dev/x/">x</a>'
            if "pypi.org" in url:
                return 404, b""
            return 200, (b'<a rel="internal" href="https://pypi.flet.dev/-/ver_1/x-1.0-2-cp313-cp313-android_24_x86_64.whl'
                         b'#sha256=00" data-requires-python="&gt;=3.8">x-1.0-2-cp313-cp313-android_24_x86_64.whl</a>')

    (df,) = F().files("x")
    assert df.url == "https://pypi.flet.dev/-/ver_1/x-1.0-2-cp313-cp313-android_24_x86_64.whl"
    assert df.requires_python == ">=3.8" and df.build == (2, "")


# --------------------------------------------------------------------------- pip ranking
def test_tag_priority_follows_pip():
    t = cmw.TARGETS["arm64-v8a"]

    def prio(fn):
        return cmw.tag_priority(cmw.parse_filename(fn, "x", "pypi"), t)

    order = ["x-1-cp313-cp313-android_24_arm64_v8a.whl", "x-1-cp313-cp313-android_21_arm64_v8a.whl",
             "x-1-cp313-abi3-android_24_arm64_v8a.whl", "x-1-cp312-abi3-android_24_arm64_v8a.whl",
             "x-1-cp37-abi3-android_24_arm64_v8a.whl", "x-1-py3-none-android_24_arm64_v8a.whl",
             "x-1-py312-none-android_24_arm64_v8a.whl", "x-1-py3-none-any.whl", "x-1-py312-none-any.whl"]
    prios = [prio(fn) for fn in order]
    assert all(p is not None for p in prios)
    assert prios == sorted(prios, reverse=True)
    assert prio("x-1-cp313-cp313-android_26_arm64_v8a.whl") is None  # above API 24
    assert prio("x-1-cp313-cp313-android_24_x86_64.whl") is None


def test_pip_rank_build_tag_breaks_ties_and_index_wins_exact_ties():
    t = cmw.TARGETS["iphoneos.arm64"]
    local = cmw.parse_filename("pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl", "pillow", "wheelhouse")
    index_same = cmw.parse_filename("pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl", "pillow", "pypi")
    index_plain = cmw.parse_filename("pillow-13.0.0-cp313-cp313-ios_13_0_arm64_iphoneos.whl", "pillow", "pypi")
    index_more = cmw.parse_filename("pillow-13.0.0-1001-cp313-cp313-ios_13_0_arm64_iphoneos.whl", "pillow", "flet")
    assert local.build == (1000, "") and index_plain.build == ()

    def best(*files):
        return max(files, key=lambda f: cmw.pip_rank(f, t))

    assert best(local, index_plain) is local
    assert best(local, index_same) is index_same
    assert best(local, index_more) is index_more
    # a better tag beats any build tag
    abi3 = cmw.parse_filename("pillow-13.0.0-1000-cp311-abi3-ios_13_0_arm64_iphoneos.whl", "pillow", "wheelhouse")
    assert best(abi3, index_plain) is index_plain


# --------------------------------------------------------------------------- plan / wheelhouse modes
def test_plan_mode_passes_and_checks_transitive_dependencies(proj):
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 0, errors_text(data)
    arm = data["targets"]["android-arm64"]
    assert arm["cryptography"]["source"] == "planned"
    assert arm["cryptography"]["file"] == "cryptography-50.0.2-1000-cp313-cp313-android_24_arm64_v8a.whl"
    assert arm["pillow"]["source"] == "planned"
    for lib in ("flet-libjpeg", "flet-libfreetype", "flet-libwebp"):   # from the planned metadata
        assert arm[lib]["source"] == "flet" and "pillow" in arm[lib]["parents"]
    assert arm["cffi"]["version"] == "2.0.0"
    assert "typing-extensions" not in arm
    assert data["targets"]["ios-device"]["pillow"]["source"] == "pypi"
    assert {row["status"] for row in data["wheelhouse"]} == {"ok"}


def test_plan_mode_fails_on_missing_transitive_wheel(proj):
    proj["index"].flet["flet-libwebp"] = []
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 1 and "flet-libwebp" in errors_text(data)


def test_wheelhouse_mode_passes(proj):
    whdir = full_wheelhouse(proj["tmp"] / "wh")
    report = proj["tmp"] / "report.md"
    rc, data = run_main(proj, "--wheelhouse", str(whdir), "--report", str(report))
    assert rc == 0, errors_text(data)
    for target in ("android-arm64", "android-x86_64", "ios-device", "ios-sim-arm64", "ios-sim-x86_64"):
        assert data["targets"][target]["cryptography"]["source"] == "wheelhouse"
    assert data["targets"]["android-x86_64"]["pillow"]["file"] == "pillow-13.0.0-1000-cp313-cp313-android_24_x86_64.whl"
    text = report.read_text(encoding="utf-8")
    assert "(wheelhouse)" in text and "Self-built wheels" in text


def test_platform_filter(proj):
    whdir = full_wheelhouse(proj["tmp"] / "wh", targets_crypto=ANDROID)
    rc, data = run_main(proj, "--wheelhouse", str(whdir), platform="android")
    assert rc == 0, errors_text(data)
    assert set(data["targets"]) == {"android-arm64", "android-x86_64"}
    rc, data = run_main(proj, "--wheelhouse", str(whdir))
    assert rc == 1
    assert "missing cryptography-50.0.2-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl" in errors_text(data)


@pytest.mark.parametrize("build", ["1000", "1001"])
def test_index_file_that_ties_or_outranks_is_an_error(proj, build):
    proj["index"].add("flet", "cryptography", f"cryptography-50.0.2-{build}-cp313-cp313-android_24_arm64_v8a.whl")
    rc, data = run_main(proj, "--wheelhouse", str(full_wheelhouse(proj["tmp"] / "wh")))
    assert rc == 1
    assert (f"[android-arm64] cryptography-50.0.2-{build}-cp313-cp313-android_24_arm64_v8a.whl (flet) outranks or "
            f"ties wheelhouse") in errors_text(data)
    assert "(raise build_tag)" in errors_text(data)
    assert "[android-x86_64]" not in errors_text(data)


def test_index_file_with_lower_build_tag_loses(proj):
    proj["index"].add("flet", "cryptography", "cryptography-50.0.2-11-cp313-cp313-android_24_arm64_v8a.whl")
    rc, data = run_main(proj, "--wheelhouse", str(full_wheelhouse(proj["tmp"] / "wh")))
    assert rc == 0, errors_text(data)
    assert data["targets"]["android-arm64"]["cryptography"]["source"] == "wheelhouse"


def test_missing_target_is_an_error(proj):
    whdir = full_wheelhouse(proj["tmp"] / "wh", targets_crypto=["arm64-v8a"] + IOS)
    rc, data = run_main(proj, "--wheelhouse", str(whdir))
    assert rc == 1
    errs = errors_text(data)
    assert "missing cryptography-50.0.2-1000-cp313-cp313-android_24_x86_64.whl" in errs
    assert "[android-x86_64] cryptography" in errs


def test_pin_mismatch_is_an_error(proj):
    pp = proj["root"] / "pyproject.toml"
    pp.write_text(PYPROJECT.replace("cryptography==50.0.2", "cryptography==50.0.3"), encoding="utf-8")
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 1
    errs = errors_text(data)
    assert "cryptography: wheelhouse.toml builds 50.0.2 but pyproject has 'cryptography==50.0.3'" in errs


def test_unpinned_range_is_an_error(proj):
    pp = proj["root"] / "pyproject.toml"
    pp.write_text(PYPROJECT.replace("pillow==13.0.0", "pillow>=13.0.0"), encoding="utf-8")
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 1 and "pyproject has 'pillow>=13.0.0'" in errors_text(data)


def test_uv_lock_sdist_mismatch_is_an_error(proj):
    lock = proj["root"] / "uv.lock"
    lock.write_text(UV_LOCK.replace(PILLOW_SHA, "f" * 64), encoding="utf-8")
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 1 and "pillow 13.0.0: sdist_sha256" in errors_text(data)
    lock.unlink()
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 1 and "uv.lock: not found" in errors_text(data)


def test_wrong_requires_dist_is_an_error(proj):
    whdir = full_wheelhouse(proj["tmp"] / "wh", targets_pillow=["x86_64"])
    make_wheel(whdir, "pillow", "13.0.0", "cp313-cp313-android_24_arm64_v8a",
               requires=["flet-libjpeg==3.0.90", "flet-libfreetype==2.13.3"])
    rc, data = run_main(proj, "--wheelhouse", str(whdir))
    assert rc == 1
    assert "pillow-13.0.0-1000-cp313-cp313-android_24_arm64_v8a.whl: Requires-Dist without extras" in errors_text(data)


def test_wrong_build_tag_and_tag_are_errors(proj):
    whdir = full_wheelhouse(proj["tmp"] / "wh", targets_crypto=ANDROID[1:] + IOS)
    make_wheel(whdir, "cryptography", "50.0.2", "cp313-cp313-android_24_arm64_v8a", build="999",
               requires=CRYPTO_REQS)
    make_wheel(whdir / "x", "cryptography", "50.0.2", "cp313-cp313-android_24_x86_64",
               wheel_tags=["cp313-cp313-android_24_arm64_v8a"], requires=CRYPTO_REQS)
    rc, data = run_main(proj, "--wheelhouse", str(whdir))
    assert rc == 1
    errs = errors_text(data)
    assert "build tag 999 is not build_tag 1000" in errs
    assert "unexpected directory x/" in errs
    rc, data = run_main(proj, "--wheelhouse", str(whdir / "x"), platform="android")
    assert "WHEEL Tag ['cp313-cp313-android_24_arm64_v8a'] does not match the filename tags" in errors_text(data)


def test_unknown_files_in_the_wheelhouse_are_errors(proj):
    whdir = full_wheelhouse(proj["tmp"] / "wh")
    make_wheel(whdir, "requests", "2.99.0", "py3-none-any")
    make_wheel(whdir, "cryptography", "50.0.1", "cp313-cp313-android_24_arm64_v8a", requires=CRYPTO_REQS)
    (whdir / "evil-1.0.tar.gz").write_bytes(b"not really")
    (whdir / "SHA256SUMS").write_text("", encoding="utf-8")
    rc, data = run_main(proj, "--wheelhouse", str(whdir))
    assert rc == 1
    errs = errors_text(data)
    assert "unknown wheel requests-2.99.0-1000-py3-none-any.whl" in errs
    assert "unknown wheel cryptography-50.0.1-1000-cp313-cp313-android_24_arm64_v8a.whl" in errs
    assert "unexpected file evil-1.0.tar.gz" in errs
    assert "SHA256SUMS does not list" in errs
    # the unknown wheels never reach the resolver
    assert data["targets"]["android-arm64"].get("requests") is None


def test_flag_combinations_are_usage_errors(proj, tmp_path):
    with pytest.raises(SystemExit) as e:
        cmw.main(["--wheelhouse", str(tmp_path), "--wheelhouse-plan"])
    assert e.value.code == 2
    with pytest.raises(SystemExit):
        cmw.main(["--verify-wheelhouse", str(tmp_path), "--wheelhouse", str(tmp_path)])
    bad = proj["root"] / "bad.toml"
    bad.write_text("schema = 2\n", encoding="utf-8")
    assert cmw.main(["--pyproject", str(proj["root"] / "pyproject.toml"), "--wheelhouse-plan",
                     "--wheelhouse-manifest", str(bad)]) == 2


# --------------------------------------------------------------------------- --verify-wheelhouse / --verify-installed
def verify(proj, directory, platform="all"):
    root = proj["root"]
    return cmw.main(["--pyproject", str(root / "pyproject.toml"), "--wheelhouse-manifest", str(root / "wheelhouse.toml"),
                     "--verify-wheelhouse", str(directory), "--platform", platform])


def write_sums(directory: Path):
    lines = [f"{cmw.file_sha256(p)}  {p.name}" for p in sorted(directory.glob("*.whl"))]
    (directory / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_verify_wheelhouse_ok(proj, capsys):
    whdir = full_wheelhouse(proj["tmp"] / "wh", targets_crypto=ANDROID)
    write_sums(whdir)
    (whdir / "provenance.json").write_text("{}", encoding="utf-8")
    assert verify(proj, whdir, "android") == 0, capsys.readouterr().out
    assert verify(proj, whdir, "all") == 1     # the iOS wheels are missing
    assert "missing cryptography-50.0.2-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl" in capsys.readouterr().out


def test_verify_wheelhouse_catches_tampering(proj, capsys):
    whdir = full_wheelhouse(proj["tmp"] / "wh", targets_crypto=ANDROID)
    write_sums(whdir)
    victim = whdir / "pillow-13.0.0-1000-cp313-cp313-android_24_x86_64.whl"
    with zipfile.ZipFile(victim, "a") as zf:   # a member RECORD does not know
        zf.writestr("PIL/_evil.so", b"payload")
    assert verify(proj, whdir, "android") == 1
    out = capsys.readouterr().out
    assert "PIL/_evil.so is not in RECORD" in out
    assert "pillow-13.0.0-1000-cp313-cp313-android_24_x86_64.whl: sha256 differs from SHA256SUMS" in out


def test_verify_wheelhouse_record_hash_mismatch(proj, capsys):
    whdir = proj["tmp"] / "wh"
    good = make_wheel(proj["tmp"] / "src", "cryptography", "50.0.2", "cp313-cp313-android_24_arm64_v8a",
                      requires=CRYPTO_REQS, files={"cryptography/__init__.py": b"x = 1\n"})
    whdir.mkdir()
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(whdir / good.name, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            dst.writestr(info, b"x = 2\n" if info.filename == "cryptography/__init__.py" else data)
    rc = verify(proj, whdir, "android")
    assert rc == 1 and "cryptography/__init__.py does not match its RECORD hash" in capsys.readouterr().out


def make_site_packages(root: Path, targets, build="1000", name="cryptography", version="50.0.2"):
    for t in targets:
        di = root / t / f"{name}-{version}.dist-info"
        di.mkdir(parents=True)
        lines = ["Wheel-Version: 1.0", "Root-Is-Purelib: false"] + ([f"Build: {build}"] if build else [])
        lines.append(f"Tag: cp313-cp313-{LABEL[t]}")
        (di / "WHEEL").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_verify_installed(proj, capsys):
    root = proj["root"]
    sp = proj["tmp"] / "site-packages"
    make_site_packages(sp, ANDROID)
    make_site_packages(sp, ANDROID, name="pillow", version="13.0.0")
    whdir = full_wheelhouse(proj["tmp"] / "wh", targets_crypto=ANDROID)
    argv = ["--wheelhouse-manifest", str(root / "wheelhouse.toml"), "--verify-installed", str(sp),
            "--platform", "android"]
    assert cmw.main(argv + ["--wheelhouse", str(whdir)]) == 0, capsys.readouterr().out
    assert cmw.main(argv) == 0
    capsys.readouterr()
    # pypi.flet.dev's copy: Build 11
    other = proj["tmp"] / "site-packages-index"
    make_site_packages(other, ANDROID, build="11")
    make_site_packages(other, ANDROID, name="pillow", version="13.0.0", build=None)
    argv[3] = str(other)
    assert cmw.main(argv) == 1
    out = capsys.readouterr().out
    assert "arm64-v8a: cryptography 50.0.2 was installed from an index, not the wheelhouse (WHEEL Build 11" in out
    assert "x86_64: pillow 13.0.0 was installed from an index, not the wheelhouse (WHEEL Build (none)" in out
    # nothing built for the platform at all
    argv[3] = str(proj["tmp"] / "empty")
    assert cmw.main(argv) == 1


def test_verify_installed_skips_arches_that_were_not_built(proj):
    sp = proj["tmp"] / "sp"
    make_site_packages(sp, ["iphonesimulator.arm64", "iphonesimulator.x86_64"])
    manifest = cmw.load_wheelhouse_manifest(proj["root"] / "wheelhouse.toml")
    errors, notes = cmw.verify_installed(sp, manifest, "ios")
    assert errors == [] and any("iphoneos.arm64: no" in n for n in notes)


# --------------------------------------------------------------------------- manifest
@pytest.mark.parametrize("change, message", [
    (("schema = 1", "schema = 3"), "unsupported schema"),
    (("build_tag = 1000", "build_tag = 0"), "build_tag must be a positive integer"),
    (('targets = ["arm64-v8a", "x86_64"]', 'targets = ["arm64-v8a", "mips"]'), "targets must be distinct keys"),
    ((f'sdist_sha256 = "{PILLOW_SHA}"', 'sdist_sha256 = "abc"'), "sdist_sha256 must be 64"),
    (('requires_dist = ["flet-libjpeg', 'requires_dist = ["furo; extra == \\"docs\\"", "flet-libjpeg'),
     "only what installs without extras"),
])
def test_manifest_validation(tmp_path, change, message):
    text = MANIFEST.replace(*change)
    assert text != MANIFEST
    p = tmp_path / "m.toml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(cmw.ManifestError, match=message):
        cmw.load_wheelhouse_manifest(p)


def test_requirement_keys_ignore_spelling():
    a = cmw.requirement_key("flet-libjpeg (==3.0.90)")
    assert a == cmw.requirement_key("flet_libjpeg==3.0.90")
    assert cmw.requirement_key("cffi>=2.0.0 ; platform_python_implementation != 'PyPy'") == \
        cmw.requirement_key('cffi>=2.0.0; platform_python_implementation != "PyPy"')
    assert cmw.runtime_requirements(['bcrypt>=3.1.5; extra == "ssh"', "cffi>=2"]) == {cmw.requirement_key("cffi>=2")}


# --------------------------------------------------------------------------- the committed files
def test_real_manifest_matches_pins_lock_and_recipes():
    manifest = cmw.load_wheelhouse_manifest(cmw.DEFAULT_WHEELHOUSE_MANIFEST)
    project = cmw.load_project(cmw.DEFAULT_PYPROJECT)
    assert cmw.check_manifest_pins(manifest, project, MOBILE / "uv.lock") == []
    assert {w.name: w.version for w in manifest.wheels} == {"cryptography": "50.0.2", "pillow": "13.0.0",
                                                            "llama-cpp-python": "0.3.37",
                                                            "flet-libffmpeg": "8.1.3", "av": "19.0.2",
                                                            "pywhispercpp": "1.5.1"}
    assert manifest.build_tag > 11, "must outrank pypi.flet.dev's build tags"
    crypto = manifest.wheel("cryptography")
    assert set(crypto.targets) == set(ANDROID + IOS), "serious_python installs all three iOS slices"
    assert set(project.android_archs) <= set(crypto.targets)
    ctx = wh.Ctx(cmw.DEFAULT_WHEELHOUSE_MANIFEST, "android")
    for w in manifest.wheels:
        recipe = ctx.recipe_dir(w)   # version and build number agree with the manifest
        assert recipe.parent.name == "recipes"
    data = manifest.data
    assert data["toolchain"]["pip_constraints"]["cffi"] == "2.0.0"
    for plat, targets in (("android", ANDROID), ("ios", IOS)):
        assets = data["openssl"][plat]["assets"]
        assert set(assets) == set(targets)
        for asset in assets.values():
            assert re.fullmatch(r"[0-9a-f]{64}", asset["sha256"])
            assert asset["file"].startswith(f"openssl-{data['openssl']['version']}-{data['openssl'][plat]['build']}-")


def test_cryptography_requires_dist_matches_the_sdist_metadata():
    """The promised Requires-Dist is what cryptography 50.0.2's own metadata declares without extras."""
    manifest = cmw.load_wheelhouse_manifest(cmw.DEFAULT_WHEELHOUSE_MANIFEST)
    sdist_requires = ["cffi>=2.0.0 ; platform_python_implementation != 'PyPy'",
                      "typing-extensions>=4.13.2 ; python_full_version < '3.11'",
                      "bcrypt>=3.1.5 ; extra == 'ssh'"]     # PKG-INFO of cryptography-50.0.2.tar.gz
    assert cmw.runtime_requirements(manifest.wheel("cryptography").requires_dist) == \
        cmw.runtime_requirements(sdist_requires)


def test_llama_wheel_is_device_only_with_mtmd_and_per_platform_requires():
    """llama-cpp-python (vision engine): the pyproject pin, no uv.lock entry (device-only) but the PyPI
    sdist URL + hash in the manifest, every target, Requires-Dist like pypi.flet.dev's build 2 (plus
    flet-libcpp-shared on Android only), and the recipe builds libmtmd without video (no ffmpeg)."""
    manifest = cmw.load_wheelhouse_manifest(cmw.DEFAULT_WHEELHOUSE_MANIFEST)
    project = cmw.load_project(cmw.DEFAULT_PYPROJECT)
    llama = manifest.wheel("llama-cpp-python")
    assert llama.sdist_url.endswith("/llama_cpp_python-0.3.37.tar.gz")
    assert ("llama-cpp-python", "0.3.37") not in cmw.load_uv_lock_sdists(MOBILE / "uv.lock")
    assert not [r for r in project.common if r.key == "llama-cpp-python"]
    assert set(llama.targets) == set(ANDROID + IOS)
    base = {"typing-extensions>=4.5.0", "numpy>=1.20.0", "diskcache>=5.6.1", "jinja2>=2.11.3"}
    assert set(llama.requires_for("iphoneos.arm64")) == base
    assert set(llama.requires_for("x86_64")) == base | {"flet-libcpp-shared>=27.2.12479018"}
    text = (MOBILE / "ci" / "wheels" / "recipes" / "llama-cpp-python" / "meta.yaml").read_text(encoding="utf-8")
    assert text.count("-DLLAVA_BUILD=ON") == 2 and "LLAVA_BUILD=OFF" not in text
    assert text.count("-DMTMD_VIDEO=OFF") == 2
    patch = (MOBILE / "ci" / "wheels" / "recipes" / "llama-cpp-python" / "patches" / "mobile.patch").read_bytes()
    assert b"\r\n" not in patch and b"+++ b/vendor/llama.cpp/tools/mtmd/CMakeLists.txt" in patch
    # a pin that is also a host dependency must come from uv.lock (sdist_url is for device-only pins)
    shared = cmw.Project.__new__(cmw.Project)
    shared.__dict__.update(project.__dict__)
    shared.common = list(project.common) + [r for r in project.android if r.key == "llama-cpp-python"]
    assert any("sdist_url is only for device-only pins" in e
               for e in cmw.check_manifest_pins(manifest, shared, MOBILE / "uv.lock"))


#: Subtitles for videos: FFmpeg's libraries, PyAV (built after them, against them) and Whisper.
VIDEO_WHEELS = ["flet-libffmpeg", "av", "pywhispercpp"]


def test_video_wheels_are_device_only_lgpl_and_patched():
    manifest = cmw.load_wheelhouse_manifest(cmw.DEFAULT_WHEELHOUSE_MANIFEST)
    project = cmw.load_project(cmw.DEFAULT_PYPROJECT)
    names = [w.name for w in manifest.wheels]
    assert names[-3:] == VIDEO_WHEELS
    for name in VIDEO_WHEELS:
        wheel = manifest.wheel(name)
        assert set(wheel.targets) == set(ANDROID + IOS) and not [r for r in project.common if r.key == name]
        assert [r.key for r in project.android].count(name) == [r.key for r in project.ios].count(name) == 1
    assert "flet-libffmpeg==8.1.3" in manifest.wheel("av").requires_for("arm64-v8a")
    recipes = MOBILE / "ci" / "wheels" / "recipes"
    build = (recipes / "flet-libffmpeg" / "build.sh").read_text(encoding="utf-8")
    arguments = build[build.index('COMMON_ARGS="'):build.index("# Glossarion")]
    assert not re.search(r"--enable-(gpl|nonfree|version3|lib)", arguments)
    assert "--disable-encoders" in arguments and "--disable-network" in arguments
    for package, patches in (("av", {"mobile.patch", "glossarion.patch"}), ("pywhispercpp", {"mobile.patch"})):
        folder = recipes / package
        assert {p.name for p in (folder / "patches").iterdir()} == patches
        text = (folder / "meta.yaml").read_text(encoding="utf-8")
        for patch in patches:
            assert f"  - {patch}" in text and b"\r\n" not in (folder / "patches" / patch).read_bytes()


def test_a_phone_only_c_library_needs_no_pypi_wheel_for_the_ci_host():
    project = cmw.load_project(cmw.DEFAULT_PYPROJECT)
    alone = cmw.Project.__new__(cmw.Project)
    alone.__dict__.update(project.__dict__)
    alone.common, alone.ios, alone.android_archs, alone.ios_archs = [], [], [], []
    alone.android = [r for r in project.android if r.key in ("flet-libffmpeg", "psutil")]
    index = types.SimpleNamespace(flet_projects=lambda: None, prefetch=lambda *a: None, files=lambda name: [])
    result = cmw.run_check(alone, index, transitive=False)
    assert result.host["flet-libffmpeg"]["host-linux"] == ("n/a (phones only)", "")
    assert result.errors and all(error.startswith("psutil") for error in result.errors)   # an app's package needs one


def test_ffmpeg_libraries_must_be_the_lgpl_build():
    good = b"\0--disable-encoders --enable-shared\0libavutil license: LGPL version 2.1 or later\0"
    assert wh.lgpl_errors("libavutil.so", good) == []
    errors = wh.lgpl_errors("libavutil.so", b"\0--enable-shared --enable-gpl\0license: GPL version 2 or later\0")
    assert len(errors) == 2 and "--enable-gpl" in errors[0]


def test_only_av_may_link_the_ffmpeg_frameworks():
    for name in wh.FFMPEG_LIBS:
        assert wh.AV_DYLIB.match(f"@rpath/{name}.dylib") and not wh.IOS_ALLOWED_DYLIB.match(f"@rpath/{name}.dylib")
    assert not wh.AV_DYLIB.match("@rpath/libssl.dylib") and not wh.AV_DYLIB.match("/opt/homebrew/lib/libavutil.dylib")


def _render_recipe(path: Path, sdk: str, arch: str = "arm64") -> dict:
    """forge's package.py: the recipe is a Jinja template over sdk, sdk_version, arch (the Android ABI
    or the Apple arch), version and py_version."""
    jinja2 = pytest.importorskip("jinja2")
    yaml = pytest.importorskip("yaml")
    text = jinja2.Template(path.read_text(encoding="utf-8")).render(
        sdk=sdk, sdk_version="24" if sdk == "android" else "13.0", arch=arch, version=None,
        py_version=sys.version_info)
    return yaml.safe_load(text)


def test_recipes_render_like_forge():
    recipes = MOBILE / "ci" / "wheels" / "recipes"
    manifest = cmw.load_wheelhouse_manifest(cmw.DEFAULT_WHEELHOUSE_MANIFEST)
    android_abis = [t for t in manifest.wheel("cryptography").targets if cmw.platform_of(t) == "android"]
    assert android_abis
    for abi in android_abis:
        android = _render_recipe(recipes / "cryptography" / "meta.yaml", "android", abi)
        assert android["package"] == {"name": "cryptography", "version": "50.0.2"}
        assert android["build"]["number"] == 1000 and android["requirements"]["host"] == ["openssl 3.5.9"]
        env = android["build"]["script_env"]
        assert env["OPENSSL_STATIC"] == "1"
        assert "IPHONEOS_DEPLOYMENT_TARGET" not in env
        # -z defs on this ABI's cargo target: forge formats script_env with its own environment
        # (build.py compile_env), so the value is forge's RUSTFLAGS plus ours
        key = f"CARGO_TARGET_{wh.RUST_TARGETS[abi].replace('-', '_').upper()}_RUSTFLAGS"
        assert [k for k in env if k.startswith("CARGO_")] == [key], abi
        forge_flags = " -L/support/install/android/x/python-3.13.15/lib -C link-arg=-undefined -C link-arg=dynamic_lookup"
        assert env[key].format(**{key: forge_flags}) == forge_flags + " -C link-arg=-Wl,-z,defs"
    for sdk, arch in (("iphoneos", "arm64"), ("iphonesimulator", "arm64"), ("iphonesimulator", "x86_64")):
        ios = _render_recipe(recipes / "cryptography" / "meta.yaml", sdk, arch)
        assert "OPENSSL_STATIC" not in ios["build"]["script_env"]       # clang_rt.osx otherwise
        assert ios["build"]["script_env"]["OPENSSL_DIR"] == "{platlib}/opt"
        assert not any(k.startswith("CARGO_") for k in ios["build"]["script_env"])
        # forge's build environment starts empty: the recipe is the only way to reach rustc
        assert ios["build"]["script_env"]["IPHONEOS_DEPLOYMENT_TARGET"] == manifest.data["toolchain"]["ios_deployment_target"]
    pillow = _render_recipe(recipes / "pillow" / "meta.yaml", "android")
    assert pillow["package"]["version"] == "13.0.0" and pillow["build"]["number"] == 1000
    assert pillow["patches"] == ["setup-13.x.patch"]
    assert pillow["requirements"]["host"] == ["flet-libjpeg 3.0.90", "flet-libfreetype 2.13.3", "flet-libwebp 1.6.0"]
    assert (recipes / "pillow" / "patches" / "setup-13.x.patch").is_file()


def test_llama_recipe_builds_cpu_variants_only_for_android_arm64():
    """Runtime CPU variants (GGML_BACKEND_DL) on arm64 phones; x86_64 and iOS keep the built-in backend."""
    recipe = MOBILE / "ci" / "wheels" / "recipes" / "llama-cpp-python" / "meta.yaml"
    variants = ("-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON", "-DCMAKE_INSTALL_BINDIR=llama_cpp/lib")
    for sdk, arch, dl in (("android", "arm64-v8a", True), ("android", "x86_64", False), ("iphoneos", "arm64", False),
                          ("iphonesimulator", "arm64", False), ("iphonesimulator", "x86_64", False)):
        args = _render_recipe(recipe, sdk, arch)["build"]["script_env"]["CMAKE_ARGS"].split()
        assert all((v in args) is dl for v in variants), (sdk, arch, args)
        assert "-DGGML_NATIVE=OFF" in args and "-DLLAVA_BUILD=ON" in args and not any("CPU_ARM_ARCH" in a for a in args)
    patch = (recipe.parent / "patches" / "mobile.patch").read_text(encoding="utf-8")
    # the variant list the loader probes is the one CMake builds, and the profile expects
    added = "\n".join(line for line in patch.splitlines() if line.startswith("+"))
    built = re.findall(r"ggml_add_cpu_backend_variant\((android_[\w.]+)", added)
    probed = re.findall(r'^\+    "(android_[^"]+)",', patch, re.M)
    assert sorted(built) == sorted(probed) == ["android_armv8.0_1", "android_armv8.2_1", "android_armv8.2_2",
                                               "android_armv8.6_1"]
    profile = wh.SITE_PROFILES["llama-cpp-python"]
    assert sorted(f"libggml-cpu-{v}" for v in built) == sorted(profile["aarch64_variants"]) == \
        sorted(s for s in wh.profile_libs(profile, "arm64-v8a") if s.startswith("libggml-cpu"))
    assert "libggml-cpu" in wh.profile_libs(profile, "x86_64") and "libggml-cpu" in wh.profile_libs(profile, "iphoneos.arm64")


def _patched_cpu_loader(ctypes_ns) -> dict:
    """The loader code mobile.patch adds to llama_cpp/_ctypes_extensions.py (the contiguous + block from
    the runtime CPU-variant comment to register_cpu_backend), run over a fake ``ctypes``."""
    import types
    from typing import List, Optional

    patch = (MOBILE / "ci" / "wheels" / "recipes" / "llama-cpp-python" / "patches" / "mobile.patch").read_text(
        encoding="utf-8").splitlines()
    start = patch.index("+# Glossarion: runtime CPU-variant selection (GGML_BACKEND_DL + GGML_CPU_ALL_VARIANTS).")
    block = []
    for line in patch[start:]:
        if not line.startswith("+"):
            break
        block.append(line[1:])
    ns = {"ctypes": ctypes_ns, "os": os, "sys": sys, "pathlib": __import__("pathlib"), "List": List,
          "Optional": Optional, "__name__": "fake_ctypes_extensions"}
    exec(compile("\n".join(block), "mobile.patch", "exec"), ns)
    assert callable(ns["register_cpu_backend"]) and ns["CPU_BACKEND_VARIANT"] is None
    return ns


class _FakeFn:
    def __init__(self, fn):
        self.fn, self.restype, self.argtypes = fn, None, None

    def __call__(self, *a):
        return self.fn(*a)


def _fake_ctypes(scores: dict, loadable=None, reg_count=0):
    """scores: {variant library name: ggml_backend_score()} of the libraries dlopen finds; ``loadable``:
    what ggml_backend_load accepts (default: a library with a score > 0)."""
    import types

    opened, loaded = [], []

    def cdll(name, mode=0):
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        if base not in scores:
            raise OSError(f"dlopen failed: library {name!r} not found")
        opened.append(name)
        return types.SimpleNamespace(ggml_backend_score=_FakeFn(lambda: scores[base]))

    def load(path):
        name = path.decode()
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        ok = (loadable(base) if loadable else scores.get(base, 0) > 0)
        loaded.append(name)
        return 0x1000 if ok else None

    libggml = types.SimpleNamespace(ggml_backend_reg_count=_FakeFn(lambda: reg_count),
                                    ggml_backend_load=_FakeFn(load))
    ns = types.SimpleNamespace(CDLL=cdll, RTLD_LOCAL=0, c_int=int, c_size_t=int, c_void_p=int, c_char_p=bytes)
    return ns, libggml, opened, loaded


V = "libggml-cpu-android_armv8.{}.so".format


def test_patched_loader_registers_the_best_cpu_variant_by_bare_soname(tmp_path, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_CPU_VARIANT", raising=False)
    zipped = tmp_path / "sitepackages.zip" / "llama_cpp" / "lib"     # Android: base_path is inside a zip
    # a Cortex-A76 phone: dotprod + fp16, no i8mm -> android_armv8.2_2
    ns_ctypes, libggml, opened, loaded = _fake_ctypes({V("6_1"): 0, V("2_2"): 7, V("2_1"): 3, V("0_1"): 1})
    ns = _patched_cpu_loader(ns_ctypes)
    assert ns["register_cpu_backend"](libggml, zipped) == "android_armv8.2_2"
    assert opened == [V("6_1"), V("2_2"), V("2_1"), V("0_1")] and loaded == [V("2_2")]
    assert ns["CPU_BACKEND_VARIANT"] == "android_armv8.2_2"
    assert ns["register_cpu_backend"](libggml, zipped) == "android_armv8.2_2" and loaded == [V("2_2")]  # once
    # a Cortex-A53 phone: only the baseline scores; the i8mm / dotprod variants are never registered
    ns_ctypes, libggml, _o, loaded = _fake_ctypes({V("6_1"): 0, V("2_2"): 0, V("2_1"): 0, V("0_1"): 1})
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, zipped) == "android_armv8.0_1"
    assert loaded == [V("0_1")]
    # an X2 / A710 core with i8mm
    ns_ctypes, libggml, _o, loaded = _fake_ctypes({V("6_1"): 23, V("2_2"): 7, V("2_1"): 3, V("0_1"): 1})
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, zipped) == "android_armv8.6_1"


def test_patched_loader_override_static_build_and_fallbacks(tmp_path, monkeypatch):
    scores = {V("6_1"): 23, V("2_2"): 7, V("2_1"): 3, V("0_1"): 1}
    # LLAMA_CPP_CPU_VARIANT tries a supported variant first ...
    monkeypatch.setenv("LLAMA_CPP_CPU_VARIANT", "android_armv8.0_1")
    ns_ctypes, libggml, _o, loaded = _fake_ctypes(scores)
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, tmp_path / "x") == "android_armv8.0_1"
    # ... but never one the CPU lacks a feature of (score 0)
    ns_ctypes, libggml, _o, loaded = _fake_ctypes({**scores, V("6_1"): 0})
    monkeypatch.setenv("LLAMA_CPP_CPU_VARIANT", "android_armv8.6_1")
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, tmp_path / "x") == "android_armv8.2_2"
    assert V("6_1") not in loaded
    monkeypatch.delenv("LLAMA_CPP_CPU_VARIANT")
    # x86_64 / iOS: libggml links the CPU backend, nothing is probed
    ns_ctypes, libggml, opened, loaded = _fake_ctypes(scores, reg_count=1)
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, tmp_path / "x") == "builtin"
    assert opened == loaded == []
    # files next to libggml (desktop Linux, extracted jniLibs) are probed by path
    lib = tmp_path / "lib"
    lib.mkdir()
    for name in (V("0_1"), V("2_1")):
        (lib / name).write_bytes(b"\x7fELF")
    ns_ctypes, libggml, opened, loaded = _fake_ctypes({V("0_1"): 1, V("2_1"): 3})
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, lib) == "android_armv8.2_1"
    assert opened[:2] == [str(lib / V("0_1")), str(lib / V("2_1"))] and loaded == [str(lib / V("2_1"))]
    # a DL build without variants, then nothing at all: llama_backend_init's own search remains
    ns_ctypes, libggml, _o, loaded = _fake_ctypes({}, loadable=lambda base: base == "libggml-cpu.so")
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, tmp_path / "x") == "default"
    ns_ctypes, libggml, _o, loaded = _fake_ctypes({}, loadable=lambda base: False)
    assert _patched_cpu_loader(ns_ctypes)["register_cpu_backend"](libggml, tmp_path / "x") == "none"


def test_cpu_variants_check_expects_what_ggml_scores():
    spec = importlib.util.spec_from_file_location("cpu_variants_check", MOBILE / "ci" / "wheels" / "cpu_variants_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cobalt = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop " \
             "sha3 sm3 sm4 asimddp sha512 sve asimdfhm dit uscat ilrcpc flagm ssbs sb paca pacg dcpodp sve2 i8mm bf16"
    assert mod.expected_variant(cobalt) == "android_armv8.6_1"
    assert mod.expected_variant("fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm "
                                "lrcpc dcpop asimddp") == "android_armv8.2_2"            # Cortex-A76
    assert mod.expected_variant("fp asimd evtstrm aes pmull sha1 sha2 crc32 cpuid") == "android_armv8.0_1"  # A53
    assert mod.expected_variant("fp asimd asimddp") == "android_armv8.2_1"
    assert tuple(mod.VARIANTS) == tuple(f"android_armv8.{v}" for v in ("6_1", "2_2", "2_1", "0_1"))
    assert set(mod.QEMU_EXPECT.values()) <= set(mod.VARIANTS)


def test_recipe_meta_reader():
    recipes = MOBILE / "ci" / "wheels" / "recipes"
    assert wh.recipe_meta(recipes / "cryptography" / "meta.yaml") == {
        "name": "cryptography", "version": "50.0.2", "openssl": "openssl 3.5.9", "number": "1000",
        "ios_deployment_target": "13.0"}
    assert wh.recipe_meta(recipes / "pillow" / "meta.yaml") == {"name": "Pillow", "version": "13.0.0", "number": "1000"}


def test_ios_recipes_must_set_the_deployment_target(tmp_path):
    """An exported IPHONEOS_DEPLOYMENT_TARGET never reaches forge's build: the recipe must set it."""
    recipes = MOBILE / "ci" / "wheels" / "recipes"
    (tmp_path / "recipes" / "cryptography").mkdir(parents=True)
    meta = (recipes / "cryptography" / "meta.yaml").read_text(encoding="utf-8")
    manifest = tmp_path / "wheelhouse.toml"
    manifest.write_text(cmw.DEFAULT_WHEELHOUSE_MANIFEST.read_text(encoding="utf-8").replace(
        '"recipes/pillow"', f'"{(recipes / "pillow").as_posix()}"'), encoding="utf-8")
    target = tmp_path / "recipes" / "cryptography" / "meta.yaml"
    for text, ok in ((meta, True),
                     (meta.replace("    IPHONEOS_DEPLOYMENT_TARGET: '13.0'\n", ""), False),
                     (meta.replace("IPHONEOS_DEPLOYMENT_TARGET: '13.0'", "IPHONEOS_DEPLOYMENT_TARGET: '12.0'"), False)):
        assert ok or text != meta
        target.write_text(text, encoding="utf-8")
        ctx = wh.Ctx(manifest, "ios")
        if ok:
            assert ctx.recipe_dir(ctx.manifest.wheel("cryptography")) == target.parent.resolve()
        else:
            with pytest.raises(wh.WheelsError, match="IPHONEOS_DEPLOYMENT_TARGET"):
                ctx.recipe_dir(ctx.manifest.wheel("cryptography"))
    # Android-only wheels need no deployment target
    ctx = wh.Ctx(manifest, "android")
    assert ctx.recipe_dir(ctx.manifest.wheel("pillow")) == (recipes / "pillow").resolve()


def test_pillow_patch_is_the_reviewed_file():
    """recipes/pillow/patches/setup-13.x.patch = mobile-forge@0fadbfab's setup-12.x.patch re-anchored on
    Pillow 13.0.0's setup.py (git blob id of the reviewed file; see recipes/pillow/meta.yaml)."""
    data = (MOBILE / "ci" / "wheels" / "recipes" / "pillow" / "patches" / "setup-13.x.patch").read_bytes()
    data = data.replace(b"\r\n", b"\n")      # a Windows checkout may add CRs
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert blob == "65ec2431c5056fad7ce5efa5ca3d5fd874f460fb"
    assert (MOBILE / "ci" / "wheels" / "recipes" / "LICENSE.mobile-forge").read_text(encoding="utf-8").startswith(
        "Copyright (c) 2023 Russell Keith-Magee.")


BUILD_SCRIPT = MOBILE / "ci" / "wheels" / "build_wheels.sh"


def test_build_script_keeps_lf_and_names_the_helpers():
    script = BUILD_SCRIPT.read_bytes()
    assert script.startswith(b"#!/usr/bin/env bash\n") and b"\r" not in script
    for needle in (b"wheels_py\" env", b"fetch --platform", b"stage-openssl", b"source ./setup.sh", b"collect --platform"):
        assert needle in script


def test_build_script_backslashes_are_only_continuations_or_quotes():
    """Outside comments, a backslash ends a line (continuation) or escapes a double quote.

    `\\n` written for a line break is a word `n` to bash (`bash -n` accepts it); that once gave
    stage-openssl a package named "n" on every build.
    """
    bad = []
    for no, line in enumerate(BUILD_SCRIPT.read_text(encoding="utf-8").split("\n"), 1):
        if line.lstrip().startswith("#"):
            continue
        for m in re.finditer(r"\\(.?)", line):
            if m.group(1) not in ('"', ""):
                bad.append(f"{no}: {line.strip()}")
    assert bad == []


def _bash() -> str:
    """bash for the stubbed build run: Git Bash on Windows (never WSL's launcher), else PATH's."""
    candidates = []
    if os.name == "nt":
        for base in (os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles")):
            if base:
                candidates.append(str(Path(base) / "Git" / "bin" / "bash.exe"))
    found = shutil.which("bash")
    if found and not (os.name == "nt" and re.search(r"[\\/](system32|windowsapps)[\\/]", found, re.IGNORECASE)):
        candidates.append(found)
    for c in candidates:
        if Path(c).is_file():
            return c
    pytest.skip("no bash")


def _arg(value: str) -> str:
    """A logged argument with paths in one spelling (C:/x and C:\\x alike on Windows)."""
    if re.match(r"^([A-Za-z]:)?[\\/]", value):
        return os.path.normcase(os.path.normpath(value))
    return value


# One tab-separated line per call; Git Bash's POSIX paths (/c/..., /tmp/...) logged as C:/... .
STUB_LOG = """\
log() {
  local IFS=$'\\t' a out=()
  for a in "$@"; do
    case "$a" in /*) if command -v cygpath > /dev/null; then a="$(cygpath -m "$a")"; fi ;; esac
    out+=("$a")
  done
  printf '%s\\n' "${out[*]}" >> "$STUB_CALLS"
}
"""
STUBS = {
    # build_wheels.sh runs wheels.py through `uv run --no-project python`: the real wheels.py for the
    # pinned values (env, recipe), only logged for the network step (fetch).
    "shim/uv": "#!/usr/bin/env bash\nset -euo pipefail\n" + STUB_LOG + """\
[ "${1:-} ${2:-} ${3:-}" = "run --no-project python" ] || { echo "stub uv: unexpected: $*" >&2; exit 97; }
shift 3
log uv-python "$@"
case "${2:-}" in
  env|recipe|packages) "$STUB_REAL_PY" "$@" | tr -d '\\r' ;;
esac
""",
    "shim/git": "#!/usr/bin/env bash\nset -euo pipefail\n" + STUB_LOG + """\
log git "$@"
if [ "$1" = init ]; then mkdir -p "$3"; exit 0; fi
[ "$1" = -C ] || exit 98
dir="$2"
shift 2
case "$1" in
  rev-parse) echo "$FORGE_REV" ;;
  checkout)
    mkdir -p "$dir/.ci"
    cp "$STUB_DIR/forge/pyproject.toml" "$dir/pyproject.toml"
    cp "$STUB_DIR/forge/install_ndk.sh" "$dir/.ci/install_ndk.sh"
    cp "$STUB_DIR/forge/setup.sh" "$dir/setup.sh" ;;
esac
""",
    "forge/install_ndk.sh": STUB_LOG + 'log install_ndk.sh "$@"\n',
    # sourced by build_wheels.sh like forge's: venv with python + forge, support tree, xcframework headers
    "forge/setup.sh": """\
printf 'setup.sh\\t%s\\t%s\\n' "$1" "$2" >> "$STUB_CALLS"
mkdir -p "$PWD/.venv/bin"
cp "$STUB_DIR/venv/python" "$STUB_DIR/venv/forge" "$PWD/.venv/bin/"
chmod +x "$PWD/.venv/bin/python" "$PWD/.venv/bin/forge"
export VIRTUAL_ENV="$PWD/.venv"
export PATH="$PWD/.venv/bin:$PATH"
export MOBILE_FORGE_ANDROID_SUPPORT_PATH="$PWD/support" MOBILE_FORGE_IOS_SUPPORT_PATH="$PWD/support"
if [ "$2" = iOS ]; then
  for slice in ios-arm64 ios-arm64_x86_64-simulator; do
    mkdir -p "$PWD/support/support/$PY_SHORT/iOS/Python.xcframework/$slice/include/python$PY_SHORT"
    echo '/* Python.h */' > "$PWD/support/support/$PY_SHORT/iOS/Python.xcframework/$slice/include/python$PY_SHORT/Python.h"
  done
fi
""",
    "venv/python": "#!/usr/bin/env bash\n" + STUB_LOG + """\
if [ "${1:-}" = -c ]; then echo "$PY_FULL"; exit 0; fi
log python "$@"
""",
    "venv/forge": "#!/usr/bin/env bash\n" + STUB_LOG + 'log forge "$@"\n',
    # Off forge's PATH like Homebrew's keg-only rustup: the script links them into $HOME/.cargo/bin.
    "shim/cargo": "#!/usr/bin/env bash\necho 'cargo 0.0.0 (stub)'\n",
    "shim/rustc": "#!/usr/bin/env bash\necho 'rustc 0.0.0 (stub)'\n",
}


@pytest.mark.parametrize("platform, packages", [
    ("android", ["cryptography", "pillow"]),
    ("android", ["pillow"]),             # a Pillow-only rebuild (cryptography came from the cache)
    ("ios", ["cryptography"]),
])
def test_build_script_runs_end_to_end_with_stubbed_tools(tmp_path, platform, packages):
    """build_wheels.sh with git, uv, forge's setup.sh, the forge venv and forge itself stubbed:
    every wheels.py and forge call gets exactly the expected arguments."""
    bash = _bash()
    manifest = cmw.load_wheelhouse_manifest(cmw.DEFAULT_WHEELHOUSE_MANIFEST).data
    tc = manifest["toolchain"]
    stubs, shim, tmp = tmp_path / "stubs", tmp_path / "stubs" / "shim", tmp_path / "runner"
    for rel, text in STUBS.items():
        p = stubs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode())
        p.chmod(0o755)
    (stubs / "forge" / "pyproject.toml").write_bytes(
        f'[project]\ndependencies = [\n    "crossenv @ git+{tc["crossenv"]["repo"]}@flet",\n]\n'.encode())
    sdk = tmp_path / "sdk"
    clang = sdk / "ndk" / tc["android_ndk"] / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "bin"
    clang.mkdir(parents=True)
    (clang / "aarch64-linux-android24-clang").write_bytes(b"")
    tmp.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    forge, cache, calls = tmp / "forge", tmp / "wheelcache", tmp_path / "calls.log"
    env = {k: v for k, v in os.environ.items() if k not in (
        "UV_PYTHON", "VIRTUAL_ENV", "PIP_CONSTRAINT", "NDK_HOME", "GITHUB_ACTIONS", "PYTHONPATH",
        "MOBILE_FORGE_ANDROID_SUPPORT_PATH", "MOBILE_FORGE_IOS_SUPPORT_PATH")}
    env.update({"STUB_CALLS": calls.as_posix(), "STUB_DIR": stubs.as_posix(), "STUB_SHIM": shim.as_posix(),
                "STUB_REAL_PY": Path(sys.executable).as_posix(), "RUNNER_TEMP": tmp.as_posix(),
                "FORGE_DIR": forge.as_posix(), "WHEELCACHE": cache.as_posix(), "ANDROID_HOME": sdk.as_posix(),
                "HOME": home.as_posix()})
    # Put the stubs first on bash's own PATH (Git Bash's launcher prepends its git otherwise).
    launcher = ('shim="$STUB_SHIM"; if command -v cygpath > /dev/null; then shim="$(cygpath -u "$shim")"; fi; '
                'PATH="$shim:$PATH"; export PATH; exec "$BASH" "$0" "$@"')
    run = subprocess.run([bash, "-c", launcher, BUILD_SCRIPT.as_posix(), platform, *packages], env=env,
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]

    host = {"android": "android", "ios": "iOS"}[platform]
    w = _arg(str(MOBILE / "ci" / "wheels" / "wheels.py"))
    f = _arg(str(forge))

    def recipe(pkg):
        return _arg(str((MOBILE / "ci" / "wheels" / "recipes" / pkg).resolve()))

    expected = [
        ["uv-python", w, "env", "--platform", platform, "--constraints-out", _arg(str(tmp / "mobile-wheels-constraints.txt"))],
        *(["uv-python", w, "recipe", "--platform", platform, p] for p in packages),
        ["git", "init", "-q", f],
        ["git", "-C", f, "remote", "add", "origin", tc["mobile_forge"]["repo"]],
        ["git", "-C", f, "fetch", "-q", "--depth", "1", "origin", tc["mobile_forge"]["rev"]],
        ["git", "-C", f, "checkout", "-q", "--detach", "FETCH_HEAD"],
        ["git", "-C", f, "rev-parse", "HEAD"],
        ["uv-python", w, "fetch", "--platform", platform, "--dest", _arg(str(forge / "downloads")),
         "--hexagon-dest", _arg(str(forge / "downloads")), *packages],
        *([["install_ndk.sh", tc["android_ndk"]],
           ["uv-python", w, "stage-opencl", "--platform", "android", "--downloads", _arg(str(forge / "downloads")),
            "--ndk", _arg(str(sdk / "ndk" / tc["android_ndk"])), "--work", _arg(str(tmp / "opencl")), *packages],
           ["uv-python", w, "stage-hexagon", "--platform", "android", "--downloads", _arg(str(forge / "downloads")),
            "--ndk", _arg(str(sdk / "ndk" / tc["android_ndk"])), "--work", _arg(str(tmp / "hexagon")), *packages]]
          if platform == "android" else []),
        ["setup.sh", tc["python_version"], host],
        ["python", w, "stage-openssl", "--platform", platform, "--downloads", _arg(str(forge / "downloads")),
         "--forge", f, *packages],
        # iOS: the engine's ANE initial cache into both Python.xcframework slices (a no-op without the engine)
        *([["python", w, "stage-ane", "--platform", "ios", "--xcframework",
            _arg(str(forge / "support" / "support" / ".".join(tc["python_version"].split(".")[:2]) / "iOS" /
                     "Python.xcframework")), "--forge", f, *packages]] if platform == "ios" else []),
        *(["forge", host, recipe(p)] for p in packages),
        ["python", w, "collect", "--platform", platform, "--dist", _arg(str(forge / "dist")), "--logs",
         _arg(str(forge / "logs")), "--cache", _arg(str(cache)), *packages],
    ]
    got = [[_arg(a) for a in line.split("\t")] for line in calls.read_text(encoding="utf-8").splitlines()]
    assert got == expected
    pyproject = (forge / "pyproject.toml").read_text(encoding="utf-8")
    assert f'"crossenv @ git+{tc["crossenv"]["repo"]}@{tc["crossenv"]["rev"]}"' in pyproject
    assert "maturin==" in (tmp / "mobile-wheels-constraints.txt").read_text(encoding="utf-8")
    if platform == "ios":
        py_short = ".".join(tc["python_version"].split(".")[:2])
        xcf = forge / "support" / "support" / py_short / "iOS" / "Python.xcframework"
        for slice_dir, name in (("ios-arm64", "arm64-iphoneos"), ("ios-arm64_x86_64-simulator", "arm64-iphonesimulator"),
                                ("ios-arm64_x86_64-simulator", "x86_64-iphonesimulator")):
            assert (xcf / slice_dir / "include" / name / "Python.h").is_file()


# --------------------------------------------------------------------------- wheels.py
GLOBAL, WEAK = 1, 2
UND, DEF = False, True


def make_elf(machine=183, align=0x4000, needed=("libc.so",), extra=b"", symbols=(), sections=True,
             code=(), soname=None) -> bytes:
    """A 64-bit little-endian ELF shared object: one LOAD, a PT_DYNAMIC with DT_NEEDED (and DT_SONAME
    ``soname``) and, with ``sections``, section headers for .dynstr, a .dynsym of ``symbols``
    [(name, binding, defined)] and a .text of the 32-bit instruction words ``code``."""
    strtab, name_off = b"\0", {}
    for n in list(needed) + [s[0] for s in symbols] + ([soname] if soname else []):
        if n not in name_off:
            name_off[n] = len(strtab)
            strtab += n.encode() + b"\0"
    dynstr_off = 64 + 2 * 56
    pad = b"\0" * ((-(dynstr_off + len(strtab))) % 8)
    dyn_off = dynstr_off + len(strtab) + len(pad)
    dyn = b"".join(struct.pack("<qQ", 1, name_off[n]) for n in needed)
    if soname:
        dyn += struct.pack("<qQ", 14, name_off[soname])
    dyn += struct.pack("<qQ", 5, dynstr_off) + struct.pack("<qQ", 0, 0)
    sym_off = dyn_off + len(dyn)
    syms = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    for n, bind, defined in symbols:
        syms += struct.pack("<IBBHQQ", name_off[n], (bind << 4) | 2, 0, 7 if defined else 0, 0, 0)
    text = b"".join(struct.pack("<I", w) for w in code)
    text_off = sym_off + len(syms) + len(extra)
    body = strtab + pad + dyn + syms + extra + text
    total = dynstr_off + len(body)
    shoff = total + (-total) % 8
    shdrs = b"\0" * 64                                                                   # SHN_UNDEF
    shdrs += struct.pack("<IIQQQQIIQQ", 0, 3, 2, dynstr_off, dynstr_off, len(strtab), 0, 0, 1, 0)       # .dynstr
    shdrs += struct.pack("<IIQQQQIIQQ", 0, 11, 2, sym_off, sym_off, len(syms), 1, 1, 8, 24)            # .dynsym
    shdrs += struct.pack("<IIQQQQIIQQ", 0, 1, 6, text_off, text_off, len(text), 0, 0, 4, 0)           # .text
    ehdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + b"\0" * 8 + struct.pack(
        "<HHIQQQIHHHHHH", 3, machine, 1, 0, 64, shoff if sections else 0, 0, 64, 56, 2, 64, 4 if sections else 0, 0)
    load = struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, total, total, align)
    dynamic = struct.pack("<IIQQQQQQ", 2, 6, dyn_off, dyn_off, dyn_off, len(dyn), len(dyn), 8)
    out = ehdr + load + dynamic + body
    return out + b"\0" * (shoff - total) + shdrs if sections else out


ARM64, X86_64 = 0x0100000C, 0x01000007
LC_VERSION_MIN_MACOSX, LC_VERSION_MIN_IPHONEOS = 0x24, 0x25
MH_NOUNDEFS, MH_DYLDLINK, MH_TWOLEVEL = 0x1, 0x4, 0x80


def make_macho(cputype=ARM64, platform=2, minos=(13, 0, 0), dylibs=("@rpath/Python.framework/Python",
               "/usr/lib/libSystem.B.dylib"), extra=b"", version_min=None, both=False, imports=(), defined=(),
               flags=MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL) -> bytes:
    """A thin Mach-O dylib. ``version_min`` (a LC_VERSION_MIN_* id) replaces LC_BUILD_VERSION, as ld
    writes it for deployment targets below iOS 12; ``both`` writes the two. LC_SYMTAB holds the
    ``imports`` [(symbol, library ordinal)] as undefined externals and ``defined`` as section symbols."""
    v = (minos[0] << 16) | (minos[1] << 8) | minos[2]
    plat_cmds = []
    if version_min is None or both:
        plat_cmds.append(struct.pack("<IIIIII", 0x32, 24, platform, v, 0, 0))
    if version_min is not None:
        plat_cmds.append(struct.pack("<IIII", version_min, 16, v, 0))
    cmds = b"".join(plat_cmds)
    for d in dylibs:
        name = d.encode() + b"\0"
        size = 24 + len(name)
        size += (-size) % 8
        cmd = struct.pack("<IIIIII", 0xC, size, 24, 0, 0x10000, 0x10000) + name
        cmds += cmd + b"\0" * (size - len(cmd))
    sizeofcmds = len(cmds) + 24
    symoff = 32 + sizeofcmds
    strtab, entries = b"\0", b""
    for sym in defined:
        entries += struct.pack("<IBBHQ", len(strtab), 0x0F, 1, 0, 0x4000)          # N_SECT | N_EXT
        strtab += sym.encode() + b"\0"
    for sym, ordinal in imports:
        entries += struct.pack("<IBBHQ", len(strtab), 0x01, 0, (ordinal & 0xFF) << 8, 0)   # N_UNDF | N_EXT
        strtab += sym.encode() + b"\0"
    cmds += struct.pack("<IIIIII", 0x2, 24, symoff, len(defined) + len(imports), symoff + len(entries), len(strtab))
    hdr = struct.pack("<IiiIIIII", 0xFEEDFACF, cputype, 0, 6, len(plat_cmds) + len(dylibs) + 1, sizeofcmds, flags, 0)
    return hdr + cmds + entries + strtab + extra


OPENSSL_TEXT = b"\0OpenSSL 3.5.9 30 Sep 2026\0"


def test_parse_elf_reads_machine_alignment_and_needed():
    elf = wh.parse_elf(make_elf(needed=("libpython3.13.so", "libdl.so", "libc.so")))
    assert elf == {"class": 64, "machine": 183, "load_aligns": [0x4000],
                   "needed": ["libpython3.13.so", "libdl.so", "libc.so"], "soname": None}
    assert wh.parse_elf(make_elf(needed=("libc.so",), soname="libOpenCL.so"))["soname"] == "libOpenCL.so"
    with pytest.raises(ValueError):
        wh.parse_elf(b"MZ\0\0")


def test_android_binary_checks():
    name = "cryptography/hazmat/bindings/_rust.abi3.so"
    good = make_elf(needed=("libpython3.13.so", "libdl.so", "libc.so"), extra=OPENSSL_TEXT)
    assert wh.check_android_binary(name, good, "arm64-v8a", "cryptography", "3.5.9") == []
    errs = wh.check_android_binary(name, good, "x86_64", "cryptography", "3.5.9")
    assert any("ELF machine 183 is not x86_64" in e for e in errs)
    assert any("LOAD alignment" in e for e in wh.check_android_binary(
        name, make_elf(align=0x1000, extra=OPENSSL_TEXT), "arm64-v8a", "cryptography", "3.5.9"))
    errs = wh.check_android_binary(name, make_elf(needed=("libpython3.so", "libcrypto_python.so", "libz.so")),
                                   "arm64-v8a", "cryptography", "3.5.9")
    text = "\n".join(errs)
    assert "libpython3.so" in text and "libcrypto_python.so" in text and "libz.so" in text
    assert "no 'OpenSSL 3.5.9' version string" in text
    old = make_elf(needed=("libc.so",), extra=b"OpenSSL 3.0.21 1 Jan 2026")
    assert any("OpenSSL 3.5.9" in e for e in wh.check_android_binary(name, old, "arm64-v8a", "cryptography", "3.5.9"))
    imaging = "PIL/_imaging.cpython-313-aarch64-linux-android.so"
    assert wh.check_android_binary(imaging, make_elf(needed=("libjpeg.so", "libz.so")), "arm64-v8a", "pillow", "3.5.9") == []
    assert any("libjpeg.so" in e for e in wh.check_android_binary(imaging, make_elf(), "arm64-v8a", "pillow", "3.5.9"))


RUST_SO = "cryptography/hazmat/bindings/_rust.abi3.so"
RUST_NEEDED = ("libpython3.13.so", "libdl.so", "libc.so")
PY_IMPORTS = [("PyObject_GetAttr", GLOBAL, UND), ("_Py_NoneStruct", GLOBAL, UND), ("PyExc_TypeError", GLOBAL, UND)]
LIBC_IMPORTS = [("malloc", GLOBAL, UND), ("pthread_once", GLOBAL, UND), ("dlopen", GLOBAL, UND),
                ("getrandom", WEAK, UND), ("getentropy", WEAK, UND)]          # weak: bionic API 28
RUST_EXPORTS = [("PyInit__rust", GLOBAL, DEF)]
# What run 37697523575 shipped: compiled against the 3.5.9 headers, linked with the support tree's
# static 3.0.21, so the 3.2+ API stayed undefined and both version texts are in the module.
OPENSSL_32_IMPORTS = [("OSSL_get_max_threads", GLOBAL, UND), ("OSSL_set_max_threads", GLOBAL, UND),
                      ("EVP_DigestSqueeze", GLOBAL, UND), ("SSL_get0_group_name", GLOBAL, UND)]
OPENSSL_3021_TEXT = b"\0OpenSSL 3.0.21 9 Jun 2026\0"


def make_ndk(root: Path, exports=None) -> Path:
    """An NDK tree with API-24 stub libraries (ELF shared objects that export ``exports``) for both ABIs."""
    exports = exports or {"libc.so": ["malloc", "free", "pthread_once"], "libdl.so": ["dlopen", "dlsym"]}
    for triple in wh.NDK_TRIPLE.values():
        d = root / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "sysroot" / "usr" / "lib" / triple / "24"
        d.mkdir(parents=True)
        for lib, names in exports.items():
            (d / lib).write_bytes(make_elf(needed=(), symbols=[(n, GLOBAL, DEF) for n in names]))
    return root


def test_elf_dynsym_reads_imports_and_exports():
    data = make_elf(needed=("libc.so",), symbols=[("malloc", GLOBAL, UND), ("getrandom", WEAK, UND), ("PyInit__rust", GLOBAL, DEF)])
    assert wh.elf_dynsym(data) == [("malloc", 1, False), ("getrandom", 2, False), ("PyInit__rust", 1, True)]
    assert wh.parse_elf(data)["needed"] == ["libc.so"]
    with pytest.raises(ValueError, match="no section headers"):
        wh.elf_dynsym(make_elf(sections=False))


def test_openssl_symbol_and_version_patterns():
    for n in ("OSSL_get_max_threads", "EVP_DigestSqueeze", "SSL_get0_group_name", "X509_free", "d2i_X509", "BN_new",
              "ERR_get_error", "OPENSSL_init_ssl", "TLS_method", "EC_KEY_free", "PKCS12_parse", "HMAC_CTX_new"):
        assert wh.OPENSSL_SYMBOL.match(n), n
    # the Python C API and what the real module imports from bionic never match
    for n in ("PyErr_SetString", "_Py_NoneStruct", "malloc", "pthread_once", "dl_iterate_phdr", "__cxa_atexit",
              "getrandom", "strerror_r", "__system_property_get", "getauxval", "__FD_SET_chk", "sched_getaffinity"):
        assert not wh.OPENSSL_SYMBOL.match(n), n
    assert wh.openssl_versions(OPENSSL_TEXT + OPENSSL_3021_TEXT + b"OpenSSL 3.5.90\0") == {"3.5.9", "3.0.21", "3.5.90"}


def test_android_imports_resolve_against_the_ndk_stubs(tmp_path):
    stubs = wh.NdkStubs(make_ndk(tmp_path / "ndk"))
    good = make_elf(needed=RUST_NEEDED, symbols=PY_IMPORTS + LIBC_IMPORTS + RUST_EXPORTS, extra=OPENSSL_TEXT)
    assert wh.check_android_binary(RUST_SO, good, "arm64-v8a", "cryptography", "3.5.9", stubs) == []
    x86 = make_elf(machine=62, needed=RUST_NEEDED, symbols=PY_IMPORTS + LIBC_IMPORTS, extra=OPENSSL_TEXT)
    assert wh.check_android_binary(RUST_SO, x86, "x86_64", "cryptography", "3.5.9", stubs) == []

    def errs(data, s=stubs):
        return "\n".join(wh.check_android_binary(RUST_SO, data, "arm64-v8a", "cryptography", "3.5.9", s))

    # a strong import bionic does not export at API 24 (pthread_cond_clockwait is API 30)
    late = make_elf(needed=RUST_NEEDED, symbols=PY_IMPORTS + [("pthread_cond_clockwait", GLOBAL, UND)], extra=OPENSSL_TEXT)
    assert ("1 undefined symbols ['pthread_cond_clockwait'] are exported by none of its NEEDED ['libdl.so', "
            "'libc.so'] at API 24") in errs(late)
    # libdl's exports count only when libdl.so is NEEDED
    no_dl = make_elf(needed=("libpython3.13.so", "libc.so"), symbols=[("dlopen", GLOBAL, UND)], extra=OPENSSL_TEXT)
    assert "['dlopen'] are exported by none of its NEEDED ['libc.so']" in errs(no_dl)
    # the Python C API needs libpython in NEEDED
    no_py = make_elf(needed=("libc.so",), symbols=PY_IMPORTS, extra=OPENSSL_TEXT)
    assert "imports 3 Python C API symbols but does not need libpython3.13.so" in errs(no_py)
    # fail closed without the stub libraries
    assert ("cannot resolve 3 undefined symbols against the NDK API 24 stubs of ['libdl.so', 'libc.so']: "
            "no NDK given") in errs(good, None)
    assert "no NDK (pass --ndk" in errs(good, wh.NdkStubs(None))
    assert "no sysroot/usr/lib/aarch64-linux-android/24 stub libraries" in errs(good, wh.NdkStubs(tmp_path / "empty"))
    partial = wh.NdkStubs(make_ndk(tmp_path / "ndk-libc-only", {"libc.so": ["malloc"]}))
    assert "libdl.so not found" in errs(good, partial)


def test_android_undefined_openssl_symbols_are_errors(tmp_path):
    stubs = wh.NdkStubs(make_ndk(tmp_path / "ndk"))
    broken = make_elf(needed=RUST_NEEDED, symbols=PY_IMPORTS + LIBC_IMPORTS + OPENSSL_32_IMPORTS + RUST_EXPORTS,
                      extra=OPENSSL_TEXT + OPENSSL_3021_TEXT)
    errs = wh.check_android_binary(RUST_SO, broken, "arm64-v8a", "cryptography", "3.5.9", stubs)
    assert errs == [
        f"{RUST_SO}: 4 undefined OpenSSL symbols ['EVP_DigestSqueeze', 'OSSL_get_max_threads', 'OSSL_set_max_threads', "
        f"'SSL_get0_group_name']: OpenSSL is not (fully) linked in, and dlopen fails on them on the device",
        f"{RUST_SO}: OpenSSL version strings ['3.0.21'] besides 3.5.9: another libcrypto/libssl was linked in "
        f"(the 3.5.9 text alone can come from the headers)"]
    # every module, weak imports included
    imaging = "PIL/_imaging.cpython-313-aarch64-linux-android.so"
    pil = make_elf(needed=("libjpeg.so", "libc.so"), symbols=[("EVP_sha256", WEAK, UND), ("malloc", GLOBAL, UND)])
    assert "1 undefined OpenSSL symbols ['EVP_sha256']" in "\n".join(
        wh.check_android_binary(imaging, pil, "arm64-v8a", "pillow", "3.5.9"))
    # no readable symbol table: fail closed
    stripped = make_elf(needed=RUST_NEEDED, extra=OPENSSL_TEXT, sections=False)
    assert any("cannot read the dynamic symbols (no section headers" in e
               for e in wh.check_android_binary(RUST_SO, stripped, "arm64-v8a", "cryptography", "3.5.9", stubs))


def _android_wheelhouse(directory: Path, rust_symbols, rust_text=OPENSSL_TEXT) -> Path:
    for target, machine in (("arm64-v8a", 183), ("x86_64", 62)):
        triple = wh.NDK_TRIPLE[target]
        make_wheel(directory, "cryptography", "50.0.2", f"cp313-cp313-{LABEL[target]}", requires=CRYPTO_REQS,
                   files={RUST_SO: make_elf(machine=machine, needed=RUST_NEEDED, symbols=rust_symbols, extra=rust_text)})
        pil = make_elf(machine=machine, needed=("libjpeg.so", "libpython3.13.so", "libc.so"),
                       symbols=[("PyModule_Create2", GLOBAL, UND), ("malloc", GLOBAL, UND)])
        make_wheel(directory, "pillow", "13.0.0", f"cp313-cp313-{LABEL[target]}", requires=PILLOW_REQS,
                   files={f"PIL/{m}.cpython-313-{triple}.so": pil for m in wh.PILLOW_MODULES})
    return directory


def test_verify_native_rejects_the_android_wheels_of_run_37697523575(proj, tmp_path, capsys, monkeypatch):
    for var in ("NDK_HOME", "ANDROID_HOME", "ANDROID_SDK_ROOT"):
        monkeypatch.delenv(var, raising=False)
    ndk = make_ndk(tmp_path / "ndk")
    good = _android_wheelhouse(tmp_path / "good", PY_IMPORTS + LIBC_IMPORTS + RUST_EXPORTS)
    bad = _android_wheelhouse(tmp_path / "bad", PY_IMPORTS + LIBC_IMPORTS + OPENSSL_32_IMPORTS + RUST_EXPORTS,
                              OPENSSL_TEXT + OPENSSL_3021_TEXT)
    argv = ["--manifest", str(proj["root"] / "wheelhouse.toml"), "verify-native", "--platform", "android"]
    assert wh.main(argv + ["--ndk", str(ndk), str(good)]) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert f"NDK for the import checks: {ndk}" in out
    assert "_rust.abi3.so NEEDED ['libpython3.13.so', 'libdl.so', 'libc.so']; 8 imports (3 Python C API, 2 weak)" in out
    assert wh.main(argv + ["--ndk", str(ndk), str(bad)]) == 1
    out = capsys.readouterr().out
    errors = [line for line in out.splitlines() if line.startswith("ERROR")]
    assert len(errors) == 4 and "verify-native (android): 4 errors" in out
    for label in ("android_24_arm64_v8a", "android_24_x86_64"):
        assert any(f"cryptography-50.0.2-1000-cp313-cp313-{label}.whl" in e and "'OSSL_get_max_threads'" in e
                   for e in errors)
        assert any(f"cryptography-50.0.2-1000-cp313-cp313-{label}.whl" in e and "['3.0.21'] besides 3.5.9" in e
                   for e in errors)
    assert not any("pillow" in e for e in errors)
    # the default NDK: $ANDROID_HOME/ndk/<toolchain.android_ndk>; none at all fails closed
    make_ndk(tmp_path / "sdk" / "ndk" / "27.3.13750724")
    monkeypatch.setenv("ANDROID_HOME", str(tmp_path / "sdk"))
    assert wh.main(argv + [str(good)]) == 0, capsys.readouterr().out
    monkeypatch.delenv("ANDROID_HOME")
    capsys.readouterr()
    assert wh.main(argv + [str(good)]) == 1
    assert "no NDK (pass --ndk, or set NDK_HOME or ANDROID_HOME)" in capsys.readouterr().out


def test_ios_binary_checks():
    name = "cryptography/hazmat/bindings/_rust.abi3.so"
    good = make_macho(extra=OPENSSL_TEXT)
    assert wh.parse_macho(good)["builds"] == [(2, (13, 0, 0))] and wh.parse_macho(good)["version_mins"] == []
    assert wh.check_ios_binary(name, good, "iphoneos.arm64", "cryptography", "3.5.9", (13, 0)) == []
    sim = make_macho(platform=7, cputype=X86_64, extra=OPENSSL_TEXT)
    assert wh.check_ios_binary(name, sim, "iphonesimulator.x86_64", "cryptography", "3.5.9", (13, 0)) == []
    errs = "\n".join(wh.check_ios_binary(name, good, "iphonesimulator.arm64", "cryptography", "3.5.9", (13, 0)))
    assert "platform IOS (LC_BUILD_VERSION) is not IOSSIMULATOR" in errs
    errs = "\n".join(wh.check_ios_binary(name, make_macho(minos=(15, 0, 0), dylibs=(
        "@rpath/Python.framework/Python", "/opt/homebrew/lib/libssl.3.dylib")), "iphoneos.arm64", "cryptography",
        "3.5.9", (13, 0)))
    assert "minos 15.0.0 (LC_BUILD_VERSION) is above 13.0" in errs and "libssl.3.dylib" in errs
    assert "OpenSSL 3.5.9" in errs
    fat = struct.pack(">II", 0xCAFEBABE, 2) + b"\0" * 64
    assert "universal" in "\n".join(wh.check_ios_binary(name, fat, "iphoneos.arm64", "cryptography", "3.5.9", (13, 0)))


# The load commands forge's Rust builds really carry (pypi.flet.dev's cryptography-43.0.1-10 and
# pydantic_core-2.47.0-4 cp313 iOS wheels, read with wheels.parse_macho): without an
# IPHONEOS_DEPLOYMENT_TARGET in the build environment, rustc links for its default iOS 10.0, so
# ld writes LC_VERSION_MIN_IPHONEOS on the device and x86_64 simulator slices; the arm64 simulator
# slice gets LC_BUILD_VERSION IOSSIMULATOR 14.0 (LLVM's floor; PyPI's ios_13_0 Pillow too).
FORGE_DYLIBS = ("/usr/lib/libiconv.2.dylib", "/usr/lib/libSystem.B.dylib", "@rpath/Python.framework/Python")
FORGE_RUST_SLICES = {
    "iphoneos.arm64": make_macho(ARM64, minos=(10, 0, 0), version_min=LC_VERSION_MIN_IPHONEOS, dylibs=FORGE_DYLIBS,
                                 extra=OPENSSL_TEXT),
    "iphonesimulator.arm64": make_macho(ARM64, platform=7, minos=(14, 0, 0), dylibs=FORGE_DYLIBS, extra=OPENSSL_TEXT),
    "iphonesimulator.x86_64": make_macho(X86_64, minos=(10, 0, 0), version_min=LC_VERSION_MIN_IPHONEOS,
                                         dylibs=FORGE_DYLIBS, extra=OPENSSL_TEXT),
}
# With the recipe's IPHONEOS_DEPLOYMENT_TARGET=13.0: LC_BUILD_VERSION 13.0, the arm64 simulator still 14.0.
RECIPE_RUST_SLICES = {
    "iphoneos.arm64": make_macho(ARM64, platform=2, minos=(13, 0, 0), dylibs=FORGE_DYLIBS, extra=OPENSSL_TEXT),
    "iphonesimulator.arm64": make_macho(ARM64, platform=7, minos=(14, 0, 0), dylibs=FORGE_DYLIBS, extra=OPENSSL_TEXT),
    "iphonesimulator.x86_64": make_macho(X86_64, platform=7, minos=(13, 0, 0), dylibs=FORGE_DYLIBS, extra=OPENSSL_TEXT),
}


@pytest.mark.parametrize("slices", [FORGE_RUST_SLICES, RECIPE_RUST_SLICES], ids=["forge-default", "recipe-13.0"])
def test_ios_binary_checks_accept_what_forge_builds(slices):
    name = "cryptography/hazmat/bindings/_rust.abi3.so"
    for target, data in slices.items():
        assert wh.check_ios_binary(name, data, target, "cryptography", "3.5.9", (13, 0)) == [], target


def test_ios_binary_checks_reject_the_wrong_slice_platform_or_minos():
    name = "cryptography/hazmat/bindings/_rust.abi3.so"

    def errs(data, target):
        return "\n".join(wh.check_ios_binary(name, data, target, "cryptography", "3.5.9", (13, 0)))

    device, sim_arm, sim_x86 = (FORGE_RUST_SLICES[t] for t in IOS)
    # LC_VERSION_MIN_IPHONEOS on arm64 is a device binary, never an arm64 simulator one
    assert "platform IOS (LC_VERSION_MIN_IPHONEOS) is not IOSSIMULATOR" in errs(device, "iphonesimulator.arm64")
    assert "platform IOSSIMULATOR (LC_BUILD_VERSION) is not IOS" in errs(sim_arm, "iphoneos.arm64")
    assert "cputype 0x1000007 is not iphoneos.arm64" in errs(sim_x86, "iphoneos.arm64")
    # 14.0 is allowed only on the arm64 simulator slice
    assert "minos 14.0.0 (LC_BUILD_VERSION) is above 13.0" in errs(
        make_macho(X86_64, platform=7, minos=(14, 0, 0), extra=OPENSSL_TEXT), "iphonesimulator.x86_64")
    assert "minos 14.0.0 (LC_VERSION_MIN_IPHONEOS) is above 13.0" in errs(
        make_macho(ARM64, minos=(14, 0, 0), version_min=LC_VERSION_MIN_IPHONEOS, extra=OPENSSL_TEXT), "iphoneos.arm64")
    assert "minos 15.0.0 (LC_BUILD_VERSION) is above 14.0" in errs(
        make_macho(ARM64, platform=7, minos=(15, 0, 0), extra=OPENSSL_TEXT), "iphonesimulator.arm64")
    # a macOS binary, two platform commands, none at all
    assert "platform MACOS (LC_VERSION_MIN_MACOSX) is not IOS" in errs(
        make_macho(ARM64, minos=(11, 0, 0), version_min=LC_VERSION_MIN_MACOSX, extra=OPENSSL_TEXT), "iphoneos.arm64")
    assert "2 platform load commands" in errs(
        make_macho(ARM64, minos=(13, 0, 0), version_min=LC_VERSION_MIN_IPHONEOS, both=True, extra=OPENSSL_TEXT),
        "iphoneos.arm64")
    hdr_only = struct.pack("<IiiIIIII", 0xFEEDFACF, ARM64, 0, 6, 0, 0, 0, 0) + OPENSSL_TEXT
    assert "0 platform load commands" in errs(hdr_only, "iphoneos.arm64")
    assert "no LC_SYMTAB, so its imports cannot be checked" in errs(hdr_only, "iphoneos.arm64")


# The real slices' dylibs (Python first) and imports of each kind, by library ordinal.
IOS_DYLIBS = ("@rpath/Python.framework/Python", "/usr/lib/libiconv.2.dylib", "/usr/lib/libSystem.B.dylib")
IOS_IMPORTS = [("_PyObject_GetAttr", 1), ("__Py_NoneStruct", 1), ("_iconv", 2), ("_malloc", 3), ("___stack_chk_fail", 3)]
OPENSSL_35_DEFINED = ["_OSSL_get_max_threads", "_EVP_DigestSqueeze", "_SSL_get0_group_name"]


def test_ios_imports_must_be_bound_two_level():
    def errs(data):
        return "\n".join(wh.check_ios_binary(RUST_SO, data, "iphoneos.arm64", "cryptography", "3.5.9", (13, 0)))

    ok = make_macho(dylibs=IOS_DYLIBS, imports=IOS_IMPORTS, defined=OPENSSL_35_DEFINED, extra=OPENSSL_TEXT)
    macho = wh.parse_macho(ok)
    assert macho["undefined"] == IOS_IMPORTS and macho["flags"] & MH_TWOLEVEL
    assert errs(ok) == ""
    assert wh.describe_macho(macho).endswith("; 5 imports (2 from Python.framework)")
    # forge links iOS with -undefined dynamic_lookup: whatever ld64 could not resolve gets no library
    lookup = make_macho(dylibs=IOS_DYLIBS, imports=IOS_IMPORTS + [("_OSSL_get_max_threads", 0xFE)], extra=OPENSSL_TEXT)
    text = errs(lookup)
    assert ("1 undefined symbols bound to none of its dylibs ['_OSSL_get_max_threads (DYNAMIC_LOOKUP_ORDINAL)'] "
            "(left unresolved at link time; dyld fails on them)") in text
    assert "1 undefined OpenSSL symbols ['_OSSL_get_max_threads']: OpenSSL is not (fully) linked in" in text
    for ordinal, label in ((0, "SELF_LIBRARY_ORDINAL"), (0xFF, "EXECUTABLE_ORDINAL"), (4, "ordinal 4")):
        assert f"['_foo ({label})']" in errs(make_macho(dylibs=IOS_DYLIBS, imports=[("_foo", ordinal)], extra=OPENSSL_TEXT))
    # Python.framework provides the C API only; OpenSSL from any dylib is an error
    text = errs(make_macho(dylibs=IOS_DYLIBS, imports=[("_SSL_new", 1), ("_EVP_sha256", 3)], extra=OPENSSL_TEXT))
    assert "1 non-Python symbols ['_SSL_new'] bound to @rpath/Python.framework/Python" in text
    assert "2 undefined OpenSSL symbols ['_EVP_sha256', '_SSL_new']" in text
    assert "flat namespace (MH_TWOLEVEL not set)" in errs(make_macho(dylibs=IOS_DYLIBS, flags=0x4, extra=OPENSSL_TEXT))
    # the iOS support tree's own OpenSSL is 3.0.18
    assert "OpenSSL version strings ['3.0.18'] besides 3.5.9" in errs(
        make_macho(dylibs=IOS_DYLIBS, extra=OPENSSL_TEXT + b"OpenSSL 3.0.18 30 Sep 2025\0"))
    with pytest.raises(ValueError, match="LC_SYMTAB points outside"):
        wh.parse_macho(ok[:-len(OPENSSL_TEXT) - 40])


def test_verify_native_accepts_forge_shaped_ios_wheels(proj, tmp_path, capsys):
    so = "cryptography/hazmat/bindings/_rust.abi3.so"
    for target, data in FORGE_RUST_SLICES.items():
        make_wheel(tmp_path / "wh", "cryptography", "50.0.2", f"cp313-cp313-{LABEL[target]}", requires=CRYPTO_REQS,
                   files={so: data})
    argv = ["--manifest", str(proj["root"] / "wheelhouse.toml"), "verify-native", "--platform", "ios",
            str(tmp_path / "wh")]
    assert wh.main(argv) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert "IOS 10.0.0 (LC_VERSION_MIN_IPHONEOS)" in out and "IOSSIMULATOR 14.0.0 (LC_BUILD_VERSION)" in out


def test_verify_native_wheel(tmp_path):
    so = "cryptography/hazmat/bindings/_rust.abi3.so"
    whl = make_wheel(tmp_path, "cryptography", "50.0.2", "cp313-cp313-android_24_x86_64", requires=CRYPTO_REQS,
                     files={so: make_elf(machine=62, needed=("libpython3.13.so", "libc.so"), extra=OPENSSL_TEXT)})
    errors, notes = wh.verify_native_wheel(whl, "cryptography", "x86_64", "3.5.9", (13, 0))
    assert errors == [] and notes
    pil = make_wheel(tmp_path, "pillow", "13.0.0", "cp313-cp313-android_24_arm64_v8a",
                     files={"PIL/_imaging.cpython-313-aarch64-linux-android.so": make_elf(needed=("libjpeg.so",))})
    errors, _ = wh.verify_native_wheel(pil, "pillow", "arm64-v8a", "3.5.9", (13, 0))
    assert errors == [f"{pil.name}: no PIL/_imagingft*.so", f"{pil.name}: no PIL/_webp*.so"]


def selftest_report(**overrides) -> dict:
    report = {
        "suite": "smoke", "ok": True, "platform": "android", "strict": True,
        "checks": [
            {"name": "fernet", "status": "pass", "detail": {"version": "50.0.2", "openssl": "OpenSSL 3.5.9 30 Sep 2026"}},
            {"name": "pillow", "status": "pass", "detail": {
                "version": "13.0.0", "features": {"jpg": True, "zlib": True, "webp": True, "freetype2": True},
                "roundtrip": {"JPEG": [16, 16], "PNG": [16, 16], "WEBP": [16, 16]}, "font": "FreeTypeFont"}},
        ],
    }
    report.update(overrides)
    return report


def test_selftest_assertion():
    assert wh.check_selftest_report(selftest_report(), "android", "50.0.2", "3.5.9", "13.0.0") == []
    errs = wh.check_selftest_report(selftest_report(suite="e2e", platform="ios"), "android", "50.0.2", "3.5.9", "13.0.0")
    assert any("suite is 'e2e'" in e for e in errs) and any("platform is 'ios'" in e for e in errs)
    report = selftest_report()
    report["checks"][0]["detail"]["openssl"] = "OpenSSL 3.0.21 27 Jan 2026"
    report["checks"][1]["detail"]["features"]["webp"] = False
    report["checks"][1]["detail"]["font"] = "ImageFont"
    errs = "\n".join(wh.check_selftest_report(report, "android", "50.0.2", "3.5.9", "13.0.0"))
    assert "expected OpenSSL 3.5.9" in errs and "['webp']" in errs and "FreeTypeFont" in errs
    report = selftest_report()
    del report["checks"][1]
    assert wh.check_selftest_report(report, "android", "50.0.2", "3.5.9", "13.0.0") == [
        "check 'pillow' is missing from the report"]


def test_assert_selftest_command_reads_pins(proj, tmp_path, capsys):
    root = proj["root"]
    report = tmp_path / "selftest-smoke.json"
    report.write_text(json.dumps(selftest_report()), encoding="utf-8")
    base = ["--manifest", str(root / "wheelhouse.toml"), "--pyproject", str(root / "pyproject.toml")]
    assert wh.main(base + ["assert-selftest", "--platform", "android", str(report)]) == 0
    (root / "pyproject.toml").write_text(PYPROJECT.replace("pillow==13.0.0", "pillow==13.0.1"), encoding="utf-8")
    assert wh.main(base + ["assert-selftest", "--platform", "android", str(report)]) == 1
    assert "pyproject pins pillow 13.0.1" in capsys.readouterr().err


def wheels_marker(report: dict) -> str:
    """The line selftest.py prints for the smoke suite (compact JSON, ASCII)."""
    payload = {k: report[k] for k in ("suite", "platform", "strict")}
    payload["checks"] = [c for c in report["checks"] if c["name"] in ("fernet", "pillow")]
    return "GLOSSARION_WHEELS " + json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def logcat(*messages: str) -> str:
    """`adb logcat -v threadtime -s flet.python` lines."""
    return "".join(f"10-08 12:00:{i:02d}.123  4321  4388 I flet.python: {m}\r\n" for i, m in enumerate(messages))


def test_assert_selftest_reads_the_marker_from_logcat(proj, tmp_path, capsys):
    """Release-mode APKs are not debuggable, so CI reads the smoke suite's details from logcat."""
    root = proj["root"]
    base = ["--manifest", str(root / "wheelhouse.toml"), "--pyproject", str(root / "pyproject.toml"),
            "assert-selftest", "--platform", "android"]
    log = tmp_path / "logcat_flet_python.txt"
    old = selftest_report()
    old["checks"][0]["detail"]["openssl"] = "OpenSSL 3.0.21 27 Jan 2026"
    log.write_text(logcat("GLOSSARION_READY", wheels_marker(old), 'GLOSSARION_SELFTEST PASS {"suite":"smoke"}',
                          wheels_marker(selftest_report()), 'GLOSSARION_SELFTEST PASS {"suite":"smoke"}',
                          'GLOSSARION_SELFTEST PASS {"suite":"e2e"}'), encoding="utf-8")
    assert wh.main(base + [str(log)]) == 0, capsys.readouterr()        # the last smoke marker counts
    assert "GLOSSARION_WHEELS line, 2 found" in capsys.readouterr().out
    log.write_text(logcat(wheels_marker(old)), encoding="utf-8")
    assert wh.main(base + [str(log)]) == 1
    assert "expected OpenSSL 3.5.9" in capsys.readouterr().out
    report, source = wh.load_selftest_evidence([log])
    assert wh.check_selftest_report(report, "android", "50.0.2", "3.0.21", "13.0.0") == [] and str(log) in source


def test_assert_selftest_falls_back_through_its_inputs(proj, tmp_path, capsys):
    root = proj["root"]
    base = ["--manifest", str(root / "wheelhouse.toml"), "--pyproject", str(root / "pyproject.toml"),
            "assert-selftest", "--platform", "android"]
    missing, tag_log, full_log = tmp_path / "selftest-smoke.json", tmp_path / "tag.txt", tmp_path / "full.txt"
    tag_log.write_text(logcat("GLOSSARION_READY"), encoding="utf-8")
    full_log.write_text(logcat("noise", wheels_marker(selftest_report())), encoding="utf-8")
    assert wh.main(base + [str(missing), str(tag_log), str(full_log)]) == 0
    assert f"{full_log} (GLOSSARION_WHEELS line, 1 found)" in capsys.readouterr().out
    # nothing usable: a clear failure, not a traceback
    cut = wheels_marker(selftest_report())[:120]
    full_log.write_text(logcat(cut), encoding="utf-8")
    assert wh.main(base + [str(missing), str(tag_log), str(full_log)]) == 1
    out = capsys.readouterr().out
    assert f"{missing}: not found" in out and f"{tag_log}: no GLOSSARION_WHEELS line" in out
    assert "none valid JSON" in out and "no self-test report or GLOSSARION_WHEELS line: FAIL" in out
    # a JSON report is used as it is, even when a log follows
    missing.write_text(json.dumps(selftest_report(suite="e2e")), encoding="utf-8")
    assert wh.main(base + [str(missing), str(full_log)]) == 1
    assert "suite is 'e2e'" in capsys.readouterr().out


def test_wheels_marker_needs_its_own_token():
    assert wh._wheels_payloads("X_GLOSSARION_WHEELS {}\nGLOSSARION_WHEELSX {}\n") == []
    assert wh._wheels_payloads("I flet.python: GLOSSARION_WHEELS {\"a\":1}  \r\n") == ['{"a":1}']


def _tar_bytes(members: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_static_openssl_keeps_only_headers_and_static_libs(tmp_path):
    tarball = tmp_path / "ossl.tar.gz"
    tarball.write_bytes(_tar_bytes({
        "include/openssl/opensslv.h": b'# define OPENSSL_VERSION_STR "3.5.9"\n',
        "include/openssl/ssl.h": b"/* ssl */\n",
        "lib/libcrypto.a": b"!<arch>\n", "lib/libssl.a": b"!<arch>\n",
        "lib/libcrypto_python.so": b"\x7fELF", "lib/ossl-modules/legacy.so": b"\x7fELF", "bin/openssl": b"\x7fELF",
    }))
    dest = tmp_path / "out"
    wh.extract_static_openssl(tarball, dest, "3.5.9")
    files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert files == ["include/openssl/opensslv.h", "include/openssl/ssl.h", "lib/libcrypto.a", "lib/libssl.a"]
    with pytest.raises(wh.WheelsError, match="not OpenSSL 3.5.8"):
        wh.extract_static_openssl(tarball, tmp_path / "out2", "3.5.8")


def test_rewrite_versions(tmp_path):
    v = tmp_path / "VERSIONS"
    v.write_text("Python version: 3.13.15\nMin iOS version: 13.0\n---\nBZip2: 1.0.8-2\nOpenSSL: 3.0.18-1\n", encoding="utf-8")
    wh.rewrite_versions(v, "3.5.9", "1")
    assert "OpenSSL: 3.5.9-1\n" in v.read_text(encoding="utf-8") and "BZip2: 1.0.8-2" in v.read_text(encoding="utf-8")
    v.write_text("bzip2: 1.0.8-1\n", encoding="utf-8")
    with pytest.raises(wh.WheelsError):
        wh.rewrite_versions(v, "3.5.9", "0")


# forge's make_dep_wheels, reduced to what stage-openssl relies on: pack the VERSIONS openssl tree
# of each ABI into dist/openssl-<version>-<build>-py3-none-<tag>.whl (opt/...), skipping existing wheels.
STUB_MAKE_DEP_WHEELS = """\
import os, pathlib, re, sys, zipfile
os_name = sys.argv[1]
support = pathlib.Path(os.environ["MOBILE_FORGE_ANDROID_SUPPORT_PATH"])
text = (support / "support" / "3.13" / os_name / "VERSIONS").read_text()
full = re.search(r"(?im)^openssl:\\s*(\\S+)", text).group(1)
for abi, tag in (("arm64-v8a", "android_24_arm64_v8a"), ("x86_64", "android_24_x86_64")):
    whl = pathlib.Path("dist") / f"openssl-{full}-py3-none-{tag}.whl"
    if whl.exists():
        continue
    src = support / "install" / os_name / abi / f"openssl-{full}"
    with zipfile.ZipFile(whl, "w") as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                zf.writestr("opt/" + p.relative_to(src).as_posix(), p.read_bytes())
        zf.writestr(f"openssl-{full.split('-')[0]}.dist-info/WHEEL", "Wheel-Version: 1.0\\n")
"""


def test_stage_openssl_leaves_only_the_staged_static_openssl(proj, tmp_path, monkeypatch, capsys):
    """The support tree's python-3.13.x/lib ships CPython's static OpenSSL 3.0.x on forge's cargo -L
    path ahead of OPENSSL_DIR/lib (run 37697523575 linked it); stage-openssl deletes it."""
    support, forge, downloads = tmp_path / "support", tmp_path / "forge", tmp_path / "downloads"
    (support / "support" / "3.13" / "android").mkdir(parents=True)
    (support / "support" / "3.13" / "android" / "VERSIONS").write_text(
        "Python version: 3.13.15\n---\nlibffi: 3.4.4-1\nopenssl: 3.0.21-1\n", encoding="utf-8")
    shipped = ["python-3.13.15/lib/libcrypto.a", "python-3.13.15/lib/libssl.a", "openssl-3.0.21-1/lib/libcrypto.a",
               "openssl-3.0.21-1/lib/libssl.a"]
    kept = ["python-3.13.15/lib/libpython3.13.so", "python-3.13.15/lib/libcrypto_python.so",
            "python-3.13.15/lib/libssl_python.so", "libffi-3.4.4-1/lib/libffi.a"]
    for abi in ANDROID:
        for rel in shipped + kept:
            p = support / "install" / "android" / abi / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"!<arch>\n3.0.21")
    manifest_text = MANIFEST.replace('recipe = "recipes/', f'recipe = "{(MOBILE / "ci" / "wheels" / "recipes").as_posix()}/')
    downloads.mkdir()
    for abi, placeholder in (("arm64-v8a", "3" * 64), ("x86_64", "4" * 64)):
        name = f"openssl-3.5.9-0-{wh.NDK_TRIPLE[abi]}.tar.gz"
        (downloads / name).write_bytes(_tar_bytes({
            "include/openssl/opensslv.h": b'# define OPENSSL_VERSION_STR "3.5.9"\n',
            "lib/libcrypto.a": b"!<arch>\n3.5.9", "lib/libssl.a": b"!<arch>\n3.5.9", "lib/libcrypto.so": b"\x7fELF"}))
        manifest_text = manifest_text.replace(placeholder, cmw.file_sha256(downloads / name))
    manifest = proj["root"] / "wheelhouse.toml"
    manifest.write_text(manifest_text, encoding="utf-8")
    (forge / "dist").mkdir(parents=True)
    (forge / "make_dep_wheels.py").write_text(STUB_MAKE_DEP_WHEELS, encoding="utf-8")
    make_wheel(forge / "dist", "openssl", "3.0.21", "py3-none-android_24_arm64_v8a", build="1")
    monkeypatch.setenv("MOBILE_FORGE_ANDROID_SUPPORT_PATH", str(support))
    monkeypatch.delenv("ANDROID_ABIS", raising=False)
    argv = ["--manifest", str(manifest), "--pyproject", str(proj["root"] / "pyproject.toml"), "stage-openssl",
            "--platform", "android", "--downloads", str(downloads), "--forge", str(forge)]
    assert wh.main(argv) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    for abi in ANDROID:
        base = support / "install" / "android" / abi
        assert [rel for rel in shipped if (base / rel).exists()] == []
        assert all((base / rel).is_file() for rel in kept)
        assert (base / "openssl-3.5.9-0" / "lib" / "libcrypto.a").read_bytes() == b"!<arch>\n3.5.9"
        assert f"removed install/android/{abi}/python-3.13.15/lib/libcrypto.a: a static OpenSSL other than" in out
    assert wh.shadow_openssl_archives(support, sorted((support / "install" / "android").glob("*/openssl-3.5.9-0"))) == []
    assert "openssl: 3.5.9-0" in (support / "support" / "3.13" / "android" / "VERSIONS").read_text(encoding="utf-8")
    assert sorted(p.name for p in (forge / "dist").glob("*.whl")) == [
        "openssl-3.5.9-0-py3-none-android_24_arm64_v8a.whl", "openssl-3.5.9-0-py3-none-android_24_x86_64.whl"]
    # anything left behind fails the stage instead of being linked later
    monkeypatch.setattr(wh, "remove_shadow_openssl", lambda support_dir, staged: [])
    (support / "install" / "android" / "x86_64" / "python-3.13.15" / "lib" / "libssl.a").write_bytes(b"!<arch>\n")
    assert wh.main(argv) == 1
    assert ("static OpenSSL archives other than the staged 3.5.9 remain" in capsys.readouterr().err)


def test_download_verified_rejects_wrong_hash(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"payload")
    url = src.resolve().as_uri()
    dest = tmp_path / "dl" / "file.bin"
    with pytest.raises(wh.WheelsError, match="does not match the pinned"):
        wh.download_verified(url, dest, "0" * 64, attempts=1)
    assert not dest.exists() and not dest.with_name("file.bin.part").exists()
    wh.download_verified(url, dest, hashlib.sha256(b"payload").hexdigest(), attempts=1)
    assert dest.read_bytes() == b"payload"


def test_collect_and_assemble(proj, tmp_path, monkeypatch):
    root = proj["root"]
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    dist = tmp_path / "dist"
    full_wheelhouse(dist)
    make_wheel(dist, "openssl", "3.5.9", "py3-none-android_24_arm64_v8a", build="0")      # forge's dependency wheels
    make_wheel(dist, "flet-libjpeg", "3.0.90", "py3-none-android_24_arm64_v8a", build="1")
    cache, out = tmp_path / "cache", tmp_path / "wheelhouse"
    base = ["--manifest", str(root / "wheelhouse.toml"), "--pyproject", str(root / "pyproject.toml")]
    assert wh.main(base + ["collect", "--platform", "android", "--dist", str(dist), "--cache", str(cache)]) == 0
    assert sorted(p.name for p in (cache / "pillow").iterdir()) == [
        "build-info.json", "pillow-13.0.0-1000-cp313-cp313-android_24_arm64_v8a.whl",
        "pillow-13.0.0-1000-cp313-cp313-android_24_x86_64.whl"]
    assert len(list((cache / "cryptography").glob("*.whl"))) == 2      # only the Android slices
    assert wh.main(base + ["assemble", "--platform", "android", "--cache", str(cache), "--out", str(out)]) == 0
    assert wh.main(base + ["provenance", "--platform", "android", "--wheelhouse", str(out), "--cache", str(cache),
                           "--built", "cryptography"]) == 0
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert {e["package"]: e["built_in_this_run"] for e in prov["wheels"]} == {"cryptography": True, "pillow": False}
    assert verify(proj, out, "android") == 0
    # a missing slice fails collect
    (dist / "cryptography-50.0.2-1000-cp313-cp313-android_24_x86_64.whl").unlink()
    assert wh.main(base + ["collect", "--platform", "android", "--dist", str(dist), "--cache", str(cache)]) == 1


def test_openssl_source_is_proven_from_the_forge_log():
    label = "android_24_arm64_v8a"
    ok = ("Looking in links: /tmp/forge/dist\n"
          "Processing /tmp/forge/dist/openssl-3.5.9-0-py3-none-android_24_arm64_v8a.whl\n"
          "Installing collected packages: openssl\n")
    assert wh.check_openssl_source(ok, "3.5.9", "0", label) is None
    assert "does not show" in wh.check_openssl_source(ok.replace("3.5.9-0", "3.0.21-1"), "3.5.9", "0", label)
    hijack = ok + "Collecting openssl==3.5.9\n  Downloading openssl-3.5.9-9999-py3-none-android_24_arm64_v8a.whl (1 MB)\n"
    assert "from an index" in wh.check_openssl_source(hijack, "3.5.9", "0", label)


def test_collect_requires_the_staged_openssl_in_the_forge_log(proj, tmp_path):
    recipes = MOBILE / "ci" / "wheels" / "recipes"
    manifest = proj["root"] / "wheelhouse.toml"
    manifest.write_text(MANIFEST.replace('recipe = "recipes/', f'recipe = "{recipes.as_posix()}/'), encoding="utf-8")
    dist, logs = tmp_path / "dist", tmp_path / "logs"
    full_wheelhouse(dist, targets_crypto=ANDROID)
    logs.mkdir()
    for t in ANDROID:
        (logs / f"cryptography-50.0.2-cp313-{LABEL[t]}.log").write_text(
            f"Processing {dist.as_posix()}/openssl-3.5.9-0-py3-none-{LABEL[t]}.whl\n", encoding="utf-8")
    argv = ["--manifest", str(manifest), "--pyproject", str(proj["root"] / "pyproject.toml"), "collect",
            "--platform", "android", "--dist", str(dist), "--cache", str(tmp_path / "cache"), "--logs", str(logs)]
    assert wh.main(argv) == 0
    (logs / "cryptography-50.0.2-cp313-android_24_x86_64.log").write_text(
        "Downloading openssl-3.5.9-0-py3-none-android_24_x86_64.whl\n", encoding="utf-8")
    assert wh.main(argv) == 1


def test_env_exports(proj, capsys):
    root = proj["root"]
    base = ["--manifest", str(cmw.DEFAULT_WHEELHOUSE_MANIFEST)]
    assert wh.main(base + ["env", "--platform", "android"]) == 0
    out = capsys.readouterr().out
    assert "export PY_FULL=3.13.15" in out and "export ANDROID_ABIS='arm64-v8a x86_64'" in out
    assert "export RUST_TARGETS=aarch64-linux-android,x86_64-linux-android" in out
    assert wh.main(base + ["env", "--platform", "ios", "--format", "github"]) == 0
    out = capsys.readouterr().out
    # forge never passes the outer environment to the build: the deployment target is the recipe's
    assert "forge_host=iOS" in out and "iphoneos_deployment_target" not in out and "openssl_static" not in out
    assert "rust_targets=aarch64-apple-ios,aarch64-apple-ios-sim,x86_64-apple-ios" in out
    assert wh.main(base + ["packages", "--platform", "ios"]) == 0
    assert capsys.readouterr().out.split() == ["cryptography", "llama-cpp-python", "flet-libffmpeg", "av", "pywhispercpp"]
    assert wh.main(["--manifest", str(root / "wheelhouse.toml"), "recipe", "--platform", "ios", "pillow"]) == 1
    assert "not built for ios" in capsys.readouterr().err


def test_workflow_and_action_wiring():
    repo = MOBILE.parents[1]
    workflow = repo / ".github" / "workflows" / "mobile-wheels.yml"
    action = repo / ".github" / "actions" / "mobile-wheelhouse" / "action.yml"
    if not workflow.is_file():
        pytest.skip("not a full repository checkout")
    text = workflow.read_text(encoding="utf-8")
    on_block = text.split("\non:", 1)[1].split("\npermissions:", 1)[0]
    assert "workflow_call:" in on_block and "workflow_dispatch:" in on_block
    assert "push:" not in on_block and "tags" not in on_block and "pull_request" not in on_block
    assert "\npermissions:\n  contents: read\n" in text.replace("\r\n", "\n")
    assert "${{ secrets." not in text and "gh release" not in text and "fury" not in text.lower()
    assert "persist-credentials: false" in text
    act = action.read_text(encoding="utf-8")
    assert "PIP_FIND_LINKS=$RUNNER_TEMP/wheelhouse" in act and "--wheelhouse \"$RUNNER_TEMP/wheelhouse\"" in act


# --------------------------------------------------------------------------- wheels.py verify-site-packages
LLAMA_LIBS = ("libggml-base", "libggml-cpu", "libggml", "libllama", "libmtmd")
LLAMA_NEEDED = {"libggml-base": (), "libggml-cpu": ("libggml-base.so",),
                "libggml": ("libggml-cpu.so", "libggml-base.so"),
                "libllama": ("libggml.so", "libggml-cpu.so", "libggml-base.so"),
                "libmtmd": ("libllama.so", "libggml.so", "libggml-base.so")}
# Android arm64 (GGML_BACKEND_DL): no libggml-cpu, four CPU variants that only need libggml-base.
CPU_VARIANTS = ("libggml-cpu-android_armv8.0_1", "libggml-cpu-android_armv8.2_1", "libggml-cpu-android_armv8.2_2",
                "libggml-cpu-android_armv8.6_1")
# The optional OpenCL backend (GPU): a module that alone needs the device's libOpenCL.so.
LLAMA_LIBS_ARM64 = ("libggml-base", "libggml", "libllama", "libmtmd") + CPU_VARIANTS + ("libggml-opencl",)
LLAMA_NEEDED_ARM64 = {"libggml-base": (), "libggml": ("libggml-base.so",),
                      "libllama": ("libggml.so", "libggml-base.so"),
                      "libmtmd": ("libllama.so", "libggml.so", "libggml-base.so"),
                      **{v: ("libggml-base.so",) for v in CPU_VARIANTS},
                      "libggml-opencl": ("libggml-base.so", "libOpenCL.so")}
# iOS: libggml-metal (GPU, registered on demand) is linked into libggml and links the system frameworks.
IOS_LLAMA_LIBS = ("libggml-base", "libggml-cpu", "libggml-metal", "libggml", "libllama", "libmtmd")
IOS_LLAMA_NEEDED = {**LLAMA_NEEDED, "libggml-metal": ("libggml-base.so",),
                    "libggml": ("libggml-cpu.so", "libggml-metal.so", "libggml-base.so")}
METAL_FRAMEWORKS = ("/System/Library/Frameworks/Metal.framework/Metal",
                    "/System/Library/Frameworks/Foundation.framework/Foundation")
# Real A64 words: plain armv8.0 code, then one instruction of each optional extension.
A64_BASE = (0x8B020020, 0x4E22CC20, 0xA9BF7BFD, 0x94000010, 0x52800000, 0xD65F03C0)   # add, fmla, stp, bl, mov, ret
SDOT, UDOT_ELEM, SMMLA, PTRUE = 0x4E829420, 0x6F82E020, 0x4E82A420, 0x2518E3E0
LLAMA_CODE_ARM64 = {"libggml-cpu-android_armv8.2_1": (SDOT,), "libggml-cpu-android_armv8.2_2": (UDOT_ELEM,),
                    "libggml-cpu-android_armv8.6_1": (SDOT, SMMLA)}


def _llama_dist_info(arch_dir: Path, build="1000", version="0.3.32", tag="cp313-cp313-x"):
    di = arch_dir / f"llama_cpp_python-{version}.dist-info"
    di.mkdir(parents=True)
    (di / "WHEEL").write_text(f"Wheel-Version: 1.0\nBuild: {build}\nTag: {tag}\n", encoding="utf-8")
    (di / "METADATA").write_text(f"Name: llama_cpp_python\nVersion: {version}\n", encoding="utf-8")


def make_llama_android(sp: Path, target="x86_64", build="1000", align=0x4000, extra_needed=(), unresolved=(),
                       libs=None, cxx_copies=1, code=None) -> Path:
    """build/site-packages/<target> with llama-cpp-python's ELF libraries + flet-libcpp-shared: the five
    of x86_64, or on arm64 the four plus the CPU variants, whose code holds their extensions' instructions
    (``code``: {stem: extra words}, replacing LLAMA_CODE_ARM64)."""
    arm64 = target == "arm64-v8a"
    libs = libs if libs is not None else (LLAMA_LIBS_ARM64 if arm64 else LLAMA_LIBS)
    deps = LLAMA_NEEDED_ARM64 if arm64 else LLAMA_NEEDED
    code = code if code is not None else (LLAMA_CODE_ARM64 if arm64 else {})
    arch = sp / target
    _llama_dist_info(arch, build)
    lib = arch / "llama_cpp" / "lib"
    lib.mkdir(parents=True)
    machine = wh.ELF_MACHINE[target]
    for stem in libs:
        needed = deps.get(stem, ()) + ("libc++_shared.so", "libm.so", "libdl.so", "libc.so") + tuple(extra_needed)
        imports = [("malloc", GLOBAL, UND), ("_ZNSt6__ndk14cout", GLOBAL, UND), ("getauxval", WEAK, UND)]
        imports += [(f"{dep[3:-3]}_api" if dep != "libOpenCL.so" else "clGetPlatformIDs", GLOBAL, UND)
                    for dep in deps.get(stem, ())]
        imports += [(n, GLOBAL, UND) for n in unresolved if stem == "libllama"]
        (lib / f"{stem}.so").write_bytes(make_elf(machine=machine, align=align, needed=needed,
                                                  symbols=imports + [(f"{stem[3:]}_api", GLOBAL, DEF)],
                                                  code=(A64_BASE if arm64 else ()) + tuple(code.get(stem, ()))))
    (lib / "cmake").mkdir()
    for i in range(cxx_copies):
        d = arch / ("opt/lib" if i == 0 else f"other{i}")
        d.mkdir(parents=True)
        (d / "libc++_shared.so").write_bytes(make_elf(machine=machine, needed=("libc.so",),
                                                       symbols=[("_ZNSt6__ndk14cout", GLOBAL, DEF)]))
    return arch


LLAMA_NDK_EXPORTS = {"libc.so": ["malloc"], "libm.so": ["sqrtf"], "libdl.so": ["dlopen"]}


def _verify_llama(sp, platform, ndk=None, **kw):
    stubs = wh.NdkStubs(ndk) if platform == "android" else None
    return wh.verify_site_packages(sp, platform, "llama-cpp-python", "0.3.32", stubs, (13, 0), **kw)


def test_verify_site_packages_android_accepts_our_vision_build(tmp_path):
    sp = tmp_path / "site-packages"
    make_llama_android(sp, "x86_64")
    make_llama_android(sp, "arm64-v8a")
    errors, notes = _verify_llama(sp, "android", make_ndk(tmp_path / "ndk", LLAMA_NDK_EXPORTS))
    assert errors == []
    assert any("x86_64: llama-cpp-python 0.3.32 build 1000" in n for n in notes)
    assert any("arm64-v8a: lib/libmtmd.so NEEDED" in n for n in notes)
    assert any("arm64-v8a: lib/libllama.so NEEDED" in n for n in notes)
    assert "arm64-v8a: lib/libggml-base.so armv8.0 only: optional instructions none" in notes
    assert ("arm64-v8a: lib/libggml-cpu-android_armv8.6_1.so CPU variant [dotprod, i8mm]: optional instructions "
            "dotprod 1, i8mm 1") in notes
    assert "arm64-v8a: lib/libggml-cpu-android_armv8.0_1.so CPU variant [armv8.0]: optional instructions none" in notes
    assert not any("optional instructions" in n for n in notes if n.startswith("x86_64"))


def test_aarch64_code_features_counts_the_optional_extensions():
    elf = make_elf(code=A64_BASE + (SDOT, UDOT_ELEM, SMMLA, 0x4E80AC00, 0x0F80F000, PTRUE, 0xC0080000))
    assert wh.aarch64_code_features(elf) == {"dotprod": 2, "i8mm": 3, "sve": 1, "sme": 1}
    assert wh.aarch64_code_features(make_elf(code=A64_BASE)) == {"dotprod": 0, "i8mm": 0, "sve": 0, "sme": 0}
    # instruction words outside the code sections (data) are not instructions
    assert wh.aarch64_code_features(make_elf(extra=struct.pack("<I", SDOT)))["dotprod"] == 0
    with pytest.raises(ValueError, match="no section headers"):
        wh.aarch64_code_features(make_elf(sections=False))


@pytest.mark.parametrize("change, message", [
    # an armv8.0 library with a dot product would SIGILL on a Cortex-A53
    ({"code": {**LLAMA_CODE_ARM64, "libggml-base": (SDOT,)}},
     "lib/libggml-base.so: uses dotprod (1 instructions) outside a runtime-selected CPU variant"),
    ({"code": {**LLAMA_CODE_ARM64, "libggml-cpu-android_armv8.2_2": (SDOT, SMMLA)}},
     "libggml-cpu-android_armv8.2_2.so: uses i8mm (1 instructions) outside"),
    ({"code": {**LLAMA_CODE_ARM64, "libggml-cpu-android_armv8.0_1": (PTRUE,)}},
     "libggml-cpu-android_armv8.0_1.so: uses sve (1 instructions)"),
    ({"code": {**LLAMA_CODE_ARM64, "libggml-cpu-android_armv8.6_1": (SDOT,)}},
     "libggml-cpu-android_armv8.6_1.so: CPU variant without any i8mm instruction"),
    # the old single-backend layout (or a forgotten variant) on arm64
    ({"libs": LLAMA_LIBS}, "holds ['libggml', 'libggml-base', 'libggml-cpu', 'libllama', 'libmtmd'], expected exactly"),
    ({"libs": LLAMA_LIBS_ARM64[:-1]}, "expected exactly ['libggml', 'libggml-base', 'libggml-cpu-android_armv8.0_1'"),
])
def test_verify_site_packages_android_arm64_cpu_variants(tmp_path, change, message):
    sp = tmp_path / "site-packages"
    make_llama_android(sp, "arm64-v8a", **change)
    errors, _ = _verify_llama(sp, "android", make_ndk(tmp_path / "ndk", LLAMA_NDK_EXPORTS))
    assert any(message in e for e in errors), errors


def test_verify_native_checks_the_arm64_variants_of_the_wheel(tmp_path):
    sp = tmp_path / "site-packages"
    arch = make_llama_android(sp, "arm64-v8a", code={**LLAMA_CODE_ARM64, "libllama": (SMMLA,)})
    whl = tmp_path / "llama_cpp_python-0.3.32-1000-cp313-cp313-android_24_arm64_v8a.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        for p in sorted((arch / "llama_cpp" / "lib").glob("*.so")):
            zf.write(p, f"llama_cpp/lib/{p.name}")
    stubs = wh.NdkStubs(make_ndk(tmp_path / "ndk", LLAMA_NDK_EXPORTS))
    errors, notes = wh.verify_profile_wheel(whl, "llama-cpp-python", "arm64-v8a", (13, 0), stubs)
    assert any("lib/libllama.so: uses i8mm (1 instructions) outside a runtime-selected CPU variant" in e
               for e in errors), errors
    assert any("libggml-cpu-android_armv8.6_1.so CPU variant [dotprod, i8mm]" in n for n in notes)


@pytest.mark.parametrize("change, message", [
    ({"build": "2"}, "has WHEEL Build 2; need build >= 1000"),   # pypi.flet.dev's build: no libmtmd
    ({"align": 0x1000}, "LOAD alignment ['0x1000']"),
    ({"extra_needed": ("libvulkan.so",)}, "NEEDED ['libvulkan.so'] beyond"),
    ({"unresolved": ("ggml_backend_metal_init",)}, "1 undefined symbols ['ggml_backend_metal_init']"),
    ({"libs": LLAMA_LIBS[:3]}, "holds ['libggml', 'libggml-base', 'libggml-cpu'], expected exactly"),
    ({"libs": LLAMA_LIBS[:4]}, "holds ['libggml', 'libggml-base', 'libggml-cpu', 'libllama'], expected exactly"),
    ({"cxx_copies": 2}, "2 copies of libc++_shared.so"),
    ({"cxx_copies": 0}, "0 copies of libc++_shared.so"),
])
def test_verify_site_packages_android_rejects(tmp_path, change, message):
    sp = tmp_path / "site-packages"
    make_llama_android(sp, "x86_64", **change)
    errors, _ = _verify_llama(sp, "android", make_ndk(tmp_path / "ndk", LLAMA_NDK_EXPORTS))
    assert any(message in e for e in errors), errors


def test_verify_site_packages_android_wrong_machine_version_and_no_ndk(tmp_path):
    sp = tmp_path / "site-packages"
    arch = make_llama_android(sp, "x86_64")
    (arch / "llama_cpp" / "lib" / "libggml.so").write_bytes(make_elf(machine=183, needed=("libc.so",)))
    (arch / "llama_cpp_python-0.3.32.dist-info").rename(arch / "llama_cpp_python-0.3.31.dist-info")
    errors, _ = _verify_llama(sp, "android", None)
    text = "\n".join(errors)
    assert "ELF machine 183 is not x86_64" in text
    assert "llama-cpp-python 0.3.31 is installed, pyproject pins 0.3.32" in text
    assert "cannot resolve the imports against the NDK API 24 stubs" in text and "no NDK" in text


def test_verify_site_packages_needs_an_arch_directory_and_the_package(tmp_path):
    errors, _ = _verify_llama(tmp_path, "ios")
    assert errors == [f"{tmp_path}: no arch directory of the ios targets"]
    (tmp_path / "iphoneos.arm64").mkdir()
    errors, _ = _verify_llama(tmp_path, "ios")
    assert errors == ["iphoneos.arm64: 0 llama-cpp-python dist-info directories in "
                      f"{tmp_path / 'iphoneos.arm64'} (expected one)"]
    # targets the project does not build are not looked at
    errors, notes = _verify_llama(tmp_path, "ios", targets=["iphonesimulator.arm64"])
    assert errors == [f"{tmp_path}: no arch directory of the ios targets"] and len(notes) == 1


IOS_SLICES = {"iphoneos.arm64": (ARM64, 2, (13, 0, 0)), "iphonesimulator.arm64": (ARM64, 7, (14, 0, 0)),
              "iphonesimulator.x86_64": (X86_64, 7, (13, 0, 0))}


def make_llama_ios(sp: Path, target: str, minos=None, extra_dylib=None, lookup=False, libs=IOS_LLAMA_LIBS,
                   frameworks_in="libggml-metal") -> Path:
    arch = sp / target
    _llama_dist_info(arch)
    lib = arch / "llama_cpp" / "lib"
    lib.mkdir(parents=True)
    cpu, platform, default_minos = IOS_SLICES[target]
    for stem in libs:
        dylibs = [f"@rpath/{d[:-3]}.dylib" for d in IOS_LLAMA_NEEDED[stem]] + ["/usr/lib/libc++.1.dylib",
                                                                              "/usr/lib/libSystem.B.dylib"]
        if stem == frameworks_in:
            dylibs += list(METAL_FRAMEWORKS)
        if extra_dylib and stem == "libllama":
            dylibs.append(extra_dylib)
        imports = [("_malloc", len(dylibs)), ("__ZNSt3__14cout", len(dylibs) - 1)]
        if lookup and stem == "libllama":
            imports.append(("_ggml_backend_metal_init", 0xFE))
        (lib / f"{stem}.dylib").write_bytes(make_macho(cputype=cpu, platform=platform, minos=minos or default_minos,
                                                       dylibs=tuple(dylibs), imports=imports))
    return arch


def test_verify_site_packages_ios_accepts_our_vision_build(tmp_path):
    for target in IOS_SLICES:
        make_llama_ios(tmp_path, target)
    errors, notes = _verify_llama(tmp_path, "ios")
    assert errors == []
    assert any("iphonesimulator.arm64: lib/libllama.dylib IOSSIMULATOR 14.0.0" in n for n in notes)


@pytest.mark.parametrize("change, message", [
    ({"minos": (14, 0, 0)}, "minos 14.0.0 (LC_BUILD_VERSION) is above 13.0"),
    ({"extra_dylib": "@rpath/libvulkan.dylib"}, "links ['@rpath/libvulkan.dylib'] (only its siblings, /usr/lib)"),
    # only the Metal backend may link Metal / Foundation
    ({"frameworks_in": "libllama"}, "lib/libllama.dylib: links ['/System/Library/Frameworks/Metal.framework/Metal'"),
    # the old CPU-only layout (no libggml-metal)
    ({"libs": LLAMA_LIBS, "frameworks_in": None}, "expected exactly ['libggml', 'libggml-base', 'libggml-cpu', "
                                                  "'libggml-metal', 'libllama', 'libmtmd']"),
    ({"lookup": True}, "_ggml_backend_metal_init (DYNAMIC_LOOKUP_ORDINAL)"),
])
def test_verify_site_packages_ios_rejects(tmp_path, change, message):
    make_llama_ios(tmp_path, "iphoneos.arm64", **change)
    errors, _ = _verify_llama(tmp_path, "ios")
    assert any(message in e for e in errors), errors


def test_verify_site_packages_ios_slice_mixup(tmp_path):
    arch = make_llama_ios(tmp_path, "iphonesimulator.x86_64")
    (arch / "llama_cpp" / "lib" / "libggml.dylib").write_bytes(make_macho(cputype=ARM64, platform=2))
    errors, _ = _verify_llama(tmp_path, "ios")
    text = "\n".join(errors)
    assert "cputype 0x100000c is not iphonesimulator.x86_64" in text and "platform IOS (LC_BUILD_VERSION)" in text


def test_verify_site_packages_command_reads_the_pin(proj, tmp_path, capsys):
    root = proj["root"]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    (root / "pyproject.toml").write_text(text.replace('"app-pure==1.0",', '"app-pure==1.0",\n  "llama-cpp-python==0.3.32",'),
                                         encoding="utf-8")
    sp = tmp_path / "site-packages"
    make_llama_android(sp, "x86_64")
    make_llama_android(sp, "arm64-v8a")
    ndk = make_ndk(tmp_path / "ndk", LLAMA_NDK_EXPORTS)
    argv = ["--manifest", str(root / "wheelhouse.toml"), "--pyproject", str(root / "pyproject.toml"),
            "verify-site-packages", "--platform", "android", "--package", "llama-cpp-python", "--ndk", str(ndk), str(sp)]
    assert wh.main(argv) == 0
    out = capsys.readouterr().out
    assert "verify-site-packages (android, llama-cpp-python 0.3.32): 0 errors" in out
    (root / "pyproject.toml").write_text(text, encoding="utf-8")
    assert wh.main(argv) == 1   # no pin
    assert "no == pin of llama-cpp-python" in capsys.readouterr().err


def test_build_tag_parsing_is_pip_compatible():
    assert cmw.parse_build_tag("1000") == (1000, "")
    assert cmw.parse_build_tag("11b") == (11, "b")
    assert cmw.parse_build_tag("") == () and cmw.parse_build_tag("x1") == ()


def _zip_tree(arch: Path, wheel: Path) -> Path:
    import zipfile

    with zipfile.ZipFile(wheel, "w") as zf:
        for path in sorted(arch.rglob("*")):
            if path.is_file() and "opt/lib" not in path.as_posix():   # flet-libcpp-shared is another wheel
                zf.write(path, path.relative_to(arch).as_posix())
    return wheel


def test_verify_native_checks_the_llama_wheels_like_the_installed_copy(tmp_path):
    """verify-native on our llama-cpp-python wheels: the five libraries (libmtmd included), checked against
    the NDK's libc++_shared.so on Android (flet-libcpp-shared ships it on the device) and like
    verify-site-packages on iOS."""
    ndk = make_ndk(tmp_path / "ndk", LLAMA_NDK_EXPORTS)
    for triple in wh.NDK_TRIPLE.values():
        d = ndk / "toolchains" / "llvm" / "prebuilt" / "linux-x86_64" / "sysroot" / "usr" / "lib" / triple
        (d / "libc++_shared.so").write_bytes(make_elf(needed=("libc.so",), symbols=[("_ZNSt6__ndk14cout", GLOBAL, DEF)]))
    stubs = wh.NdkStubs(ndk)
    arch = make_llama_android(tmp_path / "sp", "x86_64")
    wheel = _zip_tree(arch, tmp_path / "llama_cpp_python-0.3.32-1000-cp313-cp313-android_24_x86_64.whl")
    errors, notes = wh.verify_native_wheel(wheel, "llama-cpp-python", "x86_64", "3.5.9", (13, 0), stubs)
    assert errors == [] and any("lib/libmtmd.so NEEDED" in n for n in notes)
    # no libmtmd (pypi.flet.dev's build 2) and an import nothing provides are both errors
    arch = make_llama_android(tmp_path / "sp2", "x86_64", libs=LLAMA_LIBS[:4], unresolved=("ggml_metal_init",))
    wheel = _zip_tree(arch, tmp_path / "old.whl")
    errors, _ = wh.verify_native_wheel(wheel, "llama-cpp-python", "x86_64", "3.5.9", (13, 0), stubs)
    text = "\n".join(errors)
    assert "expected exactly ['libggml', 'libggml-base', 'libggml-cpu', 'libllama', 'libmtmd']" in text
    assert "['ggml_metal_init']" in text
    # without an NDK the Android imports cannot be checked: an error, not a pass
    errors, _ = wh.verify_native_wheel(_zip_tree(make_llama_android(tmp_path / "sp3", "x86_64"), tmp_path / "x.whl"),
                                       "llama-cpp-python", "x86_64", "3.5.9", (13, 0), None)
    assert errors and "no NDK" in "\n".join(errors)
    # iOS slices
    for target in IOS_SLICES:
        arch = make_llama_ios(tmp_path / "ios", target)
        wheel = _zip_tree(arch, tmp_path / f"{target}.whl")
        errors, notes = wh.verify_native_wheel(wheel, "llama-cpp-python", target, "3.5.9", (13, 0), None)
        assert errors == [] and any("lib/libmtmd.dylib" in n for n in notes), (target, errors)


# --------------------------------------------------------------------------- retagged official wheels (iOS Pillow)
# PyPI's official pillow-13.0.0 iOS wheels, promised by [wheel.retag] and retagged with build_tag 1000 so that
# pypi.flet.dev's reduced pillow-13.0.0-1 (no AVIF / ImageCms) cannot outrank them.
OFFICIAL_PILLOW_REQS = ['defusedxml; extra == "xmp"', 'olefile; extra == "fpx"']
FLET_PILLOW_IOS = [f"pillow-13.0.0-1-cp313-cp313-{LABEL[t]}.whl" for t in IOS]


def retag_url(target: str) -> str:
    return f"https://files.pythonhosted.org/packages/ab/cd/{'0' * 60}/pillow-13.0.0-cp313-cp313-{LABEL[target]}.whl"


def manifest_with_retag(shas: dict | None = None) -> str:
    """MANIFEST with pillow promised for iOS too, from PyPI's official wheels ([wheel.retag])."""
    text = MANIFEST.replace(f'targets = {json.dumps(ANDROID)}\nrequires_dist = {json.dumps(PILLOW_REQS)}',
                            f'targets = {json.dumps(ANDROID + IOS)}\nrequires_dist = {json.dumps(PILLOW_REQS)}\n'
                            f'requires_dist_ios = []')
    assert text != MANIFEST
    rows = "".join(f'"{t}" = {{ url = "{retag_url(t)}", sha256 = "{(shas or {}).get(t, "9" * 64)}" }}\n' for t in IOS)
    return text + "\n[wheel.retag]\n" + rows


def make_official_pillow(directory: Path, target: str, modules=wh.PILLOW_IOS_MODULES, wheel_build=None) -> Path:
    """A PyPI-shaped official iOS Pillow wheel: no build tag, Mach-O modules for the slice, extras-only Requires-Dist."""
    cputype, platform, minos = IOS_SLICES[target]
    sdk = "iphoneos" if target == "iphoneos.arm64" else "iphonesimulator"
    files = {"PIL/__init__.py": b"__version__ = '13.0.0'\n", "PIL/_avif.pyi": b"from typing import Any\n"}
    files.update({f"PIL/{m}.cpython-313-{sdk}.so": make_macho(cputype, platform, minos) for m in modules})
    path = make_wheel(directory, "pillow", "13.0.0", f"cp313-cp313-{LABEL[target]}", build="",
                      requires=OFFICIAL_PILLOW_REQS, files=files)
    if wheel_build:   # an official wheel that already carries a Build line (retag must replace it)
        dist_info = "pillow-13.0.0.dist-info"
        with zipfile.ZipFile(path) as zf:
            members = {n: zf.read(n) for n in zf.namelist()}
        members[f"{dist_info}/WHEEL"] = members[f"{dist_info}/WHEEL"].replace(
            b"Tag:", f"Build: {wheel_build}\nTag:".encode(), 1)
        rows = [_record_line(n, d) for n, d in members.items() if not n.endswith("/RECORD")]
        members[f"{dist_info}/RECORD"] = ("\n".join(rows + [f"{dist_info}/RECORD,,"]) + "\n").encode()
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for n, d in members.items():
                zf.writestr(n, d)
    return path


def official_set(directory: Path, **kw) -> dict:
    """{target: official wheel} for the three iOS slices."""
    return {t: make_official_pillow(directory, t, **kw) for t in IOS}


def use_retag_manifest(proj, officials: dict | None = None) -> Path:
    shas = {t: cmw.file_sha256(p) for t, p in (officials or {}).items()}
    path = proj["root"] / "wheelhouse.toml"
    path.write_text(manifest_with_retag(shas), encoding="utf-8")
    return path


def serve_official(monkeypatch, source: Path) -> list:
    """download_verified fetches files.pythonhosted.org URLs from ``source`` (still sha256-checked)."""
    real, asked = wh.download_verified, []

    def fake(url, dest, sha256, attempts=4):
        asked.append(url)
        return real((source / url.rsplit("/", 1)[1]).resolve().as_uri(), dest, sha256, attempts=1)

    monkeypatch.setattr(wh, "download_verified", fake)
    return asked


def test_retag_manifest_entries_are_validated(tmp_path):
    good = manifest_with_retag()
    p = tmp_path / "m.toml"
    p.write_text(good, encoding="utf-8")
    pillow = cmw.load_wheelhouse_manifest(p).wheel("pillow")
    assert pillow.built_targets == tuple(ANDROID)
    assert pillow.retag_source("iphoneos.arm64") == (retag_url("iphoneos.arm64"), "9" * 64)
    assert pillow.retag_source("x86_64") is None
    assert pillow.official_filename("iphonesimulator.x86_64") == "pillow-13.0.0-cp313-cp313-ios_13_0_x86_64_iphonesimulator.whl"
    assert pillow.requires_for("iphoneos.arm64") == () and pillow.requires_for("x86_64") == tuple(PILLOW_REQS)
    for change, message in [
        (('"iphoneos.arm64" = { url', '"mips" = { url'), "retag target 'mips' is not in targets"),
        (('sha256 = "' + "9" * 64, 'sha256 = "abc'), "sha256 must be 64"),
        (("pillow-13.0.0-cp313-cp313-ios_13_0_arm64_iphoneos.whl",
          "pillow-13.0.0-1-cp313-cp313-ios_13_0_arm64_iphoneos.whl"), "files.pythonhosted.org URL of pillow-13.0.0"),
        (("https://files.pythonhosted.org/packages/ab", "https://pypi.flet.dev/packages/ab"), "files.pythonhosted.org"),
    ]:
        text = good.replace(*change, 1)
        assert text != good
        p.write_text(text, encoding="utf-8")
        with pytest.raises(cmw.ManifestError, match=re.escape(message)):
            cmw.load_wheelhouse_manifest(p)


def test_retag_keeps_every_other_member_byte_identical(tmp_path):
    original = make_official_pillow(tmp_path / "official", "iphoneos.arm64")
    out = tmp_path / "out" / "pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl"
    wh.retag_wheel(original, out, 1000)
    di = "pillow-13.0.0.dist-info"
    with zipfile.ZipFile(original) as a, zipfile.ZipFile(out) as b:
        assert a.namelist() == b.namelist()
        changed = [n for n in a.namelist() if a.read(n) != b.read(n)]
        assert changed == [f"{di}/WHEEL", f"{di}/RECORD"]
        assert [(i.date_time, i.external_attr) for i in a.infolist()] == [(i.date_time, i.external_attr) for i in b.infolist()]
        old_wheel, new_wheel = a.read(f"{di}/WHEEL"), b.read(f"{di}/WHEEL")
        assert new_wheel == old_wheel.replace(b"Tag: cp313-cp313-ios_13_0_arm64_iphoneos\n",
                                              b"Tag: cp313-cp313-ios_13_0_arm64_iphoneos\nBuild: 1000\n")
        old_rows, new_rows = a.read(f"{di}/RECORD").decode().splitlines(), b.read(f"{di}/RECORD").decode().splitlines()
        diff = [(o, n) for o, n in zip(old_rows, new_rows) if o != n]
        assert len(old_rows) == len(new_rows) and diff == [(_record_line(f"{di}/WHEEL", old_wheel),
                                                            _record_line(f"{di}/WHEEL", new_wheel))]
    ww = cmw.read_wheel(out)
    assert ww.problems == [] and ww.wheel_build == "1000" and ww.build_text == "1000"
    assert cmw.check_wheel_record(ww) == []
    assert wh.compare_retag(original, out, 1000) == []
    # deterministic: the same input gives the same bytes
    again = tmp_path / "again" / out.name
    wh.retag_wheel(original, again, 1000)
    assert again.read_bytes() == out.read_bytes()
    # an existing Build line is replaced, not duplicated
    tagged = make_official_pillow(tmp_path / "tagged", "iphonesimulator.arm64", wheel_build="1")
    out2 = tmp_path / "out" / "pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphonesimulator.whl"
    wh.retag_wheel(tagged, out2, 1000)
    with zipfile.ZipFile(out2) as zf:
        assert zf.read(f"{di}/WHEEL").count(b"Build:") == 1 and b"Build: 1000\n" in zf.read(f"{di}/WHEEL")
    assert cmw.check_wheel_record(cmw.read_wheel(out2)) == []


def test_compare_retag_catches_any_other_change(tmp_path):
    original = make_official_pillow(tmp_path / "official", "iphoneos.arm64")
    out = tmp_path / "pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl"
    wh.retag_wheel(original, out, 1000)
    so = "PIL/_avif.cpython-313-iphoneos.so"
    tampered = tmp_path / "t" / out.name
    tampered.parent.mkdir()
    with zipfile.ZipFile(out) as src, zipfile.ZipFile(tampered, "w") as dst:
        for info in src.infolist():
            dst.writestr(info, src.read(info) + (b"\0" if info.filename == so else b""))
    assert wh.compare_retag(original, tampered, 1000) == [f"{out.name}: {so} differs from {original.name}"]
    assert any("WHEEL differs" in e and "beyond the build tag" in e for e in wh.compare_retag(original, out, 1001))
    extra = tmp_path / "e" / out.name
    extra.parent.mkdir()
    shutil.copy2(out, extra)
    with zipfile.ZipFile(extra, "a") as zf:
        zf.writestr("PIL/_evil.so", b"payload")
    assert "names or order differ" in wh.compare_retag(original, extra, 1000)[0]


def test_retag_command_fetches_checks_the_hash_and_records_provenance(proj, tmp_path, monkeypatch):
    officials = official_set(tmp_path / "pypi")
    manifest = use_retag_manifest(proj, officials)
    asked = serve_official(monkeypatch, tmp_path / "pypi")
    base = ["--manifest", str(manifest), "--pyproject", str(proj["root"] / "pyproject.toml")]
    cache, downloads = tmp_path / "cache", tmp_path / "official"
    assert wh.main(base + ["retag", "--platform", "android", "--downloads", str(downloads), "--cache", str(cache)]) == 0
    assert asked == [] and not cache.exists()                       # nothing to retag on Android
    assert wh.main(base + ["retag", "--platform", "ios", "--downloads", str(downloads), "--cache", str(cache)]) == 0
    assert asked == [retag_url(t) for t in IOS]
    names = sorted(p.name for p in (cache / "pillow").glob("*.whl"))
    assert names == sorted(f"pillow-13.0.0-1000-cp313-cp313-{LABEL[t]}.whl" for t in IOS)
    info = json.loads((cache / "pillow" / "build-info.json").read_text(encoding="utf-8"))
    row = info["retagged"]["wheels"]["pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl"]
    assert row["url"] == retag_url("iphoneos.arm64") and row["sha256"] == cmw.file_sha256(officials["iphoneos.arm64"])
    assert info["retagged"]["build_tag"] == 1000
    # assemble + provenance with the forge-built cryptography slices next to them
    full_wheelhouse(cache / "cryptography", targets_crypto=IOS, targets_pillow=[])
    out = tmp_path / "wheelhouse"
    assert wh.main(base + ["assemble", "--platform", "ios", "--cache", str(cache), "--out", str(out)]) == 0
    assert wh.main(base + ["provenance", "--platform", "ios", "--wheelhouse", str(out), "--cache", str(cache),
                           "--built", "cryptography"]) == 0
    prov = {e["file"]: e for e in json.loads((out / "provenance.json").read_text(encoding="utf-8"))["wheels"]}
    pil = prov["pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl"]
    assert pil["origin"].startswith("PyPI pillow-13.0.0-cp313-cp313-ios_13_0_arm64_iphoneos.whl (sha256 ")
    assert pil["retagged_in_this_run"] and not pil["built_in_this_run"] and pil["build"]["retagged"]
    crypto = prov["cryptography-50.0.2-1000-cp313-cp313-ios_13_0_arm64_iphoneos.whl"]
    assert crypto["origin"] == "mobile-forge build" and crypto["built_in_this_run"]
    sums = (out / "SHA256SUMS").read_text(encoding="utf-8")
    assert all(f"{cmw.file_sha256(out / n)}  {n}" in sums for n in names)
    assert verify(proj, out, "ios") == 0


def test_retag_refuses_an_official_wheel_with_the_wrong_hash(proj, tmp_path, monkeypatch, capsys):
    officials = official_set(tmp_path / "pypi")
    shas = {t: cmw.file_sha256(p) for t, p in officials.items()}
    shas["iphonesimulator.arm64"] = "0" * 64                           # not what PyPI serves
    (proj["root"] / "wheelhouse.toml").write_text(manifest_with_retag(shas), encoding="utf-8")
    serve_official(monkeypatch, tmp_path / "pypi")
    cache, downloads = tmp_path / "cache", tmp_path / "official"
    argv = ["--manifest", str(proj["root"] / "wheelhouse.toml"), "retag", "--platform", "ios",
            "--downloads", str(downloads), "--cache", str(cache)]
    assert wh.main(argv) == 1
    assert "does not match the pinned " + "0" * 64 in capsys.readouterr().err
    assert not (downloads / "pillow-13.0.0-cp313-cp313-ios_13_0_arm64_iphonesimulator.whl").exists()
    assert not (cache / "pillow" / "pillow-13.0.0-1000-cp313-cp313-ios_13_0_arm64_iphonesimulator.whl").exists()


def test_ios_pillow_is_promised_in_plan_and_strict_checks(proj, tmp_path):
    proj["index"].add("flet", "pillow", *FLET_PILLOW_IOS)                # pypi.flet.dev's reduced build 1
    officials = official_set(tmp_path / "pypi")
    use_retag_manifest(proj, officials)
    rc, data = run_main(proj, "--wheelhouse-plan", platform="ios")
    assert rc == 0, errors_text(data)
    for t in IOS:
        c = data["targets"][cmw.TARGETS[t].key]["pillow"]
        assert (c["file"], c["source"]) == (f"pillow-13.0.0-1000-cp313-cp313-{LABEL[t]}.whl", "planned")
    whdir = full_wheelhouse(tmp_path / "wh", targets_crypto=IOS, targets_pillow=[])
    for t, p in officials.items():
        wh.retag_wheel(p, whdir / f"pillow-13.0.0-1000-cp313-cp313-{LABEL[t]}.whl", 1000)
    rc, data = run_main(proj, "--wheelhouse", str(whdir), platform="ios")
    assert rc == 0, errors_text(data)
    assert {row["name"] for row in data["wheelhouse"]} == {"cryptography", "pillow"}
    assert all(data["targets"][cmw.TARGETS[t].key]["pillow"]["source"] == "wheelhouse" for t in IOS)
    # without the wheelhouse pip takes pypi.flet.dev's build 1 (what the last iOS build shipped)
    rc, data = run_main(proj, platform="ios")
    assert data["targets"]["ios-device"]["pillow"]["file"] == FLET_PILLOW_IOS[0]
    # a missing retagged slice fails the strict check
    missing = whdir / "pillow-13.0.0-1000-cp313-cp313-ios_13_0_x86_64_iphonesimulator.whl"
    keep = missing.read_bytes()
    missing.unlink()
    rc, data = run_main(proj, "--wheelhouse", str(whdir), platform="ios")
    assert rc == 1 and f"missing {missing.name} (pillow 13.0.0 for iphonesimulator.x86_64)" in errors_text(data)
    assert "[ios-sim-x86_64] pillow-13.0.0-1-cp313-cp313-ios_13_0_x86_64_iphonesimulator.whl (flet) outranks or " \
           "ties wheelhouse" in errors_text(data)
    missing.write_bytes(keep)
    # an index file that ties (1000) or outranks (1001) it fails too
    for build in ("1000", "1001"):
        proj["index"].flet["pillow"] = FLET_PILLOW_IOS + [f"pillow-13.0.0-{build}-cp313-cp313-ios_13_0_arm64_iphoneos.whl"]
        rc, data = run_main(proj, "--wheelhouse", str(whdir), platform="ios")
        assert rc == 1 and (f"[ios-device] pillow-13.0.0-{build}-cp313-cp313-ios_13_0_arm64_iphoneos.whl (flet) "
                            f"outranks or ties wheelhouse") in errors_text(data)


def test_verify_installed_proves_ios_pillow_came_from_the_wheelhouse(proj, tmp_path, capsys):
    use_retag_manifest(proj)
    root = proj["root"]
    sp = tmp_path / "site-packages"
    make_site_packages(sp, IOS)
    make_site_packages(sp, IOS, name="pillow", version="13.0.0")
    argv = ["--wheelhouse-manifest", str(root / "wheelhouse.toml"), "--verify-installed", str(sp), "--platform", "ios"]
    assert cmw.main(argv) == 0, capsys.readouterr().out
    assert "iphoneos.arm64: pillow 13.0.0 build 1000 cp313-cp313-ios_13_0_arm64_iphoneos (wheelhouse)" in \
        capsys.readouterr().out
    flet = tmp_path / "site-packages-flet"
    make_site_packages(flet, IOS)
    make_site_packages(flet, IOS, name="pillow", version="13.0.0", build="1")
    argv[3] = str(flet)
    assert cmw.main(argv) == 1
    assert "iphonesimulator.arm64: pillow 13.0.0 was installed from an index, not the wheelhouse (WHEEL Build 1" in \
        capsys.readouterr().out
    # PyPI's untagged official wheel straight from the index is not the wheelhouse copy either
    plain = tmp_path / "site-packages-pypi"
    make_site_packages(plain, IOS)
    make_site_packages(plain, IOS, name="pillow", version="13.0.0", build=None)
    argv[3] = str(plain)
    assert cmw.main(argv) == 1 and "WHEEL Build (none)" in capsys.readouterr().out


def test_verify_native_proves_the_retagged_wheels(proj, tmp_path, capsys):
    officials = official_set(tmp_path / "official")
    use_retag_manifest(proj, officials)
    whdir = tmp_path / "wh"
    so = "cryptography/hazmat/bindings/_rust.abi3.so"
    for target, data in FORGE_RUST_SLICES.items():
        make_wheel(whdir, "cryptography", "50.0.2", f"cp313-cp313-{LABEL[target]}", requires=CRYPTO_REQS,
                   files={so: data})
    for t, p in officials.items():
        wh.retag_wheel(p, whdir / f"pillow-13.0.0-1000-cp313-cp313-{LABEL[t]}.whl", 1000)
    argv = ["--manifest", str(proj["root"] / "wheelhouse.toml"), "verify-native", "--platform", "ios"]
    assert wh.main(argv + ["--official", str(tmp_path / "official"), str(whdir)]) == 0, capsys.readouterr().out
    out = capsys.readouterr().out
    assert "every member identical except WHEEL Build and RECORD" in out and "PIL/_avif.cpython-313-iphoneos.so" in out
    # without the originals nothing proves where the retagged wheels came from
    assert wh.main(argv + [str(whdir)]) == 1
    assert "pass --official DIR" in capsys.readouterr().out
    # an original that is not the manifest's file
    other = tmp_path / "other"
    shutil.copytree(tmp_path / "official", other)
    victim = other / "pillow-13.0.0-cp313-cp313-ios_13_0_arm64_iphoneos.whl"
    victim.write_bytes(victim.read_bytes() + b"\0")
    assert wh.main(argv + ["--official", str(other), str(whdir)]) == 1
    assert "is not the manifest's" in capsys.readouterr().out
    # a reduced Pillow (pypi.flet.dev's: no _avif, no _imagingcms) fails even when retagged faithfully
    reduced = official_set(tmp_path / "reduced", modules=wh.PILLOW_MODULES)
    use_retag_manifest(proj, reduced)
    for t, p in reduced.items():
        wh.retag_wheel(p, whdir / f"pillow-13.0.0-1000-cp313-cp313-{LABEL[t]}.whl", 1000)
    assert wh.main(argv + ["--official", str(tmp_path / "reduced"), str(whdir)]) == 1
    out = capsys.readouterr().out
    assert "no PIL/_avif*.so" in out and "no PIL/_imagingcms*.so" in out


def test_selftest_requires_avif_and_littlecms2_on_ios():
    def report(modules):
        r = selftest_report(platform="ios")
        if modules is not None:
            r["checks"][1]["detail"]["modules"] = modules
        return r

    assert wh.check_selftest_report(report({"avif": True, "littlecms2": True}), "ios", "50.0.2", "3.5.9", "13.0.0") == []
    errs = wh.check_selftest_report(report({"avif": False, "littlecms2": True}), "ios", "50.0.2", "3.5.9", "13.0.0")
    assert len(errs) == 1 and "Pillow on iOS lacks ['avif']" in errs[0]
    assert "['avif', 'littlecms2']" in wh.check_selftest_report(report(None), "ios", "50.0.2", "3.5.9", "13.0.0")[0]
    # Android's self-built Pillow has neither, and that is fine there
    assert wh.check_selftest_report(selftest_report(), "android", "50.0.2", "3.5.9", "13.0.0") == []


def test_real_manifest_retags_pypi_official_ios_pillow():
    manifest = cmw.load_wheelhouse_manifest(cmw.DEFAULT_WHEELHOUSE_MANIFEST)
    pillow = manifest.wheel("pillow")
    assert set(pillow.targets) == set(ANDROID + IOS) and set(pillow.built_targets) == set(ANDROID)
    assert {t for t, _u, _s in pillow.retag} == set(IOS)
    assert pillow.requires_for("iphoneos.arm64") == ()
    for t in IOS:
        url, sha = pillow.retag_source(t)
        assert url.endswith("/" + pillow.official_filename(t)) and re.fullmatch(r"[0-9a-f]{64}", sha)
    assert all(w.retag == () for w in manifest.wheels if w.name != "pillow")
    android, ios = wh.Ctx(cmw.DEFAULT_WHEELHOUSE_MANIFEST, "android"), wh.Ctx(cmw.DEFAULT_WHEELHOUSE_MANIFEST, "ios")
    assert android.retagged() == [] and [w.name for w in android.wheels()] == ["cryptography", "pillow", "llama-cpp-python"] + VIDEO_WHEELS
    assert [w.name for w in ios.wheels()] == ["cryptography", "llama-cpp-python"] + VIDEO_WHEELS
    assert [(w.name, t) for w, t in ios.retagged()] == [("pillow", t) for t in IOS]
    assert android.targets() == ANDROID and ios.targets() == IOS


def test_workflow_expected_packages_match_the_manifest(capsys):
    repo = MOBILE.parents[1]
    workflow = repo / ".github" / "workflows" / "mobile-wheels.yml"
    if not workflow.is_file():
        pytest.skip("not a full repository checkout")
    text = workflow.read_text(encoding="utf-8").replace("\r\n", "\n")
    expected = dict(re.findall(r'(android|\*)\) expected="([^"]*)"; expected_retagged="[^"]*"', text))
    retagged = dict(re.findall(r'(android|\*)\) expected="[^"]*"; expected_retagged="([^"]*)"', text))
    assert set(expected) == set(retagged) == {"android", "*"}
    base = ["--manifest", str(cmw.DEFAULT_WHEELHOUSE_MANIFEST)]
    for plat, key in (("android", "android"), ("ios", "*")):
        assert wh.main(base + ["packages", "--platform", plat]) == 0
        assert capsys.readouterr().out.strip() == expected[key]
        assert wh.main(base + ["packages", "--platform", plat, "--retagged"]) == 0
        assert capsys.readouterr().out.strip() == retagged[key]
    # the retag step runs only for a platform that retags, after the forge build and before assemble, and
    # verify-native gets the originals; the Pillow cache stays Android-only (no iOS Pillow is built)
    steps = text.split("\n      - name: ")
    names = [s.split("\n", 1)[0] for s in steps]
    retag = names.index("Fetch and retag PyPI's official wheels (iOS Pillow)")
    assert names.index("Build wheels (mobile-forge)") < retag < names.index("Assemble the wheelhouse")
    assert "if: steps.pins.outputs.retagged != ''" in steps[retag] and "--downloads \"$RUNNER_TEMP/official\"" in steps[retag]
    assert "--official \"$RUNNER_TEMP/official\"" in steps[names.index("Verify the wheelhouse (native binaries)")]
    assert "inputs.platform == 'android'" in steps[names.index("Restore cached Pillow wheels")]
    assert 'if [ "$PLATFORM" = android ] && [ "$HIT_PILLOW" != true ]' in steps[names.index("Packages to build")]


# --------------------------------------------------------------------------- index wheels held at an older build
# pypi.flet.dev's flet-libxslt 1.1.45 build 12 requires flet-libxml2==2.15.4 while its lxml 6.1.1 wheels still
# require 2.15.3. index_holds.toml holds build 11: index_holds.py retags it with build_tag 1000 into the wheelhouse.
_ih_spec = importlib.util.spec_from_file_location("mobile_ci_index_holds", MOBILE / "ci" / "wheels" / "index_holds.py")
ih = importlib.util.module_from_spec(_ih_spec)
_ih_spec.loader.exec_module(ih)

XSLT_HOLD = """
schema = 1

[[hold]]
name = "flet-libxslt"
version = "1.1.45"
index_build = 11
tag = "py3-none"
requires_dist = ["flet-libxml2==2.15.3"]

[hold.files]
"""
ALL_TARGETS = ANDROID + IOS


def xslt_name(target: str, build: str = "1000") -> str:
    return f"flet_libxslt-1.1.45-{build}-py3-none-{LABEL[target]}.whl"


def use_xslt_hold(proj, tmp_path, shas: dict | None = None) -> dict:
    """lxml 6.1.1 pinned; the index has flet-libxslt 1.1.45 build 11 (libxml2 2.15.3) and build 12 (2.15.4),
    and index_holds.toml holds build 11. Returns {target: the index's build 11 wheel}."""
    index, originals = proj["index"], {}
    for t in ALL_TARGETS:
        lxml = make_wheel(tmp_path / "flet", "lxml", "6.1.1", f"cp313-cp313-{LABEL[t]}", build="1",
                          requires=["flet-libxslt (==1.1.45)", "flet-libxml2 (==2.15.3)"])
        index.add("flet", "lxml", lxml.name)
        index.blobs[f"{cmw.FLET_INDEX}/files/{lxml.name}"] = lxml.read_bytes()
        for build, xml2 in (("11", "2.15.3"), ("12", "2.15.4")):
            w = make_wheel(tmp_path / "flet", "flet-libxslt", "1.1.45", f"py3-none-{LABEL[t]}", build=build,
                           requires=[f"flet-libxml2 (=={xml2})"], files={"opt/lib/libxslt.a": b"!<arch>\n" + build.encode()})
            index.add("flet", "flet-libxslt", w.name)
            index.blobs[f"{cmw.FLET_INDEX}/files/{w.name}"] = w.read_bytes()
            if build == "11":
                originals[t] = w
        index.add("flet", "flet-libxml2", f"flet_libxml2-2.15.3-11-py3-none-{LABEL[t]}.whl",
                  f"flet_libxml2-2.15.4-1-py3-none-{LABEL[t]}.whl")
    index.meta[("flet-libxml2", "2.15.3")] = index.meta[("flet-libxml2", "2.15.4")] = []
    index.add("pypi", "lxml", "lxml-6.1.1.tar.gz", requires=[], version="6.1.1")
    root = proj["root"]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    (root / "pyproject.toml").write_text(text.replace('"app-pure==1.0",', '"app-pure==1.0",\n  "lxml==6.1.1",'),
                                         encoding="utf-8")
    rows = "".join(f'"{t}" = {{ sha256 = "{(shas or {}).get(t) or cmw.file_sha256(originals[t])}" }}\n'
                   for t in ALL_TARGETS)
    (root / "index_holds.toml").write_text(XSLT_HOLD + rows, encoding="utf-8")
    return originals


def serve_index_files(monkeypatch, source: Path) -> list:
    """index_holds.py downloads pypi.flet.dev files from ``source`` (still sha256-checked)."""
    real, asked = ih.wheels.download_verified, []

    def fake(url, dest, sha256, attempts=4):
        asked.append(url)
        return real((source / url.rsplit("/", 1)[1]).resolve().as_uri(), dest, sha256, attempts=1)

    monkeypatch.setattr(ih.wheels, "download_verified", fake)
    return asked


def hold_argv(proj, command: str, platform: str, wheelhouse: Path, downloads: Path) -> list:
    return ["--manifest", str(proj["root"] / "wheelhouse.toml"), command, "--platform", platform,
            "--wheelhouse", str(wheelhouse), "--downloads", str(downloads)]


def test_index_holds_are_validated(tmp_path):
    manifest = tmp_path / "wheelhouse.toml"
    manifest.write_text(MANIFEST, encoding="utf-8")
    assert cmw.load_wheelhouse_manifest(manifest).held == []          # no index_holds.toml next to it
    good = XSLT_HOLD + "".join(f'"{t}" = {{ sha256 = "{"9" * 64}" }}\n' for t in ALL_TARGETS)
    holds = tmp_path / "index_holds.toml"
    holds.write_text(good, encoding="utf-8")
    m = cmw.load_wheelhouse_manifest(manifest)
    (xslt,) = m.held
    assert (xslt.name, xslt.version, xslt.held_build, xslt.py_abi) == ("flet-libxslt", "1.1.45", "11", "py3-none")
    assert xslt.built_targets == () and xslt.targets == tuple(ALL_TARGETS)
    assert xslt.retag_source("x86_64") == ("", "9" * 64)
    assert xslt.official_filename("iphoneos.arm64") == "flet_libxslt-1.1.45-11-py3-none-ios_13_0_arm64_iphoneos.whl"
    assert xslt.filename("iphoneos.arm64", m.build_tag) == xslt_name("iphoneos.arm64")
    assert xslt.requires_for("arm64-v8a") == ("flet-libxml2==2.15.3",)
    # held wheels are known to the wheelhouse checks but are not wheels we build
    assert m.wheel("flet-libxslt") is None and m.known("flet-libxslt") is xslt and m.known("pillow") is m.wheel("pillow")
    assert [w.name for w in m.wheels] == ["cryptography", "pillow"]
    assert all(w.name != "flet-libxslt" for w, _t in m.promised())
    assert [t for _w, t in m.held_targets("ios")] == IOS
    assert m.expected("android") == m.promised("android") + m.held_targets("android")
    # the promised wheels keep their names
    assert m.wheel("pillow").filename("x86_64", 1000) == "pillow-13.0.0-1000-cp313-cp313-android_24_x86_64.whl"
    for change, message in [
        (("schema = 1", "schema = 2"), "unsupported schema"),
        (("index_build = 11", "index_build = 1000"), "below build_tag 1000"),
        (("index_build = 11", 'index_build = "11"'), "index_build must be the index's build number"),
        (('tag = "py3-none"', 'tag = "py2-none"'), "tag must be the wheel's interpreter and ABI tags"),
        (('name = "flet-libxslt"', 'name = "cryptography"'), "cryptography is a wheel wheelhouse.toml builds"),
        (('"x86_64" = {', '"mips" = {'), "files must be a table of target = { sha256 }"),
        (('sha256 = "' + "9" * 64, 'sha256 = "abc'), "64 lowercase hex digits"),
        (('tag = "py3-none"', 'tag = "py3-none"\nurl = "https://example.org/x.whl"'), "unknown keys ['url']"),
        (('["flet-libxml2==2.15.3"]', '["flet-libxml2==2.15.3; extra == \\"x\\""]'), "installs without extras"),
    ]:
        text = good.replace(*change, 1)
        assert text != good
        holds.write_text(text, encoding="utf-8")
        with pytest.raises(cmw.ManifestError, match=re.escape(message)):
            cmw.load_wheelhouse_manifest(manifest)
    holds.write_text(good + good.split("schema = 1", 1)[1], encoding="utf-8")
    with pytest.raises(cmw.ManifestError, match="flet-libxslt is listed twice"):
        cmw.load_wheelhouse_manifest(manifest)


def test_a_held_build_makes_the_pins_resolve_again(proj, tmp_path):
    use_xslt_hold(proj, tmp_path)
    holds = proj["root"] / "index_holds.toml"
    kept = holds.read_text(encoding="utf-8")
    holds.unlink()
    # without the hold pip takes build 12, whose libxml2 pin contradicts lxml's
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 1 and "flet-libxml2" in errors_text(data)
    holds.write_text(kept, encoding="utf-8")
    rc, data = run_main(proj, "--wheelhouse-plan")
    assert rc == 0, errors_text(data)
    for t in ALL_TARGETS:
        row = data["targets"][cmw.TARGETS[t].key]
        assert (row["flet-libxslt"]["file"], row["flet-libxslt"]["source"]) == (xslt_name(t), "planned")
        assert row["flet-libxml2"]["version"] == "2.15.3" and row["lxml"]["version"] == "6.1.1"
    assert {(r["name"], r["status"]) for r in data["wheelhouse"]} >= {("flet-libxslt", "ok"), ("cryptography", "ok")}


def test_a_hold_nothing_needs_is_an_error(proj, tmp_path):
    use_xslt_hold(proj, tmp_path)
    root = proj["root"]
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    (root / "pyproject.toml").write_text(text.replace('  "lxml==6.1.1",\n', ""), encoding="utf-8")
    rc, data = run_main(proj, "--wheelhouse-plan", platform="android")
    assert rc == 1
    assert ("[android-arm64] flet-libxslt: not in the dependency tree of android-arm64 (nothing needs the hold in "
            "index_holds.toml any more)") in errors_text(data)


def test_index_holds_add_fetches_retags_lists_and_records(proj, tmp_path, monkeypatch, capsys):
    originals = use_xslt_hold(proj, tmp_path)
    asked = serve_index_files(monkeypatch, tmp_path / "flet")
    whdir = full_wheelhouse(tmp_path / "wh", targets_crypto=ANDROID)
    write_sums(whdir)
    before = (whdir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    downloads = tmp_path / "held"
    # the strict checks expect the held wheels: the wheelhouse is incomplete until add has run
    assert verify(proj, whdir, "android") == 1
    assert f"missing {xslt_name('x86_64')} (flet-libxslt 1.1.45 for x86_64)" in capsys.readouterr().out
    assert ih.main(hold_argv(proj, "add", "android", whdir, downloads)) == 0
    assert asked == [f"{cmw.FLET_INDEX}/files/{xslt_name(t, '11')}" for t in ANDROID]
    for t in ANDROID:
        held = whdir / xslt_name(t)
        assert ih.wheels.compare_retag(originals[t], held, 1000) == []
        ww = cmw.read_wheel(held)
        assert ww.problems == [] and ww.wheel_build == "1000" and ww.requires_dist == ["flet-libxml2 (==2.15.3)"]
    sums = (whdir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert set(before) < set(sums) and len(sums) == len(before) + 2
    assert all(f"{cmw.file_sha256(whdir / xslt_name(t))}  {xslt_name(t)}" in sums for t in ANDROID)
    assert verify(proj, whdir, "android") == 0, capsys.readouterr().out
    # pip's view: the held build 1000 outranks the index's build 12, and libxml2 stays at 2.15.3
    rc, data = run_main(proj, "--wheelhouse", str(whdir), platform="android")
    assert rc == 0, errors_text(data)
    arm = data["targets"]["android-arm64"]
    assert (arm["flet-libxslt"]["file"], arm["flet-libxslt"]["source"]) == (xslt_name("arm64-v8a"), "wheelhouse")
    assert arm["flet-libxml2"]["version"] == "2.15.3"
    assert {row["name"] for row in data["wheelhouse"]} == {"cryptography", "pillow", "flet-libxslt"}
    # provenance: wheels.py does not know the held wheels; index_holds.py records their source
    base = ["--manifest", str(proj["root"] / "wheelhouse.toml"), "--pyproject", str(proj["root"] / "pyproject.toml")]
    assert wh.main(base + ["provenance", "--platform", "android", "--wheelhouse", str(whdir),
                           "--built", "cryptography pillow"]) == 0
    assert ih.main(hold_argv(proj, "provenance", "android", whdir, downloads)) == 0
    doc = json.loads((whdir / "provenance.json").read_text(encoding="utf-8"))
    prov = {e["file"]: e for e in doc["wheels"]}
    row = prov[xslt_name("arm64-v8a")]
    assert row["origin"].startswith(f"pypi.flet.dev {xslt_name('arm64-v8a', '11')} (sha256 ")
    assert "held at index build 11" in row["origin"] and row["package"] == "flet-libxslt"
    assert row["retagged_in_this_run"] and not row["built_in_this_run"]
    assert row["held"] == {"url": f"{cmw.FLET_INDEX}/files/{xslt_name('arm64-v8a', '11')}",
                           "file": xslt_name("arm64-v8a", "11"), "sha256": cmw.file_sha256(originals["arm64-v8a"]),
                           "index_build": 11, "build_tag": 1000}
    assert prov["cryptography-50.0.2-1000-cp313-cp313-android_24_arm64_v8a.whl"]["origin"] == "mobile-forge build"
    assert doc["index_holds"]["sha256"] == cmw.file_sha256(proj["root"] / "index_holds.toml")
    assert verify(proj, whdir, "android") == 0
    # a missing held wheel fails the strict check, and the index's build 12 then wins
    (whdir / xslt_name("x86_64")).unlink()
    rc, data = run_main(proj, "--wheelhouse", str(whdir), platform="android")
    assert rc == 1 and f"missing {xslt_name('x86_64')}" in errors_text(data)


def test_index_holds_add_refuses_a_wrong_hash_or_a_file_the_index_lost(proj, tmp_path, monkeypatch, capsys):
    use_xslt_hold(proj, tmp_path, shas={"x86_64": "0" * 64})
    serve_index_files(monkeypatch, tmp_path / "flet")
    whdir = full_wheelhouse(tmp_path / "wh", targets_crypto=ANDROID)
    write_sums(whdir)
    sums = (whdir / "SHA256SUMS").read_text(encoding="utf-8")
    assert ih.main(hold_argv(proj, "add", "android", whdir, tmp_path / "held")) == 1
    assert "does not match the pinned " + "0" * 64 in capsys.readouterr().err
    assert not (whdir / xslt_name("x86_64")).exists()
    assert (whdir / "SHA256SUMS").read_text(encoding="utf-8") == sums       # listed only when every wheel was added
    assert verify(proj, whdir, "android") == 1
    capsys.readouterr()
    # the index no longer has build 11
    proj["index"].flet["flet-libxslt"] = [n for n in proj["index"].flet["flet-libxslt"] if "-11-" not in n]
    assert ih.main(hold_argv(proj, "add", "ios", whdir, tmp_path / "held")) == 1
    assert f"expected one {xslt_name('iphoneos.arm64', '11')}, found 0" in capsys.readouterr().err
    # nothing held for a platform: nothing to do
    (proj["root"] / "index_holds.toml").write_text("schema = 1\n", encoding="utf-8")
    assert ih.main(hold_argv(proj, "add", "android", whdir, tmp_path / "held")) == 0
    assert ih.main(hold_argv(proj, "provenance", "android", whdir, tmp_path / "held")) == 0


def test_verify_installed_checks_the_held_wheel(proj, tmp_path, capsys):
    use_xslt_hold(proj, tmp_path)
    manifest = cmw.load_wheelhouse_manifest(proj["root"] / "wheelhouse.toml")

    def site_packages(name: str, build: str) -> Path:
        sp = tmp_path / name
        make_site_packages(sp, ANDROID)
        make_site_packages(sp, ANDROID, name="pillow", version="13.0.0")
        for t in ANDROID:
            di = sp / t / "flet_libxslt-1.1.45.dist-info"
            di.mkdir(parents=True)
            (di / "WHEEL").write_text(f"Wheel-Version: 1.0\nBuild: {build}\nTag: py3-none-{LABEL[t]}\n", encoding="utf-8")
        return sp

    errors, notes = cmw.verify_installed(site_packages("held", "1000"), manifest, "android")
    assert errors == []
    assert "x86_64: flet-libxslt 1.1.45 build 1000 py3-none-android_24_x86_64 (wheelhouse)" in notes
    errors, _ = cmw.verify_installed(site_packages("index", "12"), manifest, "android")
    assert errors == [f"{t}: flet-libxslt 1.1.45 was installed from an index, not the wheelhouse (WHEEL Build 12, "
                      f"Tag py3-none-{LABEL[t]}; expected Build 1000, Tag py3-none-{LABEL[t]})" for t in ANDROID]


def test_real_index_holds_and_the_workflow_steps():
    manifest = cmw.load_wheelhouse_manifest(MOBILE / "ci" / "wheels" / "wheelhouse.toml")
    project = cmw.load_project(MOBILE / "pyproject.toml")
    built = set(project.android_archs) | set(project.ios_archs)
    for w in manifest.held:
        assert manifest.wheel(w.name) is None and set(w.targets) == built, w.name
    if manifest.known("flet-libxslt") is not None:
        # held because lxml 6.1.1's index wheels need flet-libxml2 2.15.3; drop the hold with the lxml bump
        assert any(r.key == "lxml" and str(r.spec) == "==6.1.1" for r in project.common), \
            "lxml moved on: drop the flet-libxslt hold from ci/wheels/index_holds.toml"
    workflow = (MOBILE.parents[1] / ".github" / "workflows" / "mobile-wheels.yml").read_text(encoding="utf-8")
    assemble, add = workflow.index("wheels.py assemble "), workflow.index("index_holds.py add ")
    verify_at, prov = workflow.index("--verify-wheelhouse "), workflow.index("wheels.py provenance ")
    assert assemble < add < verify_at < prov < workflow.index("index_holds.py provenance ")
    # a hold must not change the cache keys of the wheels we compile
    assert all("index_holds" not in line for line in workflow.splitlines() if line.strip().startswith("key:"))
