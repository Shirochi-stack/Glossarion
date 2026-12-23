"""Host tests for Flet Mini, the desktop builds of this app ("Glossarion Mobile for Windows / macOS / Linux").

* the updater: each desktop platform picks only its own ``X_Glossarion_Flet_Mini_*`` file (the phones and the
  PySide updater never do), and ``DesktopInstaller.prepare`` stages it beside the app and writes the hand-off;
* the dependency sets: every desktop platform gets [project] + psutil, RapidOCR and the engine at the same pins as
  the phones, the WebView2 extension only on Windows, no Qualcomm NPU file anywhere;
* ``.github/workflows/build-flet-mini.yml`` and its composite actions: jobs, runners, build commands, artifact and
  release names, the release upload only on tags (never a new release); mobile-wheels.yml's desktop job;
* that it triggers and publishes like ``build-mobile.yml``: v* tags, the same dispatch inputs (rebuild,
  targets, require_python_ci), workflow_call, and the same shared Python CI gate and release step;
* ``ci/flet_mini.py`` (locate, smoke scan, package) and ``ci/wheels/desktop_wheels.py`` (wheel and bundle checks);
* the WebView choice per platform, the native extension's desktop platforms and the window defaults.

No network, no Flutter. Run from src/mobile:
    python -m pytest -p no:cacheprovider tests_host/test_flet_mini.py
"""

from __future__ import annotations

import fnmatch
import importlib.util
import io
import os
import re
import sys
import tarfile
import tomllib
import types
import zipfile
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
REPO = MOBILE_DIR.parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
for path in (APP_DIR, MOBILE_DIR / "ci", MOBILE_DIR / "ci" / "wheels",
             MOBILE_DIR / "extensions" / "flet_glossarion_webview_windows" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

import desktop_wheels  # noqa: E402
import flet_mini  # noqa: E402
from glossarion_mobile import desktop_window  # noqa: E402
from glossarion_mobile.services import updates as up  # noqa: E402

WORKFLOWS = REPO / ".github" / "workflows"
ACTIONS = REPO / ".github" / "actions"
FLET_MINI_WF = WORKFLOWS / "build-flet-mini.yml"
BUILD_MOBILE_WF = WORKFLOWS / "build-mobile.yml"
RELEASE_ACTION = ACTIONS / "update-tag-release" / "action.yml"
PYTHON_CI_ACTION = ACTIONS / "require-python-ci" / "action.yml"
PYPROJECT = MOBILE_DIR / "pyproject.toml"
GH = "https://github.com/Shirochi-stack/Glossarion/releases/download/v9.16.0/"
DESKTOP = ("windows", "macos", "linux")


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


needs_requests = pytest.mark.skipif(not (_has("requests") and _has("packaging")), reason="requests/packaging missing")


def _yaml(path: Path) -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _asset(name: str, size: int = 90 * 1024 * 1024) -> dict:
    return {"name": name, "size": size, "browser_download_url": GH + name}


RELEASE_FILES = [
    "Glossarion_v9.16.0.exe", "L_Glossarion_TurboLite_v9.16.0.exe", "Glossarion_v9.16.0_MAC.dmg",
    "Z_Glossarion_v9.16.0_Linux.zip", "Glossarion_v9.16.0_android_arm64-v8a.apk",
    "Glossarion_v9.16.0_iOS_unsigned.ipa",
    "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip", "X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg",
    "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip",
]


# ---------------------------------------------------------------------------------------------------------------
# updater: the asset each platform picks
# ---------------------------------------------------------------------------------------------------------------

@needs_requests  # the release's APK names go through update_core
@pytest.mark.parametrize("platform,arch,expected", [
    ("windows", "x64", "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip"),
    ("windows", "unknown", "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip"),
    ("macos", "arm64", "X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg"),
    ("linux", "x64", "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"),
    ("windows", "arm64", "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip"),  # x64 emulation on Windows on Arm
    ("macos", "x64", None),      # Apple silicon only
])
def test_each_desktop_platform_picks_only_its_flet_mini_file(platform, arch, expected):
    release = {"assets": [_asset(n) for n in RELEASE_FILES]}
    downloads = up.select_downloads(release, platform, arch)
    assert downloads.platform == platform
    assert (downloads.desktop.name if downloads.desktop else None) == expected
    assert downloads.available is (expected is not None)
    assert downloads.apk is None and not downloads.other_apks and downloads.ipa is None


@needs_requests
def test_phones_never_pick_a_flet_mini_file():
    release = {"assets": [_asset(n) for n in RELEASE_FILES]}
    android = up.select_downloads(release, "android", "arm64")
    assert android.apk.name.endswith("_android_arm64-v8a.apk") and android.desktop is None
    assert all("flet_mini" not in a.name.lower() for a in android.other_apks)
    ios = up.select_downloads(release, "ios", "arm64")
    assert ios.ipa.name.endswith("_iOS_unsigned.ipa") and ios.desktop is None


def test_flet_mini_names_and_hotfix_order():
    for name, target in (("X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip", ("windows", "x64")),
                         ("X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg", ("macos", "arm64")),
                         ("X_Glossarion_Flet_Mini_v9.16.0_MAC.zip", ("macos", "arm64")),
                         ("X_Glossarion_Flet_Mini_v9.16.0_hotfix2_Linux.zip", ("linux", "x64"))):
        assert up.classify_asset(name) == "flet_mini" and up.flet_mini_platform(name) == target
    for name in ("Glossarion_v9.16.0_MAC.dmg", "Z_Glossarion_v9.16.0_Linux.zip", "Glossarion_v9.16.0.exe",
                 "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.exe"):
        assert up.classify_asset(name) != "flet_mini"
    release = {"assets": [_asset("X_Glossarion_Flet_Mini_v9.16.0_MAC.zip"),
                          _asset("X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg"),
                          _asset("X_Glossarion_Flet_Mini_v9.16.0_hotfix1_MAC.zip")]}
    assert up.select_downloads(release, "macos", "arm64").desktop.name.endswith("_hotfix1_MAC.zip")
    release["assets"].pop()
    assert up.select_downloads(release, "macos", "arm64").desktop.name.endswith("_MAC.dmg")


def test_ci_asset_names_are_what_the_updater_picks():
    for platform in DESKTOP:
        name = flet_mini.asset_name(platform, "9.16.0")
        assert up.flet_mini_platform(name)[0] == platform, name
        assert name.startswith("X_Glossarion_Flet_Mini_v9.16.0_")
    assert flet_mini.ARTIFACT_NAMES == {"windows": "X_Glossarion-Flet-Mini-Windows",
                                        "macos": "X_Glossarion-Flet-Mini-MAC", "linux": "X_Glossarion-Flet-Mini-Linux"}
    with pytest.raises(flet_mini.CheckError):
        flet_mini.asset_name("android", "9.16.0")


def test_a_rebuild_names_the_files_like_a_mobile_hotfix():
    """rebuild N (the last two digits of the build number) -> ``_hotfixN`` right after the version, the owner's
    mobile hotfix convention; the updater reads N and ranks it above the release's own file."""
    assert flet_mini.rebuild_of(9160000) == 0 and flet_mini.rebuild_of("9160003") == 3
    assert flet_mini.rebuild_of("") == 0 and flet_mini.rebuild_of(None) == 0
    with pytest.raises(flet_mini.CheckError):
        flet_mini.rebuild_of("9.16")
    expected = {"windows": "X_Glossarion_Flet_Mini_v9.16.0_hotfix2_Windows_x64.zip",
                "macos": "X_Glossarion_Flet_Mini_v9.16.0_hotfix2_MAC.dmg",
                "linux": "X_Glossarion_Flet_Mini_v9.16.0_hotfix2_Linux.zip"}
    for platform in DESKTOP:
        name = flet_mini.asset_name(platform, "9.16.0", 2)
        assert name == expected[platform]
        assert up.flet_mini_platform(name)[0] == platform and up.hotfix_number(name) == 2
        assert flet_mini.asset_name(platform, "9.16.0", 0) == flet_mini.asset_name(platform, "9.16.0")
        assert up.hotfix_number(flet_mini.asset_name(platform, "9.16.0")) == 0
    with pytest.raises(flet_mini.CheckError):
        flet_mini.asset_name("linux", "9.16.0", 100)
    # the build action hands the build number to `package`
    package = next(s for s in _yaml(ACTIONS / "flet-mini-build" / "action.yml")["runs"]["steps"]
                   if s["name"] == "Package the release file")
    assert package["env"]["BUILD_NUMBER"] == "${{ inputs.build-number }}"
    assert '--build-number "$BUILD_NUMBER"' in package["run"]


@needs_requests
def test_pyside_updater_never_offers_flet_mini_files():
    import update_core

    mixin = update_core.UpdateCoreMixin
    for name in ("X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg", "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip",
                 "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"):
        assert not mixin._installable_asset_name(name), name
    assert mixin._installable_asset_name("Glossarion_v9.16.0_MAC.dmg")


@needs_requests
def test_mobile_checker_accepts_only_this_desktop_platform():
    host = types.SimpleNamespace(config={}, save_config=lambda show_message=False: None)
    checker = up._mobile_checker(host, "9.15.0", "x64", "linux")
    assert checker._compatible_update_asset({"name": "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"})
    assert not checker._compatible_update_asset({"name": "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip"})
    assert not checker._compatible_update_asset({"name": "Z_Glossarion_v9.16.0_Linux.zip"})
    android = up._mobile_checker(host, "9.15.0", "arm64", "android")
    assert not android._compatible_update_asset({"name": "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"})


def test_desktop_app_root():
    assert up.desktop_app_root("windows", r"C:\Apps\Glossarion\glossarion.exe") == os.path.dirname(
        os.path.abspath(r"C:\Apps\Glossarion\glossarion.exe"))
    mac = "/Applications/Glossarion.app/Contents/MacOS/Glossarion"
    assert up.desktop_app_root("macos", mac).replace("\\", "/").endswith("/Applications/Glossarion.app")
    assert up.desktop_app_root("linux", "/usr/bin/python3.12") is None  # flet run / host tests
    assert up.desktop_app_root("macos", "/opt/glossarion/bin/glossarion") is None  # no .app
    assert up.desktop_app_root("android", "/data/glossarion") is None


@needs_requests
def test_desktop_installer_stages_beside_the_app_and_writes_the_handoff(tmp_path, monkeypatch):
    app = tmp_path / "apps" / "Glossarion_Flet_Mini"
    app.mkdir(parents=True)
    (app / "glossarion").write_text("old", encoding="utf-8")
    folder = tmp_path / "cache" / "updates"
    folder.mkdir(parents=True)
    package = folder / "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"
    new = tmp_path / "new"
    new.mkdir()
    (new / "glossarion").write_text("new", encoding="utf-8")
    (new / "lib").mkdir()
    (new / "lib" / "libapp.so").write_bytes(b"\0")
    flet_mini.zip_dir(new, package, flet_mini.TOP_FOLDER)
    monkeypatch.setattr(up, "running_executable", lambda: str(app / "glossarion"))
    installer = up.DesktopInstaller(None, "linux", folder=str(folder), app_root=str(app))
    installer.path = str(package)
    command = installer.prepare()
    assert command[0] == "/bin/sh" and command[1].endswith("update_glossarion.sh")
    staged = tmp_path / "apps" / up.STAGING_DIR / "staged" / flet_mini.TOP_FOLDER
    assert (staged / "glossarion").read_text(encoding="utf-8") == "new"
    assert (staged / "lib" / "libapp.so").is_file()
    script = Path(command[1]).read_text(encoding="utf-8")
    assert f"pid={os.getpid()}" in script and "mv -f" in script
    assert str(staged) in script and str(app / "glossarion") in script
    assert str(tmp_path / "apps" / up.STAGING_DIR) in script and str(package) in script  # cleaned up after
    # a package without the running executable is refused before anything is written
    (folder / "update_glossarion.sh").unlink()
    flet_mini.zip_dir(tmp_path / "cache", package, "other")
    with pytest.raises(ValueError):
        installer.prepare()


# ---------------------------------------------------------------------------------------------------------------
# dependency sets
# ---------------------------------------------------------------------------------------------------------------

def _flet() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["flet"]


def test_every_desktop_platform_gets_the_same_extra_packages_as_the_phones():
    flet = _flet()
    android = set(flet["android"]["dependencies"])
    for platform in DESKTOP:
        deps = set(flet[platform]["dependencies"])
        assert {"psutil==7.2.2", "rapidocr-onnxruntime==1.2.3", "pyclipper==1.4.0", "shapely==2.1.2",
                "llama-cpp-python==0.3.37"} <= deps, platform
        # a computer reads videos with the ffmpeg program and transcribes with KoboldCpp
        assert android - {"psutil==7.2.2", "av==19.0.2", "flet-libffmpeg==8.1.3", "pywhispercpp==1.5.1"} <= deps, platform
        assert ("flet-glossarion-webview-windows==0.1.0" in deps) is (platform == "windows"), platform
        assert not any(re.search(r"hexagon|htp|npu|qnn", d, re.I) for d in deps), platform
    assert flet["macos"]["target_arch"] == ["arm64"]
    assert "flet-glossarion-webview-windows" in flet["dev_packages"]


def test_project_media_storage_and_permission_packages_reach_the_desktop():
    project = desktop_wheels.requirements("linux", PYPROJECT)
    for name in ("flet-permission-handler", "flet-secure-storage", "flet-audio", "flet-video",
                 "flet-glossarion-native", "flet-webview"):
        assert project[name], name


def test_engine_version_equals_the_desktop_pin():
    text = (APP_DIR / "glossarion_mobile" / "services" / "local_llm" / "engine.py").read_text(encoding="utf-8")
    version = re.search(r'^ENGINE_VERSION = "([^"]+)"', text, re.M).group(1)
    assert desktop_wheels.engine_entry()["version"] == version
    for platform in DESKTOP:
        assert desktop_wheels.requirements(platform, PYPROJECT)["llama-cpp-python"] == version


def test_desktop_cmake_args_never_build_the_npu_backend():
    for platform in DESKTOP:
        args = desktop_wheels.cmake_args(platform).split()
        assert "-DGGML_NATIVE=OFF" in args and "-DGGML_HEXAGON=OFF" in args and "-DLLAVA_BUILD=ON" in args
        assert ("-DGGML_METAL=ON" in args) is (platform == "macos")
        assert "-DGGML_VULKAN=OFF" in args and "-DGGML_BACKEND_DL=ON" not in args
    assert "-DGGML_AVX2=ON" in desktop_wheels.cmake_args("windows").split()


# ---------------------------------------------------------------------------------------------------------------
# desktop_wheels.py: the engine wheel and the finished bundle
# ---------------------------------------------------------------------------------------------------------------

def _engine_members(platform: str) -> dict:
    suffix = desktop_wheels.LIB_SUFFIX[platform]
    prefix = "" if platform == "windows" else "lib"
    files = {f"llama_cpp/lib/{prefix}{stem}{suffix}": b"\0" for stem in desktop_wheels.ENGINE_LIBS}
    files["llama_cpp/_ctypes_extensions.py"] = b"def register_gpu_backend(name):\n    pass\n"
    files["llama_cpp/__init__.py"] = b""
    return files


@pytest.mark.parametrize("platform,tag", [("windows", "win_amd64"), ("macos", "macosx_13_0_arm64"),
                                          ("linux", "linux_x86_64")])
def test_verify_wheelhouse(tmp_path, platform, tag):
    house = tmp_path / "house"
    house.mkdir()
    wheel = house / f"llama_cpp_python-0.3.37-cp313-cp313-{tag}.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in _engine_members(platform).items():
            archive.writestr(name, data)
    assert desktop_wheels.verify_wheelhouse(house, platform) == wheel
    desktop_wheels.write_sums(wheel, platform)
    assert (house / "SHA256SUMS").read_text(encoding="utf-8").endswith(f"  {wheel.name}\n")
    other = {"windows": "linux", "macos": "windows", "linux": "macos"}[platform]
    with pytest.raises(desktop_wheels.CheckError, match="platform tag"):
        desktop_wheels.verify_wheelhouse(house, other)
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("llama_cpp/lib/libggml-hexagon.so", b"\0")
    with pytest.raises(desktop_wheels.CheckError, match="NPU"):
        desktop_wheels.verify_wheelhouse(house, platform)


def test_verify_wheelhouse_wants_the_patch_and_one_wheel(tmp_path):
    house = tmp_path / "house"
    house.mkdir()
    wheel = house / "llama_cpp_python-0.3.37-cp313-cp313-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in _engine_members("linux").items():
            archive.writestr(name, b"" if name.endswith("_ctypes_extensions.py") else data)
    with pytest.raises(desktop_wheels.CheckError, match="patch"):
        desktop_wheels.verify_wheelhouse(house, "linux")
    (house / "numpy-2.4.6-cp313-cp313-linux_x86_64.whl").write_bytes(b"")
    with pytest.raises(desktop_wheels.CheckError, match="exactly one"):
        desktop_wheels.verify_wheelhouse(house, "linux")


def _site(tmp_path: Path, platform: str, *, skip: str = "", wrong: str = "", extra: tuple = ()) -> Path:
    site = tmp_path / "site-packages"
    if platform == "macos":
        site = site / "arm64"
    site.mkdir(parents=True)
    for name, pin in desktop_wheels.requirements(platform, PYPROJECT).items():
        if name == skip:
            continue
        version = "0.0.1" if name == wrong else (pin or "1.0")
        (site / f"{name.replace('-', '_')}-{version}.dist-info").mkdir()
    for name in extra:
        (site / f"{name.replace('-', '_')}-0.1.0.dist-info").mkdir()
    for name, data in _engine_members(platform).items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_bytes(data)
    return tmp_path / "site-packages"


@pytest.mark.parametrize("platform", DESKTOP)
def test_verify_bundle(tmp_path, platform):
    assert desktop_wheels.verify_bundle(_site(tmp_path / "ok", platform), platform, PYPROJECT) == []
    missing = desktop_wheels.verify_bundle(_site(tmp_path / "missing", platform, skip="flet-video"), platform,
                                           PYPROJECT)
    assert missing == ["flet-video is not installed"]
    wrong = desktop_wheels.verify_bundle(_site(tmp_path / "wrong", platform, wrong="pillow"), platform, PYPROJECT)
    assert wrong == ["pillow 0.0.1 installed, 13.0.0 pinned"]


def test_verify_bundle_reads_the_compiled_engine(tmp_path):
    """flet build compiles packages and deletes their .py sources: the patch marker is read from the .pyc."""
    import py_compile

    site = _site(tmp_path / "pyc", "linux")
    root = desktop_wheels.site_root(site) / "llama_cpp"
    source = root / "_ctypes_extensions.py"
    py_compile.compile(str(source), cfile=str(root / "_ctypes_extensions.pyc"), doraise=True)
    source.unlink()
    assert desktop_wheels.verify_bundle(site, "linux", PYPROJECT) == []
    source.write_text("def something_else():\n    pass\n", encoding="utf-8")
    py_compile.compile(str(source), cfile=str(root / "_ctypes_extensions.pyc"), doraise=True)
    source.unlink()
    assert desktop_wheels.verify_bundle(site, "linux", PYPROJECT) == ["llama_cpp is not Glossarion's patched build"]


def test_verify_bundle_refuses_the_windows_webview_elsewhere_and_npu_files(tmp_path):
    site = _site(tmp_path / "a", "linux", extra=("flet-glossarion-webview-windows",))
    assert desktop_wheels.verify_bundle(site, "linux", PYPROJECT) == ["flet-glossarion-webview-windows is Windows-only"]
    site = _site(tmp_path / "b", "linux")
    (site / "llama_cpp" / "lib" / "libggml-htp-v73.so").write_bytes(b"\0")
    assert any("NPU" in p for p in desktop_wheels.verify_bundle(site, "linux", PYPROJECT))


def test_extract_sdist_drops_the_top_folder_and_refuses_escapes(tmp_path):
    sdist = tmp_path / "llama_cpp_python-0.3.37.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        for name, data in (("llama_cpp_python-0.3.37/pyproject.toml", b"[project]\n"),
                           ("llama_cpp_python-0.3.37/llama_cpp/__init__.py", b"")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    out = desktop_wheels.extract_sdist(sdist, tmp_path / "src")
    assert (out / "pyproject.toml").is_file() and (out / "llama_cpp" / "__init__.py").is_file()
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as archive:
        info = tarfile.TarInfo("top/../../escape.txt")
        info.size = 1
        archive.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(tarfile.TarError):
        desktop_wheels.extract_sdist(bad, tmp_path / "bad")
    assert not (tmp_path / "escape.txt").exists()


# ---------------------------------------------------------------------------------------------------------------
# flet_mini.py: locate, smoke scan, package
# ---------------------------------------------------------------------------------------------------------------

def test_locate_the_built_app(tmp_path):
    win = tmp_path / "w"
    (win / "windows").mkdir(parents=True)
    (win / "windows" / "glossarion.exe").write_bytes(b"MZ")
    (win / "windows" / "data").mkdir()
    (win / "flutter" / "build").mkdir(parents=True)
    (win / "flutter" / "build" / "glossarion.exe").write_bytes(b"MZ")
    assert flet_mini.locate("windows", win) == win / "windows"
    lin = tmp_path / "l"
    (lin / "linux" / "lib").mkdir(parents=True)
    (lin / "linux" / "glossarion").write_bytes(b"\x7fELF")
    (lin / "linux" / "data" / "glossarion").mkdir(parents=True)
    (lin / "linux" / "data" / "glossarion" / "glossarion").write_bytes(b"")  # deeper: not the bundle's own
    assert flet_mini.locate("linux", lin) == lin / "linux"
    mac = tmp_path / "m"
    (mac / "macos" / "Glossarion.app" / "Contents" / "MacOS").mkdir(parents=True)
    (mac / "macos" / "Glossarion.app" / "Contents" / "MacOS" / "Glossarion").write_bytes(b"")
    app = flet_mini.locate("macos", mac)
    assert app == mac / "macos" / "Glossarion.app"
    assert flet_mini.executable("macos", app).name == "Glossarion"
    with pytest.raises(flet_mini.CheckError):
        flet_mini.locate("linux", tmp_path / "w")


PASS_LOG = ('GLOSSARION_READY\nINFO UI ready (expanded, windows)\nGLOSSARION_BACKEND_READY {"secs":4}\n'
            'GLOSSARION_SELFTEST PASS {"suite":"smoke","passed":15}\n')


def test_smoke_scan_wants_ui_backend_and_the_self_test():
    assert flet_mini.scan({"out": PASS_LOG}) == ([], [])
    # the stages may come from different sources (stdout, run.log)
    assert flet_mini.scan({"out": "UI ready", "run.log": PASS_LOG.split("\n", 2)[2]}) == ([], [])
    missing, failures = flet_mini.scan({"out": "boot\nINFO UI ready (expanded, windows)\n"})
    assert missing == ["GLOSSARION_BACKEND_READY", "self-test PASS"] and failures == []
    assert flet_mini.scan({"out": "starting"})[0] == ["UI ready", "GLOSSARION_BACKEND_READY", "self-test PASS"]
    # another suite's PASS is not the smoke suite's
    assert "self-test PASS" in flet_mini.scan({"out": PASS_LOG.replace('"suite":"smoke"', '"suite":"e2e"')})[0]


@pytest.mark.parametrize("text,marker", [
    ("Traceback (most recent call last):", "Traceback"),
    ("Fatal Python error: Segmentation fault", "Fatal Python error"),
    ('GLOSSARION_SELFTEST FAIL {"suite":"smoke","failed":1}', "GLOSSARION_SELFTEST FAIL"),
    ("GLOSSARION_BACKEND_FAIL ImportError", "GLOSSARION_BACKEND_FAIL"),
])
def test_smoke_failure_markers(text, marker):
    missing, failures = flet_mini.scan({"out": PASS_LOG, "crash.log": text})
    assert f"crash.log: {marker}" in failures
    if marker == "GLOSSARION_BACKEND_FAIL":  # never read as GLOSSARION_BACKEND_READY
        assert "GLOSSARION_BACKEND_READY" in flet_mini.scan({"out": "UI ready\n" + text})[0]
    with pytest.raises(flet_mini.CheckError, match="failure markers"):
        flet_mini.verdict(missing, failures, None, 60, Path("."))


def test_smoke_verdict_fails_an_app_that_exits_by_itself():
    flet_mini.verdict([], [], None, 60, Path("."))  # all stages, still running: ok
    with pytest.raises(flet_mini.CheckError, match="after the self-test passed"):
        flet_mini.verdict([], [], -11, 60, Path("."))  # died during the grace period (a segfault)
    with pytest.raises(flet_mini.CheckError, match="never reached self-test PASS"):
        flet_mini.verdict(["self-test PASS"], [], 1, 60, Path("."))
    with pytest.raises(flet_mini.CheckError, match="no GLOSSARION_BACKEND_READY"):
        flet_mini.verdict(["GLOSSARION_BACKEND_READY"], [], None, 60, Path("."))


def test_smoke_starts_the_strict_self_test_from_the_launch_environment():
    from glossarion_mobile import runtime_bootstrap as rb
    from glossarion_mobile.diagnostics import selftest

    assert flet_mini.SMOKE_ENV == {rb.CI_SELFTEST_ENV: "smoke", selftest.STRICT_ENV: "1"}
    assert "smoke" in selftest.SUITES and "llama_engine" in dict(selftest.SUITES["smoke"])


def test_selftest_strict_switch(monkeypatch):
    from glossarion_mobile.diagnostics import selftest

    monkeypatch.delenv(selftest.STRICT_ENV, raising=False)
    assert selftest.strict_from_env() is False
    monkeypatch.setenv(selftest.STRICT_ENV, "1")
    assert selftest.strict_from_env() is True
    monkeypatch.setenv(selftest.STRICT_ENV, "0")
    assert selftest.strict_from_env() is False


def test_recent_logs_only_the_apps_own(tmp_path):
    (tmp_path / "Glossarion" / "logs").mkdir(parents=True)
    (tmp_path / "Glossarion" / "logs" / "run.log").write_text("UI ready", encoding="utf-8")
    (tmp_path / "Other" / "logs").mkdir(parents=True)
    (tmp_path / "Other" / "logs" / "run.log").write_text("x", encoding="utf-8")
    assert flet_mini.recent_logs([tmp_path], 0) == [tmp_path / "Glossarion" / "logs" / "run.log"]
    assert flet_mini.log_dirs("linux", home=tmp_path, env={})[0] == tmp_path / ".local" / "share"
    assert flet_mini.log_dirs("windows", env={"APPDATA": "C:/a", "LOCALAPPDATA": "C:/b"}) == [Path("C:/a"),
                                                                                          Path("C:/b")]


@needs_requests
def test_package_zip_round_trips_through_the_updaters_extractor(tmp_path):
    import update_core

    app = tmp_path / "bundle"
    (app / "lib").mkdir(parents=True)
    (app / "glossarion").write_bytes(b"\x7fELF")
    (app / "lib" / "libapp.so").write_bytes(b"\0" * 10)
    if os.name != "nt":
        os.chmod(app / "glossarion", 0o755)
        os.symlink("libapp.so", app / "lib" / "libapp.so.1")
    out = flet_mini.package("linux", app, "9.16.0", tmp_path / "dist")
    assert out.name == "X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"
    with zipfile.ZipFile(out) as archive:
        assert {n.split("/", 1)[0] for n in archive.namelist()} == {flet_mini.TOP_FOLDER}
    dest = tmp_path / "unpacked"
    dest.mkdir()
    assert update_core.safe_extract_zip(str(out), str(dest)) == [flet_mini.TOP_FOLDER]
    assert (dest / flet_mini.TOP_FOLDER / "lib" / "libapp.so").read_bytes() == b"\0" * 10
    if os.name != "nt":
        assert os.stat(dest / flet_mini.TOP_FOLDER / "glossarion").st_mode & 0o111
        assert os.readlink(dest / flet_mini.TOP_FOLDER / "lib" / "libapp.so.1") == "libapp.so"


# ---------------------------------------------------------------------------------------------------------------
# workflow and composite actions
# ---------------------------------------------------------------------------------------------------------------

def _triggers(wf: dict) -> dict:
    triggers = wf.get("on", wf.get(True))
    return triggers


def _steps_text(steps: list) -> str:
    return "\n".join(str(s.get("run", "")) + str(s.get("uses", "")) + str(s.get("with", "")) for s in steps)


def test_workflow_jobs_and_triggers():
    wf = _yaml(FLET_MINI_WF)
    triggers = _triggers(wf)
    assert set(triggers) == {"push", "workflow_dispatch", "workflow_call"}
    assert triggers["push"] == {"tags": ["v*"]}
    assert set(wf["jobs"]) == {"prepare", "wheels-windows", "wheels-macos", "wheels-linux", "windows", "macos",
                               "linux", "update-release"}
    assert wf["permissions"] == {"contents": "read"}
    runners = {job: wf["jobs"][job]["runs-on"] for job in ("windows", "macos", "linux")}
    assert runners == {"windows": "windows-latest", "macos": "macos-26", "linux": "ubuntu-24.04"}
    for platform in DESKTOP:
        wheels = wf["jobs"][f"wheels-{platform}"]
        assert wheels["uses"] == "./.github/workflows/mobile-wheels.yml"
        assert wheels["with"]["platform"] == platform
        job = wf["jobs"][platform]
        assert job["needs"] == ["prepare", f"wheels-{platform}"]
        build = [s for s in job["steps"] if s.get("uses") == "./.github/actions/flet-mini-build"]
        assert len(build) == 1 and build[0]["with"]["platform"] == platform
        bundle = [s for s in job["steps"] if s.get("uses") == "./.github/actions/mobile-bundle"]
        assert bundle and bundle[0]["with"]["artifact"] == "flet-mini-prepared"
    linux_text = _steps_text(wf["jobs"]["linux"]["steps"])
    for package in ("clang", "cmake", "ninja-build", "pkg-config", "libgtk-3-dev", "libsecret-1-dev",
                    "libmpv-dev", "libgstreamer1.0-dev", "xvfb"):
        assert package in linux_text, package
    text = FLET_MINI_WF.read_text(encoding="utf-8")
    assert "Lite" not in text and "Glossarion Desktop" not in text


def test_prepare_shares_build_mobiles_steps():
    wf = _yaml(FLET_MINI_WF)
    mobile = _yaml(WORKFLOWS / "build-mobile.yml")
    uses = [s.get("uses") for s in wf["jobs"]["prepare"]["steps"]]
    assert "./.github/actions/mobile-version" in uses and "./.github/actions/mobile-prepare-bundle" in uses
    mobile_uses = [s.get("uses") for s in mobile["jobs"]["prepare"]["steps"]]
    assert "./.github/actions/mobile-version" in mobile_uses and "./.github/actions/mobile-prepare-bundle" in mobile_uses
    for job in ("android", "ios"):
        assert "./.github/actions/mobile-bundle" in [s.get("uses") for s in mobile["jobs"][job]["steps"]]
    upload = next(s for s in wf["jobs"]["prepare"]["steps"] if s.get("name") == "Upload prepared bundle")
    assert upload["with"]["name"] == "flet-mini-prepared"


SMOKE_STEP = "Smoke run (UI ready, backend ready, self-test smoke PASS, no Traceback)"


def test_build_action_commands_and_names():
    action = _yaml(ACTIONS / "flet-mini-build" / "action.yml")
    steps = action["runs"]["steps"]
    by_name = {s["name"]: s for s in steps}
    build = next(s for s in steps if str(s.get("uses", "")).startswith("flet-dev/flet-build-action@"))
    assert build["with"]["target"] == "${{ inputs.platform }}"
    assert build["with"]["working-directory"] == "src/mobile"
    wheelhouse = next(s for s in steps if s.get("uses") == "./.github/actions/mobile-wheelhouse")
    assert wheelhouse["with"]["platform"] == "${{ inputs.platform }}"
    text = _steps_text(steps)
    assert "desktop_wheels.py verify-bundle" in text
    assert "flet_mini.py smoke" in text and "linux_desktop_session.sh" in text  # xvfb-run inside that script
    assert "flet_mini.py package" in text
    order = [s["name"] for s in steps]
    assert order.index(build["name"]) < order.index("Check the bundle (every pinned package, engine libraries, no NPU files)") \
        < order.index(SMOKE_STEP) < order.index("Package the release file")
    upload = by_name["Upload the release file"]
    name = upload["with"]["name"]
    for artifact in flet_mini.ARTIFACT_NAMES.values():
        assert f"'{artifact}'" in name
    assert upload["with"]["if-no-files-found"] == "error"


def test_release_upload_only_on_tags_and_never_creates_a_release():
    wf = _yaml(FLET_MINI_WF)
    job = wf["jobs"]["update-release"]
    assert "startsWith(github.ref, 'refs/tags/')" in job["if"]
    assert job["permissions"] == {"contents": "write"}
    assert "release create" not in FLET_MINI_WF.read_text(encoding="utf-8")
    download = next(s for s in job["steps"] if "download-artifact" in str(s.get("uses", "")))
    assert download["with"]["pattern"] == "X_Glossarion-Flet-Mini-*"
    attach = next(s for s in job["steps"] if s.get("name") == "Attach them to the existing release")
    assert attach["uses"] == "./.github/actions/update-tag-release"
    assert attach["with"]["tag"] == "${{ github.ref_name }}"
    patterns = attach["with"]["files"].split()
    assert patterns == [flet_mini.ASSET_NAMES[p].format(version="*") for p in DESKTOP]
    for platform in DESKTOP:  # a hotfix-named file matches the same pattern
        assert fnmatch.fnmatch(flet_mini.asset_name(platform, "9.16.0", 1), patterns[DESKTOP.index(platform)])
    for job_id, other in wf["jobs"].items():
        if job_id != "update-release":
            assert "permissions" not in other or other["permissions"] == {"contents": "read"}, job_id


def test_mobile_wheels_builds_the_desktop_engine_in_its_own_job():
    wf = _yaml(WORKFLOWS / "mobile-wheels.yml")
    dispatch = _triggers(wf)["workflow_dispatch"]["inputs"]["platform"]
    assert dispatch["options"] == ["android", "ios", "windows", "macos", "linux"]
    assert "windows" in wf["jobs"]["build"]["if"] and "!contains" in wf["jobs"]["build"]["if"]
    desktop = wf["jobs"]["desktop"]
    assert "contains(" in desktop["if"] and "macos-26" in desktop["runs-on"] and "windows-latest" in desktop["runs-on"]
    text = _steps_text(desktop["steps"])
    assert "desktop_wheels.py sdist" in text and "mobile.patch" in text and "desktop_wheels.py verify" in text
    assert "pip wheel --no-deps" in text
    upload = next(s for s in desktop["steps"] if s.get("name") == "Upload the wheelhouse")
    assert upload["with"]["name"] == "mobile-wheelhouse-${{ inputs.platform }}"
    action = _yaml(ACTIONS / "mobile-wheelhouse" / "action.yml")
    check = next(s for s in action["runs"]["steps"] if s["name"] == "Check inputs")
    assert "android|ios|windows|macos|linux)" in check["run"]
    strict = next(s for s in action["runs"]["steps"] if s["name"].startswith("Check the wheelhouse against"))
    assert strict["if"] == "inputs.platform == 'android' || inputs.platform == 'ios'"


# ---------------------------------------------------------------------------------------------------------------
# WebView choice, native extension platforms, window defaults
# ---------------------------------------------------------------------------------------------------------------

def _page(platform: str, web: bool = False):
    return types.SimpleNamespace(platform=types.SimpleNamespace(value=platform), web=web)


@pytest.mark.skipif(not _has("flet"), reason="flet not installed")
def test_webview_class_per_platform(monkeypatch):
    import flet_webview
    from flet_glossarion_webview_windows import DISABLE_ENV, WindowsWebView
    from glossarion_mobile.ui.reader.reader_view import webview_class

    monkeypatch.delenv(DISABLE_ENV, raising=False)
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    for platform in ("android", "ios", "macos"):
        assert webview_class(_page(platform)) is flet_webview.WebView, platform
    assert webview_class(_page("linux")) is None
    assert webview_class(_page("windows")) is None  # flet run: the stock client has no WebView2 control
    assert webview_class(_page("android", web=True)) is None
    monkeypatch.setenv("FLET_PLATFORM", "windows")
    assert webview_class(_page("windows")) is WindowsWebView
    monkeypatch.setenv(DISABLE_ENV, "1")
    assert webview_class(_page("windows")) is None


def test_native_extension_builds_on_every_desktop_platform():
    pubspec = _yaml(MOBILE_DIR / "extensions" / "flet_glossarion_native" / "src" / "flutter"
                    / "flet_glossarion_native" / "pubspec.yaml")
    platforms = pubspec["flutter"]["plugin"]["platforms"]
    for platform in DESKTOP:
        # macOS adds its native notification plugin (UserNotifications); Windows / Linux post from Dart
        expected = {"dartPluginClass": "GlossarionNativeDesktop"}
        if platform == "macos":
            expected["pluginClass"] = "GlossarionNativeMacPlugin"
        assert platforms[platform] == expected, platform
    assert {"android", "ios"} <= set(platforms)
    dependencies = pubspec["dependencies"]
    assert {"flutter_local_notifications_windows", "flutter_local_notifications_linux"} <= set(dependencies)
    assert "flutter_local_notifications" not in dependencies  # Android desugaring (extension README)
    windows_pub = _yaml(MOBILE_DIR / "extensions" / "flet_glossarion_webview_windows" / "src" / "flutter"
                        / "flet_glossarion_webview_windows" / "pubspec.yaml")
    assert "webview_windows" in windows_pub["dependencies"]


def test_window_plan_defaults(tmp_path, monkeypatch):
    # the write throttle is module state: a test that ran before with the real clock would block the writes
    monkeypatch.setattr(desktop_window, "_LAST_WRITE", [0.0, None])
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    assert desktop_window.window_plan(_page("android")) is None
    assert desktop_window.window_plan(_page("windows", web=True)) is None
    assert desktop_window.window_plan(_page("windows")) == {"width": 412, "height": 860}  # flet run
    # no phone wording on the desktop: the built apps' window is just "Glossarion"
    monkeypatch.setenv("FLET_PLATFORM", "macos")
    for platform in ("windows", "macos", "linux", "android"):
        assert desktop_window.window_title(_page(platform)) == "Glossarion"
    monkeypatch.delenv("FLET_PLATFORM")
    monkeypatch.setenv("FLET_PLATFORM", "linux")
    assert desktop_window.is_desktop_build(_page("linux")) and not desktop_window.is_desktop_build(_page("windows"))
    plan = desktop_window.window_plan(_page("linux"), tmp_path)
    # first launch: 1280 x 800, centred (Linux: no work area to clamp to)
    assert plan == {"width": 1280, "height": 800, "min_width": 380, "min_height": 560, "resizable": True,
                    "visible": True, "center": True}
    clock = iter([100.0, 100.5, 102.0])
    assert desktop_window.remember(tmp_path, 1400, 900, clock=lambda: next(clock))
    assert not desktop_window.remember(tmp_path, 1500, 900, clock=lambda: next(clock))  # within a second
    assert desktop_window.remember(tmp_path, 1500, 950, clock=lambda: next(clock))
    assert desktop_window.window_plan(_page("linux"), tmp_path)["width"] == 1500
    assert not desktop_window.remember(tmp_path, 100, 100, force=True)  # below the minimum
    (tmp_path / desktop_window.STATE_FILE).write_text("{broken", encoding="utf-8")
    assert desktop_window.saved_size(tmp_path) is None


# ---------------------------------------------------------------------------------------------------------------
# review fixes: smoke environment, install confirmation, hotfixes, WebView2 profile and navigation, CI details
# ---------------------------------------------------------------------------------------------------------------

def test_linux_smoke_runs_with_a_session_bus_and_an_unlocked_keyring():
    action = _yaml(ACTIONS / "flet-mini-build" / "action.yml")
    smoke = next(s for s in action["runs"]["steps"] if s["name"] == SMOKE_STEP)
    assert "sh src/mobile/ci/linux_desktop_session.sh" in smoke["run"]  # shared with the update end-to-end step
    run = (MOBILE_DIR / "ci" / "linux_desktop_session.sh").read_text(encoding="utf-8")
    assert "dbus-run-session" in run and "gnome-keyring-daemon --unlock --components=secrets" in run
    assert run.index("exec dbus-run-session") < run.index("exec xvfb-run")
    assert int(action["inputs"]["smoke-seconds"]["default"]) >= 300
    linux_text = _steps_text(_yaml(FLET_MINI_WF)["jobs"]["linux"]["steps"])
    for package in ("dbus-x11", "gnome-keyring"):
        assert package in linux_text, package


def test_windows_job_allows_long_paths_before_the_checkout():
    steps = _yaml(FLET_MINI_WF)["jobs"]["windows"]["steps"]
    names = [s.get("name") for s in steps]
    long_paths = steps[names.index("Allow long paths")]
    assert "core.longpaths true" in long_paths["run"] and "LongPathsEnabled" in long_paths["run"]
    assert names.index("Allow long paths") < names.index("Checkout")


def _release_job_shape(job: dict) -> dict:
    """What an update-release job does, without the file names: when it runs, its token, its steps."""
    return {"runs-on": job["runs-on"], "permissions": job["permissions"],
            "tag-only": job["if"].replace(" ", "").startswith("${{always()&&startsWith(github.ref,'refs/tags/')"),
            "steps": [(s.get("name"), s.get("uses"), (s.get("with") or {}).get("tag"),
                       (s.get("with") or {}).get("path"), (s.get("with") or {}).get("sparse-checkout"))
                      for s in job["steps"]]}


def test_triggers_and_inputs_match_build_mobile():
    """Owner: Flet Mini must trigger the same way the mobile workflow does after a release (v* tag push), and
    dispatch / call with the equivalent inputs."""
    mini, mobile = _yaml(FLET_MINI_WF), _yaml(BUILD_MOBILE_WF)
    t_mini, t_mobile = _triggers(mini), _triggers(mobile)
    assert set(t_mini) == set(t_mobile) == {"push", "workflow_dispatch", "workflow_call"}
    assert t_mini["push"] == t_mobile["push"] == {"tags": ["v*"]}
    d_mini, d_mobile = t_mini["workflow_dispatch"]["inputs"], t_mobile["workflow_dispatch"]["inputs"]
    for name in ("rebuild", "require_python_ci"):  # the same input, word for word apart from the description
        strip = lambda spec: {k: v for k, v in spec.items() if k != "description"}  # noqa: E731
        assert strip(d_mini[name]) == strip(d_mobile[name]), name
    assert d_mini["rebuild"]["default"] == "0" and d_mini["rebuild"]["type"] == "string"
    assert "0-99" in d_mini["rebuild"]["description"] and "hotfix1 = 1" in d_mini["rebuild"]["description"]
    assert d_mini["require_python_ci"]["default"] is False
    assert d_mini["targets"]["type"] == d_mobile["targets"]["type"] == "choice"
    assert d_mini["targets"]["options"] == ["all", "windows", "macos", "linux"] and d_mini["targets"]["default"] == "all"
    assert set(d_mini) == {"rebuild", "targets", "require_python_ci", "fresh_wheels"}
    c_mini, c_mobile = t_mini["workflow_call"], t_mobile["workflow_call"]
    assert c_mini["inputs"]["targets"] == {**c_mobile["inputs"]["targets"],
                                           "description": c_mini["inputs"]["targets"]["description"]}
    assert set(c_mini["inputs"]) == {"targets"} and not c_mini.get("secrets") and not c_mini.get("outputs")
    # both read the inputs the same way: targets falls back to all, rebuild to 0 through mobile-version
    for wf in (mini, mobile):
        meta = next(s for s in wf["jobs"]["prepare"]["steps"] if s.get("id") == "meta")
        assert meta["uses"] == "./.github/actions/mobile-version"
        assert meta["with"]["rebuild"] == "${{ inputs.rebuild || '0' }}"
        opts = next(s for s in wf["jobs"]["prepare"]["steps"] if s.get("id") == "opts")
        assert opts["env"]["IN_TARGETS"] == "${{ inputs.targets }}" and 'targets="${IN_TARGETS:-all}"' in opts["run"]
    # tag builds never cancel; a caller's run and a direct dispatch do not cancel each other
    for wf in (mini, mobile):
        assert "${{ github.workflow }}-${{ github.ref }}" in wf["concurrency"]["group"]
        assert wf["concurrency"]["cancel-in-progress"] == "${{ !startsWith(github.ref, 'refs/tags/') }}"
    # whoever calls build-mobile.yml after a release calls this workflow too
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        if path in (FLET_MINI_WF, BUILD_MOBILE_WF):
            continue
        jobs = (_yaml(path).get("jobs") or {}).values()
        calls_mobile = any("build-mobile.yml" in str(job.get("uses", "")) for job in jobs)
        calls_mini = any("build-flet-mini.yml" in str(job.get("uses", "")) for job in jobs)
        assert calls_mobile == calls_mini, path.name


def test_python_ci_gate_is_build_mobiles():
    mini, mobile = _yaml(FLET_MINI_WF), _yaml(BUILD_MOBILE_WF)
    for wf in (mini, mobile):
        steps = wf["jobs"]["prepare"]["steps"]
        names = [s.get("name") for s in steps]
        gate = steps[names.index("Require successful Python CI on this commit")]
        assert gate == {"name": "Require successful Python CI on this commit", "if": "inputs.require_python_ci",
                        "uses": "./.github/actions/require-python-ci"}
        assert names.index("Require successful Python CI on this commit") < names.index("Upload prepared bundle")
    host = next(s for s in mini["jobs"]["prepare"]["steps"] if s.get("name", "").startswith("Flet Mini host tests"))
    assert host["env"]["PYTEST_ADDOPTS"] == "${{ inputs.require_python_ci && '--runxfail' || '' }}"
    run = "\n".join(s.get("run", "") for s in _yaml(PYTHON_CI_ACTION)["runs"]["steps"])
    assert "actions/workflows/$WORKFLOW/runs" in run and "head_sha=$GITHUB_SHA" in run
    assert _yaml(PYTHON_CI_ACTION)["inputs"]["workflow"]["default"] == "python-app.yml"
    for path in (FLET_MINI_WF, BUILD_MOBILE_WF):
        assert "head_sha=" not in path.read_text(encoding="utf-8"), path.name  # no copy of the gate


def test_release_job_is_build_mobiles():
    """Same publishing as build-mobile.yml: v* tags only, the shared step that attaches to the tag's existing
    release (gh release view gate, no release -> a notice and nothing uploaded, --clobber), never a new one."""
    mini, mobile = _yaml(FLET_MINI_WF)["jobs"]["update-release"], _yaml(BUILD_MOBILE_WF)["jobs"]["update-release"]
    assert _release_job_shape(mini) == _release_job_shape(mobile)
    assert [s.get("uses") for s in mini["steps"]] == ["actions/checkout@v7", "actions/download-artifact@v8",
                                                      "./.github/actions/update-tag-release"]
    action = _yaml(RELEASE_ACTION)
    run = "\n".join(s.get("run", "") for s in action["runs"]["steps"])
    view, upload = run.index('gh release view "$TAG"'), run.index('gh release upload "$TAG"')
    assert view < run.index("::notice title=No release::") < run.index("exit 0") < upload
    assert "--clobber" in run[upload:] and "sleep" not in run
    code = "\n".join(line for line in RELEASE_ACTION.read_text(encoding="utf-8").splitlines()
                     if not line.lstrip().startswith("#"))
    assert not re.search(r"\bgh\s+release\s+(create|edit|delete)\b|\bgit\s+(push|tag)\b", code)
    for path in (FLET_MINI_WF, BUILD_MOBILE_WF):
        code = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines()
                         if not line.lstrip().startswith("#"))
        assert "gh release" not in code and "GH_TOKEN" not in code, path.name  # no copy of the step


def _run_release_action(tmp_path, tag: str, files: str, have: list, exists: bool) -> tuple:
    """Run the shared release step under bash with a fake gh; (gh calls, exit code, stdout)."""
    import shutil
    import subprocess
    bash = shutil.which("bash") if os.name != "nt" else next(
        (c for c in (r"C:\Program Files\Git\bin\bash.exe",) if os.path.isfile(c)), None)
    if bash is None:
        pytest.skip("bash not available")
    fake = tmp_path / "bin"
    fake.mkdir(parents=True)
    log = tmp_path / "gh.log"
    (fake / "gh").write_text(f'#!/usr/bin/env bash\necho "$*" >> "{log.as_posix()}"\n'
                             f'if [ "$1 $2" = "release view" ]; then exit {0 if exists else 1}; fi\nexit 0\n',
                             encoding="utf-8", newline="\n")
    (fake / "gh").chmod(0o755)
    files_dir = tmp_path / "release-files"
    for name in have:
        (files_dir / "artifact").mkdir(parents=True, exist_ok=True)
        (files_dir / "artifact" / name).write_bytes(b"x")
    step = _yaml(RELEASE_ACTION)["runs"]["steps"][0]
    script = tmp_path / "attach.sh"
    script.write_bytes(step["run"].encode("utf-8"))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GITHUB_", "GH_"))}
    env.update({"PATH": fake.as_posix() + os.pathsep + env.get("PATH", ""), "TAG": tag, "REPO": "o/r",
                "FILES": files, "DIR": "release-files", "EXCLUDE": "", "WHAT": "Flet Mini file", "GH_TOKEN": "x"})
    proc = subprocess.run([bash, "--noprofile", "--norc", "-e", script.name], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return calls, proc.returncode, proc.stdout + proc.stderr


def test_release_step_uploads_only_to_an_existing_release(tmp_path):
    files = _yaml(FLET_MINI_WF)["jobs"]["update-release"]["steps"][-1]["with"]["files"]
    have = [flet_mini.asset_name(p, "9.16.0") for p in DESKTOP] + ["flet-mini-smoke.log"]
    calls, rc, out = _run_release_action(tmp_path / "none", "v9.16.0", files, have, exists=False)
    assert rc == 0, out
    assert calls == ["release view v9.16.0 --repo o/r"] and "No release exists for v9.16.0" in out
    calls, rc, out = _run_release_action(tmp_path / "some", "v9.16.0", files, have, exists=True)
    assert rc == 0, out
    assert calls[0] == "release view v9.16.0 --repo o/r" and len(calls) == 2
    upload = calls[1].split()
    assert upload[:3] == ["release", "upload", "v9.16.0"] and upload[-3:] == ["--repo", "o/r", "--clobber"]
    assert sorted(Path(f).name for f in upload[3:-3]) == sorted(have[:3])  # the smoke log stays behind


def test_prepare_compiles_the_windows_webview_package():
    action = (ACTIONS / "mobile-prepare-bundle" / "action.yml").read_text(encoding="utf-8")
    assert "extensions/flet_glossarion_webview_windows/src" in action


class _FakeService:
    def __init__(self, ready=None):
        self.ready = ready
        self.downloads = 0

    def ready_apk(self, asset, folder):
        return self.ready

    def prune_downloads(self, folder, keep):
        return None

    def download_apk(self, asset, folder, progress, cancelled):
        self.downloads += 1
        path = os.path.join(folder, asset.name)
        with open(path, "wb") as stream:
            stream.write(b"zip")
        return path


async def _run_inline(fn, *args):
    return fn(*args)


def _mini_asset(name="X_Glossarion_Flet_Mini_v9.16.0_Linux.zip"):
    return up.MobileAsset(kind="flet_mini", name=name, url=GH + name, size=3, platform="linux", arch="x64",
                          hotfix=up.hotfix_number(name))


def test_desktop_download_stops_at_ready_and_never_installs_by_itself(tmp_path):
    import asyncio

    service = _FakeService()
    calls = []
    installer = up.DesktopInstaller(service, "linux", folder=str(tmp_path), app_root=str(tmp_path / "app"),
                                    run_io=_run_inline, launch=lambda command: calls.append(command),
                                    exit_app=lambda: calls.append("exit"))
    installer.install = lambda: (_ for _ in ()).throw(AssertionError("installed without the button"))
    assert asyncio.run(installer.download(_mini_asset())) == "ready"
    assert installer.state == "ready" and service.downloads == 1 and calls == []
    # a download that was already verified earlier (the startup snackbar's "Update") stops there too
    service.ready = installer.path
    assert asyncio.run(installer.download(_mini_asset())) == "ready" and service.downloads == 1 and calls == []


def test_desktop_install_records_flushes_then_exits(tmp_path, monkeypatch):
    import asyncio

    app_root = tmp_path / "apps" / "Glossarion_Flet_Mini"
    app_root.mkdir(parents=True)
    package = tmp_path / "X_Glossarion_Flet_Mini_v9.16.0_hotfix1_Linux.zip"
    package.write_bytes(b"zip")
    record = tmp_path / "data"
    events = []
    installer = up.DesktopInstaller(None, "linux", folder=str(tmp_path), app_root=str(app_root),
                                    run_io=_run_inline, launch=lambda command: events.append("launch"),
                                    exit_app=lambda: events.append("exit"), exit_delay=0.01,
                                    before_exit=lambda: events.append("flush"), record_dir=str(record),
                                    jobs_busy=lambda: True)
    monkeypatch.setattr(installer, "prepare", lambda: ["/bin/sh", "update_glossarion.sh"])
    installer.asset, installer.path = _mini_asset(package.name), str(package)
    assert installer.needs_confirmation()

    async def go():
        outcome = await installer.install()
        await asyncio.sleep(0.05)
        return outcome

    assert asyncio.run(go()) == "installer"
    assert events == ["launch", "flush", "exit"] and installer.state == "installing"
    assert up.read_installed_record(str(record)) == package.name
    broken = up.DesktopInstaller(None, "linux", folder=str(tmp_path), app_root=str(app_root),
                                 jobs_busy=lambda: 1 / 0)
    assert broken.needs_confirmation() is False


def test_desktop_install_refuses_a_read_only_or_translocated_app(tmp_path):
    reason = up.blocked_install_reason("macos", "/private/var/folders/x/AppTranslocation/ABC/d/Glossarion.app")
    assert "Applications" in reason
    assert "Applications" in up.blocked_install_reason("macos", "/Volumes/Glossarion Mobile/Glossarion.app")
    app = tmp_path / "Glossarion_Flet_Mini"
    app.mkdir()
    assert up.blocked_install_reason("linux", str(app)) == ""
    assert up.blocked_install_reason("linux", None)


def test_windows_on_arm_takes_the_x64_build_but_macos_intel_does_not():
    assert up.flet_mini_arch_ok("windows", "x64", "arm64")
    assert not up.flet_mini_arch_ok("macos", "arm64", "x64")
    assert not up.flet_mini_arch_ok("linux", "x64", "arm64")
    assert up.flet_mini_arch_ok("linux", "x64", "unknown")


@needs_requests
def test_mobile_checker_accepts_the_x64_file_on_windows_on_arm():
    host = types.SimpleNamespace(config={}, save_config=lambda show_message=False: None)
    checker = up._mobile_checker(host, "9.15.0", "arm64", "windows")
    assert checker._compatible_update_asset({"name": "X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip"})


def _hotfix_result(installed_record, tmp_path, current="9.16.0", files=("X_Glossarion_Flet_Mini_v9.16.0_Linux.zip",
                                                                          "X_Glossarion_Flet_Mini_v9.16.0_hotfix2_Linux.zip")):
    service = up.UpdateService(None, current, platform="linux", arch="x64", installed_record_dir=str(tmp_path))
    if installed_record:
        up.write_installed_record(str(tmp_path), installed_record)
    downloads = up.select_downloads({"assets": [_asset(n) for n in files]}, "linux", "x64")
    result = up.UpdateResult("current", tag="v9.16.0", downloads=downloads)
    service._match_hotfix(result)
    return service, result


@needs_requests
def test_flet_mini_hotfixes_like_android(tmp_path):
    # installed by the app's updater: the release's own file -> hotfix 2 is offered as a hotfix
    service, result = _hotfix_result("X_Glossarion_Flet_Mini_v9.16.0_Linux.zip", tmp_path / "a")
    assert result.status == "hotfix" and result.install_asset.name.endswith("_hotfix2_Linux.zip")
    assert service._message(result) == "Hotfix 2 for Glossarion v9.16.0 is available."
    # hotfix 2 already installed: nothing to offer
    _service, result = _hotfix_result("X_Glossarion_Flet_Mini_v9.16.0_hotfix2_Linux.zip", tmp_path / "b")
    assert result.status == "current" and result.install_asset is None
    # unknown (no record, or a record from another version): offered with the "cannot tell" note, as a CI APK
    service, result = _hotfix_result("", tmp_path / "c")
    assert result.status == "current" and result.install_asset.name.endswith("_hotfix2_Linux.zip")
    assert "cannot tell" in service._message(result)
    _service, result = _hotfix_result("X_Glossarion_Flet_Mini_v9.15.0_Linux.zip", tmp_path / "d")
    assert result.installed == "" and result.install_asset is not None
    # no hotfix file: nothing
    _service, result = _hotfix_result("", tmp_path / "e", files=("X_Glossarion_Flet_Mini_v9.16.0_Linux.zip",))
    assert result.install_asset is None


def test_installed_record_ignores_other_files(tmp_path):
    assert up.read_installed_record(None) == "" and up.read_installed_record(str(tmp_path)) == ""
    up.write_installed_record(str(tmp_path), "Glossarion_v9.16.0.exe")
    assert up.read_installed_record(str(tmp_path)) == ""
    (tmp_path / up.INSTALLED_RECORD).write_text("[1]", encoding="utf-8")
    assert up.read_installed_record(str(tmp_path)) == ""


@pytest.mark.skipif(not _has("flet"), reason="flet not installed")
def test_updates_screen_asks_before_an_install_stops_a_job():
    import asyncio
    from glossarion_mobile.ui.screens.updates import UpdatesScreen

    class Installer:
        busy = False
        installs = 0

        def needs_confirmation(self):
            return self.busy

        async def install(self):
            self.installs += 1
            return "installer"

    screen = UpdatesScreen.__new__(UpdatesScreen)
    screen.service = types.SimpleNamespace(platform="linux")
    screen.installer = Installer()
    screen.ctx = types.SimpleNamespace(page=None)
    assert asyncio.run(screen.install()) == "installer" and screen.installer.installs == 1
    screen.installer.busy = True  # a job runs and no page can ask: nothing happens
    assert asyncio.run(screen.install()) == "cancelled" and screen.installer.installs == 1


@pytest.mark.skipif(not _has("flet"), reason="flet not installed")
def test_updates_feature_saves_before_the_restart_and_sees_jobs(monkeypatch):
    from glossarion_mobile import runtime_bootstrap as rb
    from glossarion_mobile.ui.screens.updates import UpdatesFeature

    flushed = []
    store = types.SimpleNamespace(flush=lambda: flushed.append("config"))
    prefs = types.SimpleNamespace(flush=lambda: flushed.append("prefs"))
    app = types.SimpleNamespace(config_store=store, prefs=prefs, _remember_window=lambda force: flushed.append(force),
                                job_service=types.SimpleNamespace(any_busy=True))
    monkeypatch.setattr(rb, "flush_logs", lambda: flushed.append("logs"))
    feature = UpdatesFeature(app)
    feature._save_before_exit()
    assert flushed == ["config", "prefs", True, "logs"]
    assert feature._jobs_busy() is True
    app.job_service = types.SimpleNamespace(any_busy=False)
    assert feature._jobs_busy() is False


@pytest.mark.skipif(not _has("flet"), reason="flet not installed")
def test_windows_webview_profile_lives_in_the_app_data_folder(monkeypatch, tmp_path):
    from flet_glossarion_webview_windows import WindowsWebView
    from flet_glossarion_webview_windows.webview import default_user_data_folder

    assert default_user_data_folder({}) is None
    assert default_user_data_folder({"FLET_APP_STORAGE_DATA": str(tmp_path)}) == str(tmp_path / "webview2")
    monkeypatch.setenv("FLET_APP_STORAGE_DATA", str(tmp_path))
    assert WindowsWebView(url="http://127.0.0.1/").user_data_folder == str(tmp_path / "webview2")
    assert WindowsWebView(user_data_folder="D:/x").user_data_folder == "D:/x"


def test_windows_webview_dart_sets_the_profile_blocks_navigations_and_follows_bgcolor():
    dart = (MOBILE_DIR / "extensions" / "flet_glossarion_webview_windows" / "src" / "flutter"
            / "flet_glossarion_webview_windows" / "lib" / "src" / "windows_webview.dart").read_text(encoding="utf-8")
    assert "WebviewController.initializeEnvironment(" in dart and '"user_data_folder"' in dart
    assert dart.index("_ensureEnvironment(") < dart.index("await _controller.initialize()")
    assert "_undoNavigation(url)" in dart and "_prevented(url, _preventLinks())" in dart
    assert "void didUpdateWidget(" in dart and "_applyBgcolor(context)" in dart


def test_macos_build_on_an_intel_mac_says_why(monkeypatch):
    monkeypatch.setenv("FLET_PLATFORM", "macos")
    assert "Apple silicon" in desktop_window.unsupported_cpu(_page("macos"), machine="x86_64")
    assert desktop_window.unsupported_cpu(_page("macos"), machine="arm64") == ""
    assert desktop_window.unsupported_cpu(_page("windows"), machine="x86_64") == ""
    monkeypatch.delenv("FLET_PLATFORM")
    assert desktop_window.unsupported_cpu(_page("macos"), machine="x86_64") == ""  # flet run


def test_macos_secure_storage_uses_the_login_keychain():
    """The unsigned / ad-hoc signed Flet Mini .app has no keychain-access-groups entitlement: the data protection
    keychain (flutter_secure_storage's macOS default) fails every write with -34018 and the keys ended up in the
    fallback file (CI smoke self-test, check encryption_keys). The login keychain needs no entitlement."""
    pytest.importorskip("flet_secure_storage")
    from glossarion_mobile.app import GlossarionApp

    storage = GlossarionApp._make_secure_storage()
    assert storage.macos_options.uses_data_protection_keychain is False
    defaults = type(storage)()  # the other platforms keep the package defaults
    for name in ("android_options", "ios_options", "windows_options", "web_options"):
        assert getattr(storage, name) == getattr(defaults, name), name


def test_make_dmg_keeps_stdout_for_the_file_path(monkeypatch, tmp_path):
    """`flet_mini.py package` prints the release file's path and the action writes stdout to $GITHUB_OUTPUT:
    hdiutil's own "created: ..." line on stdout made that output invalid (macOS CI)."""
    calls: list = []
    monkeypatch.setattr(flet_mini.subprocess, "run", lambda args, **kwargs: calls.append((args[0], kwargs)))
    monkeypatch.setattr(flet_mini.os, "symlink", lambda *args: None)
    app = tmp_path / "glossarion.app"
    app.mkdir()
    out = flet_mini.make_dmg(app, tmp_path / "dist" / "X.dmg")
    assert out == tmp_path / "dist" / "X.dmg"
    assert [tool for tool, _ in calls] == ["ditto", "hdiutil"]
    assert all(kwargs.get("stdout") is sys.stderr and kwargs.get("check") for _, kwargs in calls)
