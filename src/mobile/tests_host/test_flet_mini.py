"""Host tests for Flet Mini, the desktop builds of this app ("Glossarion Mobile for Windows / macOS / Linux").

* the updater: each desktop platform picks only its own ``X_Glossarion_Flet_Mini_*`` file (the phones and the
  PySide updater never do), and ``DesktopInstaller.prepare`` stages it beside the app and writes the hand-off;
* the dependency sets: every desktop platform gets [project] + psutil, RapidOCR and the engine at the same pins as
  the phones, the WebView2 extension only on Windows, no Qualcomm NPU file anywhere;
* ``.github/workflows/build-flet-mini.yml`` and its composite actions: jobs, runners, build commands, artifact and
  release names, the release upload only on tags (never a new release); mobile-wheels.yml's desktop job;
* ``ci/flet_mini.py`` (locate, smoke scan, package) and ``ci/wheels/desktop_wheels.py`` (wheel and bundle checks);
* the WebView choice per platform, the native extension's desktop platforms and the window defaults.

No network, no Flutter. Run from src/mobile:
    python -m pytest -p no:cacheprovider tests_host/test_flet_mini.py
"""

from __future__ import annotations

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
    ("windows", "arm64", None),  # no Windows-on-ARM build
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
        assert android - {"psutil==7.2.2"} <= deps, platform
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


def test_smoke_scan():
    assert flet_mini.scan({"out": "boot\nINFO UI ready (expanded, windows)\n"}) == (True, [])
    ready, failures = flet_mini.scan({"out": "UI ready", "run.log": "Traceback (most recent call last):"})
    assert ready and failures == ["run.log"]
    assert flet_mini.scan({"out": "starting"}) == (False, [])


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
    return wf.get("on", wf.get(True))


def _steps_text(steps: list) -> str:
    return "\n".join(str(s.get("run", "")) + str(s.get("uses", "")) + str(s.get("with", "")) for s in steps)


def test_workflow_jobs_and_triggers():
    wf = _yaml(FLET_MINI_WF)
    triggers = _triggers(wf)
    assert set(triggers) == {"push", "workflow_dispatch"}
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
    assert "flet_mini.py smoke" in text and "xvfb-run" in text
    assert "flet_mini.py package" in text
    order = [s["name"] for s in steps]
    assert order.index(build["name"]) < order.index("Check the bundle (every pinned package, engine libraries, no NPU files)") \
        < order.index("Smoke run (UI ready, no Traceback)") < order.index("Package the release file")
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
    run = "\n".join(s.get("run", "") for s in job["steps"])
    assert 'gh release view "$TAG"' in run and "--clobber" in run
    assert "release create" not in FLET_MINI_WF.read_text(encoding="utf-8")
    download = next(s for s in job["steps"] if "download-artifact" in str(s.get("uses", "")))
    assert download["with"]["pattern"] == "X_Glossarion-Flet-Mini-*"
    for platform in DESKTOP:
        pattern = flet_mini.ASSET_NAMES[platform].format(version="*")
        assert f"'{pattern}'" in run, pattern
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
        assert platforms[platform] == {"dartPluginClass": "GlossarionNativeDesktop"}, platform
    assert {"android", "ios"} <= set(platforms)
    windows_pub = _yaml(MOBILE_DIR / "extensions" / "flet_glossarion_webview_windows" / "src" / "flutter"
                        / "flet_glossarion_webview_windows" / "pubspec.yaml")
    assert "webview_windows" in windows_pub["dependencies"]


def test_window_plan_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    assert desktop_window.window_plan(_page("android")) is None
    assert desktop_window.window_plan(_page("windows", web=True)) is None
    assert desktop_window.window_plan(_page("windows")) == {"width": 412, "height": 860}  # flet run
    assert desktop_window.window_title(_page("macos")) == "Glossarion Mobile for macOS"
    assert desktop_window.window_title(_page("android")) == "Glossarion"
    monkeypatch.setenv("FLET_PLATFORM", "linux")
    assert desktop_window.is_desktop_build(_page("linux")) and not desktop_window.is_desktop_build(_page("windows"))
    plan = desktop_window.window_plan(_page("linux"), tmp_path)
    assert plan == {"width": 1180, "height": 820, "min_width": 380, "min_height": 560, "resizable": True}
    clock = iter([100.0, 100.5, 102.0])
    assert desktop_window.remember(tmp_path, 1400, 900, clock=lambda: next(clock))
    assert not desktop_window.remember(tmp_path, 1500, 900, clock=lambda: next(clock))  # within a second
    assert desktop_window.remember(tmp_path, 1500, 950, clock=lambda: next(clock))
    assert desktop_window.window_plan(_page("linux"), tmp_path)["width"] == 1500
    assert not desktop_window.remember(tmp_path, 100, 100, force=True)  # below the minimum
    (tmp_path / desktop_window.STATE_FILE).write_text("{broken", encoding="utf-8")
    assert desktop_window.saved_size(tmp_path) is None
