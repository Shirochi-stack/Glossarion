"""Runtime packages: optional parts of Glossarion (manga, GPU, PyTorch...) downloaded after the app is installed.

GUI-free; the PySide6 and Flet Update Manager "Packages" tab and the manga panel's download screen are built on it.

* The catalog (:data:`CATALOG`): every package with its id, title, "what it is for" line, group (mandatory,
  recommended, optional), what it needs, what it conflicts with, the modules that tell whether it is here, and an
  approximate size. The ids and words are shared with the Rust app and the setup installer.
* The manifest (:func:`load_manifest`): the exact wheels of each package for this interpreter (``cp312-win_amd64``
  for PySide6, ``cp313-win_amd64`` for Flet), with url, sha256 and size. It is generated in CI by
  ``build_packages_manifest.py`` and published as the release asset :func:`manifest_asset_name`, verified like an
  update (``update_core``: the GitHub sha256 digest or the ``.sha256.json`` sidecar and the exact size). A copy
  bundled with the build (same file name, beside the app) is used first.
* The packages folder (:func:`packages_dir`): ``<app data>/packages/<target>/``; each package in its own folder
  ``<id>/`` with its marker ``<id>.json`` beside it, written last. A download goes to ``.downloads/`` (``.partial``
  files resume), is unpacked into ``.staging/<id>/`` and moved in. When the package being replaced is loaded in this
  run, the new copy waits as ``<id>.pending`` until the next start.
* :func:`activate` runs once at app start, before any feature probe: it finishes pending installs and removals,
  puts the installed packages ahead of the app's own (frozen) modules with :class:`PreferFolders` and registers
  their DLL folders (``os.add_dll_directory``: a frozen Windows build ignores PATH).
* :func:`run_selftest` imports each package and runs a tiny smoke test; ``python -m runtime_packages --selftest``
  and the app's ``--package-selftest`` flag (:func:`handle_package_flags`) print it as JSON.

Nothing here needs pip: compiled builds have none, and wheels are plain zip files.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import json
import os
import re
import shutil
import sys
import threading
import time
import dataclasses
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

SCHEMA_VERSION = 1
MANIFEST_ASSET = "Glossarion_packages_manifest_{target}.json"
#: tests and the CI package test point these at their own folder / manifest file
PACKAGES_DIR_ENV = "GLOSSARION_PACKAGES_DIR"
MANIFEST_ENV = "GLOSSARION_PACKAGES_MANIFEST"
#: set to 0 to start without the downloaded packages (a broken package can never stop the app from starting)
DISABLE_ENV = "GLOSSARION_PACKAGES"

SELFTEST_FLAG = "--package-selftest"
INSTALL_FLAG = "--package-install"
REMOVE_FLAG = "--package-remove"
LIST_FLAG = "--package-list"
MANIFEST_FLAG = "--package-manifest"
OUT_FLAG = "--package-out"
#: With this set, `--package-install` prints one `PROGRESS_LINE` + JSON of an :class:InstallProgress per tick on stderr
#: (the setup installer, rust/engine/crates/glossarion-setup, shows it); without it only the phase texts.
PROGRESS_ENV = "GLOSSARION_PACKAGE_PROGRESS"
PROGRESS_LINE = "GLOSSARION_PROGRESS "

DOWNLOADS_DIRNAME = ".downloads"
STAGING_DIRNAME = ".staging"
PENDING_SUFFIX = ".pending"
#: bytes read per network read (tests make it small to cancel half-way)
DOWNLOAD_CHUNK = 256 * 1024

GROUPS = ("mandatory", "recommended", "optional")
GROUP_TITLES = {"mandatory": "Mandatory", "recommended": "Recommended", "optional": "Optional"}

STATE_BUILT_IN = "built_in"
STATE_INSTALLED = "installed"
STATE_MISSING = "missing"
STATE_UNAVAILABLE = "unavailable"
STATE_LABELS = {STATE_BUILT_IN: "Built in", STATE_INSTALLED: "Installed", STATE_MISSING: "Not installed",
                STATE_UNAVAILABLE: "Not available here"}
RESTART_NOTE = "Restart Glossarion to finish."

# ---- error texts (shown as they are) ----------------------------------------------------------------------------
ERR_UNKNOWN = "Unknown package: {id}."
ERR_PHONE = "Packages cannot be installed on phones."
ERR_PLATFORM = "{title} is not available on this system."
ERR_NOT_IN_MANIFEST = "{title} is not in this release's package list."
ERR_NO_MANIFEST = "This release has no package list for this app."
ERR_BAD_MANIFEST = "The package list is damaged: {detail}"
ERR_CONFLICT = "{title} cannot be installed together with {other}."
ERR_INCLUDED = "{other} already includes {title}."
ERR_NEEDED_BY = "{needed_by} needs {title}. Remove it first."
ERR_BUILT_IN_REMOVE = "{title} is built into this app and cannot be removed."
ERR_CHECKSUM = "{filename} did not match its published size or checksum, so it was not installed."
ERR_CANCELLED = "Download cancelled. Starting it again resumes where it stopped."
ERR_BUSY = "Another package download is running."
ERR_INCOMPLETE = "{title} was downloaded but is incomplete."


class PackageError(Exception):
    """A package could not be installed or removed; ``str(error)`` is the text to show."""


class PackageCancelled(PackageError):
    """The download was cancelled; the partial files are kept and the next install resumes them."""


class PackageConflict(PackageError):
    """The selection conflicts with what is installed (or with itself), or another package needs this one."""


class PackageUnavailable(PackageError):
    """The package cannot be installed here (phone, other OS, not in the manifest)."""


class ManifestError(PackageError):
    """No usable package list (missing, unverified or damaged)."""


# ---- the catalog --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Package:
    """One catalog entry. ``needs_any``: at least one of these must be here (built in, installed or chosen with it).
    ``conflicts``: cannot be installed while one of these is here. ``replaces``: installed packages it removes.
    ``modules``: the top-level modules whose presence in the app bundle means "built in". ``priority``: lower wins
    when two packages ship the same module (``gpu``'s onnxruntime-gpu before ``manga``'s onnxruntime)."""

    id: str
    title: str
    purpose: str
    group: str
    modules: tuple = ()
    needs_any: tuple = ()
    conflicts: tuple = ()
    replaces: tuple = ()
    platforms: tuple = ("windows", "linux", "macos")
    approx_size: int = 0
    priority: int = 50
    #: another build of that package, offered as a choice beside it (``gpu`` is the GPU build of ``pytorch``): every
    #: GUI shows the two as one "PyTorch" entry with a CPU / GPU choice, the base package chosen by default
    variant_of: str = ""
    #: "" = wheels from the manifest; "ffmpeg" = the pinned programs of ffmpeg_deps (no wheels, not importable);
    #: "local_voice" = tts_voice_setup does the work; "app" = the app itself
    delegate: str = ""

    @property
    def locked(self) -> bool:
        return self.group == "mandatory"


_MB = 1024 * 1024
CATALOG: List[Package] = [
    Package("app", "Glossarion", "The app itself.", "mandatory", delegate="app", priority=0),
    Package("manga", "Manga translation",
            "OCR, bubble detection and cleaning with ONNX models (onnxruntime, OpenCV, RapidOCR).",
            "recommended", modules=("onnxruntime", "cv2", "rapidocr_onnxruntime"), approx_size=120 * _MB,
            priority=60),
    Package("gpu", "PyTorch (GPU)",
            "CUDA PyTorch and onnxruntime-gpu, so the manga models and the local voice run on an NVIDIA card.",
            "recommended", modules=("torch",), replaces=("pytorch",), platforms=("windows", "linux"),
            approx_size=3000 * _MB, priority=10, variant_of="pytorch"),
    Package("pytorch", "PyTorch (CPU)", "For the PyTorch bubble detector and inpainter models.", "recommended",
            modules=("torch",), conflicts=("gpu",), approx_size=250 * _MB, priority=20),
    Package("huggingface", "Hugging Face models",
            "RT-DETR detector and Qwen-Image-Edit cleaning (transformers, diffusers).", "optional",
            modules=("transformers", "diffusers"), needs_any=("pytorch", "gpu"), approx_size=60 * _MB, priority=30),
    Package("qa_truncation", "QA truncation check",
            "Finds silently cut-off chapters in QA Scan (sentence-transformers, scikit-learn).", "optional",
            modules=("sentence_transformers", "sklearn", "deep_translator"), needs_any=("pytorch", "gpu"),
            approx_size=80 * _MB, priority=40),
    Package("argos", "Offline translator", "Argos Translate: a fallback translator that works without internet.",
            "optional", modules=("argostranslate",), needs_any=("pytorch", "gpu"), approx_size=60 * _MB, priority=45),
    Package("local_voice", "Local voice engine", "Reads books aloud with the Halgakos voice on this computer.",
            "optional", modules=("qwen_tts",), needs_any=("pytorch", "gpu"), platforms=("windows", "linux", "macos"),
            approx_size=150 * _MB, priority=90, delegate="local_voice"),
    Package("ffmpeg", "Video subtitles (ffmpeg)",
            "Reads video and audio files and adds translated subtitles to them (ffmpeg and ffprobe).", "optional",
            approx_size=56 * _MB, priority=95, delegate="ffmpeg"),
]


def catalog() -> List[Package]:
    return list(CATALOG)


def get_package(package_id: str) -> Package:
    for package in CATALOG:
        if package.id == package_id:
            return package
    raise PackageError(ERR_UNKNOWN.format(id=package_id))


def installable_ids() -> List[str]:
    """Every id a user can tick (the app itself excluded)."""
    return [p.id for p in CATALOG if not p.locked]


def format_size(num_bytes: int) -> str:
    from verified_download import format_size as _format
    return _format(num_bytes)


# ---- where things are -----------------------------------------------------------------------------------------

def platform_tag() -> str:
    """``win_amd64``, ``linux_x86_64``, ``macosx_11_0_arm64``... (the wheel platform tag of this interpreter)."""
    import sysconfig
    return re.sub(r"[-.]", "_", sysconfig.get_platform())


def current_target() -> str:
    """The manifest target of this interpreter: ``cp312-win_amd64`` (PySide6), ``cp313-win_amd64`` (Flet)."""
    return f"cp{sys.version_info[0]}{sys.version_info[1]}-{platform_tag()}"


def manifest_asset_name(target: Optional[str] = None) -> str:
    return MANIFEST_ASSET.format(target=target or current_target())


def os_name() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def on_phone() -> bool:
    """Android or iOS. Not ``mobile_runtime.is_mobile()``: every Flet run sets ``GLOSSARION_MOBILE``, Flet Mini on a
    computer too, where packages install. ``GLOSSARION_PLATFORM`` is the Flet bootstrap's platform (it follows
    ``GLOSSARION_SIMULATE_PLATFORM`` in host tests)."""
    for name in ("GLOSSARION_PLATFORM", "FLET_PLATFORM"):
        if str(os.environ.get(name) or "").strip().lower() in ("android", "ios"):
            return True
    return sys.platform in ("android", "ios")


def _app_data_dir() -> str:
    try:
        import app_paths
        return app_paths._APP_DIR
    except Exception:
        return os.path.dirname(os.path.abspath(__file__))


def packages_dir(target: Optional[str] = None) -> str:
    """``<app data>/packages/<target>`` (``GLOSSARION_PACKAGES_DIR`` replaces ``<app data>/packages``). On Windows
    an installed app's data folder is ``%LOCALAPPDATA%\\Glossarion``."""
    base = os.environ.get(PACKAGES_DIR_ENV) or os.path.join(_app_data_dir(), "packages")
    return os.path.join(os.path.abspath(base), target or current_target())


def package_dir(package_id: str) -> str:
    return os.path.join(packages_dir(), package_id)


def _marker_path(package_id: str, pending: bool = False) -> str:
    return os.path.join(packages_dir(), package_id + (PENDING_SUFFIX if pending else "") + ".json")


def read_marker(package_id: str, pending: bool = False) -> Optional[dict]:
    """The marker of an installed (or pending) package, or None (missing, damaged, another target)."""
    try:
        with open(_marker_path(package_id, pending), encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        return None
    folder = os.path.join(packages_dir(), package_id + (PENDING_SUFFIX if pending else ""))
    if (not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or data.get("id") != package_id
            or data.get("target") != current_target() or not os.path.isdir(folder)):
        return None
    return data


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _under(path: str, root: str) -> bool:
    if not path:
        return False
    path, root = _norm(path), _norm(root)
    return path == root or path.startswith(root.rstrip("\\/") + os.sep)


# ---- import order: downloaded packages first -------------------------------------------------------------------

class PreferFolders(importlib.abc.MetaPathFinder):
    """Import ``names`` (and their submodules) from ``folders`` before anything else, the frozen importer included.

    Shared by :func:`activate` and the GPU voice process (``halgakos_voice_worker``). ``sys.path`` entries inside
    one of the folders come first: OpenCV's loader puts its own ``cv2`` folder first on ``sys.path`` and imports
    ``cv2`` again to reach the binary module."""

    def __init__(self, folders, names):
        self.folders = [f for f in folders if f and os.path.isdir(f)]
        self.names = set(names)

    def _search(self):
        roots = [_norm(f) for f in self.folders]
        inner = [p for p in sys.path if isinstance(p, str) and p
                 and any(_norm(p) == r or _norm(p).startswith(r.rstrip("\\/") + os.sep) for r in roots)]
        return inner + [f for f in self.folders if f not in inner]

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] not in self.names:
            return None
        search = list(path) if path is not None and "." in fullname else self._search()
        return importlib.machinery.PathFinder.find_spec(fullname, search)


def top_level_modules(folder: str) -> List[str]:
    """The importable top-level names in an unpacked site folder (packages, modules, extension modules)."""
    names = set()
    try:
        entries = os.listdir(folder)
    except OSError:
        return []
    for entry in entries:
        full = os.path.join(folder, entry)
        if os.path.isdir(full):
            if entry.endswith((".dist-info", ".data", ".libs", ".egg-info")) or entry in ("__pycache__", "bin"):
                continue
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry):
                names.add(entry)
        elif entry.endswith((".py", ".pyd", ".so")):
            stem = entry.split(".", 1)[0]
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stem) and stem != "__init__":
                names.add(stem)
    return sorted(names)


def dll_folders(folder: str) -> List[str]:
    """Folders under ``folder`` (relative paths) that hold DLLs: what ``os.add_dll_directory`` needs on Windows."""
    found = []
    for root, _dirs, files in os.walk(folder):
        if any(name.lower().endswith(".dll") for name in files):
            found.append(os.path.relpath(root, folder))
    return sorted(found)


_LOCK = threading.RLock()
_FINDER: Optional[PreferFolders] = None
_ACTIVE: Dict[str, str] = {}          # id -> folder, packages on the import path in this run
_REMOVED_ACTIVE: set = set()         # ids removed in this run while still on the import path
_DLL_HANDLES: Dict[str, Any] = {}    # folder -> os.add_dll_directory handle (kept: closing it unregisters)
_ACTIVATED = False
_BUNDLE_CACHE: Dict[str, bool] = {}


def _priority(package_id: str) -> int:
    try:
        return get_package(package_id).priority
    except PackageError:
        return 99


def _sync_import_path() -> None:
    """Make the finder, ``sys.path`` and the DLL folders match :data:`_ACTIVE` (lowest priority value first)."""
    global _FINDER
    ordered = sorted(_ACTIVE, key=_priority)
    folders = [_ACTIVE[i] for i in ordered]
    names = set()
    for package_id in ordered:
        marker = read_marker(package_id) or {}
        names.update(marker.get("modules") or top_level_modules(_ACTIVE[package_id]))
        for rel in marker.get("dll_dirs") or []:
            _add_dll_dir(os.path.normpath(os.path.join(_ACTIVE[package_id], rel)))
    root = packages_dir()
    sys.path[:] = [p for p in sys.path if not (_under(p, root) and os.path.dirname(_norm(p)) == _norm(root))]
    sys.path[0:0] = folders
    if _FINDER is None:
        _FINDER = PreferFolders(folders, names)
    _FINDER.folders = [f for f in folders if os.path.isdir(f)]
    _FINDER.names = names
    if folders and _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
    importlib.invalidate_caches()


def _add_dll_dir(folder: str) -> None:
    if folder in _DLL_HANDLES or not os.path.isdir(folder):
        return
    if hasattr(os, "add_dll_directory"):
        try:
            _DLL_HANDLES[folder] = os.add_dll_directory(folder)
        except OSError:
            return
    else:
        _DLL_HANDLES[folder] = None
    # child processes started from a source run (the voice worker) find them too
    os.environ["PATH"] = folder + os.pathsep + os.environ.get("PATH", "")


OLD_SUFFIX = ".old"


def _move_aside(folder: str) -> bool:
    """Rename ``folder`` out of the way (``<folder>.old``) before deleting it, so a folder that another running
    Glossarion has loaded is never half-deleted: Windows refuses the rename while a file in it is in use. True when
    ``folder`` is gone (or was not there)."""
    if not os.path.isdir(folder):
        return True
    old = folder + OLD_SUFFIX
    shutil.rmtree(old, ignore_errors=True)
    try:
        os.replace(folder, old)
    except OSError:
        return False
    shutil.rmtree(old, ignore_errors=True)
    return True


def _finish_pending(root: str) -> None:
    """At start (nothing loaded yet): swap in pending installs, delete what was removed or left half-done."""
    if not os.path.isdir(root):
        return
    for package in CATALOG:
        pending_marker = _marker_path(package.id, pending=True)
        pending = os.path.join(root, package.id + PENDING_SUFFIX)
        if os.path.isfile(pending_marker) and read_marker(package.id, pending=True):
            current = os.path.join(root, package.id)
            if not _move_aside(current):
                continue   # still in use (another Glossarion is running): tried again next start
            try:
                if os.path.exists(_marker_path(package.id)):
                    os.remove(_marker_path(package.id))
                os.replace(pending, current)
                os.replace(pending_marker, _marker_path(package.id))
            except OSError:
                continue
    for entry in os.listdir(root):
        full = os.path.join(root, entry)
        if entry.startswith(".") or not os.path.isdir(full):
            continue
        if entry.endswith(OLD_SUFFIX):
            shutil.rmtree(full, ignore_errors=True)
            continue
        package_id = entry[:-len(PENDING_SUFFIX)] if entry.endswith(PENDING_SUFFIX) else entry
        pending = entry.endswith(PENDING_SUFFIX)
        if not os.path.isfile(_marker_path(package_id, pending)):
            _move_aside(full)   # removed, or an install the app was closed during
    shutil.rmtree(os.path.join(root, STAGING_DIRNAME), ignore_errors=True)


@dataclass
class ActivationReport:
    folder: str
    active: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)


def activate(force: bool = False, finish_pending: bool = True) -> ActivationReport:
    """Call once at app start, before any feature probe (manga import, QA truncation check). Later calls return the
    same report unless ``force``. ``GLOSSARION_PACKAGES=0`` skips it. ``finish_pending=False``: a helper process of
    a running app (a multiprocessing child, a translation instance) only puts the packages on its import path; the
    pending installs and removals wait for the app's own next start."""
    global _ACTIVATED
    root = packages_dir()
    report = ActivationReport(folder=root)
    with _LOCK:
        if _ACTIVATED and not force:
            report.active = sorted(_ACTIVE, key=_priority)
            return report
        _ACTIVATED = True
        if str(os.environ.get(DISABLE_ENV, "1")).strip().lower() in ("0", "false", "no", "off") or on_phone():
            return report
        if finish_pending:
            try:
                _finish_pending(root)
            except OSError as exc:
                report.errors["*"] = str(exc)
        for package in CATALOG:
            if package.delegate:
                continue
            marker = read_marker(package.id)
            if marker:
                _ACTIVE[package.id] = os.path.join(root, package.id)
        try:
            _sync_import_path()
        except Exception as exc:   # never stop the app from starting
            report.errors["*"] = f"{type(exc).__name__}: {exc}"
        report.active = sorted(_ACTIVE, key=_priority)
    return report


def active_ids() -> List[str]:
    return sorted(_ACTIVE, key=_priority)


def _module_folder_loaded(folder: str) -> bool:
    """A module imported in this run came from ``folder`` (its files are in use and cannot be replaced)."""
    for module in list(sys.modules.values()):
        location = getattr(module, "__file__", None)
        if location and _under(location, folder):
            return True
    return False


# ---- built in? --------------------------------------------------------------------------------------------------

def _bundle_has(name: str) -> bool:
    """``name`` can be imported from the app itself (the bundle, or site-packages in a source run), not from the
    packages folder. Nothing is imported."""
    if name in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[name]
    root = os.path.dirname(packages_dir())
    result = False
    module = sys.modules.get(name)
    if module is not None:
        location = getattr(module, "__file__", None) or next(iter(getattr(module, "__path__", []) or []), "")
        result = not _under(location, root)
    else:
        search = [p for p in sys.path if not _under(p or os.getcwd(), root)]
        for finder in list(sys.meta_path):
            if isinstance(finder, PreferFolders):
                continue
            try:
                if finder is importlib.machinery.PathFinder or getattr(finder, "__name__", "") == "PathFinder":
                    spec = finder.find_spec(name, search)
                else:
                    spec = finder.find_spec(name, None)
            except Exception:
                spec = None
            if spec is None:
                continue
            locations = [spec.origin] if spec.origin and spec.origin not in ("namespace", "built-in", "frozen") \
                else list(spec.submodule_search_locations or [])
            if locations and all(_under(location, root) for location in locations):
                continue
            result = True
            break
    _BUNDLE_CACHE[name] = result
    return result


def _bundled_torch_has_cuda() -> bool:
    module = sys.modules.get("torch")
    root = os.path.dirname(packages_dir())
    if module is not None and not _under(getattr(module, "__file__", "") or "", root):
        return bool(getattr(getattr(module, "version", None), "cuda", None))
    if not _bundle_has("torch"):
        return False
    origin = ""
    for finder in sys.meta_path:
        if isinstance(finder, PreferFolders):
            continue
        try:
            spec = finder.find_spec("torch", None) if getattr(finder, "__name__", "") != "PathFinder" else \
                finder.find_spec("torch", [p for p in sys.path if not _under(p or os.getcwd(), root)])
        except Exception:
            spec = None
        if spec is not None and spec.origin:
            origin = spec.origin
            break
    lib = os.path.join(os.path.dirname(origin), "lib") if origin else ""
    return any(os.path.exists(os.path.join(lib, name)) for name in ("c10_cuda.dll", "libc10_cuda.so"))


def _built_in(package: Package) -> bool:
    if package.delegate == "app":
        return True
    if package.delegate in ("local_voice", "ffmpeg"):
        return False
    if not package.modules or not all(_bundle_has(name) for name in package.modules):
        return False
    if package.id == "gpu":
        return _bundled_torch_has_cuda()
    return True


# ---- the manifest -----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Wheel:
    name: str
    version: str
    filename: str
    url: str
    sha256: str
    size: int

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version, "filename": self.filename, "url": self.url,
                "sha256": self.sha256, "size": self.size}


@dataclass
class Manifest:
    app_version: str
    target: str
    packages: Dict[str, List[Wheel]]
    base: Dict[str, str] = field(default_factory=dict)
    source: str = ""

    def wheels(self, package_id: str) -> List[Wheel]:
        return list(self.packages.get(package_id) or [])

    def total_size(self, package_id: str) -> int:
        return sum(w.size for w in self.wheels(package_id))

    def has(self, package_id: str) -> bool:
        return package_id in self.packages


_WHEEL_NAME = re.compile(r"[A-Za-z0-9_.+!-]+\.whl")
_LOOPBACK = ("127.0.0.1", "localhost", "::1")


def _wheel_url_ok(url: str) -> bool:
    from urllib.parse import urlparse
    try:
        parts = urlparse(url)
    except ValueError:
        return False
    if parts.username or parts.password:
        return False
    return parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in _LOOPBACK)


def parse_manifest(data: Any, target: Optional[str] = None, source: str = "") -> Manifest:
    """A validated :class:`Manifest` (``ManifestError`` otherwise)."""
    target = target or current_target()

    def bad(detail):
        return ManifestError(ERR_BAD_MANIFEST.format(detail=detail))

    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise bad("unknown schema")
    if data.get("target") != target:
        raise bad(f"it is for {data.get('target')}, this app needs {target}")
    packages = data.get("packages")
    if not isinstance(packages, dict):
        raise bad("no packages")
    parsed: Dict[str, List[Wheel]] = {}
    for package_id, entry in packages.items():
        wheels = (entry or {}).get("wheels") if isinstance(entry, dict) else None
        if not isinstance(wheels, list):
            raise bad(f"{package_id} has no wheel list")
        items = []
        for raw in wheels:
            try:
                wheel = Wheel(str(raw["name"]), str(raw["version"]), str(raw["filename"]), str(raw["url"]),
                              str(raw["sha256"]).lower(), raw["size"])
            except (KeyError, TypeError) as exc:
                raise bad(f"{package_id}: {exc}") from exc
            if (not _WHEEL_NAME.fullmatch(wheel.filename) or not re.fullmatch(r"[0-9a-f]{64}", wheel.sha256)
                    or not isinstance(wheel.size, int) or isinstance(wheel.size, bool) or wheel.size <= 0
                    or not _wheel_url_ok(wheel.url)):
                raise bad(f"{package_id}: {raw.get('filename')!r}")
            items.append(wheel)
        parsed[str(package_id)] = items
    base = data.get("base") if isinstance(data.get("base"), dict) else {}
    return Manifest(str(data.get("app_version") or ""), target, parsed, dict(base), source)


def _app_version() -> str:
    try:
        from app_version import APP_VERSION
        return str(APP_VERSION)
    except Exception:
        return "0.0.0"


def _bundled_manifest_paths(target: str) -> List[str]:
    roots = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(meipass)
    roots.append(os.path.dirname(os.path.abspath(__file__)))
    if getattr(sys, "frozen", False):
        roots.append(os.path.dirname(os.path.abspath(sys.executable)))
    return [os.path.join(root, manifest_asset_name(target)) for root in roots]


def _cache_path(target: str) -> str:
    return os.path.join(packages_dir(target), manifest_asset_name(target))


def _read_manifest_file(path: str, target: str) -> Manifest:
    with open(path, encoding="utf-8") as stream:
        return parse_manifest(json.load(stream), target, source=path)


def ffmpeg_manifest() -> Manifest:
    """The downloads of the ``ffmpeg`` package as a package list: the pins of :mod:`ffmpeg_deps`, the same for every
    release (none for a computer without a build)."""
    import ffmpeg_deps
    files = [Wheel(a.tool, ffmpeg_deps.VERSION, a.archive, a.url, a.sha256, a.size)
             for a in ffmpeg_deps.current_assets()]
    return Manifest(_app_version(), current_target(), {"ffmpeg": files} if files else {}, source="pinned")


_MANIFESTS: Dict[str, Manifest] = {}


def load_manifest(target: Optional[str] = None, *, path: Optional[str] = None, allow_fetch: bool = True,
                  app_version: Optional[str] = None) -> Manifest:
    """This app's package list: ``path``, else ``GLOSSARION_PACKAGES_MANIFEST``, else the copy fetched earlier (same
    app version), else the copy bundled with the build, else the release asset (:func:`fetch_release_manifest`,
    only with ``allow_fetch``; saved for next time). ``ManifestError`` when none is usable."""
    target = target or current_target()
    version = app_version or _app_version()
    explicit = path or os.environ.get(MANIFEST_ENV)
    if explicit:
        return _read_manifest_file(explicit, target)
    if target in _MANIFESTS:
        return _MANIFESTS[target]
    candidates = [_cache_path(target)] + _bundled_manifest_paths(target)
    for candidate in candidates:
        if os.path.isfile(candidate):
            try:
                manifest = _read_manifest_file(candidate, target)
            except (OSError, ValueError, ManifestError):
                continue
            if manifest.app_version == version:
                _MANIFESTS[target] = manifest
                return manifest
    if not allow_fetch:
        raise ManifestError(ERR_NO_MANIFEST)
    data = fetch_release_manifest(target, version)
    manifest = parse_manifest(data, target, source="release")
    try:
        os.makedirs(packages_dir(target), exist_ok=True)
        from app_paths import _atomic_json_write
        _atomic_json_write(_cache_path(target), data)
    except Exception:
        pass
    _MANIFESTS[target] = manifest
    return manifest


def forget_manifest() -> None:
    _MANIFESTS.clear()


def _release_checker(version: str):
    """An ``update_core`` checker (its release lookup, GitLab fallback and digest / sidecar verification)."""
    from update_core import HeadlessUpdateChecker

    class _NoConfig:
        config: dict = {}

        def save_config(self, show_message=False):
            return None

    return HeadlessUpdateChecker(_NoConfig(), version, build_variant="Packages")


def fetch_release_manifest(target: str, app_version: str, limit: int = 8_000_000) -> dict:
    """The manifest asset of release ``v<app_version>``, verified the way ``update_core`` verifies an update (GitHub's
    sha256 digest or the ``.sha256.json`` sidecar, and the exact size). GitHub first, GitLab when GitHub is down;
    the update test feed (``GLOSSARION_UPDATE_TEST_FEED``) replaces both."""
    import hashlib
    from urllib.parse import quote
    import update_core
    checker = _release_checker(app_version)
    tag = "v" + str(app_version).removeprefix("v")
    name = manifest_asset_name(target)
    try:
        try:
            feed = update_core.update_test_feed()
            if feed:
                raws = checker._json(feed + update_core.TEST_FEED_RELEASES)
                raw = next((r for r in raws if isinstance(r, dict) and r.get("tag_name") == tag), None)
                if raw is None:
                    raise ManifestError(ERR_NO_MANIFEST)
            else:
                raw = checker._json(checker.GITHUB_API_URL + "/tags/" + quote(tag, safe=""))
            release = checker._normalise_release(raw, "github")
        except ManifestError:
            raise
        except Exception as exc:
            if not checker._can_fallback(exc):
                raise
            release = checker._gitlab_release_for_tag(tag, hydrate=False)
        matches = [a for a in release.get("assets", []) if a.get("name") == name]
        if len(matches) != 1:
            raise ManifestError(ERR_NO_MANIFEST)
        prepared = checker._prepare_update_asset(matches[0], release)
        if prepared["size"] > limit:
            raise ManifestError(ERR_BAD_MANIFEST.format(detail="too large"))
        digest, chunks, length = hashlib.sha256(), [], 0
        with checker._get(prepared["browser_download_url"], stream=True) as response:
            for chunk in response.iter_content(65536):
                length += len(chunk)
                if length > prepared["size"]:
                    raise ManifestError(ERR_BAD_MANIFEST.format(detail="larger than published"))
                digest.update(chunk)
                chunks.append(chunk)
        if length != prepared["size"] or digest.hexdigest() != prepared["_sha256"]:
            raise ManifestError(ERR_BAD_MANIFEST.format(detail="size or SHA-256 does not match the release"))
        return json.loads(b"".join(chunks))
    except ManifestError:
        raise
    except Exception as exc:
        raise ManifestError(f"{ERR_NO_MANIFEST} ({exc})") from exc


# ---- status -----------------------------------------------------------------------------------------------------

@dataclass
class PackageStatus:
    """What the Packages tab shows for one package. ``state``: built_in / installed / missing / unavailable.
    ``size``: bytes to download now (manifest, else the catalog estimate); ``size_text`` "120 MB" ("" when there is
    nothing to download). ``included_in``: the package that provides this one (PyTorch inside GPU acceleration).
    ``restart_required``: an install or removal finishes at the next start. ``reason``: why it is unavailable or
    another note. ``locked``: mandatory (the app itself)."""

    id: str
    title: str
    purpose: str
    group: str
    state: str
    size: int = 0
    size_text: str = ""
    exact_size: bool = False
    needs_any: tuple = ()
    conflicts: tuple = ()
    included_in: str = ""
    restart_required: bool = False
    active: bool = False
    installable: bool = False
    removable: bool = False
    locked: bool = False
    #: installed, but this release's manifest lists other wheels (an app update): install() brings it up to date
    outdated: bool = False
    version: str = ""
    reason: str = ""

    @property
    def label(self) -> str:
        return STATE_LABELS.get(self.state, self.state)

    @property
    def present(self) -> bool:
        return self.state in (STATE_BUILT_IN, STATE_INSTALLED)

    def to_dict(self) -> dict:
        data = dict(self.__dict__)
        data["needs_any"] = list(self.needs_any)
        data["conflicts"] = list(self.conflicts)
        data["label"] = self.label
        return data


_NVIDIA: List[str] = []


def nvidia_gpu() -> str:
    """The NVIDIA card's name, or '' (tts_voice_setup asks the driver once per run; nothing is imported)."""
    if not _NVIDIA:
        try:
            import tts_voice_setup
            _NVIDIA.append(tts_voice_setup.nvidia_gpu())
        except Exception:
            _NVIDIA.append("")
    return _NVIDIA[0]


def effective_group(package: Package) -> str:
    """The package's group (an NVIDIA card no longer moves anything: PyTorch (CPU) is the default choice)."""
    return package.group


# ---- one entry, two builds: PyTorch (CPU) / PyTorch (GPU) -----------------------------------------------------------

#: the title of the entry that holds a package and its variants (``pytorch`` + ``gpu``)
CHOICE_TITLES = {"pytorch": "PyTorch"}
#: on its own line below the choice when the driver names a card: "NVIDIA GeForce RTX 4090 found"
GPU_FOUND_NOTE = "{gpu} found"
#: the first choice of an entry: none of its builds (choosing it where a build is here offers that build's Remove)
NONE_CHOICE = "none"
NONE_LABEL = "None"


def variants_of(package_id: str) -> List[str]:
    """The ids of the packages offered as other builds of ``package_id`` (``["gpu"]`` for ``pytorch``)."""
    return [p.id for p in CATALOG if p.variant_of == package_id]


def choice_entries(statuses_list: Sequence[PackageStatus]) -> List[tuple]:
    """``statuses`` as the GUIs list them: ``(base, [base, variant...])`` per entry, catalog order, a variant listed
    with its base package and not on its own. A variant that cannot be installed here (``unavailable``: macOS has no
    CUDA) is left out of the choice; a package without variants is ``(status, [status])``."""
    by_id = {s.id: s for s in statuses_list}
    out: List[tuple] = []
    for st in statuses_list:
        try:
            package = get_package(st.id)
        except PackageError:
            out.append((st, [st]))
            continue
        if package.variant_of and package.variant_of in by_id:
            continue
        options = [st] + [by_id[v] for v in variants_of(st.id)
                          if v in by_id and by_id[v].state != STATE_UNAVAILABLE]
        out.append((st, options))
    return out


def chosen_variant(options: Sequence[PackageStatus]) -> str:
    """The choice an entry starts on: the build that is here (installed or built in), else the base package (CPU)."""
    return present_variant(options) or (options[0].id if options else "")


def present_variant(options: Sequence[PackageStatus]) -> str:
    """The build of an entry that is here (installed or built in, not only inside another build), else ``""``."""
    for st in options:
        if st.present and not st.included_in:
            return st.id
    return ""


def _try_manifest(manifest: Optional[Manifest]) -> Optional[Manifest]:
    if manifest is not None:
        return manifest
    try:
        return load_manifest(allow_fetch=False)
    except Exception:
        return None


def _local_voice_status(status: PackageStatus) -> PackageStatus:
    try:
        import tts_voice_setup as setup
        voice = setup.local_voice_status()
    except Exception as exc:
        status.state, status.reason = STATE_UNAVAILABLE, str(exc)
        return status
    if voice.get("ready"):
        status.state, status.removable = STATE_INSTALLED, True
    elif voice.get("installable"):
        status.state, status.installable = STATE_MISSING, True
    elif voice.get("reason") == getattr(setup, "LOCAL_REASON_NO_TORCH", None):
        status.state, status.installable = STATE_MISSING, True   # comes with PyTorch / GPU acceleration
    else:
        status.state = STATE_UNAVAILABLE
    if status.state == STATE_UNAVAILABLE:
        status.reason = str(voice.get("reason") or "")
    return status


def _outdated(package: Package, marker: dict, manifest: Manifest) -> bool:
    have = {str(w.get("sha256", "")).lower() for w in marker.get("wheels") or []}
    provided = _provided_by_needs(package, (), manifest)
    want = {w.sha256 for w in manifest.wheels(package.id) if (w.name.lower(), w.version) not in provided}
    return have != want


def status(package_id: str, manifest: Optional[Manifest] = None) -> PackageStatus:
    get_package(package_id)   # PackageError for an unknown id
    return next(s for s in statuses(manifest) if s.id == package_id)


def statuses(manifest: Optional[Manifest] = None) -> List[PackageStatus]:
    """Every catalog package, in catalog order (the Packages tab, the manga download screen). Reads no network:
    without ``manifest`` the cached or bundled one is used, else the catalog's size estimates."""
    manifest = _try_manifest(manifest)
    phone = on_phone()
    here = os_name()
    result: Dict[str, PackageStatus] = {}
    release = manifest
    for package in CATALOG:
        manifest = ffmpeg_manifest() if package.delegate == "ffmpeg" else release
        st = PackageStatus(package.id, package.title, package.purpose, effective_group(package), STATE_MISSING,
                           needs_any=package.needs_any, conflicts=package.conflicts, locked=package.locked,
                           active=package.id in _ACTIVE)
        if package.delegate == "app":
            st.state = STATE_BUILT_IN
        elif _built_in(package):
            st.state = STATE_BUILT_IN
        elif phone:
            st.state, st.reason = STATE_UNAVAILABLE, ERR_PHONE
        elif here not in package.platforms or (package.delegate == "ffmpeg" and not manifest.has(package.id)):
            st.state, st.reason = STATE_UNAVAILABLE, ERR_PLATFORM.format(title=package.title)
        elif package.delegate == "local_voice":
            _local_voice_status(st)
        else:
            marker = read_marker(package.id)
            if marker:
                st.state, st.removable, st.version = STATE_INSTALLED, True, str(marker.get("app_version") or "")
                if manifest is not None and manifest.has(package.id):
                    st.outdated = _outdated(package, marker, manifest)
                    st.installable = st.outdated
            elif manifest is not None and not manifest.has(package.id):
                st.state, st.reason = STATE_UNAVAILABLE, ERR_NOT_IN_MANIFEST.format(title=package.title)
            else:
                st.installable = True
            if read_marker(package.id, pending=True):
                st.restart_required, st.reason = True, RESTART_NOTE
            if package.id in _REMOVED_ACTIVE:
                st.restart_required, st.reason = True, RESTART_NOTE
        if st.state == STATE_MISSING and package.delegate in ("", "ffmpeg"):
            if manifest is not None and manifest.has(package.id):
                st.size, st.exact_size = manifest.total_size(package.id), True
            else:
                st.size = package.approx_size
        elif st.state == STATE_MISSING:
            st.size = package.approx_size
        st.size_text = format_size(st.size) if st.size else ""
        result[package.id] = st
    # PyTorch (CPU) is part of GPU acceleration: shown as present with it, never installed beside it
    for package in CATALOG:
        st = result[package.id]
        for other in package.conflicts:
            other_status = result.get(other)
            if other_status and other_status.present and st.state == STATE_MISSING:
                st.state, st.included_in, st.installable = other_status.state, other, False
                st.size, st.size_text = 0, ""
                st.reason = ERR_INCLUDED.format(other=other_status.title, title=package.title)
    return [result[p.id] for p in CATALOG]


def missing_for(package_ids: Iterable[str], manifest: Optional[Manifest] = None) -> List[PackageStatus]:
    """The packages among ``package_ids`` that are not here yet (the manga panel asks for ``["manga"]``)."""
    wanted = set(package_ids)
    return [s for s in statuses(manifest) if s.id in wanted and not s.present]


# ---- the words every GUI shows (PySide6 Packages tab, Flet Packages section; the Rust app uses the same) ------------

PACKAGES_INTRO = "Parts of Glossarion you can add or remove. Install only what you use."
REMOVE_TEXT = "Its files are deleted. You can install it again later."
INSTALLED_NOTE = "{names} installed."
REMOVED_NOTE = "{title} removed."


def _title_of(package_id: str) -> str:
    try:
        return get_package(package_id).title
    except PackageError:
        return package_id


def install_question(plan: "InstallPlan", title_of: Optional[Callable[[str], str]] = None) -> tuple:
    """``(title, text)`` of the question asked before an install downloads anything: the download size, what comes
    with the chosen packages and what goes, e.g. ``("Install Hugging Face models?", "Downloads 300 MB. Hugging Face
    models needs PyTorch (CPU), so that is installed too.")``."""
    title_of = title_of or _title_of
    added = list(getattr(plan, "added", None) or [])
    chosen = [title_of(i) for i in getattr(plan, "ids", None) or [] if i not in added]
    parts = [f"Downloads {plan.total_text}."]
    if added:
        parts.append(f"{', '.join(chosen) or 'It'} needs {', '.join(title_of(i) for i in added)}, "
                     "so that is installed too.")
    replaced = [title_of(i) for i in getattr(plan, "replaced", None) or []]
    if replaced:
        parts.append(f"{', '.join(replaced)} is removed.")
    return f"Install {', '.join(chosen)}?", " ".join(parts)


def remove_question(package_id: str, title_of: Optional[Callable[[str], str]] = None) -> tuple:
    """``(title, text)`` of the question asked before a package is removed."""
    return f"Remove {(title_of or _title_of)(package_id)}?", REMOVE_TEXT


# ---- what the manga settings need (the manga download screen of every GUI, the Rust app's MangaDepsGate) -----------

#: the packages the manga translator needs on a computer (onnxruntime, OpenCV, RapidOCR)
MANGA_PACKAGES = ("manga",)
MANGA_GATE_TITLE = "Manga needs a few downloads first"
MANGA_GATE_CHECKING = "Checking what is installed…"
MANGA_GATE_BUTTON = "Download dependencies"
MANGA_GATE_KEPT = "Finished files are kept; the download resumes where it stopped."
MANGA_GATE_STOPPED = "Download cancelled. " + MANGA_GATE_KEPT
MANGA_GATE_HINT = ("To download less (or nothing), open Manga Options and choose image-edit (API) cleaning, a cloud "
                   "OCR, or a smaller detector.")


def manga_gate_intro(total_bytes: int, phone: bool = False) -> str:
    """The download screen's explanation with the total still to download."""
    where, press = ("this device", "tap") if phone else ("this computer", "click")
    return (f"Your current manga settings run these on {where}. They are not part of the app download. About "
            f"{format_size(int(total_bytes or 0))} will be downloaded into the app's data folder; nothing is "
            f"downloaded until you {press} the button.")


@dataclass
class NeedItem:
    """One line of the manga download screen: a package (``kind`` "package") or a local model ("model")."""

    kind: str
    id: str
    name: str
    description: str = ""
    size: int = 0
    installed: bool = False


@dataclass
class MangaNeeds:
    """``items``: everything the settings need (installed ones too, like the Rust list). ``restart``: a package was
    installed in this run but needs a restart. ``download_bytes``: what is left to download."""

    items: List[NeedItem] = field(default_factory=list)
    restart: bool = False
    packages_dir: str = ""
    models_dir: str = ""

    @property
    def missing(self) -> List[NeedItem]:
        return [item for item in self.items if not item.installed]

    @property
    def download_bytes(self) -> int:
        return sum(int(item.size or 0) for item in self.missing)

    @property
    def ready(self) -> bool:
        return not self.missing and not self.restart


def manga_needs(config: Optional[dict], *, package_statuses: Optional[Iterable[PackageStatus]] = None,
                packages_folder: str = "", models_module: Any = None) -> MangaNeeds:
    """What a manga run with ``config`` needs, each item marked installed or not (blocking: run it off the UI thread).

    ``package_statuses``: the :func:`statuses` to take the :data:`MANGA_PACKAGES` from (None: no packages, e.g. a
    phone, where they are built in). ``models_module``: the ``manga_models`` registry (None: import it; False: no
    models); its ``required_models(config)`` are listed after the packages."""
    needs = MangaNeeds(packages_dir=str(packages_folder or ""))
    for st in package_statuses or []:
        if st.id not in MANGA_PACKAGES:
            continue
        needs.items.append(NeedItem("package", st.id, st.title, st.purpose, int(st.size or 0), bool(st.present)))
        if st.present and st.restart_required:
            needs.restart = True
    if models_module is None:
        try:
            models_module = importlib.import_module("manga_models")
        except Exception:
            models_module = False
    if not models_module:
        return needs
    seen = set()
    for spec in models_module.required_models(dict(config or {})):
        if spec.key in seen:
            continue
        seen.add(spec.key)
        needs.items.append(NeedItem("model", spec.key, str(spec.title), str(getattr(spec, "description", "") or ""),
                                    int(spec.size or 0), bool(models_module.is_installed(spec))))
        if not needs.models_dir:
            try:
                needs.models_dir = os.path.dirname(str(models_module.cache_dir(spec.cache_env)))
            except Exception:
                pass
    return needs


# ---- planning -----------------------------------------------------------------------------------------------------

@dataclass
class InstallPlan:
    """``ids``: what will be installed, in order (needed packages first). ``added``: ids added because a chosen
    package needs them. ``replaced``: installed ids removed afterwards (PyTorch when GPU acceleration comes).
    ``skipped``: chosen ids already here. ``wheels``: per id, the wheels to download. ``total_bytes``."""

    ids: List[str]
    added: List[str] = field(default_factory=list)
    replaced: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    wheels: Dict[str, List[Wheel]] = field(default_factory=dict)
    total_bytes: int = 0

    @property
    def total_text(self) -> str:
        return format_size(self.total_bytes)


def plan_install(package_ids: Sequence[str], manifest: Optional[Manifest] = None,
                 default_provider: str = "pytorch") -> InstallPlan:
    """Check a selection and work out the downloads (no network unless the manifest must be fetched)."""
    if on_phone():
        raise PackageUnavailable(ERR_PHONE)
    wanted = []
    for package_id in package_ids:
        package = get_package(package_id)
        if package.locked or package_id in wanted:
            continue
        wanted.append(package_id)
    current = {s.id: s for s in statuses(manifest)}
    plan = InstallPlan(ids=[])
    chosen: List[str] = []
    for package_id in wanted:
        st = current[package_id]
        if st.present and not st.included_in and not st.outdated:
            plan.skipped.append(package_id)
            continue
        if st.included_in:
            raise PackageConflict(ERR_INCLUDED.format(other=current[st.included_in].title, title=st.title))
        if st.state == STATE_UNAVAILABLE:
            raise PackageUnavailable(st.reason or ERR_PLATFORM.format(title=st.title))
        chosen.append(package_id)
    for package_id in chosen:
        package = get_package(package_id)
        for other in package.conflicts:
            if other in chosen:
                raise PackageConflict(ERR_CONFLICT.format(title=package.title, other=get_package(other).title))
    # needs: one of the alternatives must be here or chosen; else the default provider is added
    for package_id in list(chosen):
        package = get_package(package_id)
        if not package.needs_any:
            continue
        if any(current[o].present or o in chosen for o in package.needs_any):
            continue
        provider = default_provider if default_provider in package.needs_any else package.needs_any[0]
        if current[provider].state == STATE_UNAVAILABLE:
            raise PackageUnavailable(current[provider].reason)
        chosen.insert(0, provider)
        plan.added.append(provider)
    chosen.sort(key=lambda i: (0 if any(i in get_package(c).needs_any for c in chosen) else 1, _priority(i)))
    plan.ids = chosen
    needs_manifest = [i for i in chosen if not get_package(i).delegate]
    if needs_manifest:
        manifest = manifest or load_manifest()
    for package_id in chosen:
        package = get_package(package_id)
        for old in package.replaces:
            if read_marker(old):
                plan.replaced.append(old)
        if package.delegate == "ffmpeg":
            plan.wheels[package_id] = ffmpeg_manifest().wheels(package_id)
            plan.total_bytes += sum(w.size for w in plan.wheels[package_id])
            continue
        if package.delegate:
            plan.total_bytes += package.approx_size
            continue
        if not manifest.has(package_id):
            raise PackageUnavailable(ERR_NOT_IN_MANIFEST.format(title=package.title))
        provided = _provided_by_needs(package, chosen, manifest)
        wheels = [w for w in manifest.wheels(package_id) if (w.name.lower(), w.version) not in provided]
        plan.wheels[package_id] = wheels
        plan.total_bytes += sum(w.size for w in wheels)
    return plan


def _provided_by_needs(package: Package, chosen: Sequence[str], manifest: Manifest) -> set:
    """(name, version) of the wheels a needed package already brings (installed, or in this same selection)."""
    provided = set()
    for other in package.needs_any:
        marker = read_marker(other)
        if marker:
            provided.update((str(w.get("name", "")).lower(), str(w.get("version", "")))
                            for w in marker.get("wheels") or [])
        elif other in chosen:
            provided.update((w.name.lower(), w.version) for w in manifest.wheels(other))
    return provided


# ---- install / remove ------------------------------------------------------------------------------------------

@dataclass
class InstallProgress:
    """One progress report (called on the installing thread). ``phase``: 'download', 'verify', 'unpack' or 'done'.
    ``done_bytes`` / ``total_bytes`` cover the whole install; ``file_done`` / ``file_total`` the current file;
    ``index`` / ``count`` number the files of ``package_id``."""

    package_id: str
    phase: str
    filename: str = ""
    done_bytes: int = 0
    total_bytes: int = 0
    file_done: int = 0
    file_total: int = 0
    bytes_per_sec: float = 0.0
    index: int = 0
    count: int = 0

    @property
    def fraction(self) -> float:
        return min(1.0, self.done_bytes / self.total_bytes) if self.total_bytes > 0 else 0.0

    @property
    def percent(self) -> int:
        return int(self.fraction * 100)

    @property
    def text(self) -> str:
        title = get_package(self.package_id).title if self.package_id in {p.id for p in CATALOG} else self.package_id
        if self.phase == "unpack":
            return f"{title}: unpacking"
        if self.phase == "done":
            return f"{title}: done"
        speed = f", {format_size(int(self.bytes_per_sec))}/s" if self.bytes_per_sec > 0 else ""
        return (f"{title}: {format_size(self.done_bytes)} of {format_size(self.total_bytes)}"
                f" ({self.percent}%{speed})")


@dataclass
class InstallResult:
    """``installed``: ids now installed (live or after restart). ``live``: ids usable in this run already (re-run the
    feature probes). ``removed``: ids removed (replaced). ``restart_required``: restart to finish."""

    installed: List[str] = field(default_factory=list)
    live: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    restart_required: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _wheel_complete(path: str, wheel: Wheel) -> bool:
    try:
        if os.path.getsize(path) != wheel.size:
            return False
        from verified_download import sha256_file
        return sha256_file(path) == wheel.sha256
    except OSError:
        return False


def _merge_tree(source: str, target: str) -> None:
    os.makedirs(target, exist_ok=True)
    for entry in os.listdir(source):
        src, dst = os.path.join(source, entry), os.path.join(target, entry)
        if os.path.isdir(src) and os.path.isdir(dst):
            _merge_tree(src, dst)
        else:
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            os.replace(src, dst)


def unpack_wheel(archive: str, folder: str) -> None:
    """Unpack a wheel into a site folder (``update_core.safe_extract_zip``: no absolute or parent paths); a wheel's
    ``<dist>.data/purelib`` and ``platlib`` join the folder, its scripts and headers are dropped."""
    from update_core import safe_extract_zip
    safe_extract_zip(archive, folder)
    for entry in os.listdir(folder):
        data = os.path.join(folder, entry)
        if entry.endswith(".data") and os.path.isdir(data):
            for part in ("purelib", "platlib"):
                if os.path.isdir(os.path.join(data, part)):
                    _merge_tree(os.path.join(data, part), folder)
            shutil.rmtree(data, ignore_errors=True)


def _unpack(package: Package, archive: str, folder: str) -> None:
    if package.delegate == "ffmpeg":
        import ffmpeg_deps
        try:
            ffmpeg_deps.unpack(archive, folder)
        except ffmpeg_deps.BadBinary as exc:
            raise PackageError(ERR_CHECKSUM.format(filename=os.path.basename(archive))) from exc
    else:
        unpack_wheel(archive, folder)


def _folder_size(folder: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def _write_marker(path: str, data: dict) -> None:
    from app_paths import _atomic_json_write
    _atomic_json_write(path, data)


def _install_wheels(package: Package, wheels: List[Wheel], report, cancel, offset: int, total: int) -> dict:
    """Download, verify and unpack ``wheels`` into the staging folder; returns the marker to write."""
    from verified_download import (ChecksumMismatch, DownloadCancelled, ModelDownloadError, download_file)
    root = packages_dir()
    downloads = os.path.join(root, DOWNLOADS_DIRNAME)
    os.makedirs(downloads, exist_ok=True)
    done = offset
    files = []
    for index, wheel in enumerate(wheels, 1):
        target = os.path.join(downloads, wheel.filename)
        if not _wheel_complete(target, wheel):
            if os.path.exists(target):
                os.remove(target)

            def on_bytes(progress, _wheel=wheel, _index=index, _base=done):
                report(InstallProgress(package.id, progress.phase if progress.phase != "done" else "verify",
                                       _wheel.filename, _base + progress.downloaded, total, progress.downloaded,
                                       _wheel.size, progress.bytes_per_sec, _index, len(wheels)))

            try:
                download_file(wheel.filename, package.id, wheel.size, wheel.sha256, target, wheel.url,
                              report=on_bytes, cancel=cancel, chunk_size=DOWNLOAD_CHUNK)
            except DownloadCancelled as exc:
                raise PackageCancelled(ERR_CANCELLED) from exc
            except ChecksumMismatch as exc:
                raise PackageError(ERR_CHECKSUM.format(filename=wheel.filename)) from exc
            except ModelDownloadError as exc:
                raise PackageError(str(exc)) from exc
        done += wheel.size
        report(InstallProgress(package.id, "verify", wheel.filename, done, total, wheel.size, wheel.size, 0.0,
                               index, len(wheels)))
        files.append(target)
    from verified_download import cancelled as is_cancelled
    if is_cancelled(cancel):
        raise PackageCancelled(ERR_CANCELLED)
    report(InstallProgress(package.id, "unpack", "", done, total, 0, 0, 0.0, len(wheels), len(wheels)))
    staging = os.path.join(root, STAGING_DIRNAME, package.id)
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    for path in files:
        _unpack(package, path, staging)
    modules = top_level_modules(staging)
    return {"schema_version": SCHEMA_VERSION, "id": package.id, "target": current_target(),
            "app_version": _app_version(), "installed_at": time.time(),
            "wheels": [{"name": w.name, "version": w.version, "sha256": w.sha256, "size": w.size} for w in wheels],
            "modules": modules, "dll_dirs": dll_folders(staging) if os_name() == "windows" else [],
            "size_on_disk": _folder_size(staging), "_staging": staging, "_files": files}


def _place(package: Package, marker: dict) -> tuple:
    """Move the staged package in (or beside, as pending, when the old copy is loaded). ``(live, restart)``."""
    root = packages_dir()
    staging = marker.pop("_staging")
    files = marker.pop("_files")
    current = os.path.join(root, package.id)
    loaded = package.id in _ACTIVE and _module_folder_loaded(current)
    clash = [m for m in marker["modules"] if m in sys.modules
             and not _under(getattr(sys.modules[m], "__file__", "") or "", current)]
    if not loaded:
        # the old copy is in use by another running Glossarion: the new one waits as pending too
        loaded = not _move_aside(current)
        if not loaded and os.path.exists(_marker_path(package.id)):
            os.remove(_marker_path(package.id))
    if loaded:
        pending = current + PENDING_SUFFIX
        shutil.rmtree(pending, ignore_errors=True)
        os.replace(staging, pending)
        _write_marker(_marker_path(package.id, pending=True), marker)
        live, restart = False, True
    else:
        os.replace(staging, current)
        _write_marker(_marker_path(package.id), marker)   # last: the package counts as installed from here on
        _REMOVED_ACTIVE.discard(package.id)
        restart = bool(clash)
        live = not restart
        if live and not package.delegate:   # programs (ffmpeg) are started, not imported
            _ACTIVE[package.id] = current
            _sync_import_path()
    for path in files:
        try:
            os.remove(path)
        except OSError:
            pass
    return live, restart


def _install_local_voice(report, cancel, offset, total) -> None:
    import tts_voice_setup as setup
    from verified_download import cancelled as is_cancelled
    if is_cancelled(cancel):
        raise PackageCancelled(ERR_CANCELLED)

    def progress(done, size):
        report(InstallProgress("local_voice", "download", "", offset + int(done), max(total, offset + abs(size)),
                               int(done), abs(size)))

    try:
        setup.install_local_engine(progress=progress)
    except Exception as exc:
        raise PackageError(str(exc)) from exc


_BUSY = threading.Lock()


def install(package_ids: Sequence[str], progress: Optional[Callable[[InstallProgress], Any]] = None,
            cancel: Any = None, manifest: Optional[Manifest] = None) -> InstallResult:
    """Install ``package_ids`` (and what they need). Blocking: run it on a worker thread. ``progress`` gets
    :class:`InstallProgress`; ``cancel`` is a ``threading.Event`` or a callable returning True to stop (raises
    :class:`PackageCancelled`; the next install resumes). Raises :class:`PackageError` subclasses with the text to
    show."""
    if not _BUSY.acquire(blocking=False):
        raise PackageError(ERR_BUSY)
    try:
        plan = plan_install(package_ids, manifest)
        result = InstallResult()
        report = progress or (lambda _p: None)
        done = 0
        for package_id in plan.ids:
            package = get_package(package_id)
            if package.delegate == "local_voice":
                _install_local_voice(report, cancel, done, plan.total_bytes)
                result.installed.append(package_id)
                done += package.approx_size
                continue
            wheels = plan.wheels.get(package_id, [])
            marker = _install_wheels(package, wheels, report, cancel, done, plan.total_bytes)
            done += sum(w.size for w in wheels)
            if not marker["modules"] and wheels and not package.delegate:
                raise PackageError(ERR_INCOMPLETE.format(title=package.title))
            with _LOCK:
                live, restart = _place(package, marker)
            result.installed.append(package_id)
            if live:
                result.live.append(package_id)
            result.restart_required |= restart
            report(InstallProgress(package_id, "done", "", done, plan.total_bytes))
        for old in plan.replaced:
            if old in result.installed:
                continue
            removed = _remove_one(get_package(old))
            result.removed.append(old)
            result.restart_required |= removed
        if result.live:
            _BUNDLE_CACHE.clear()
        return result
    finally:
        _BUSY.release()


def _remove_one(package: Package) -> bool:
    """Remove an installed package; True when the restart finishes it (its files are in use)."""
    root = packages_dir()
    folder = os.path.join(root, package.id)
    for pending in (True, False):
        try:
            os.remove(_marker_path(package.id, pending))
        except FileNotFoundError:
            pass
    shutil.rmtree(folder + PENDING_SUFFIX, ignore_errors=True)
    with _LOCK:
        loaded = package.id in _ACTIVE and _module_folder_loaded(folder)
        if package.id in _ACTIVE and not loaded:
            del _ACTIVE[package.id]
            _sync_import_path()
        if loaded:
            _REMOVED_ACTIVE.add(package.id)
            return True   # the folder goes at the next start (activate removes folders without a marker)
    if _move_aside(folder):
        return False
    with _LOCK:
        _REMOVED_ACTIVE.add(package.id)   # in use by another running Glossarion: deleted at a later start
    return True


def remove(package_ids: Sequence[str]) -> InstallResult:
    """Remove installed packages. Refused (:class:`PackageConflict`) while another installed package needs one of
    them and nothing else provides it. ``restart_required`` when a removed package is loaded in this run."""
    result = InstallResult()
    ids = [i for i in dict.fromkeys(package_ids)]
    current = {s.id: s for s in statuses()}
    for package_id in ids:
        package = get_package(package_id)
        st = current[package_id]
        if st.state == STATE_BUILT_IN and not st.included_in:
            raise PackageConflict(ERR_BUILT_IN_REMOVE.format(title=package.title))
    # PyTorch (CPU) shown as part of GPU acceleration goes with it
    remaining = {i for i, s in current.items() if s.present and i not in ids and s.included_in not in ids}
    for other_id in sorted(remaining):
        other = get_package(other_id)
        if other.needs_any and not any(o in remaining for o in other.needs_any) \
                and any(o in ids for o in other.needs_any):
            needed = next(o for o in other.needs_any if o in ids)
            raise PackageConflict(ERR_NEEDED_BY.format(needed_by=other.title, title=get_package(needed).title))
    for package_id in ids:
        package = get_package(package_id)
        if current[package_id].state != STATE_INSTALLED or current[package_id].included_in:
            continue
        if package.delegate == "local_voice":
            result.restart_required |= _remove_local_voice()
        else:
            result.restart_required |= _remove_one(package)
        result.removed.append(package_id)
    return result


def _remove_local_voice() -> bool:
    import tts_voice_setup as setup
    loaded = any(name in sys.modules for name in ("qwen_tts", "faster_qwen3_tts"))
    if loaded:
        return True
    for folder in (setup.engine_dir(), setup.gpu_dir()):
        shutil.rmtree(folder, ignore_errors=True)
    return False


# ---- self-test ----------------------------------------------------------------------------------------------------

def tiny_png() -> bytes:
    """A valid 1x1 RGBA PNG (the cv2.imdecode smoke), built with zlib."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00\xff"))
            + chunk(b"IEND", b""))


def _version_of(module) -> str:
    return str(getattr(module, "__version__", "") or "?")


def _smoke_manga() -> str:
    import onnxruntime
    providers = onnxruntime.get_available_providers()
    import numpy
    import cv2
    import safe_image  # the app's only way to cv2.imdecode (tests/test_cv2_decode_gate.py)
    image = safe_image.cv2_imdecode(numpy.frombuffer(tiny_png(), numpy.uint8), cv2.IMREAD_COLOR)
    if image is None or tuple(image.shape[:2]) != (1, 1):
        raise RuntimeError("cv2.imdecode could not read a 1x1 PNG")
    importlib.import_module("rapidocr_onnxruntime")
    return f"onnxruntime {_version_of(onnxruntime)} ({', '.join(providers)}), OpenCV {_version_of(cv2)}"


def _smoke_torch() -> str:
    import torch
    total = float((torch.tensor([1.0, 2.0]) + 1).sum())
    if total != 5.0:
        raise RuntimeError(f"torch tensor add gave {total}")
    return f"torch {torch.__version__}"


def _smoke_gpu() -> str:
    text = _smoke_torch()
    import torch
    if not getattr(torch.version, "cuda", None):
        raise RuntimeError(f"torch {torch.__version__} has no CUDA")
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA device"
    import onnxruntime
    providers = onnxruntime.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"onnxruntime {onnxruntime.__version__} has no CUDAExecutionProvider")
    return f"{text}, CUDA {torch.version.cuda} ({device}), onnxruntime {onnxruntime.__version__}"


def _smoke_huggingface() -> str:
    import transformers
    import diffusers
    import safetensors  # noqa: F401
    return f"transformers {_version_of(transformers)}, diffusers {_version_of(diffusers)}"


def _smoke_qa() -> str:
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    TfidfVectorizer().fit(["one chapter", "another chapter"])
    import sentence_transformers
    import deep_translator  # noqa: F401
    return f"sentence-transformers {_version_of(sentence_transformers)}, scikit-learn {_version_of(sklearn)}"


def _smoke_argos() -> str:
    import argostranslate.translate  # noqa: F401
    import argostranslate
    return f"argostranslate {_version_of(argostranslate)}"


def _smoke_local_voice() -> str:
    import importlib.util
    import tts_voice_setup
    tts_voice_setup.use_engine_dir()
    if importlib.util.find_spec("qwen_tts") is None:
        raise RuntimeError("qwen_tts cannot be found")
    return "qwen_tts found"


def _smoke_ffmpeg() -> str:
    import video_media
    return ", ".join(video_media.FfmpegBackend().versions())


SMOKES: Dict[str, Callable[[], str]] = {
    "manga": _smoke_manga, "gpu": _smoke_gpu, "pytorch": _smoke_torch, "huggingface": _smoke_huggingface,
    "qa_truncation": _smoke_qa, "argos": _smoke_argos, "local_voice": _smoke_local_voice,
    "ffmpeg": _smoke_ffmpeg,
}


def _smoke_modules(package: Package) -> str:
    versions = []
    for name in package.modules:
        module = importlib.import_module(name)
        versions.append(f"{name} {_version_of(module)}")
    return ", ".join(versions)


def run_selftest(package_ids: Optional[Sequence[str]] = None) -> Dict[str, dict]:
    """``{id: {"ok": bool, "detail": str, "state": str}}``: each package imported and smoke-tested in this process
    (call :func:`activate` first). Without ids: every package that is built in or installed."""
    current = {s.id: s for s in statuses()}
    if package_ids:
        ids = [i for i in package_ids if i != "app"]
    else:
        ids = [i for i, s in current.items() if s.present and i != "app" and not s.included_in]
    results: Dict[str, dict] = {}
    for package_id in ids:
        try:
            package = get_package(package_id)
            smoke = SMOKES.get(package_id) or (lambda p=package: _smoke_modules(p))
            detail = smoke()
            results[package_id] = {"ok": True, "detail": detail, "state": current[package_id].state}
        except BaseException as exc:   # a DLL failure can raise SystemError or OSError; never stop the others
            if isinstance(exc, KeyboardInterrupt):
                raise
            results[package_id] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}",
                                   "state": current[package_id].state if package_id in current else "unknown"}
    return results


# ---- command line --------------------------------------------------------------------------------------------------

def _emit(data, out: Optional[str]) -> None:
    text = json.dumps(data, indent=1, sort_keys=True)
    if out:
        with open(out, "w", encoding="utf-8") as stream:
            stream.write(text + "\n")
    stream = sys.stdout
    if stream is not None:
        try:
            stream.write(text + "\n")
            stream.flush()
        except Exception:
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m runtime_packages`` ``--selftest [ids]`` | ``--list`` | ``--install ids`` | ``--remove ids``,
    with ``--manifest PATH`` and ``--out PATH`` (JSON there as well as on stdout). Exit 0 on success."""
    import argparse
    parser = argparse.ArgumentParser(prog="runtime_packages")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selftest", nargs="*", metavar="ID")
    group.add_argument("--list", action="store_true")
    group.add_argument("--install", nargs="+", metavar="ID")
    group.add_argument("--remove", nargs="+", metavar="ID")
    parser.add_argument("--manifest")
    parser.add_argument("--out")
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    activate()
    manifest = load_manifest(path=args.manifest) if args.manifest else None
    try:
        if args.list:
            _emit({"folder": packages_dir(), "target": current_target(),
                   "packages": [s.to_dict() for s in statuses(manifest)]}, args.out)
            return 0
        if args.install:
            json_progress = bool(os.environ.get(PROGRESS_ENV))
            last_sent = [0.0, ""]

            def show(p: InstallProgress):
                if sys.stderr is None:
                    return
                if json_progress:
                    # the setup installer reads these lines (rust/engine glossarion-setup); a download tick is
                    # sent at most five times a second, every phase change at once
                    now = time.monotonic()
                    key = f"{p.package_id}/{p.phase}/{p.filename}"
                    if key != last_sent[1] or now - last_sent[0] >= 0.2 or p.done_bytes >= p.total_bytes:
                        last_sent[0], last_sent[1] = now, key
                        print(PROGRESS_LINE + json.dumps(dataclasses.asdict(p)), file=sys.stderr, flush=True)
                elif p.phase in ("unpack", "done"):
                    print(p.text, file=sys.stderr)
            result = install(args.install, progress=show, manifest=manifest)
            _emit(result.to_dict(), args.out)
            return 0
        if args.remove:
            _emit(remove(args.remove).to_dict(), args.out)
            return 0
        results = run_selftest(args.selftest or None)
        _emit({"target": current_target(), "packages": results}, args.out)
        return 0 if results and all(r["ok"] for r in results.values()) else 1
    except PackageError as exc:
        _emit({"error": str(exc)}, args.out)
        return 1


def handle_package_flags(argv: Optional[Sequence[str]] = None) -> Optional[int]:
    """For the app's entry points, before any GUI import: when ``argv`` carries ``--package-selftest [ids]``,
    ``--package-install ids``, ``--package-remove ids`` or ``--package-list`` (with ``--package-manifest PATH`` /
    ``--package-out PATH``), run it and return the exit code; else None (start the app normally)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    mapping = {SELFTEST_FLAG: "--selftest", INSTALL_FLAG: "--install", REMOVE_FLAG: "--remove", LIST_FLAG: "--list",
               MANIFEST_FLAG: "--manifest", OUT_FLAG: "--out"}
    if not any(flag in argv for flag in (SELFTEST_FLAG, INSTALL_FLAG, REMOVE_FLAG, LIST_FLAG)):
        return None
    start = min(argv.index(flag) for flag in mapping if flag in argv)
    try:
        return main([mapping.get(arg, arg) for arg in argv[start:]])
    except SystemExit:
        raise
    except BaseException:
        # a windowed build would show the error in a dialog and wait for a click (an unattended run hangs)
        import traceback
        text = traceback.format_exc()
        if sys.stderr is not None:
            try:
                sys.stderr.write(text)
                sys.stderr.flush()
            except Exception:
                pass
        try:
            _emit({"error": text.strip().splitlines()[-1]}, _cli_out(argv))
        except Exception:
            pass
        return 1


def _cli_out(argv: Sequence[str]) -> Optional[str]:
    """The ``--package-out`` path of a package command line, if any."""
    if OUT_FLAG in argv:
        i = list(argv).index(OUT_FLAG)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import runtime_packages as _module   # one copy of the module state, also for code that imports it by name
    raise SystemExit(_module.main())
