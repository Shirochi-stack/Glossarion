"""Host tests for the manga download screen (``ui/tools/manga/deps_gate.py``, the Rust app's MangaDepsGate).

* ``services.packages.manga_needs``: the ``manga`` package (computers only) and the local models
  ``manga_models.required_models`` lists for the settings, installed ones included;
* the screen: the Rust words, the itemised list with sizes, nothing downloads before the button, one bar for the
  package install and the model downloads with Cancel, the error / cancelled notes, the restart note;
* ``MangaScreen``: the gate replaces the tabs only when something is missing, Manga Options opens the Settings tab
  with Back, and the tabs open once everything is here.

Fakes: a ``manga_models``-like registry and a ``ModelManager``-like downloader, and a ``PackageService`` over a fake
``runtime_packages``; nothing is downloaded.

Run from src/mobile with the mobile venv:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_manga_deps_gate_flet.py
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


needs_flet = pytest.mark.skipif(not (_has("flet") and _has("msgpack")), reason="flet / msgpack not installed")
needs_core = pytest.mark.skipif(not _has("runtime_packages"), reason="runtime_packages not importable")

MB = 1024 * 1024


def _load(name: str, filename: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------

class FakeModels:
    """``manga_models``: two required models (detector + inpainter); ``cloud`` settings need none."""

    def __init__(self, tmp_path):
        self.root = tmp_path / "models"
        self.installed: set = set()
        self.specs = [
            types.SimpleNamespace(key="rtdetr", title="RT-DETR detector", description="Finds speech bubbles.",
                                  size=40 * MB, cache_env="BUBBLE_CACHE_DIR"),
            types.SimpleNamespace(key="lama", title="LaMa inpainter", description="Cleans the text away.",
                                  size=200 * MB, cache_env="MODEL_CACHE_DIR"),
        ]

    def required_models(self, config):
        return [] if config.get("cloud") else list(self.specs)

    def is_installed(self, spec):
        return spec.key in self.installed

    def cache_dir(self, env):
        return str(self.root / env)


class FakeManager:
    """``services.manga.ModelManager``: downloads report two progress steps; ``fail`` / ``cancel`` script it."""

    available = False  # the tabs' model rows (not what these tests cover)

    def __init__(self, models):
        self.module = models
        self.downloads: list = []
        self.fail = ""
        self.cancelled: list = []
        self.hold = threading.Event()
        self.hold.set()

    def download(self, model_id, on_progress=None):
        from glossarion_mobile.services.manga import ModelEntry

        spec = next(s for s in self.module.specs if s.key == model_id)
        self.downloads.append(model_id)
        on_progress(ModelEntry(model_id, spec.title, size=spec.size, status="downloading", progress=0.5))
        self.hold.wait(5)
        if model_id in self.cancelled:
            return ModelEntry(model_id, spec.title, size=spec.size, status="error", error="Cancelled · Download resumes")
        if self.fail:
            return ModelEntry(model_id, spec.title, size=spec.size, status="error", error=self.fail)
        self.module.installed.add(model_id)
        return ModelEntry(model_id, spec.title, size=spec.size, status="ready")

    def cancel(self, model_id):
        self.cancelled.append(model_id)
        self.hold.set()
        return True


class FakeRuntime:
    """The ``runtime_packages`` surface ``PackageService`` / ``manga_needs`` use."""

    def __init__(self, rp, *, manga="missing", phone=False):
        self.rp = rp
        self.manga = manga
        self.phone = phone
        self.restart = False
        self.installs: list = []
        self.RESTART_NOTE = rp.RESTART_NOTE
        self.PackageError = rp.PackageError
        self.get_package = rp.get_package
        self.format_size = rp.format_size

    def on_phone(self):
        return self.phone

    def packages_dir(self):
        return "C:/data/packages/cp313-win_amd64"

    def statuses(self):
        package = self.rp.get_package("manga")
        st = self.rp.PackageStatus("manga", package.title, package.purpose, "recommended", self.manga,
                                   size=95 * MB if self.manga == "missing" else 0, installable=self.manga == "missing")
        st.restart_required = self.restart
        return [st]

    def install(self, ids, progress=None, cancel=None):
        self.installs.append(list(ids))
        progress(self.rp.InstallProgress("manga", "download", "onnxruntime.whl", 50 * MB, 95 * MB))
        self.manga = "installed"
        return self.rp.InstallResult(installed=list(ids), live=list(ids))


class _Ctx:
    def __init__(self, config=None):
        self.config = dict(config or {})
        self.page = None
        self.extras: dict = {}
        self.pushed: list = []

    def config_snapshot(self):
        return dict(self.config)

    async def io(self, fn, *args):
        return await asyncio.to_thread(fn, *args)

    def spawn(self, coro):
        return asyncio.ensure_future(coro)

    def push(self, *controls):
        self.pushed.extend(controls)

    def say(self, message):
        self.extras.setdefault("said", []).append(message)


def _texts(control) -> list:
    out = []

    def walk(node):
        if node is None or isinstance(node, str):
            return
        for attr in ("value", "content", "label", "tooltip"):
            value = getattr(node, attr, None)
            if isinstance(value, str):
                out.append(value)
        for attr in ("content", "title", "leading", "trailing"):
            walk(getattr(node, attr, None))
        for child in getattr(node, "controls", None) or []:
            walk(child)

    walk(control)
    return out


def _find(control, prefix):
    found = []

    def walk(node):
        if node is None or isinstance(node, str):
            return
        if str(getattr(node, "key", "") or "").startswith(prefix):
            found.append(node)
        for attr in ("content", "title", "leading", "trailing"):
            walk(getattr(node, attr, None))
        for child in getattr(node, "controls", None) or []:
            walk(child)

    walk(control)
    return found


def _gate(tmp_path, *, manga="missing", phone=False, config=None):
    from glossarion_mobile.services.packages import PackageService
    from glossarion_mobile.ui.tools.manga.deps_gate import MangaDepsGate

    rp = importlib.import_module("runtime_packages")
    runtime = FakeRuntime(rp, manga=manga, phone=phone)
    models = FakeModels(tmp_path)
    session = types.SimpleNamespace(models=FakeManager(models))
    events: list = []
    gate = MangaDepsGate(_Ctx(config), session, on_ready=lambda: events.append("ready"),
                         on_options=lambda: events.append("options"), service=PackageService(runtime))
    return gate, runtime, models, session.models, events, rp


# ---------------------------------------------------------------------------
# what the settings need
# ---------------------------------------------------------------------------

@needs_core
def test_manga_needs_lists_package_and_models(tmp_path):
    from glossarion_mobile.services.packages import PackageService, manga_needs

    rp = importlib.import_module("runtime_packages")
    models = FakeModels(tmp_path)
    models.installed.add("rtdetr")
    needs = manga_needs({}, models_module=models, service=PackageService(FakeRuntime(rp)))
    assert [(i.kind, i.id, i.installed) for i in needs.items] == [
        ("package", "manga", False), ("model", "rtdetr", True), ("model", "lama", False)]
    assert needs.download_bytes == 95 * MB + 200 * MB and not needs.ready
    assert needs.packages_dir.endswith("cp313-win_amd64") and needs.models_dir == str(models.root)
    # a phone (or packages=False) only checks the models; cloud settings need nothing; built-in manga is ready
    assert [i.kind for i in manga_needs({}, models_module=models, service=PackageService(FakeRuntime(rp, phone=True))).items] \
        == ["model", "model"]
    assert manga_needs({"cloud": True}, models_module=models, service=PackageService(FakeRuntime(rp, manga="built_in"))).ready
    assert manga_needs({}, models_module=False, service=PackageService(FakeRuntime(rp, manga="built_in"))).items[0].installed


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------

@needs_flet
@needs_core
def test_gate_lists_items_then_downloads_everything(tmp_path):
    gate, runtime, models, manager, events, rp = _gate(tmp_path)

    async def scenario():
        assert "Checking what is installed…" in _texts(gate.control)
        needs = await gate.check()
        texts = _texts(gate.control)
        assert "Manga needs a few downloads first" in texts and "Manga Options" in texts
        intro = next(t for t in texts if t.startswith("Your current manga settings"))
        assert intro == ("Your current manga settings run these on this computer. They are not part of the app "
                         "download. About 335 MB will be downloaded into the app's data folder; nothing is "
                         "downloaded until you click the button.")
        assert {"Manga translation", "RT-DETR detector", "LaMa inpainter", "~95 MB", "~40 MB", "~200 MB"} <= set(texts)
        assert any(t.startswith("To download less (or nothing), open Manga Options") for t in texts)
        assert runtime.installs == [] and manager.downloads == []  # nothing before the button
        assert needs.missing and _find(gate.control, "manga-deps-download-")

        _find(gate.control, "manga-deps-options-")[0].on_click(None)
        assert events == ["options"]

        manager.hold.clear()
        task = asyncio.ensure_future(gate.download())
        for _ in range(100):
            await asyncio.sleep(0.02)
            if manager.downloads:
                break
        await asyncio.sleep(0.05)
        assert gate.running and _find(gate.control, "manga-deps-cancel-")
        assert not _find(gate.control, "manga-deps-header-")[0].visible  # Manga Options hidden while downloading
        assert gate.line.value == "Downloading RT-DETR detector"
        assert gate.amount.value == "115 MB / 335 MB (34%)"  # the package (95) + half the detector (20)
        manager.hold.set()
        assert await task is True
        assert runtime.installs == [["manga"]] and manager.downloads == ["rtdetr", "lama"]
        assert events == ["options", "ready"] and gate.needs.ready

    asyncio.run(scenario())


@needs_flet
@needs_core
def test_gate_failed_and_cancelled_downloads_keep_files(tmp_path):
    gate, runtime, models, manager, events, rp = _gate(tmp_path, manga="built_in")

    async def scenario():
        await gate.check()
        manager.fail = "HTTP 503"
        assert await gate.download() is False
        texts = _texts(gate.control)
        assert "HTTP 503 Finished files are kept; the download resumes where it stopped." in texts
        assert "Installed" in texts  # the built-in package is listed as installed
        assert runtime.installs == [] and events == []

        manager.fail = ""
        manager.hold.clear()
        task = asyncio.ensure_future(gate.download())
        for _ in range(100):
            await asyncio.sleep(0.02)
            if gate._model is not None:
                break
        assert gate.cancel() and manager.cancelled == ["rtdetr"]
        assert await task is False
        assert "Download cancelled. Finished files are kept; the download resumes where it stopped." in _texts(gate.control)
        assert _find(gate.control, "manga-deps-download-")  # Download dependencies again (resumes)

    asyncio.run(scenario())


@needs_flet
@needs_core
def test_gate_restart_note_and_phone_words(tmp_path):
    gate, runtime, *_rest, rp = _gate(tmp_path, manga="installed", config={"cloud": True})
    runtime.restart = True

    async def scenario():
        needs = await gate.check()
        assert needs.restart and not needs.ready and not needs.missing
        texts = _texts(gate.control)
        assert rp.RESTART_NOTE in texts and not _find(gate.control, "manga-deps-download-")

        phone, phone_runtime, *_ = _gate(tmp_path, phone=True)
        await phone.check()
        intro = next(t for t in _texts(phone.control) if t.startswith("Your current manga settings"))
        assert "on this device" in intro and "until you tap the button" in intro
        assert "Manga translation" not in _texts(phone.control)

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# the manga screen
# ---------------------------------------------------------------------------

@needs_flet
@needs_core
def test_manga_screen_gate_options_and_tabs(tmp_path, monkeypatch):
    mu = _load("_glossarion_u8_manga_ui_for_gate", "test_manga_ui.py")
    for name, value in (("OUTPUT_DIRECTORY", tmp_path / "Output"), ("HOME", tmp_path / "home"),
                        ("USERPROFILE", tmp_path / "home"), ("GLOSSARION_DATA_DIR", tmp_path / "data")):
        value.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(value))
    monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "config.json"))  # never src/config.json
    monkeypatch.delenv("GLOSSARION_MOBILE", raising=False)

    from glossarion_mobile.services.packages import PackageService
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools.manga import deps_gate
    from glossarion_mobile.ui.tools.manga.screen import MangaScreen

    rp = importlib.import_module("runtime_packages")
    runtime = FakeRuntime(rp, manga="built_in")
    service = PackageService(runtime)
    original = deps_gate.MangaDepsGate.__init__

    def init(self, *args, **kwargs):
        kwargs["service"] = service
        original(self, *args, **kwargs)

    monkeypatch.setattr(deps_gate.MangaDepsGate, "__init__", init)

    async def scenario():
        _conn, fsession = mu._tb()._fake_session("android")
        page = fsession.page
        store: dict = {}
        ctx = mu._ctx(page, store)
        manga = mu._session(tmp_path, store)
        manga.models = FakeManager(FakeModels(tmp_path))
        screen = MangaScreen(parse_route("/tools/manga?tab=files"), ctx, session=manga)
        mu._mount(page, screen.get_body())
        tabs = screen.layout_slot.content
        screen.did_show()
        await mu._settle(20)
        assert screen.gate_mode == "gate" and screen.layout_slot.content is screen.gate.control
        assert "Manga needs a few downloads first" in _texts(screen.layout_slot.content)

        # Manga Options: the Settings tab with Back; Back with cloud settings opens the tabs
        screen.gate.on_options()
        assert screen.gate_mode == "options" and screen.tab_bodies["settings"] in _walk(screen.layout_slot.content)
        assert screen.handle_back() is True  # back to the downloads, checked again
        await mu._settle(20)
        assert screen.gate_mode == "gate"
        store["cloud"] = True
        screen.gate.on_options()
        _find(screen.layout_slot.content, "manga-options-back-")[0].on_click(None)
        await mu._settle(20)
        assert screen.gate_mode == "" and screen.layout_slot.content is not tabs and screen.tabs is not None
        assert screen.layout_slot.content is screen.tabs and screen.current_tab == "files"
        screen.dispose()

        # nothing missing: the tabs open as before, no gate
        screen = MangaScreen(parse_route("/tools/manga?tab=files"), ctx, session=manga)
        mu._mount(page, screen.get_body())
        screen.did_show()
        await mu._settle(20)
        assert screen.gate_mode == "" and screen.layout_slot.content is screen.tabs
        screen.dispose()

    asyncio.run(scenario())


def _walk(control) -> list:
    out = []

    def walk(node):
        if node is None or isinstance(node, str):
            return
        out.append(node)
        walk(getattr(node, "content", None))
        for child in getattr(node, "controls", None) or []:
            walk(child)

    walk(control)
    return out
