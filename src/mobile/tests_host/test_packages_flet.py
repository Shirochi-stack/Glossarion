"""Host tests for the Flet Packages section (Settings > App updates > Packages) and its service.

* ``services.packages.PackageService`` over the real ``runtime_packages`` core: a tiny synthetic wheel served from a
  loopback HTTP server is installed (progress reported, verified, live import), cancelled mid-download and resumed,
  then removed. The packages folder and the manifest are temp files (``GLOSSARION_PACKAGES_DIR`` /
  ``GLOSSARION_PACKAGES_MANIFEST``); nothing big is ever downloaded.
* ``ui.screens.packages.PackagesSection`` inside the real ``UpdatesScreen`` (fake context, scripted answers): the
  groups and words of the shared catalog, Install asks first (size, what comes with it), progress + Cancel,
  Remove asks first, the restart note, and a phone lists what is built in without any button.
* ``runtime_bootstrap.activate_packages`` activates the folder on a computer and does nothing on a phone.

Run from src/mobile with the mobile venv:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_packages_flet.py
"""

from __future__ import annotations

import asyncio
import hashlib
import http.server
import importlib
import importlib.util
import json
import os
import sys
import threading
import types
import zipfile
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


needs_flet = pytest.mark.skipif(not _has("flet"), reason="flet not installed")
needs_core = pytest.mark.skipif(not _has("runtime_packages"), reason="runtime_packages not importable")

FAKE_MODULE = "argostranslate"  # the "argos" package's module; never installed in the host venv


# ---------------------------------------------------------------------------
# a packages folder, a manifest and a loopback wheel server
# ---------------------------------------------------------------------------

def make_wheel(folder: Path, name: str, version: str, module: str, blob: int = 0) -> Path:
    path = folder / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr(f"{module}/__init__.py", "VALUE = 42\n")
        if blob:
            archive.writestr(f"{module}/blob.bin", os.urandom(blob))
        dist = f"{name}-{version}.dist-info"
        archive.writestr(f"{dist}/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        archive.writestr(f"{dist}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{dist}/RECORD", "")
    return path


class _Server:
    def __init__(self, folder: Path) -> None:
        handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(folder), **k)  # noqa: E731
        http.server.SimpleHTTPRequestHandler.log_message = lambda *a, **k: None
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def packages_env(tmp_path, monkeypatch):
    """A temp packages folder + a manifest listing the "argos" package as one synthetic wheel (1.5 MB, so the
    download reports progress several times)."""
    rp = importlib.import_module("runtime_packages")
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    wheel = make_wheel(wheels, FAKE_MODULE, "1.0", FAKE_MODULE, blob=1_500_000)
    server = _Server(wheels)
    data = wheel.read_bytes()
    manifest = {
        "schema_version": 1, "app_version": "9.99.0", "target": rp.current_target(), "python": "3", "platform": "x",
        "generated_at": "2026-12-19", "base": {},
        "packages": {"argos": {"wheels": [{"name": FAKE_MODULE, "version": "1.0", "filename": wheel.name,
                                            "url": server.base + wheel.name, "sha256": hashlib.sha256(data).hexdigest(),
                                            "size": len(data)}],
                               "total_size": len(data), "requirements": []}},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv(rp.PACKAGES_DIR_ENV, str(tmp_path / "packages"))
    monkeypatch.setenv(rp.MANIFEST_ENV, str(manifest_path))
    rp.forget_manifest()
    rp._BUNDLE_CACHE.clear()
    sys.modules.pop(FAKE_MODULE, None)
    try:
        yield types.SimpleNamespace(rp=rp, size=len(data), server=server, root=tmp_path / "packages")
    finally:
        server.close()
        sys.modules.pop(FAKE_MODULE, None)
        with rp._LOCK:
            rp._ACTIVE.clear()
            rp._REMOVED_ACTIVE.clear()
            rp._sync_import_path()
        if rp._FINDER in sys.meta_path:
            sys.meta_path.remove(rp._FINDER)
        rp.forget_manifest()
        rp._BUNDLE_CACHE.clear()


# ---------------------------------------------------------------------------
# the service over the real core
# ---------------------------------------------------------------------------

@needs_core
def test_service_installs_cancels_resumes_and_removes(packages_env, monkeypatch):
    from glossarion_mobile.services.packages import PackageService

    rp = packages_env.rp
    # PyTorch is part of the app here (as in a NoCuda build), so "argos" alone is installed; a host without torch
    # (the Linux CI venv) would otherwise need the PyTorch package, which the test manifest does not list
    bundle_has = rp._bundle_has
    monkeypatch.setattr(rp, "_bundle_has", lambda name: name == "torch" or bundle_has(name))
    if any(s.id == "argos" and s.state != "missing" for s in rp.statuses()):
        pytest.skip("Argos Translate in this environment")

    async def scenario():
        service = PackageService()
        ticks: list = []
        states: list = []
        service.subscribe(lambda progress_only: (ticks if progress_only else states).append(service.state))
        assert service.can_install() and not service.on_phone()
        plan = await asyncio.to_thread(service.plan, ["argos"])
        assert plan.ids == ["argos"] and plan.total_bytes == packages_env.size

        # Cancel on the first progress report (from the install thread): nothing is installed, the text says so
        original = service._on_progress

        def cancel_once(report):
            original(report)
            service._cancel.set()

        service._on_progress = cancel_once
        assert await service.install(["argos"]) is None
        assert service.cancelled and service.error == rp.ERR_CANCELLED and service.state == "idle"
        assert rp.read_marker("argos") is None
        assert any(p.suffix == ".partial" for p in (packages_env.root / rp.current_target() / ".downloads").iterdir())

        # again: resumes, verifies, unpacks and is usable at once
        service._on_progress = original
        result = await service.install(["argos"])
        assert result is not None and result.installed == ["argos"] and "argos" in result.live
        assert service.error == "" and not service.cancelled and states[-1] == "idle" and ticks
        assert service.progress is not None and service.progress.phase == "done"
        assert importlib.import_module(FAKE_MODULE).VALUE == 42
        status = next(s for s in service.statuses() if s.id == "argos")
        assert status.state == "installed" and status.removable and status.label == "Installed"

        # removed while loaded in this run: it goes at the next start
        removed = await service.remove(["argos"])
        assert removed.removed == ["argos"] and removed.restart_required and service.restart_required
        assert service.restart_note == rp.RESTART_NOTE

    asyncio.run(scenario())


@needs_core
def test_service_reports_package_errors_as_text(packages_env):
    from glossarion_mobile.services.packages import PackageService

    async def scenario():
        service = PackageService()
        assert await service.remove(["app"]) is None
        assert service.error == packages_env.rp.ERR_BUILT_IN_REMOVE.format(title="Glossarion")
        assert await service.install(["nope"]) is None and service.error == "Unknown package: nope."

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# the section in the Updates screen (fake service, real catalog types)
# ---------------------------------------------------------------------------

class FakeModule:
    """The ``runtime_packages`` surface the section uses, with scripted statuses and installs."""

    def __init__(self, rp, *, phone=False):
        self.rp = rp
        self.phone = phone
        for name in ("GROUPS", "GROUP_TITLES", "RESTART_NOTE", "ERR_PHONE", "PackageError", "get_package"):
            setattr(self, name, getattr(rp, name))
        self.gpu = ""
        self.installed: list = []
        self.removed: list = []
        self.gate: threading.Event = threading.Event()
        self.restart = False

    def on_phone(self):
        return self.phone

    def nvidia_gpu(self):
        return self.gpu

    def statuses(self):
        rp, out = self.rp, []
        for package in rp.CATALOG:
            state = "built_in" if package.id in ("app", "manga") else "missing"
            if package.id in self.installed:
                state = "installed"
            if self.phone and state == "missing":
                state = "unavailable"
            st = rp.PackageStatus(package.id, package.title, package.purpose, package.group, state,
                                  size=0 if state != "missing" else package.approx_size, locked=package.locked,
                                  installable=state == "missing", removable=state == "installed",
                                  reason=rp.ERR_PHONE if state == "unavailable" else "")
            st.size_text = rp.format_size(st.size) if st.size else ""
            out.append(st)
        return out

    def plan_install(self, ids):
        rp = self.rp
        added = ["pytorch"] if "huggingface" in ids else []
        return rp.InstallPlan(ids=added + list(ids), added=added, total_bytes=300 * 1024 * 1024)

    def install(self, ids, progress=None, cancel=None):
        rp = self.rp
        progress(rp.InstallProgress(ids[-1], "download", "x.whl", 10 * 1024 * 1024, 300 * 1024 * 1024))
        self.gate.wait(5)
        if cancel.is_set():
            raise rp.PackageCancelled(rp.ERR_CANCELLED)
        self.installed += list(ids)
        return rp.InstallResult(installed=list(ids), live=list(ids), restart_required=self.restart)

    def remove(self, ids):
        self.removed += list(ids)
        self.installed = [i for i in self.installed if i not in ids]
        return self.rp.InstallResult(removed=list(ids), restart_required=True)


class _Ctx:
    def __init__(self):
        self.said: list = []
        self.extras = {"answers": []}
        self.page = None

    def say(self, message):
        self.said.append(message)

    async def run_io(self, fn, *args):
        return await asyncio.to_thread(fn, *args)

    def spawn(self, coro):
        return asyncio.ensure_future(coro)


def _texts(control) -> list:
    out = []

    def walk(node):
        if node is None or isinstance(node, str):
            return
        for attr in ("value", "content", "title", "label", "tooltip", "subtitle"):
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


def _screen(service):
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.screens.updates import UpdatesScreen

    service_stub = types.SimpleNamespace(current_version="9.99.0", platform="windows", last=None,
                                         last_checked=lambda: 0, startup_enabled=lambda: True)
    ctx = _Ctx()
    screen = UpdatesScreen(parse_route("/settings/updates"), ctx, service=service_stub, packages=service)
    return screen, ctx


@needs_flet
@needs_core
def test_section_lists_groups_installs_with_progress_and_removes():
    from glossarion_mobile.services.packages import PackageService

    rp = importlib.import_module("runtime_packages")
    module = FakeModule(rp)
    service = PackageService(module)

    async def scenario():
        screen, ctx = _screen(service)
        body = screen.get_body()
        section = screen.packages
        assert section.control in body.controls and "Checking packages…" in _texts(section.control)
        screen.did_show()
        await asyncio.sleep(0.2)
        texts = _texts(section.control)
        assert {"Packages", "Mandatory", "Recommended", "Optional"} <= set(texts)
        for package in rp.CATALOG:
            # the GPU build's line shows when it is chosen in the PyTorch entry
            assert package.title in texts and (package.purpose in texts) == (package.id != "gpu")
        assert "Built in" in texts and "Not installed" in texts
        assert not _find(section.control, "packages-install-app-") and not _find(section.control, "packages-install-manga-")
        assert _find(section.control, "packages-size-pytorch-")

        # Install asks first: the size and what comes with it; Cancel in the question installs nothing
        ctx.extras["answers"] = ["cancel"]
        assert await section.install("huggingface") is None and module.installed == []
        title, body_text = ctx.extras["asked"][-1]
        assert title == "Install Hugging Face models?"
        assert body_text == "Downloads 300 MB. Hugging Face models needs PyTorch (CPU), so that is installed too."

        # Install: progress bar + text + Cancel while it runs, then the row says Installed
        ctx.extras["answers"] = ["install"]
        task = asyncio.ensure_future(section.install("argos"))
        for _ in range(50):
            await asyncio.sleep(0.02)
            if section.bar is not None and service.progress is not None:
                break
        assert service.state == "installing" and section.bar is not None
        assert section.line.value == "Offline translator: 10 MB of 300 MB (3%)"
        assert _find(section.control, "packages-cancel-")
        assert all(b.disabled for b in _find(section.control, "packages-install-"))
        module.gate.set()
        result = await task
        assert result.installed == ["argos"] and ctx.said[-1] == "Offline translator installed."
        await asyncio.sleep(0.2)
        assert _find(section.control, "packages-remove-argos-") and section.bar is None

        # Remove asks first; a package in use says to restart
        ctx.extras["answers"] = ["remove"]
        removed = await section.remove("argos")
        assert removed.removed == ["argos"] and ctx.extras["asked"][-1][0] == "Remove Offline translator?"
        assert ctx.said[-1] == rp.RESTART_NOTE
        await asyncio.sleep(0.2)
        assert rp.RESTART_NOTE in _texts(section.control)
        screen.dispose()
        assert service._listeners == []

    asyncio.run(scenario())


@needs_flet
@needs_core
def test_section_cancel_shows_the_shared_text():
    from glossarion_mobile.services.packages import PackageService

    rp = importlib.import_module("runtime_packages")
    module = FakeModule(rp)
    service = PackageService(module)

    async def scenario():
        screen, ctx = _screen(service)
        screen.get_body()
        await screen.packages.refresh()
        ctx.extras["answers"] = ["install"]
        task = asyncio.ensure_future(screen.packages.install("pytorch"))
        for _ in range(50):
            await asyncio.sleep(0.02)
            if service.state == "installing":
                break
        cancel = _find(screen.packages.control, "packages-cancel-")[0]
        cancel.on_click(None)
        module.gate.set()
        assert await task is None
        assert service.cancelled and service.error == rp.ERR_CANCELLED
        await asyncio.sleep(0.2)
        assert rp.ERR_CANCELLED in _texts(screen.packages.control)
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
@needs_core
def test_pytorch_is_one_entry_with_a_cpu_or_gpu_choice():
    from glossarion_mobile.services.packages import PackageService

    rp = importlib.import_module("runtime_packages")
    module = FakeModule(rp)
    module.gpu = "NVIDIA GeForce RTX 4090"
    service = PackageService(module)

    async def scenario():
        screen, _ctx = _screen(service)
        screen.get_body()
        section = screen.packages
        await section.refresh()
        control = section.control
        texts = _texts(control)
        assert "PyTorch" in texts and "NVIDIA GeForce RTX 4090 found" in texts
        group = _find(control, "packages-choice-pytorch-")[0]
        assert group.value == "pytorch"  # CPU by default, even with an NVIDIA card
        assert [r.label for r in _find(control, "packages-radio-")] == ["None", "PyTorch (CPU)", "PyTorch (GPU)"]
        # the card is named on its own line below the choice, not beside a radio
        entry = _find(control, "packages-entry-pytorch-")[0]
        keys = [getattr(c, "key", "") or "" for c in entry.controls]
        assert keys.index(next(k for k in keys if k.startswith("packages-gpu-found-"))) == \
            keys.index(next(k for k in keys if k.startswith("packages-choice-pytorch-"))) + 1
        assert _find(control, "packages-install-pytorch-") and not _find(control, "packages-install-gpu-")
        assert not _find(control, "packages-row-gpu-")
        # choosing GPU shows its row (its line, size and Install) in the same entry
        group.on_change(types.SimpleNamespace(control=types.SimpleNamespace(value="gpu")))
        control = section.control
        assert _find(control, "packages-choice-pytorch-")[0].value == "gpu"
        assert _find(control, "packages-install-gpu-") and not _find(control, "packages-install-pytorch-")
        assert rp.get_package("gpu").purpose in _texts(control)
        # None with nothing here: no row, nothing to install or remove
        group = _find(control, "packages-choice-pytorch-")[0]
        group.on_change(types.SimpleNamespace(control=types.SimpleNamespace(value="none")))
        control = section.control
        assert _find(control, "packages-choice-pytorch-")[0].value == "none"
        assert not _find(control, "packages-row-pytorch-") and not _find(control, "packages-row-gpu-")
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
@needs_core
def test_none_offers_the_remove_of_the_build_that_is_here_and_asks_first():
    from glossarion_mobile.services.packages import PackageService

    rp = importlib.import_module("runtime_packages")
    module = FakeModule(rp)
    module.installed = ["pytorch"]
    service = PackageService(module)

    async def scenario():
        screen, ctx = _screen(service)
        screen.get_body()
        section = screen.packages
        await section.refresh()
        group = _find(section.control, "packages-choice-pytorch-")[0]
        assert group.value == "pytorch"
        group.on_change(types.SimpleNamespace(control=types.SimpleNamespace(value="none")))
        control = section.control
        assert _find(control, "packages-choice-pytorch-")[0].value == "none"
        # the radio removes nothing; the row of the build that is here has only its Remove
        assert module.removed == []
        assert _find(control, "packages-remove-pytorch-")
        assert not _find(control, "packages-install-pytorch-") and not _find(control, "packages-install-gpu-")
        ctx.extras["answers"] = ["cancel"]
        await section.remove("pytorch")
        assert module.removed == [] and ctx.extras["asked"][-1][0] == "Remove PyTorch (CPU)?"
        # a reload keeps None (its Remove is still on offer)
        await section.refresh()
        assert _find(section.control, "packages-choice-pytorch-")[0].value == "none"
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
@needs_core
def test_phone_lists_built_in_packages_without_buttons():
    from glossarion_mobile.services.packages import PackageService

    rp = importlib.import_module("runtime_packages")
    service = PackageService(FakeModule(rp, phone=True))

    async def scenario():
        screen, _ctx = _screen(service)
        screen.get_body()
        await screen.packages.refresh()
        control = screen.packages.control
        texts = _texts(control)
        assert rp.ERR_PHONE in texts and "Built in" in texts and "Not available here" in texts
        assert texts.count(rp.ERR_PHONE) == 1  # the note, not once per row
        for prefix in ("packages-install-", "packages-remove-", "packages-update-"):
            assert not _find(control, prefix)
        screen.dispose()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# start-up activation
# ---------------------------------------------------------------------------

@needs_core
def test_activate_packages_on_a_computer_only(packages_env, monkeypatch):
    from glossarion_mobile import runtime_bootstrap as rb

    rp = packages_env.rp
    monkeypatch.setenv("GLOSSARION_MOBILE", "1")  # every Flet run sets it, the computer ones too
    monkeypatch.setenv("GLOSSARION_PLATFORM", "desktop")
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    assert not rp.on_phone()  # Flet Mini installs packages
    monkeypatch.setenv("GLOSSARION_PLATFORM", "android")
    assert rp.on_phone()
    monkeypatch.setenv("GLOSSARION_PLATFORM", "desktop")
    assert rb.activate_packages(types.SimpleNamespace(platform="android")) is None
    assert rb.activate_packages(types.SimpleNamespace(platform="ios")) is None
    calls: list = []
    monkeypatch.setattr(rp, "activate", lambda force=False: calls.append(force) or rp.ActivationReport(folder="x"))
    report = rb.activate_packages(types.SimpleNamespace(platform="desktop"))
    assert calls == [False] and report.folder == "x"

    def boom(force=False):
        raise RuntimeError("broken")

    monkeypatch.setattr(rp, "activate", boom)
    assert rb.activate_packages(types.SimpleNamespace(platform="desktop")) is None  # never stops the start


def test_main_activates_packages_right_after_bootstrap():
    source = (APP_DIR / "main.py").read_text(encoding="utf-8")
    boot = source.index("runtime_bootstrap.bootstrap(")
    activate = source.index("runtime_bootstrap.activate_packages(")
    assert boot < activate < source.index("from glossarion_mobile.app import main")
