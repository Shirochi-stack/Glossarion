"""runtime_packages: install / remove / activate / self-test with tiny synthetic wheels from a loopback server,
the release manifest through update_core's verification, and build_packages_manifest (pip's resolver, offline)."""
from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import subprocess
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import runtime_packages as rp  # noqa: E402
import build_packages_manifest as bpm  # noqa: E402

TEST_CATALOG = [
    rp.Package("app", "Glossarion", "The app itself.", "mandatory", delegate="app", priority=0),
    rp.Package("alpha", "Alpha", "Alpha things.", "recommended", modules=("rpk_alpha",), priority=60),
    rp.Package("torchy", "Torchy (CPU)", "Tensor things.", "optional", modules=("rpk_torch",),
               conflicts=("gputhing",), priority=20),
    rp.Package("gputhing", "GPU thing", "Fast tensor things.", "optional", modules=("rpk_torch", "rpk_gpu"),
               replaces=("torchy",), priority=10),
    rp.Package("beta", "Beta", "Needs tensors.", "optional", modules=("rpk_beta",), needs_any=("torchy", "gputhing"),
               priority=30),
    rp.Package("broken", "Broken", "Fails its self-test.", "optional", modules=("rpk_broken",), priority=70),
    rp.Package("datapkg", "Data", "Ships its module in .data/purelib.", "optional", modules=("rpk_datamod",),
               priority=80),
    rp.Package("loader", "Loader", "Re-imports itself like OpenCV.", "optional", modules=("rpk_loader",),
               priority=85),
]

#: OpenCV's cv2/__init__.py: put its own folder first on sys.path and import "cv2" again to reach the binary module
_CV2_LIKE_LOADER = """import importlib, os, sys
if getattr(sys, "_rpk_loading", False):
    raise ImportError("recursion is detected during loading")
sys._rpk_loading = True
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
del sys.modules["rpk_loader"]
try:
    native = importlib.import_module("rpk_loader")
finally:
    sys.path.remove(here)
    sys._rpk_loading = False
sys.modules["rpk_loader"] = native
"""


# ---- helpers ------------------------------------------------------------------------------------------------------

def make_wheel(folder, dist, version, files, pad=0):
    filename = f"{dist}-{version}-py3-none-any.whl"
    path = os.path.join(folder, filename)
    info = f"{dist}-{version}.dist-info"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name, text in files.items():
            archive.writestr(name, text)
        if pad:
            archive.writestr(f"{dist}_pad/blob.bin", os.urandom(pad))
        archive.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\n"
                                          "Tag: py3-none-any\n")
        archive.writestr(f"{info}/RECORD", "")
    return path


def wheel_entry(path, base_url, name, version):
    data = open(path, "rb").read()
    return {"name": name, "version": version, "filename": os.path.basename(path),
            "url": base_url + os.path.basename(path), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


class _Server:
    def __init__(self, root):
        self.root = root
        self.requests = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = os.path.join(server.root, *unquote(self.path.split("?")[0]).lstrip("/").split("/"))
                server.requests.append((self.path, self.headers.get("Range")))
                if not os.path.isfile(path):
                    self.send_response(404)
                    self.end_headers()
                    return
                data = open(path, "rb").read()
                byte_range = self.headers.get("Range")
                if byte_range:
                    start = int(byte_range.split("=")[1].split("-")[0])
                    body = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    body = data
                    self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _reset_state(root=None):
    if rp._FINDER is not None and rp._FINDER in sys.meta_path:
        sys.meta_path.remove(rp._FINDER)
    rp._FINDER = None
    rp._ACTIVE.clear()
    rp._REMOVED_ACTIVE.clear()
    rp._BUNDLE_CACHE.clear()
    rp._MANIFESTS.clear()
    rp._ACTIVATED = False
    if root:
        sys.path[:] = [p for p in sys.path if not rp._under(p or os.getcwd(), root)]
    for name in list(sys.modules):
        if name.startswith("rpk_"):
            del sys.modules[name]
    importlib.invalidate_caches()


@pytest.fixture
def env(tmp_path, monkeypatch):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    root = tmp_path / "packages"
    server = _Server(str(wheels))
    monkeypatch.setenv(rp.PACKAGES_DIR_ENV, str(root))
    monkeypatch.setattr(rp, "CATALOG", list(TEST_CATALOG))
    monkeypatch.setattr(rp, "SMOKES", {})
    monkeypatch.setattr(rp, "nvidia_gpu", lambda: "")
    monkeypatch.setattr(rp, "on_phone", lambda: False)
    _reset_state(str(root))

    class Env:
        pass

    e = Env()
    e.tmp, e.wheels, e.root, e.server = tmp_path, str(wheels), str(root), server
    e.packages = {}

    def add(package_id, dist, version, files, pad=0):
        path = make_wheel(e.wheels, dist, version, files, pad)
        entry = wheel_entry(path, server.url, dist, version)
        e.packages.setdefault(package_id, []).append(entry)
        return entry

    def write_manifest(mutate=None):
        data = {"schema_version": 1, "app_version": rp._app_version(), "target": rp.current_target(),
                "packages": {k: {"wheels": [dict(w) for w in v]} for k, v in e.packages.items()}}
        if mutate:
            mutate(data)
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setenv(rp.MANIFEST_ENV, str(path))
        rp._MANIFESTS.clear()
        return str(path)

    e.add, e.write_manifest = add, write_manifest
    add("alpha", "rpk-alpha", "1.0", {"rpk_alpha/__init__.py": "VALUE = 'package'\n__version__ = '1.0'\n"})
    add("torchy", "rpk-torch", "2.0", {"rpk_torch/__init__.py": "KIND = 'cpu'\n"})
    add("torchy", "rpk-shared", "1.0", {"rpk_shared/__init__.py": "X = 1\n"})
    add("gputhing", "rpk-torch-gpu", "2.0", {"rpk_torch/__init__.py": "KIND = 'gpu'\n",
                                             "rpk_gpu/__init__.py": "ON = True\n"})
    add("gputhing", "rpk-shared", "1.0", {"rpk_shared/__init__.py": "X = 1\n"})
    add("beta", "rpk-beta", "1.0", {"rpk_beta/__init__.py": "import rpk_shared\nB = 2\n"})
    add("beta", "rpk-shared", "1.0", {"rpk_shared/__init__.py": "X = 1\n"})
    add("broken", "rpk-broken", "1.0", {"rpk_broken/__init__.py": "raise ImportError('missing DLL')\n"})
    add("datapkg", "rpk-datamod", "1.0", {"rpk-datamod-1.0.data/purelib/rpk_datamod.py": "D = 4\n"})
    add("loader", "rpk-loader", "1.0", {"rpk_loader/__init__.py": _CV2_LIKE_LOADER,
                                        "rpk_loader/rpk_loader.py": "NATIVE = True\n"})
    write_manifest()
    yield e
    _reset_state(str(root))
    server.close()


def _marker(env, package_id, pending=False):
    return os.path.join(env.root, rp.current_target(), package_id + (".pending" if pending else "") + ".json")


def _folder(env, package_id):
    return os.path.join(env.root, rp.current_target(), package_id)


# ---- install --------------------------------------------------------------------------------------------------

def test_install_downloads_verifies_and_activates_live(env):
    reports = []
    result = rp.install(["alpha"], progress=reports.append)
    assert result.installed == ["alpha"] and result.live == ["alpha"] and not result.restart_required
    assert os.path.isfile(_marker(env, "alpha"))
    marker = json.load(open(_marker(env, "alpha"), encoding="utf-8"))
    assert marker["modules"] == ["rpk_alpha"] and marker["wheels"][0]["name"] == "rpk-alpha"
    import rpk_alpha
    assert rpk_alpha.VALUE == "package"
    assert rp._under(rpk_alpha.__file__, _folder(env, "alpha"))
    phases = [r.phase for r in reports]
    assert "download" in phases and phases[-1] == "done"
    assert reports[-1].fraction == 1.0 and "Alpha" in reports[-1].text
    st = rp.status("alpha")
    assert st.state == rp.STATE_INSTALLED and st.removable and st.active
    # the downloaded wheel and the staging folder are gone
    downloads = os.path.join(env.root, rp.current_target(), rp.DOWNLOADS_DIRNAME)
    assert not [f for f in os.listdir(downloads) if f.endswith(".whl")]


def test_wheel_data_purelib_is_unpacked(env):
    rp.install(["datapkg"])
    import rpk_datamod
    assert rpk_datamod.D == 4
    assert not [d for d in os.listdir(_folder(env, "datapkg")) if d.endswith(".data")]


def test_a_loader_that_reimports_itself_like_opencv(env):
    rp.install(["loader"])
    import rpk_loader
    assert rpk_loader.NATIVE is True


def test_sha256_mismatch_is_refused(env):
    env.write_manifest(lambda d: d["packages"]["alpha"]["wheels"][0].update(sha256="0" * 64))
    with pytest.raises(rp.PackageError) as caught:
        rp.install(["alpha"])
    assert str(caught.value) == rp.ERR_CHECKSUM.format(filename="rpk-alpha-1.0-py3-none-any.whl")
    assert not os.path.exists(_marker(env, "alpha")) and not os.path.isdir(_folder(env, "alpha"))
    assert rp.status("alpha").state == rp.STATE_MISSING


def test_size_mismatch_is_refused(env):
    env.write_manifest(lambda d: d["packages"]["alpha"]["wheels"][0].update(
        size=d["packages"]["alpha"]["wheels"][0]["size"] + 1))
    with pytest.raises(rp.PackageError) as caught:
        rp.install(["alpha"])
    assert "did not match its published size or checksum" in str(caught.value)
    assert not os.path.exists(_marker(env, "alpha"))


def test_cancel_then_resume(env, monkeypatch):
    env.packages["alpha"] = []
    env.add("alpha", "rpk-alpha", "1.0", {"rpk_alpha/__init__.py": "VALUE = 'package'\n"}, pad=600_000)
    env.write_manifest()
    monkeypatch.setattr(rp, "DOWNLOAD_CHUNK", 16 * 1024)
    stop = threading.Event()

    def progress(p):
        if p.phase == "download" and p.file_done > 0:
            stop.set()

    with pytest.raises(rp.PackageCancelled) as caught:
        rp.install(["alpha"], progress=progress, cancel=stop)
    assert str(caught.value) == rp.ERR_CANCELLED
    downloads = os.path.join(env.root, rp.current_target(), rp.DOWNLOADS_DIRNAME)
    partial = [f for f in os.listdir(downloads) if f.endswith(".partial")]
    assert partial and not os.path.exists(_marker(env, "alpha"))
    kept = os.path.getsize(os.path.join(downloads, partial[0]))
    assert 0 < kept < env.packages["alpha"][0]["size"]
    env.server.requests.clear()
    result = rp.install(["alpha"])
    assert result.installed == ["alpha"]
    assert env.server.requests and env.server.requests[0][1] == f"bytes={kept}-"
    import rpk_alpha
    assert rpk_alpha.VALUE == "package"


# ---- remove ---------------------------------------------------------------------------------------------------

def test_remove_unloaded_package(env):
    rp.install(["alpha"])
    result = rp.remove(["alpha"])
    assert result.removed == ["alpha"] and not result.restart_required
    assert not os.path.exists(_marker(env, "alpha")) and not os.path.isdir(_folder(env, "alpha"))
    assert rp.status("alpha").state == rp.STATE_MISSING
    assert "alpha" not in rp.active_ids()


def test_remove_loaded_package_finishes_at_next_start(env):
    rp.install(["alpha"])
    import rpk_alpha  # noqa: F401
    result = rp.remove(["alpha"])
    assert result.restart_required
    assert not os.path.exists(_marker(env, "alpha")) and os.path.isdir(_folder(env, "alpha"))
    st = rp.status("alpha")
    assert st.state == rp.STATE_MISSING and st.restart_required and st.reason == rp.RESTART_NOTE
    _reset_state(env.root)   # the next start
    rp.activate()
    assert not os.path.isdir(_folder(env, "alpha"))


def test_built_in_package_cannot_be_removed(env, tmp_path):
    shadow = tmp_path / "bundle"
    shadow.mkdir()
    (shadow / "rpk_alpha.py").write_text("VALUE = 'bundle'\n", encoding="utf-8")
    sys.path.insert(0, str(shadow))
    try:
        rp._BUNDLE_CACHE.clear()
        with pytest.raises(rp.PackageConflict) as caught:
            rp.remove(["alpha"])
        assert str(caught.value) == rp.ERR_BUILT_IN_REMOVE.format(title="Alpha")
    finally:
        sys.path.remove(str(shadow))


# ---- needs / conflicts ----------------------------------------------------------------------------------------

def test_needs_adds_the_provider_and_shares_its_wheels(env):
    plan = rp.plan_install(["beta"])
    assert plan.ids == ["torchy", "beta"] and plan.added == ["torchy"]
    assert [w.name for w in plan.wheels["beta"]] == ["rpk-beta"]   # rpk-shared comes with torchy
    result = rp.install(["beta"])
    assert result.installed == ["torchy", "beta"]
    import rpk_beta
    assert rpk_beta.B == 2
    marker = json.load(open(_marker(env, "beta"), encoding="utf-8"))
    assert [w["name"] for w in marker["wheels"]] == ["rpk-beta"]


def test_needed_package_cannot_be_removed(env):
    rp.install(["beta"])
    with pytest.raises(rp.PackageConflict) as caught:
        rp.remove(["torchy"])
    assert str(caught.value) == rp.ERR_NEEDED_BY.format(needed_by="Beta", title="Torchy (CPU)")
    assert rp.remove(["beta", "torchy"]).removed == ["beta", "torchy"]


def test_conflicting_selection_is_refused(env):
    with pytest.raises(rp.PackageConflict) as caught:
        rp.plan_install(["torchy", "gputhing"])
    assert str(caught.value) == rp.ERR_CONFLICT.format(title="Torchy (CPU)", other="GPU thing")


def test_gpu_replaces_cpu_and_includes_it(env):
    rp.install(["torchy"])
    result = rp.install(["gputhing"])
    assert result.removed == ["torchy"]
    assert not os.path.exists(_marker(env, "torchy"))
    st = rp.status("torchy")
    assert st.included_in == "gputhing" and st.present and not st.installable
    with pytest.raises(rp.PackageConflict) as caught:
        rp.plan_install(["torchy"])
    assert str(caught.value) == rp.ERR_INCLUDED.format(other="GPU thing", title="Torchy (CPU)")
    import rpk_torch
    assert rpk_torch.KIND == "gpu"


def test_unavailable_on_phones(env, monkeypatch):
    monkeypatch.setattr(rp, "on_phone", lambda: True)
    assert rp.status("alpha").state == rp.STATE_UNAVAILABLE
    with pytest.raises(rp.PackageUnavailable):
        rp.plan_install(["alpha"])


def test_package_missing_from_manifest_is_unavailable(env):
    env.packages.pop("broken")
    env.write_manifest()
    st = rp.status("broken")
    assert st.state == rp.STATE_UNAVAILABLE and st.reason == rp.ERR_NOT_IN_MANIFEST.format(title="Broken")


# ---- activation, built in, restart ----------------------------------------------------------------------------

class _FakeFrozenImporter(importlib.abc.MetaPathFinder):
    """Serves modules from a folder ahead of PathFinder, like PyInstaller's FrozenImporter."""

    def __init__(self, folder):
        self.folder = folder

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("rpk_"):
            return None
        return importlib.machinery.PathFinder.find_spec(fullname, [self.folder])


def test_activate_puts_packages_ahead_of_the_bundle(env, tmp_path):
    rp.install(["alpha"])
    _reset_state(env.root)   # the next start, with a "bundled" rpk_alpha served by a frozen-style importer
    shadow = tmp_path / "bundle"
    shadow.mkdir()
    (shadow / "rpk_alpha.py").write_text("VALUE = 'bundle'\n", encoding="utf-8")
    frozen = _FakeFrozenImporter(str(shadow))
    sys.meta_path.insert(0, frozen)
    sys.path.insert(0, str(shadow))
    try:
        assert rp.status("alpha").state == rp.STATE_BUILT_IN   # the bundle has it (checked without our folder)
        report = rp.activate()
        assert report.active == ["alpha"] and not report.errors
        assert sys.meta_path[0] is rp._FINDER and isinstance(rp._FINDER, rp.PreferFolders)
        import rpk_alpha
        assert rpk_alpha.VALUE == "package"
        assert rp.activate().active == ["alpha"]   # once per run
    finally:
        sys.meta_path.remove(frozen)
        sys.path.remove(str(shadow))


def test_activate_can_be_turned_off(env, monkeypatch):
    rp.install(["alpha"])
    _reset_state(env.root)
    monkeypatch.setenv(rp.DISABLE_ENV, "0")
    assert rp.activate().active == []
    with pytest.raises(ImportError):
        importlib.import_module("rpk_alpha")


def test_built_in_package_is_not_downloaded(env, tmp_path):
    shadow = tmp_path / "bundle"
    shadow.mkdir()
    (shadow / "rpk_alpha.py").write_text("VALUE = 'bundle'\n", encoding="utf-8")
    sys.path.insert(0, str(shadow))
    try:
        st = rp.status("alpha")
        assert st.state == rp.STATE_BUILT_IN and st.label == "Built in" and not st.size
        plan = rp.plan_install(["alpha"])
        assert plan.ids == [] and plan.skipped == ["alpha"]
    finally:
        sys.path.remove(str(shadow))


def test_restart_required_when_a_module_it_brings_is_already_imported(env, tmp_path):
    shadow = tmp_path / "bundle"
    shadow.mkdir()
    (shadow / "rpk_shared.py").write_text("X = 'bundle'\n", encoding="utf-8")
    sys.path.insert(0, str(shadow))
    try:
        import rpk_shared   # the app's own copy is in use (as a NoCuda build's CPU torch would be)
        assert rpk_shared.X == "bundle"
        result = rp.install(["torchy"])   # torchy brings rpk_shared too
        assert result.installed == ["torchy"] and result.restart_required and result.live == []
        assert os.path.isfile(_marker(env, "torchy")) and "torchy" not in rp.active_ids()
    finally:
        sys.path.remove(str(shadow))
    _reset_state(env.root)   # the next start
    rp.activate()
    import rpk_shared as fresh
    assert fresh.X == 1


def test_reinstall_over_a_loaded_package_waits_for_restart(env):
    rp.install(["alpha"])
    import rpk_alpha  # noqa: F401  (its files are in use now)
    assert not rp.status("alpha").outdated
    env.packages["alpha"] = []   # the next release ships another build of it
    env.add("alpha", "rpk-alpha", "1.0", {"rpk_alpha/__init__.py": "VALUE = 'new'\n"})
    env.write_manifest()
    st = rp.status("alpha")
    assert st.state == rp.STATE_INSTALLED and st.outdated and st.installable
    result = rp.install(["alpha"])
    assert result.restart_required and result.live == []
    assert os.path.isfile(_marker(env, "alpha", pending=True))
    assert rp.status("alpha").restart_required
    _reset_state(env.root)   # the next start swaps the pending copy in
    rp.activate()
    assert not os.path.exists(_marker(env, "alpha", pending=True))
    import rpk_alpha as fresh
    assert fresh.VALUE == "new"


# ---- self-test and command line ---------------------------------------------------------------------------------

def test_selftest_reports_ok_and_errors(env):
    rp.install(["alpha", "broken"])
    results = rp.run_selftest(["alpha", "broken"])
    assert results["alpha"]["ok"] and "rpk_alpha 1.0" in results["alpha"]["detail"]
    assert not results["broken"]["ok"] and results["broken"]["detail"] == "ImportError: missing DLL"
    assert set(rp.run_selftest()) == {"alpha", "broken"}   # every installed package


def test_package_flags_run_the_selftest(env, tmp_path):
    rp.install(["alpha"])
    out = tmp_path / "selftest.json"
    assert rp.handle_package_flags(["--other"]) is None
    assert rp.handle_package_flags([rp.SELFTEST_FLAG, "alpha", rp.OUT_FLAG, str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["packages"]["alpha"]["ok"] and data["target"] == rp.current_target()
    assert rp.main(["--selftest", "broken"]) == 1


def test_command_line_install_and_list(env, tmp_path):
    out = tmp_path / "out.json"
    assert rp.handle_package_flags([rp.INSTALL_FLAG, "alpha", rp.OUT_FLAG, str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["installed"] == ["alpha"]
    assert rp.main(["--list", "--out", str(out)]) == 0
    listed = {p["id"]: p for p in json.loads(out.read_text(encoding="utf-8"))["packages"]}
    assert listed["alpha"]["state"] == "installed" and listed["app"]["locked"]


def test_command_line_error_exits_instead_of_raising(env, tmp_path, monkeypatch):
    # a windowed build shows an uncaught error in a dialog that waits for a click (CI hung 10 min on a bad --out)
    bad = tmp_path / "no_such_folder" / "out.json"
    assert rp.handle_package_flags([rp.LIST_FLAG, rp.OUT_FLAG, str(bad)]) == 1
    good = tmp_path / "out.json"

    def boom(*_a, **_k):
        raise RuntimeError("list broke")
    monkeypatch.setattr(rp, "statuses", boom)
    assert rp.handle_package_flags([rp.LIST_FLAG, rp.OUT_FLAG, str(good)]) == 1
    assert "list broke" in json.loads(good.read_text(encoding="utf-8"))["error"]


def test_module_runs_as_a_script(env):
    completed = subprocess.run([sys.executable, os.path.join(SRC, "runtime_packages.py"), "--selftest", "nope"],
                               capture_output=True, text=True, env=dict(os.environ))
    assert completed.returncode == 1 and "Unknown package" in completed.stdout


# ---- the real catalog and statuses ---------------------------------------------------------------------------

def test_real_catalog_ids_groups_and_words():
    ids = [p.id for p in rp.CATALOG]
    assert ids == ["app", "manga", "gpu", "pytorch", "huggingface", "qa_truncation", "argos", "local_voice",
                   "ffmpeg"]
    by_id = {p.id: p for p in rp.CATALOG}
    assert by_id["app"].locked and by_id["manga"].group == "recommended"
    assert by_id["gpu"].replaces == ("pytorch",) and by_id["pytorch"].conflicts == ("gpu",)
    assert by_id["gpu"].priority < by_id["manga"].priority   # onnxruntime-gpu wins over onnxruntime
    for package_id in ("huggingface", "qa_truncation", "argos"):
        assert by_id[package_id].needs_any == ("pytorch", "gpu")
    assert by_id["local_voice"].delegate == "local_voice" and by_id["ffmpeg"].delegate == "ffmpeg"
    assert set(bpm.PACKAGE_REQUIREMENTS) == {p.id for p in rp.CATALOG if not p.delegate}


def test_pytorch_cpu_and_gpu_are_one_recommended_choice_cpu_first(monkeypatch):
    gpu, cpu = rp.get_package("gpu"), rp.get_package("pytorch")
    assert (gpu.title, gpu.variant_of, cpu.title, cpu.variant_of) == ("PyTorch (GPU)", "pytorch", "PyTorch (CPU)", "")
    assert rp.variants_of("pytorch") == ["gpu"] and rp.variants_of("manga") == []
    # an NVIDIA card no longer moves anything
    for card in ("NVIDIA GeForce RTX 4090", ""):
        monkeypatch.setattr(rp, "nvidia_gpu", lambda card=card: card)
        assert rp.effective_group(gpu) == rp.effective_group(cpu) == "recommended"
    st = lambda i, state="missing", **kw: rp.PackageStatus(i, rp.get_package(i).title, "", "recommended", state, **kw)
    entries = rp.choice_entries([st("manga"), st("gpu"), st("pytorch")])
    assert [(b.id, [o.id for o in opts]) for b, opts in entries] == [("manga", ["manga"]), ("pytorch", ["pytorch", "gpu"])]
    assert rp.chosen_variant(entries[1][1]) == "pytorch"
    # the GPU build is here: the entry opens on it (PyTorch (CPU) shows as part of it)
    here = rp.choice_entries([st("gpu", "installed"), st("pytorch", "installed", included_in="gpu")])
    assert rp.chosen_variant(here[0][1]) == "gpu"
    # None comes first in the choice; its Remove is for the build that is here, if any
    assert (rp.NONE_CHOICE, rp.NONE_LABEL) == ("none", "None")
    assert rp.present_variant(here[0][1]) == "gpu" and rp.present_variant(entries[1][1]) == ""
    # no GPU build on this system (macOS): PyTorch (CPU) alone
    mac = rp.choice_entries([st("gpu", "unavailable"), st("pytorch")])
    assert [(b.id, [o.id for o in opts]) for b, opts in mac] == [("pytorch", ["pytorch"])]
    assert rp.GPU_FOUND_NOTE.format(gpu="NVIDIA GeForce RTX 4090") == "NVIDIA GeForce RTX 4090 found"


def test_targets_and_asset_names():
    assert rp.current_target() == f"cp{sys.version_info[0]}{sys.version_info[1]}-{rp.platform_tag()}"
    assert rp.manifest_asset_name("cp313-win_amd64") == "Glossarion_packages_manifest_cp313-win_amd64.json"
    assert bpm.parse_target("cp313-win_amd64") == {"python": "3.13", "abi": "cp313", "platform": "win_amd64"}


def test_tiny_png_is_a_valid_png():
    data = rp.tiny_png()
    assert data.startswith(b"\x89PNG\r\n\x1a\n") and data.endswith(b"IEND\xaeB`\x82")


# ---- manifest ---------------------------------------------------------------------------------------------------

def test_manifest_validation(env):
    good = json.load(open(env.write_manifest(), encoding="utf-8"))
    rp.parse_manifest(good)
    for mutate in (lambda d: d.update(schema_version=2), lambda d: d.update(target="cp39-win32"),
                   lambda d: d["packages"]["alpha"]["wheels"][0].update(url="http://example.com/a.whl"),
                   lambda d: d["packages"]["alpha"]["wheels"][0].update(filename="../evil.whl"),
                   lambda d: d["packages"]["alpha"]["wheels"][0].update(sha256="xyz"),
                   lambda d: d["packages"]["alpha"]["wheels"][0].update(size=0)):
        data = json.loads(json.dumps(good))
        mutate(data)
        with pytest.raises(rp.ManifestError):
            rp.parse_manifest(data)


def test_bundled_manifest_is_used_without_network(env, monkeypatch, tmp_path):
    monkeypatch.delenv(rp.MANIFEST_ENV)
    bundled = tmp_path / "app"
    bundled.mkdir()
    data = {"schema_version": 1, "app_version": rp._app_version(), "target": rp.current_target(),
            "packages": {"alpha": {"wheels": env.packages["alpha"]}}}
    (bundled / rp.manifest_asset_name()).write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(rp, "_bundled_manifest_paths", lambda target: [str(bundled / rp.manifest_asset_name())])
    monkeypatch.setattr(rp, "fetch_release_manifest", lambda *a, **k: pytest.fail("no network"))
    manifest = rp.load_manifest()
    assert manifest.has("alpha") and manifest.total_size("alpha") == env.packages["alpha"][0]["size"]
    rp.forget_manifest()
    data["app_version"] = "0.0.1"   # another version's list is not used
    (bundled / rp.manifest_asset_name()).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(rp.ManifestError):
        rp.load_manifest(allow_fetch=False)


def test_release_manifest_is_verified_like_an_update(env, monkeypatch, tmp_path):
    monkeypatch.delenv(rp.MANIFEST_ENV)
    feed = os.path.join(env.wheels, "feed")
    os.makedirs(feed)
    target = rp.current_target()
    name = rp.manifest_asset_name(target)
    payload = json.dumps({"schema_version": 1, "app_version": "9.99.0", "target": target,
                          "packages": {"alpha": {"wheels": env.packages["alpha"]}}}).encode()
    with open(os.path.join(feed, name), "wb") as stream:
        stream.write(payload)
    feed_url = env.server.url + "feed/"

    def release(digest):
        return [{"tag_name": "v9.99.0", "draft": False, "prerelease": False, "body": "", "assets": [
            {"name": name, "size": len(payload), "digest": "sha256:" + digest,
             "browser_download_url": feed_url + name}]}]

    monkeypatch.setenv("GLOSSARION_UPDATE_TEST_FEED", feed_url)
    with open(os.path.join(feed, "releases.json"), "w", encoding="utf-8") as stream:
        json.dump(release(hashlib.sha256(payload).hexdigest()), stream)
    manifest = rp.load_manifest(app_version="9.99.0")
    assert manifest.source == "release" and manifest.has("alpha")
    cached = os.path.join(env.root, target, name)
    assert os.path.isfile(cached)   # kept for the next start
    rp.forget_manifest()
    os.remove(cached)
    with open(os.path.join(feed, "releases.json"), "w", encoding="utf-8") as stream:
        json.dump(release("0" * 64), stream)
    with pytest.raises(rp.ManifestError) as caught:
        rp.load_manifest(app_version="9.99.0")
    assert "does not match" in str(caught.value)


# ---- the manifest generator -------------------------------------------------------------------------------------

def _fake_report(*wheels):
    return {"install": [{"download_info": {"url": f"https://files.example/{n}-{v}-py3-none-any.whl",
                                           "archive_info": {"hashes": {"sha256": hashlib.sha256(n.encode()).hexdigest()}}},
                         "metadata": {"name": n, "version": v}} for n, v in wheels]}


def test_generator_pins_shares_and_drops_what_providers_bring():
    calls = []
    closures = {
        "onnxruntime": [("onnxruntime", "1.24.4"), ("numpy", "2.2.6"), ("protobuf", "6.0")],
        "torch": [("torch", "2.13.0+cpu"), ("numpy", "2.2.6"), ("sympy", "1.14")],
        "transformers": [("torch", "2.13.0+cpu"), ("sympy", "1.14"), ("transformers", "4.57.3")],
    }

    def runner(command, report):
        calls.append(command)
        if "transformers" in command:
            key = "transformers"
        elif any(c.startswith("torch==") for c in command):
            key = "torch"
        else:
            key = "onnxruntime"
        constraints = command[command.index("-c") + 1]
        calls.append(open(constraints, encoding="utf-8").read())
        return _fake_report(*closures[key])

    table = {"manga": {"requirements": ["onnxruntime"]},
             "pytorch": {"requirements": ["torch==2.13.0+cpu"], "index": bpm.CPU_INDEX},
             "huggingface": {"requirements": ["transformers"]}}
    manifest = bpm.build_manifest("cp312-win_amd64", base={"protobuf": "6.0"}, app_version="9.99.0",
                                  requirements=table, runner=runner, size_of=lambda url: 10, log=lambda _m: None)
    packages = manifest["packages"]
    assert [w["name"] for w in packages["manga"]["wheels"]] == ["onnxruntime", "numpy"]   # protobuf is in the base
    assert [w["name"] for w in packages["pytorch"]["wheels"]] == ["torch", "numpy", "sympy"]
    assert [w["name"] for w in packages["huggingface"]["wheels"]] == ["transformers"]   # torch comes with pytorch
    assert packages["manga"]["total_size"] == 20
    # numpy picked for manga is pinned for the later packages; the base pins go everywhere
    assert "numpy==2.2.6" in calls[3] and "protobuf==6.0" in calls[1]
    hf_command = calls[4]
    assert "torch==2.13.0+cpu" in hf_command and bpm.CPU_INDEX in hf_command
    assert {"--dry-run", "--ignore-installed", "--only-binary=:all:", "--report"} <= set(hf_command)
    assert hf_command[hf_command.index("--platform") + 1] == "win_amd64"
    assert hf_command[hf_command.index("--python-version") + 1] == "3.12"
    rp.parse_manifest(manifest, "cp312-win_amd64")


def test_generator_with_pips_real_resolver_offline(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    make_wheel(str(wheels), "rpk_dep", "1.0", {"rpk_dep/__init__.py": ""})
    path = os.path.join(str(wheels), "rpk_top-1.0-py3-none-any.whl")
    info = "rpk_top-1.0.dist-info"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("rpk_top/__init__.py", "")
        archive.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\nName: rpk-top\nVersion: 1.0\n"
                                             "Requires-Dist: rpk-dep\n")
        archive.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr(f"{info}/RECORD", "")
    manifest = bpm.build_manifest("cp313-win_amd64", ["manga"], app_version="9.99.0",
                                  pip_args=["--no-index", "--find-links", str(wheels)],
                                  requirements={"manga": {"requirements": ["rpk-top"]}}, log=lambda _m: None)
    wheels_out = manifest["packages"]["manga"]["wheels"]
    assert sorted(w["name"] for w in wheels_out) == ["rpk-dep", "rpk-top"]
    for wheel in wheels_out:
        data = open(os.path.join(str(wheels), wheel["filename"]), "rb").read()
        assert wheel["size"] == len(data) and wheel["sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["target"] == "cp313-win_amd64" and manifest["python"] == "3.13"


def test_read_constraints(tmp_path):
    path = tmp_path / "base.txt"
    path.write_text("# base\nNumPy==2.2.6\nrequests[socks]==2.32.0 ; python_version>'3'\n-e .\nfoo>=1\n",
                    encoding="utf-8")
    assert bpm.read_constraints(str(path)) == {"numpy": "2.2.6", "requests": "2.32.0"}


# ---- the voice worker reuses the finder --------------------------------------------------------------------------

def test_voice_worker_uses_the_shared_finder(tmp_path):
    import halgakos_voice_worker as worker
    saved_meta, saved_path = list(sys.meta_path), list(sys.path)
    try:
        worker._prefer(str(tmp_path), "")
        assert isinstance(sys.meta_path[0], rp.PreferFolders)
        assert sys.meta_path[0].folders == [str(tmp_path)] and "torch" in sys.meta_path[0].names
    finally:
        sys.meta_path[:] = saved_meta
        sys.path[:] = saved_path
    assert not hasattr(worker, "_PreferFolders")


# ---- review fixes ------------------------------------------------------------------------------------------------

def test_flet_on_a_computer_is_not_a_phone(monkeypatch):
    monkeypatch.setenv("GLOSSARION_MOBILE", "1")   # every Flet run sets it, Flet Mini on Windows too
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    monkeypatch.setenv("GLOSSARION_PLATFORM", "desktop")
    assert not rp.on_phone()
    for platform in ("android", "ios"):
        monkeypatch.setenv("GLOSSARION_PLATFORM", platform)
        assert rp.on_phone()
    monkeypatch.delenv("GLOSSARION_PLATFORM")
    monkeypatch.setenv("FLET_PLATFORM", "android")
    assert rp.on_phone()


def test_removing_gpu_is_refused_while_a_package_needs_torch(env):
    rp.install(["beta"])            # brings torchy
    rp.install(["gputhing"])        # replaces torchy; torchy now shows as part of it
    assert rp.status("torchy").included_in == "gputhing"
    with pytest.raises(rp.PackageConflict) as caught:
        rp.remove(["gputhing"])
    assert str(caught.value) == rp.ERR_NEEDED_BY.format(needed_by="Beta", title="GPU thing")
    assert rp.remove(["beta", "gputhing"]).removed == ["beta", "gputhing"]


@pytest.mark.skipif(os.name != "nt", reason="Windows refuses to rename a folder with an open file")
def test_a_folder_in_use_is_never_half_deleted(tmp_path):
    folder = tmp_path / "pkg"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.py").write_text("A = 1\n", encoding="utf-8")
    held = open(folder / "sub" / "lib.dll", "wb")   # like a DLL another Glossarion has loaded
    try:
        assert rp._move_aside(str(folder)) is False
        assert (folder / "a.py").is_file()   # nothing was deleted
    finally:
        held.close()
    assert rp._move_aside(str(folder)) is True
    assert not folder.exists() and not (tmp_path / ("pkg" + rp.OLD_SUFFIX)).exists()


def test_helper_processes_leave_pending_work_to_the_app(env):
    rp.install(["alpha"])
    import rpk_alpha  # noqa: F401
    env.packages["alpha"] = []
    env.add("alpha", "rpk-alpha", "1.0", {"rpk_alpha/__init__.py": "VALUE = 'new'\n"})
    env.write_manifest()
    assert rp.install(["alpha"]).restart_required
    _reset_state(env.root)   # a multiprocessing child of the running app
    report = rp.activate(finish_pending=False)
    assert report.active == ["alpha"]
    assert os.path.isfile(_marker(env, "alpha", pending=True))   # untouched
    _reset_state(env.root)   # the app's next start
    rp.activate()
    assert not os.path.exists(_marker(env, "alpha", pending=True))
    import rpk_alpha as fresh
    assert fresh.VALUE == "new"


def test_generator_hashes_a_wheel_its_index_publishes_no_hash_for():
    report = _fake_report(("torch", "2.13.0+cpu"), ("jinja2", "3.1.6"))
    del report["install"][1]["download_info"]["archive_info"]["hashes"]
    hashed = []

    def hash_of(url):
        hashed.append(url)
        return "a" * 64, 123

    manifest = bpm.build_manifest("cp312-win_amd64", ["pytorch"], app_version="9.99.0",
                                  requirements={"pytorch": {"requirements": ["torch==2.13.0+cpu"]}},
                                  runner=lambda command, path: report, size_of=lambda url: 10,
                                  hash_of=hash_of, log=lambda _m: None)
    wheels = {w["name"]: w for w in manifest["packages"]["pytorch"]["wheels"]}
    assert hashed == [wheels["jinja2"]["url"]]
    assert wheels["jinja2"]["sha256"] == "a" * 64 and wheels["jinja2"]["size"] == 123
    assert wheels["torch"]["size"] == 10
    rp.parse_manifest(manifest, "cp312-win_amd64")


def test_url_sha256_hashes_a_local_file(tmp_path):
    path = tmp_path / "x-1.0-py3-none-any.whl"
    path.write_bytes(b"wheel bytes")
    assert bpm.url_sha256(path.as_uri()) == (hashlib.sha256(b"wheel bytes").hexdigest(), 11)
    with pytest.raises(ValueError):
        bpm.url_sha256("http://example.com/x.whl")


def test_translator_gui_activates_before_freeze_support():
    """Multiprocessing children run their work inside freeze_support(): the packages must be active there too, and
    the helpers must not finish pending installs under the running app."""
    source = open(os.path.join(SRC, "translator_gui.py"), encoding="utf-8").read()
    head = source[:source.index("class ")]
    activate = head.index("_runtime_packages.activate(finish_pending=")
    assert activate < head.index("multiprocessing.freeze_support()")
    assert head.index("--halgakos-voice-worker") < activate
    for flag in ("--multiprocessing-fork", "--run-metadata-translation-worker", "--run-translation-instance"):
        assert flag in head[activate - 600:activate + 400]
    assert head.count("_runtime_packages.activate(") == 1


# ---- the shared words and the manga download screen's list ----------------------------------------------------

def test_install_and_remove_questions_are_the_words_every_gui_shows():
    plan = rp.InstallPlan(ids=["pytorch", "huggingface"], added=["pytorch"], total_bytes=300 * 1024 * 1024)
    assert rp.install_question(plan) == (
        "Install Hugging Face models?",
        "Downloads 300 MB. Hugging Face models needs PyTorch (CPU), so that is installed too.")
    gpu = rp.InstallPlan(ids=["gpu"], replaced=["pytorch"], total_bytes=3 * 1024 ** 3)
    assert rp.install_question(gpu) == ("Install PyTorch (GPU)?",
                                        "Downloads 3.0 GB. PyTorch (CPU) is removed.")
    assert rp.remove_question("argos") == ("Remove Offline translator?", rp.REMOVE_TEXT)
    assert rp.install_question(plan, lambda i: i.upper())[0] == "Install HUGGINGFACE?"


def test_manga_needs_lists_the_manga_package_then_the_models_the_settings_load():
    import types
    MB = 1024 * 1024
    specs = [types.SimpleNamespace(key="det", title="Detector", description="Finds bubbles.", size=11 * MB,
                                   cache_env="BUBBLE_CACHE_DIR"),
             types.SimpleNamespace(key="det", title="Detector", description="", size=11 * MB, cache_env="X"),
             types.SimpleNamespace(key="inp", title="Inpainter", description="", size=22 * MB,
                                   cache_env="MODEL_CACHE_DIR")]
    models = types.SimpleNamespace(required_models=lambda config: [] if config.get("cloud") else specs,
                                   is_installed=lambda spec: spec.key == "det",
                                   cache_dir=lambda env: os.path.join("C:/m", env))
    manga = rp.PackageStatus("manga", "Manga translation", "OCR...", "recommended", "missing", size=64 * MB)
    other = rp.PackageStatus("argos", "Offline translator", "", "optional", "missing", size=60 * MB)
    needs = rp.manga_needs({}, package_statuses=[manga, other], packages_folder="C:/p", models_module=models)
    assert [(i.kind, i.id, i.installed) for i in needs.items] == [
        ("package", "manga", False), ("model", "det", True), ("model", "inp", False)]
    assert needs.download_bytes == 86 * MB and not needs.ready
    assert needs.packages_dir == "C:/p" and needs.models_dir == "C:/m"
    # a phone: no packages; cloud settings: no models; built-in manga: ready
    assert [i.kind for i in rp.manga_needs({}, models_module=models).items] == ["model", "model"]
    built_in = rp.PackageStatus("manga", "Manga translation", "", "recommended", "built_in")
    assert rp.manga_needs({"cloud": True}, package_statuses=[built_in], models_module=models).ready
    pending = rp.PackageStatus("manga", "Manga translation", "", "recommended", "installed", restart_required=True)
    assert rp.manga_needs({}, package_statuses=[pending], models_module=False).restart
    assert rp.manga_gate_intro(86 * MB) == (
        "Your current manga settings run these on this computer. They are not part of the app download. About "
        "86 MB will be downloaded into the app's data folder; nothing is downloaded until you click the button.")
    assert "on this device" in rp.manga_gate_intro(0, phone=True) and "you tap the button" in rp.manga_gate_intro(0, True)
