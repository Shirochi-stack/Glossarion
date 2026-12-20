"""The PySide6 base: the standard Windows folder build (src/translatoronefileoff.spec, released as
Glossarion_v<ver>.zip) that the setup installer installs and whose heavy libraries come from runtime_packages, its
spec helpers (spec_slim.bundled_distributions / dist_info_entries), the package test driver
(tools/base_package_test.py) and the CI workflow (.github/workflows/build-windows-base.yml). The separate Lite-derived
translator_Base.spec is retired: it had no QtWebEngine (web previews) and no package to add it back."""
import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BASE_SPEC = SRC / "translatoronefileoff.spec"
WORKFLOW = ROOT / ".github" / "workflows" / "build-windows-base.yml"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import runtime_packages  # noqa: E402
import spec_slim  # noqa: E402


def _load_tool():
    spec = importlib.util.spec_from_file_location("base_package_test_under_test", ROOT / "tools" / "base_package_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spec_list(source, name):
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{name} = ["))
    end = next(j for j in range(start + 1, len(lines)) if lines[j].rstrip() == "]")
    return ast.literal_eval("\n".join(lines[start:end + 1]).split("=", 1)[1].strip())


def _top_level_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            top.add(node.module.split(".")[0])
    return top


def _base_source():
    return BASE_SPEC.read_text(encoding="utf-8")


# ---- the spec ------------------------------------------------------------------------------------------------------

def test_base_is_the_standard_windows_folder_build():
    source = _base_source()
    text = source.replace("\r\n", "\n")
    assert "\nONE_FILE = False" in text
    assert 'APP_NAME = get_spec_app_name("translator.spec")' in source
    # the folder (and so the zip's one top folder) is Glossarion_v<ver>, the exe "Glossarion v<ver>.exe"
    assert "name=APP_NAME.replace(' ', '_')," in text
    import app_version
    name = app_version.get_spec_app_name("translator.spec")
    assert name == f"Glossarion {app_version.VERSION_TAG}"
    # a plain name: the title shows "Glossarion v<ver>", not an edition label
    assert app_version.get_runtime_package_label(name + ".exe") == ""
    assert "translator_Base.spec" not in app_version.SPEC_APP_NAMES
    assert not (SRC / "translator_Base.spec").exists()
    ast.parse(source)
    data = BASE_SPEC.read_bytes()
    assert data.count(b"\r\n") in (0, data.count(b"\n"))


def test_runtime_packages_ships_in_every_spec_and_the_generator_in_none():
    specs = sorted(SRC.glob("translator*.spec"))
    assert len(specs) == 14 and BASE_SPEC in specs
    for spec in specs:
        source = spec.read_text(encoding="utf-8")
        files = [Path(entry[0]).stem for entry in _spec_list(source, "app_files")]
        modules = _spec_list(source, "app_modules")
        assert files.count("runtime_packages") == 1 and modules.count("runtime_packages") == 1, spec.name
        assert "build_packages_manifest" not in files and "build_packages_manifest" not in modules, spec.name
    # GUI-free (it is imported before any GUI, by translator_gui's flag hook and the voice worker)
    assert not _top_level_imports(SRC / "runtime_packages.py") & {
        "PySide6", "flet", "translator_gui", "dpi_setup", "manga_integration", "update_manager"}


def test_base_ships_the_manga_scripts_and_the_local_voice_but_not_their_libraries():
    source = _base_source()
    files = [Path(entry[0]).stem for entry in _spec_list(source, "app_files")]
    modules = _spec_list(source, "app_modules")
    for name in ("manga_integration", "manga_translator", "bubble_detector", "local_inpainter", "ocr_manager",
                 "ImageRenderer", "manga_settings_dialog", "hayai_ocr", "halgakos_local_voice",
                 "halgakos_voice_worker"):
        assert files.count(name) == 1 and modules.count(name) == 1, name
    # the standard build's own contents stay: the Library / web previews (QtWebEngine) and PDF export (WeasyPrint)
    assert files.count("epub_library") == 1 and modules.count("epub_library") == 1
    text = source.replace("\r\n", "\n")
    for kept in ("PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "weasyprint"):
        assert kept not in set(_spec_list(source, "excludes")), kept
    assert "Qt6WebEngineCore" not in text and "msys2_bin" in text
    assert "(os.path.join('local_voice', 'halgakos.wav'), 'local_voice')" in text
    assert "datas.append(('Halgakos_NoChibi.png', '.'))" in text
    excludes = set(_spec_list(source, "excludes"))
    for package in runtime_packages.CATALOG:
        for module in package.modules:
            if package.delegate != "local_voice":
                assert module in excludes, (package.id, module)
    for module in ("torchvision", "torchaudio", "ultralytics", "diffusers", "rapidocr_onnxruntime", "qwen_tts",
                   "scipy", "matplotlib", "onnx"):
        assert module in excludes, module
    # what a downloaded package needs from the standard library / numpy stays
    # (numpy.f2py: SciPy's array_api_compat getattr()s every name in dir(numpy), the lazy f2py submodule included)
    for module in ("unittest", "doctest", "numpy.testing", "numpy.f2py", "numpy.f2py.*", "pdb", "manga_integration",
                   "manga_translator"):
        assert module not in excludes, module
    assert "getattr(sys, 'stdlib_module_names', ())" in text and "collect_submodules(_package, filter=_not_tests)" in text
    namespace: dict = {}
    exec(text[text.index("def _not_tests"):text.index("for _package in ('numpy', 'PIL', 'packaging')")], namespace)
    assert namespace["_not_tests"]("numpy.f2py.f2py2e") and namespace["_not_tests"]("numpy.f2py._backends")
    assert not namespace["_not_tests"]("numpy.f2py.tests.test_kind") and not namespace["_not_tests"]("numpy.tests")


def test_base_writes_its_pins_and_ships_the_metadata():
    text = _base_source().replace("\r\n", "\n")
    assert "bundled_distributions(a)" in text and "dist_info_entries(_base_dists)" in text
    assert 'f"Glossarion_packages_base_{_runtime_packages.current_target()}.txt"' in text
    # after the last filter of the analysis: the pins describe what really ships
    assert text.rindex("a.pure = [") < text.index("bundled_distributions(a)") < text.index("pyz = PYZ(")


def test_bundled_distributions_finds_dists_with_a_file_in_the_build(tmp_path):
    from importlib import metadata
    site = tmp_path / "site"
    for name, version, module in (("Pkg_A", "1.2", "pkg_a"), ("pkg-b", "3.0", "pkg_b"), ("Pkg.C", "0.1", "pkg_c")):
        (site / module).mkdir(parents=True)
        (site / module / "__init__.py").write_text("x = 1\n", encoding="utf-8")
        info = site / f"{module}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
        (info / "RECORD").write_text(f"{module}/__init__.py,,\n{info.name}/METADATA,,\n", encoding="utf-8")
        (info / "top_level.txt").write_text(module + "\n", encoding="utf-8")
    (site / "pkg_c" / "data.bin").write_bytes(b"\x00")
    with open(site / "pkg_c-0.1.dist-info" / "RECORD", "a", encoding="utf-8") as stream:
        stream.write("pkg_c/data.bin,,\n")
    analysis = SimpleNamespace(
        pure=[("pkg_a", str(site / "pkg_a" / "__init__.py"), "PYMODULE")],
        binaries=[],
        datas=[("pkg_c/data.bin", str(site / "pkg_c" / "data.bin"), "DATA")])
    found = spec_slim.bundled_distributions(analysis, metadata.distributions(path=[str(site)]))
    assert set(found) == {"pkg-a", "pkg-c"}
    assert found["pkg-a"][0] == "1.2" and Path(found["pkg-a"][1]).name == "pkg_a-1.2.dist-info"
    entries = spec_slim.dist_info_entries(found)
    dests = sorted(Path(dest).as_posix() for dest, _src, kind in entries if kind == "DATA")
    assert dests == ["pkg_a-1.2.dist-info/METADATA", "pkg_a-1.2.dist-info/top_level.txt",
                     "pkg_c-0.1.dist-info/METADATA", "pkg_c-0.1.dist-info/top_level.txt"]
    # the pins file build_packages_manifest.py reads
    import build_packages_manifest as bpm
    pins = tmp_path / "base.txt"
    pins.write_text("# comment\n" + "".join(f"{n}=={v}\n" for n, (v, _p) in sorted(found.items())), encoding="utf-8")
    assert bpm.read_constraints(str(pins)) == {"pkg-a": "1.2", "pkg-c": "0.1"}


def test_requirements_base_is_requirements_without_the_package_libraries():
    def names(path):
        result = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                result.add(line)
        return result
    full, base = names(ROOT / "requirements.txt"), names(ROOT / "requirements-base.txt")
    # torch 2.13 needs setuptools>=77.0.3 and the base pins the setuptools (pkg_resources) it bundles
    assert base - full == {"setuptools>=77.0.3,<81"}
    base -= {"setuptools>=77.0.3,<81"}
    assert base < full
    assert {line.split(">")[0].split("=")[0] for line in full - base} == {
        "torch", "sentence-transformers", "deep-translator", "scikit-learn", "opencv-python-headless"}


# ---- the CI workflow -----------------------------------------------------------------------------------------------

def test_workflow_builds_tests_and_uploads_the_base():
    import yaml
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = wf["jobs"]["base"]
    assert job["runs-on"] == "windows-latest"
    python = next(s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/setup-python"))
    assert python["with"]["python-version"] == "3.12"
    text = "\n".join(str(s.get("run", "")) for s in job["steps"])
    assert "pyinstaller --clean -y translatoronefileoff.spec" in text
    assert "pip install -r requirements-base.txt" in text
    assert "build_packages_manifest.py --target $env:PACKAGES_TARGET --base" in text
    assert "generate_update_metadata.py" not in text   # no .sha256.json sidecars: GitHub's asset digest
    # the release's Glossarion_v<ver>.zip: one top folder Glossarion_v<ver>/ (the spec's COLLECT name)
    assert 'Glossarion_v$version${hf}.zip' in text and "-Filter 'Glossarion_v*'" in text
    assert 'if ($env:BASE_NAME -ne "Glossarion_v$version")' in text
    assert "Compress-Archive -Path $env:BASE_APP " in text
    assert "tools/base_package_test.py run" in text
    assert text.index("Compress-Archive") < text.index("base_package_test.py run")  # zipped before any install
    assert wf["env"]["PACKAGES_TARGET"] == "cp312-win_amd64"
    # the CPU packages: every catalog package with wheels except the GPU one
    cpu = [p.id for p in runtime_packages.CATALOG if not p.locked and not p.delegate and p.id != "gpu"]
    assert wf["env"]["CPU_PACKAGES"].split() == cpu
    uploads = {s["with"]["name"]: s for s in job["steps"] if str(s.get("uses", "")).startswith("actions/upload-artifact")}
    assert set(uploads) == {"Glossarion-Windows-folder", "Glossarion-packages-manifest-cp312-win_amd64",
                            "base-package-test-records"}
    assert uploads["Glossarion-Windows-folder"]["with"]["path"] == "release-files/Glossarion_v*.zip"
    assert uploads["base-package-test-records"]["if"] == "always()"
    assert wf["permissions"] == {"contents": "read"}
    assert "release create" not in WORKFLOW.read_text(encoding="utf-8")


def test_release_job_attaches_the_folder_zip_and_manifest_without_sidecars():
    import fnmatch
    import yaml
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = wf["jobs"]["update-release"]["steps"]
    attach = next(s for s in steps if s.get("uses") == "./.github/actions/update-tag-release")
    patterns = attach["with"]["files"].split()
    assert patterns == ["Glossarion_v*.zip", "Glossarion_packages_manifest_*.json"]
    assert attach["with"]["exclude"] == "*.sha256.json"
    download = next(s for s in steps if str(s.get("uses", "")).startswith("actions/download-artifact"))
    assert download["with"]["pattern"] == "{Glossarion-Windows-folder,Glossarion-packages-manifest-cp312-win_amd64}"

    def uploaded(name):
        return (any(fnmatch.fnmatchcase(name, p) for p in patterns)
                and not fnmatch.fnmatchcase(name, attach["with"]["exclude"]))
    assert uploaded("Glossarion_v9.15.35.zip") and uploaded("Glossarion_v9.15.35_hotfix2.zip")
    assert uploaded("Glossarion_packages_manifest_cp312-win_amd64.json")
    for name in ("Glossarion_v9.15.35.zip.sha256.json", "Glossarion_packages_manifest_cp312-win_amd64.json.sha256.json",
                 "Glossarion_packages_base_cp312-win_amd64.txt"):
        assert not uploaded(name), name


def test_setup_workflow_names_the_installer_b_glossarion_setup_without_a_sidecar():
    import yaml
    path = ROOT / ".github" / "workflows" / "build-setup.yml"
    text = path.read_text(encoding="utf-8")
    wf = yaml.safe_load(text)
    run = wf["jobs"]["prepare"]["steps"][1]["run"]
    assert 'echo "asset=B_Glossarion_Setup_v${version}${hf}.exe"' in run
    assert 'echo "macos_asset=B_Glossarion_Setup_v${version}${hf}_MAC.dmg"' in run
    assert 'echo "linux_asset=B_Glossarion_Setup_v${version}${hf}_Linux.AppImage"' in run
    assert "generate_update_metadata.py" not in text and ".sha256.json" not in text.split("\nname:", 1)[1]
    assert "S_Glossarion" not in text
    attach = next(s for s in wf["jobs"]["update-release"]["steps"] if s.get("uses") == "./.github/actions/update-tag-release")
    assert attach["with"]["files"].split() == ["B_Glossarion_Setup_v*.exe", "B_Glossarion_Setup_v*_MAC.dmg",
                                               "B_Glossarion_Setup_v*_Linux.AppImage"]


def test_workflow_runs_only_when_its_files_change():
    """About 1 GB per run: by hand, from another workflow, or when a file the folder build is made from changes."""
    import yaml
    wf = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch", "workflow_call", "push", "pull_request"}
    paths = {"src/runtime_packages.py", "src/build_packages_manifest.py", "src/translatoronefileoff.spec",
             "src/spec_slim.py", "requirements-base.txt", "tools/base_package_test.py", ".github/workflows/build-windows-base.yml"}
    assert set(on["pull_request"]["paths"]) == paths == set(on["push"]["paths"])
    assert on["push"]["branches"] == ["main"]


def test_flet_mini_workflow_generates_the_cp313_manifest():
    import yaml
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "build-flet-mini.yml").read_text(encoding="utf-8"))
    steps = wf["jobs"]["windows"]["steps"]
    names = [s.get("name") for s in steps]
    step = steps[names.index("Runtime packages manifest (cp313-win_amd64)")]
    assert names.index("Build, check, smoke-run and package") < names.index(step["name"])
    assert "base_package_test.py pins src/mobile/build/site-packages" in step["run"]
    assert "build_packages_manifest.py --target cp313-win_amd64 --base" in step["run"]
    assert "generate_update_metadata.py" not in step["run"]   # no sidecar: GitHub's asset digest


# ---- tools/base_package_test.py ------------------------------------------------------------------------------------

def test_site_pins_lists_every_distribution(tmp_path):
    tool = _load_tool()
    for name, version in (("Numpy", "2.2.6"), ("opencv_python_headless", "4.12.0.88")):
        info = tmp_path / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    assert tool.site_pins(str(tmp_path)) == ["numpy==2.2.6", "opencv-python-headless==4.12.0.88"]
    out = tmp_path / "pins.txt"
    assert tool.main(["pins", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8").splitlines() == ["numpy==2.2.6", "opencv-python-headless==4.12.0.88"]


class _FakeApp:
    """Stands in for the frozen exe: answers the --package-* flags by writing the JSON runtime_packages would."""

    def __init__(self, built_in=(), selftest_ok=True, install_code=0):
        self.installed = set()
        self.built_in = set(built_in)
        self.selftest_ok = selftest_ok
        self.install_code = install_code
        self.calls = []

    def __call__(self, command, cwd=None, timeout=None, capture_output=False, text=False, errors=None):
        args = command[1:]
        self.calls.append(args)
        out = Path(args[args.index("--package-out") + 1])
        ids = [a for a in args[1:args.index("--package-out")] if not a.startswith("--") and not a.endswith(".json")]
        code = 0
        if args[0] == "--package-list":
            def state(i):
                return "built_in" if i in self.built_in else "installed" if i in self.installed else "missing"
            data = {"packages": [{"id": "app", "state": "built_in"}]
                    + [{"id": p.id, "state": state(p.id)} for p in runtime_packages.CATALOG if p.id != "app"]}
        elif args[0] == "--package-install":
            code = self.install_code
            if code == 0:
                self.installed.update(ids)
                data = {"installed": ids, "live": ids, "removed": [], "restart_required": []}
            else:
                data = {"error": "Download cancelled."}
        else:
            data = {"packages": {i: {"ok": self.selftest_ok, "detail": f"{i} fine" if self.selftest_ok else "ImportError",
                                     "state": "installed"} for i in ids}}
            code = 0 if self.selftest_ok else 1
        out.write_text(json.dumps(data), encoding="utf-8")
        return SimpleNamespace(returncode=code, stdout="", stderr="")


def _run_tool(tmp_path, monkeypatch, fake, packages=("manga", "pytorch")):
    tool = _load_tool()
    app = tmp_path / "Glossarion_Base_v1"
    app.mkdir()
    (app / "Glossarion_Base_v1.exe").write_bytes(b"MZ")
    monkeypatch.setattr(tool.subprocess, "run", fake)
    return tool.main(["run", "--app", str(app), "--packages", *packages, "--manifest", str(tmp_path / "m.json"),
                      "--records", str(tmp_path / "records")])


def test_package_test_passes_when_every_step_does(tmp_path, monkeypatch):
    fake = _FakeApp()
    assert _run_tool(tmp_path, monkeypatch, fake) == 0
    assert [c[0] for c in fake.calls] == ["--package-list", "--package-install", "--package-list", "--package-selftest"]
    install = fake.calls[1]
    assert install[1:3] == ["manga", "pytorch"] and "--package-manifest" in install
    assert json.loads((tmp_path / "records" / "selftest.json").read_text(encoding="utf-8"))["packages"]["manga"]["ok"]


@pytest.mark.parametrize("fake", [_FakeApp(built_in=("manga",)), _FakeApp(selftest_ok=False), _FakeApp(install_code=1)],
                         ids=["built-in", "selftest", "install"])
def test_package_test_fails_on_any_step(tmp_path, monkeypatch, fake):
    assert _run_tool(tmp_path, monkeypatch, fake) == 1
