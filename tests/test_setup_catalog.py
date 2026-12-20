"""The setup installer (rust/engine/crates/glossarion-setup) carries the catalog's words in catalog.json and reads
the app's --package-install progress lines. These tests keep both in step with src/runtime_packages.py."""
import io
import json
import os
import sys
from contextlib import redirect_stderr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import runtime_packages as rp  # noqa: E402

CATALOG_JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rust", "engine", "crates",
                            "glossarion-setup", "src", "catalog.json")


def test_installer_catalog_matches_runtime_packages():
    with open(CATALOG_JSON, encoding="utf-8") as stream:
        shipped = json.load(stream)
    expected = [{"id": p.id, "title": p.title, "purpose": p.purpose, "group": p.group,
                 "needs_any": list(p.needs_any), "conflicts": list(p.conflicts), "replaces": list(p.replaces),
                 "platforms": list(p.platforms), "approx_size": p.approx_size,
                 "recommended_with_nvidia": p.recommended_with_nvidia, "delegate": p.delegate}
                for p in rp.CATALOG]
    assert shipped == expected, ("rust/engine/crates/glossarion-setup/src/catalog.json is out of date: regenerate it "
                                 "from runtime_packages.CATALOG")


def _run_install_cli(monkeypatch, tmp_path, env):
    def fake_install(ids, progress=None, cancel=None, manifest=None):
        progress(rp.InstallProgress("manga", "download", "a.whl", 10, 100, 10, 100, 5.0, 1, 2))
        progress(rp.InstallProgress("manga", "unpack", "a.whl", 100, 100, 100, 100, 5.0, 1, 2))
        progress(rp.InstallProgress("manga", "done"))
        return rp.InstallResult()

    monkeypatch.setattr(rp, "install", fake_install)
    monkeypatch.setattr(rp, "activate", lambda *a, **k: None)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    out = tmp_path / "out.json"
    err = io.StringIO()
    with redirect_stderr(err):
        code = rp.main(["--install", "manga", "--out", str(out)])
    return code, err.getvalue().splitlines(), out


def test_install_prints_json_progress_lines_for_the_installer(monkeypatch, tmp_path):
    code, lines, out = _run_install_cli(monkeypatch, tmp_path, {rp.PROGRESS_ENV: "1"})
    assert code == 0 and out.is_file()
    progress = [json.loads(line[len(rp.PROGRESS_LINE):]) for line in lines if line.startswith(rp.PROGRESS_LINE)]
    assert [p["phase"] for p in progress] == ["download", "unpack", "done"]
    assert progress[0]["package_id"] == "manga" and progress[0]["done_bytes"] == 10 and progress[0]["total_bytes"] == 100
    assert progress[0]["bytes_per_sec"] == 5.0 and progress[0]["index"] == 1 and progress[0]["count"] == 2


def test_install_without_the_variable_prints_only_the_phase_texts(monkeypatch, tmp_path):
    monkeypatch.delenv(rp.PROGRESS_ENV, raising=False)
    code, lines, _out = _run_install_cli(monkeypatch, tmp_path, {})
    assert code == 0
    assert lines == ["Manga translation: unpacking", "Manga translation: done"]
