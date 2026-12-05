"""Book page › Images / TTS during a running translation: every chapter of the book is listed (the untranslated ones
as "Waiting for translation", never built, never failed) and the notice files carry the Glossary tab's Special File
(Skipped) mark when the glossary skips them -- the skip rules read through a ``ProgressOwner`` like the Glossary tab
and the Interactive Images job, and the spine read from the book's source EPUB when the workspace has no OPF.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \
        tests_host/test_interactive_images_whole_book_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MOBILE_DIR = HERE.parent
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")
pytest.importorskip("interactive_images_core")

import interactive_images_progress_core as ipc  # noqa: E402

NAMES = (["cover", "info"] + [f"chapter_notice{i:04d}" for i in range(1, 6)]
         + [f"chapter{i:04d}" for i in range(1, 7)])
NOTICES = [f"response_chapter_notice{i:04d}.html" for i in range(1, 6)]
WAITING = [f"response_chapter{i:04d}.html" for i in range(2, 7)]


def _ix():
    name = "_glossarion_interactive_images_mobile_whole_book"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _body(name: str) -> str:
    return '<img src="../Images/cover.jpg"/>' if name == "cover" else f"<h1>{name}</h1><p>Text of {name}.</p>"


def _book(tmp_path: Path) -> Path:
    """A Korean-style EPUB mid-translation; the workspace has no content.opf, only ``source_epub.txt``."""
    epub = tmp_path / "novel.epub"
    manifest = "".join(f'<item id="{n}" href="Text/{n}.xhtml" media-type="application/xhtml+xml"/>' for n in NAMES)
    spine = "".join(f'<itemref idref="{n}"/>' for n in NAMES)
    with zipfile.ZipFile(epub, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml",
                         '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                         'version="1.0"><rootfiles><rootfile full-path="OEBPS/content.opf" '
                         'media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr("OEBPS/content.opf",
                         '<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                         f"<metadata/><manifest>{manifest}</manifest><spine>{spine}</spine></package>")
        for name in NAMES:
            archive.writestr(f"OEBPS/Text/{name}.xhtml", f"<html><body>{_body(name)}</body></html>")
    out = tmp_path / "novel_workspace"
    out.mkdir()
    (out / "source_epub.txt").write_text(str(epub), encoding="utf-8")
    chapters = {}
    for name in NAMES[:9]:
        status = {"cover": "completed_image_only", "chapter0002": "in_progress"}.get(name, "completed")
        chapters[name] = {"actual_num": int(name[-4:]) if name[-1].isdigit() else 0,
                          "output_file": f"response_{name}.html", "status": status,
                          "original_basename": f"{name}.xhtml"}
        if status != "in_progress":
            (out / f"response_{name}.html").write_text(f"<html><body>{_body(name)}</body></html>", encoding="utf-8")
    (out / "translation_progress.json").write_text(json.dumps({"chapters": chapters}), encoding="utf-8")
    return out


@pytest.fixture(autouse=True)
def _no_run_env(monkeypatch):
    monkeypatch.delenv("EPUB_PATH", raising=False)
    ipc._SOURCE_CACHE.clear()
    yield
    ipc._SOURCE_CACHE.clear()


def test_images_and_tts_tabs_list_the_whole_book_with_the_glossary_special_marks(tmp_path):
    folder = _book(tmp_path)
    ix = _ix()
    saved: list = []

    class Service(ix.FakeService):
        config = {"never_consider_in_between_files_as_special": False}

        def config_snapshot(self):
            return dict(self.config)

        def save_owner_config(self, config):
            saved.append(config)
            return []

    async def scenario():
        from glossarion_mobile.ui.library import progress_model as pm
        from glossarion_mobile.ui.library.images_tab import ImagesTab

        u7 = ix._u7()
        _conn, session = u7._tb()._fake_session("android")
        service = Service(folder)
        # the rules are read through a ProgressOwner, as the job and the Glossary tab read them
        rules = pm.images_skip_rules(service, ipc)
        assert rules["special"]["protect_interior_special_files"] is False
        ctx = u7._tools_ctx(session.page, service=service)
        page = ix.FakeBookPage(ctx, service, folder)
        tab = ImagesTab(page)
        page.images_tab = tab
        u7._tools()._mount(session.page, tab.build())
        await page.reload_images()
        rows = {r.key: r for r in tab.view.rows}
        assert list(rows) == [f"response_{name}.html" for name in NAMES]
        assert [k for k, r in rows.items() if r.status == "waiting"] == WAITING
        assert all(rows[k].label == "Waiting for translation" and rows[k].palette == "queued" for k in WAITING)
        assert all(rows[k].status == "skipped" and "Special File (Skipped)" in rows[k].error for k in NOTICES)
        assert rows["response_cover.html"].error == "Image Only (Skipped)"
        # the counts cover the whole book: info and the six chapters (cover and notices skipped)
        assert tab.view.tab_count == "0/7"
        assert tab.view.total_text.startswith("Total: 7")
        chips = {c.key for c in tab.stats_row.controls}
        assert "ix-chip-waiting" in chips
        sheet = tab.open_row_sheet(rows[WAITING[0]])
        reasons = {item.key: item.disabled_reason for item in sheet.items}
        assert reasons["ix-act-build"] == "The selected chapters are not translated yet"
        # the TTS list: the same book
        tts = {r.key: r for r in tab.view.tts_rows}
        assert list(tts) == list(rows)
        assert [k for k, r in tts.items() if r.status == "waiting"] == WAITING
        assert "Waiting: 5" in tab.view.tts_text and tab.view.tts_text.startswith("Total: 7")
        # the setting turned back on: the notices are ordinary chapters again (the glossary extracts them too)
        Service.config = {}
        await page.reload_images()
        rows = {r.key: r for r in tab.view.rows}
        assert all(rows[k].status == "not_built" for k in NOTICES)

    asyncio.run(scenario())
