"""🔄️ Update Existing EPUB in the Flet app (Library card ⋯ and Book page ⋯) over the shared ``source_update`` module.

The fixture Library of test_library_ui (Library/Raw/Book.epub ch001-ch004 + Output/Book): chapters 1-3 are
translated, the new EPUB (another file name) has ch001, ch002, ch004, ch005, ch006 (ch003 removed). The summary
says kept 2 / new 3 / missing 1; Cancel changes nothing; Update renames the source to Book.epub.bak, copies the new
file in under the old name, and the Book page lists the new chapters as pending while the translated ones keep their
status and output. A running job, the current source itself and a non-EPUB are refused before anything changes.

Run from src/mobile with the mobile venv (Python 3.12):
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_update_epub_flet.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import sys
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

_TLU_SPEC = importlib.util.spec_from_file_location("_glossarion_tlu_update_epub",
                                                   Path(__file__).with_name("test_library_ui.py"))
_TLU = importlib.util.module_from_spec(_TLU_SPEC)
_TLU_SPEC.loader.exec_module(_TLU)

real_env = _TLU.real_env  # noqa: F811 - the fixture, re-exported for this module
needs_flet = _TLU.needs_flet

NEW_CHAPTERS = ["ch001.xhtml", "ch002.xhtml", "ch004.xhtml", "ch005.xhtml", "ch006.xhtml"]


def _needs_cores():
    if _TLU._core("source_update", "plan_update", "apply_update") is None or _TLU._core(
            "progress_core", "build_book_progress", "read_only_view_data") is None:
        pytest.skip("source_update / progress_core not importable")


def _translate_three(env):
    """Chapters 1-3 translated (the fixture has 1 completed, 2 qa_failed, 3 pending)."""
    path = env["ws"] / "translation_progress.json"
    prog = json.loads(path.read_text(encoding="utf-8"))
    prog["chapters"]["3"]["status"] = "completed"
    prog["chapter_chunks"] = {}
    path.write_text(json.dumps(prog), encoding="utf-8")
    (env["ws"] / "response_ch003.html").write_text("<html><body>ch003</body></html>", encoding="utf-8")


class FakeFiles:
    """``FileBridge.pick_files``: the picked file copied into an Inbox (``ImportedFile`` path / source)."""

    def __init__(self, inbox: Path, picked=None) -> None:
        self.inbox = inbox
        self.picked = picked
        self.calls = []

    async def pick_files(self, **kwargs):
        self.calls.append(kwargs)
        if self.picked is None:
            return []
        self.inbox.mkdir(parents=True, exist_ok=True)
        copy = self.inbox / os.path.basename(self.picked)
        shutil.copyfile(self.picked, copy)
        return [types.SimpleNamespace(path=str(copy), name=copy.name, source=str(self.picked), reused=False)]


def _ctx(page, service, files, answers):
    from glossarion_mobile.ui.library.common import LibraryContext

    notes = []
    ctx = LibraryContext(service=service, page=page, files=files, prefs=service.prefs, platform="windows",
                         navigate=lambda *a, **k: None,
                         notify=lambda message, action=None, on_action=None: notes.append(message))
    ctx.extras["answers"] = list(answers)
    ctx.notes = notes
    return ctx


def test_labels_match_the_shared_module():
    su = _TLU._core("source_update", "BUTTON_LABEL", "TOOLTIP")
    if su is None:
        pytest.skip("source_update not importable")
    from glossarion_mobile.ui.library import update_epub

    assert update_epub.LABEL == su.BUTTON_LABEL == "🔄️ Update Existing EPUB"
    assert update_epub.TOOLTIP == su.TOOLTIP
    assert update_epub.update_epub_reason({"raw_source_path": "/x/Book.epub"}) is None
    assert update_epub.update_epub_reason({"raw_source_path": "/x/Book.txt"}) == update_epub.NOT_EPUB_REASON
    assert update_epub.update_epub_reason({"raw_source_path": "/x/Book.epub", "missing_raw_file": True})
    assert update_epub.update_epub_reason({}) == update_epub.NOT_EPUB_REASON


def test_manifest_bundles_source_update():
    text = (MOBILE_DIR / "backend_manifest.toml").read_text(encoding="utf-8")
    assert '"source_update"' in text


@needs_flet
def test_card_menu_offers_update_epub_and_cancel_changes_nothing(real_env, tmp_path):
    _needs_cores()
    from glossarion_mobile.ui.library.home import LibraryScreen
    from glossarion_mobile.ui.router import parse_route

    _translate_three(real_env)
    service = real_env["service"]
    raw = Path(real_env["raw"])
    before = raw.read_bytes()
    new = Path(_TLU.make_epub(tmp_path / "Downloads" / "Book 1-1200.epub", NEW_CHAPTERS))
    files = FakeFiles(tmp_path / "Inbox", picked=new)

    async def scenario():
        conn, session = _TLU._TB._fake_session("android")
        ctx = _ctx(session.page, service, files, ["cancel"])
        screen = LibraryScreen(parse_route("/library"), ctx)
        screen.actions()
        _TLU._mount(session.page, screen.get_body())
        await _TLU._scanned_screen(screen)
        book = service.snapshot.in_progress[0]
        items = {i.label: i for i in screen.card_actions(book).items}
        item = items["🔄️ Update Existing EPUB"]
        assert item.disabled_reason is None and item.key == "card-update-epub"
        result = await screen.update_epub(book)
        assert result is None
        (title, body), = ctx.extras["asked"]
        assert title == "Update EPUB"
        assert "Current file: Book.epub (4 chapters)" in body
        assert "New file: Book 1-1200.epub (5 chapters)" in body
        assert "Kept (translated chapters found in the new file): 2" in body
        assert "New chapters (pending): 3" in body
        assert "Missing from the new file: 1 (their translations stay in the output folder)" in body
        assert "ch003.xhtml" in body and "Book.epub.bak" in body
        assert files.calls[0]["dialog_title"] == "Pick the new EPUB for this book"
        assert files.calls[0]["allowed_extensions"] == ["epub"] and files.calls[0]["allow_multiple"] is False
        assert files.calls[0]["initial_directory"] == str(raw.parent)
        screen.dispose()

    asyncio.run(scenario())
    assert raw.read_bytes() == before and not Path(str(raw) + ".bak").exists()
    assert not list((tmp_path / "Inbox").iterdir())  # the Inbox copy is removed


@needs_flet
def test_book_page_update_keeps_progress_and_lists_new_chapters_pending(real_env, tmp_path):
    _needs_cores()
    from glossarion_mobile.ui.library.book_page import BookPageScreen
    from glossarion_mobile.ui.router import parse_route

    _translate_three(real_env)
    service = real_env["service"]
    raw = Path(real_env["raw"])
    Path(str(raw) + ".bak").write_bytes(b"an older backup")  # the second backup is numbered
    new = Path(_TLU.make_epub(tmp_path / "Downloads" / "Book 1-1200.epub", NEW_CHAPTERS))
    old_bytes = raw.read_bytes()
    files = FakeFiles(tmp_path / "Inbox", picked=new)

    async def scenario():
        conn, session = _TLU._TB._fake_session("android")
        page = session.page
        await service.refresh()
        book = service.snapshot.in_progress[0]
        ctx = _ctx(page, service, files, ["update", "ok"])
        screen = BookPageScreen(parse_route(f"/library/book/{service.bid_for(book)}?tab=chapters"), ctx)
        screen.actions()
        menu = {getattr(i, "key", None): i for i in screen.menu.items}
        item = menu["book-update-epub"]
        assert not item.disabled and item.content.value == "🔄️ Update Existing EPUB"
        assert item.content.tooltip.startswith("Replace this book's source EPUB")
        _TLU._mount(page, screen.get_body())
        await screen.load()
        result = await screen.update_epub()
        assert result is not None
        assert [t for t, _b in ctx.extras["asked"]] == ["Update EPUB", "Update EPUB"]
        assert ctx.extras["asked"][1][1] == ("Updated Book.epub from Book 1-1200.epub.\n"
                                             "The old file is kept as Book.epub.bak2.")
        rows = {r.filename: r for r in screen.progress.rows if r.filename}
        assert {"ch005.xhtml", "ch006.xhtml"} <= set(rows)
        assert rows["ch001.xhtml"].status == "completed"
        assert rows["ch001.xhtml"].output_file == "response_ch001.html"
        assert rows["ch002.xhtml"].status == "qa_failed"
        for name in ("ch004.xhtml", "ch005.xhtml", "ch006.xhtml"):
            assert rows[name].status not in ("completed", "qa_failed"), (name, rows[name].status)
        screen.dispose()

    asyncio.run(scenario())
    assert raw.read_bytes() == new.read_bytes()
    assert Path(str(raw) + ".bak2").read_bytes() == old_bytes
    assert Path(str(raw) + ".bak").read_bytes() == b"an older backup"
    assert (real_env["ws"] / "response_ch003.html").exists()  # a missing chapter keeps its output
    assert new.exists()


@pytest.mark.parametrize("case", ["running", "same_file", "not_epub", "picker_cancelled"])
@needs_flet
def test_refusals_change_nothing(real_env, tmp_path, case):
    _needs_cores()
    from glossarion_mobile.ui.library.update_epub import update_epub_flow

    service = real_env["service"]
    raw = Path(real_env["raw"])
    before = raw.read_bytes()
    picked = {"running": None, "same_file": raw, "picker_cancelled": None}.get(case)
    if case == "not_epub":
        picked = tmp_path / "Downloads" / "notes.epub"
        picked.parent.mkdir(parents=True)
        picked.write_text("not a zip", encoding="utf-8")
    files = FakeFiles(tmp_path / "Inbox", picked=picked)
    if case == "running":
        service.jobs = types.SimpleNamespace(any_busy=lambda: True)

    async def scenario():
        await service.refresh()
        book = service.snapshot.in_progress[0]
        ctx = _ctx(None, service, files, ["ok"])
        assert await update_epub_flow(ctx, book) is None
        return ctx

    ctx = asyncio.run(scenario())
    asked = ctx.extras.get("asked", [])
    if case == "running":
        assert asked == [("Update EPUB", "A translation or glossary job is running. "
                                         "Stop it or wait for it to finish, then update the EPUB.")]
        assert files.calls == []  # refused before the picker
    elif case == "same_file":
        assert asked == [("Update EPUB",
                          "The picked file is this book's current source EPUB. Pick the newer EPUB.")]
    elif case == "not_epub":
        assert asked == [("Update EPUB", "The picked file is not a readable EPUB:\nnotes.epub")]
    else:
        assert asked == [] and len(files.calls) == 1
    assert raw.read_bytes() == before
    assert not [p for p in raw.parent.iterdir() if ".bak" in p.name]
