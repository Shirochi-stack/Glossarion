"""Book page › "+ Update EPUB" in the Flet app (the desktop Progress Manager's Update EPUB tab).

The fixture Library of test_library_ui (Library/Raw/Book.epub ch001-ch004 + Output/Book, chapters 1-3 translated).
The new EPUB keeps ch001 and ch004 as they are, changes ch002's text, drops ch003 and adds ch005 / ch006: the panels
show 2 new (green), 1 overwritten (orange, translated), 1 deleted (red), 2 unchanged. The EPUBs are read on the io
pool while the Halgakos loader shows; Update asks once (counts, warning, summary), applies, rebuilds the page and
reads the Current panel again from the new file.

Run from src/mobile with the mobile venv (Python 3.12):
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_update_epub_tab_flet.py
"""

from __future__ import annotations

import asyncio
import importlib.util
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

_UE_SPEC = importlib.util.spec_from_file_location("_glossarion_update_epub_tab_base",
                                                  Path(__file__).with_name("test_update_epub_flet.py"))
_UE = importlib.util.module_from_spec(_UE_SPEC)
_UE_SPEC.loader.exec_module(_UE)
_TLU = _UE._TLU

real_env = _TLU.real_env  # noqa: F811 - the fixture, re-exported for this module
needs_flet = _TLU.needs_flet

NEW_CHAPTERS = ["ch001.xhtml", "ch002.xhtml", "ch004.xhtml", "ch005.xhtml", "ch006.xhtml"]


def _new_epub(path: Path) -> Path:
    """The new EPUB: ch002 has different text (overwritten), ch003 is gone, ch005 / ch006 are added."""
    plain = Path(_TLU.make_epub(path.with_name("plain.epub"), NEW_CHAPTERS))
    with zipfile.ZipFile(plain) as src, zipfile.ZipFile(path, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "OEBPS/ch002.xhtml":
                data = data.replace(b"<p>text</p>", b"<p>rewritten text</p>")
            dst.writestr(info, data)
    plain.unlink()
    return path


def _screen(real_env, tmp_path, answers, picked=None, tab="update"):
    from glossarion_mobile.ui.library.book_page import BookPageScreen
    from glossarion_mobile.ui.router import parse_route

    service = real_env["service"]
    files = _UE.FakeFiles(tmp_path / "Inbox", picked=picked)
    conn, session = _TLU._TB._fake_session("android")
    book = service.snapshot.in_progress[0]
    ctx = _UE._ctx(session.page, service, files, answers)
    screen = BookPageScreen(parse_route(f"/library/book/{service.bid_for(book)}?tab={tab}"), ctx)
    screen.actions()
    _TLU._mount(session.page, screen.get_body())
    return screen, ctx, files


def test_tab_strings_match_the_shared_module():
    su = _TLU._core("source_update", "TAB_TITLE", "PICK_BUTTON", "CURRENT_PANEL", "AFTER_PANEL", "LOADING")
    if su is None:
        pytest.skip("source_update (tab strings) not importable")
    from glossarion_mobile.ui.library import update_epub
    from glossarion_mobile.ui.library.book_page import _TAB_LABELS

    assert update_epub.TAB_TITLE == su.TAB_TITLE == _TAB_LABELS["update"] == "+ Update EPUB"
    assert update_epub.PICK_BUTTON == su.PICK_BUTTON
    assert update_epub.CURRENT_PANEL == su.CURRENT_PANEL and update_epub.AFTER_PANEL == su.AFTER_PANEL
    assert update_epub.LOADING == su.LOADING
    assert update_epub.UPDATE_BUTTON == su.CONFIRM_BUTTON


def test_panels_stack_on_phones_and_sit_side_by_side_from_tablets():
    from glossarion_mobile.ui.library.update_tab import panels_side_by_side
    from glossarion_mobile.ui.responsive import SizeClass

    assert not panels_side_by_side(SizeClass.PHONE) and not panels_side_by_side("large_phone")
    assert panels_side_by_side(SizeClass.TABLET) and panels_side_by_side("wide") and panels_side_by_side("extra_wide")


def test_offered_for_epub_books_only():
    from glossarion_mobile.ui.library.update_tab import UpdateEpubTab

    page = types.SimpleNamespace(ctx=None, book={"raw_source_path": "/x/Book.epub"})
    tab = UpdateEpubTab(page)
    assert tab.offered
    page.book = {"raw_source_path": "/x/Book.txt"}
    assert not tab.offered
    page.book = {"raw_source_path": "/x/Book.epub", "missing_raw_file": True}
    assert not tab.offered


@needs_flet
def test_tab_reads_off_the_ui_thread_then_compares_and_updates(real_env, tmp_path, monkeypatch):
    _UE._needs_cores()
    su = _TLU._core("source_update", "current_files", "compare_update")
    if su is None:
        pytest.skip("source_update (comparison) not importable")
    _UE._translate_three(real_env)
    service = real_env["service"]
    raw = Path(real_env["raw"])
    new = _new_epub(tmp_path / "Downloads" / "Book 1-1200.epub")
    threads = []
    real_current, real_compare = su.current_files, su.compare_update

    def current_files(*a, **k):
        threads.append(("current", threading.current_thread() is threading.main_thread()))
        return real_current(*a, **k)

    def compare_update(*a, **k):
        threads.append(("compare", threading.current_thread() is threading.main_thread()))
        return real_compare(*a, **k)

    monkeypatch.setattr(su, "current_files", current_files)
    monkeypatch.setattr(su, "compare_update", compare_update)

    async def scenario():
        await service.refresh()
        screen, ctx, files = _screen(real_env, tmp_path, ["update", "ok"], picked=new)
        tab = screen.update_tab
        assert "update" in screen.tab_names and screen.current_tab == "update"
        bar_tab = screen.tabs.content.controls[0].tabs[screen.tab_index["update"]]
        art, label = bar_tab.label.controls
        assert label.value == "+ Update EPUB" and art.src == "halgakos_avatar.png"
        assert tab.loader.visible and tab.update_button.disabled  # the Halgakos loader until the panel is read
        assert tab.loader.content.controls[0].controls[0].src == "halgakos_chibi.png"
        await screen.load()
        assert not tab.loader.visible and tab.error == ""
        current = [(r.name, r.status, r.translation) for r in tab.comparison.current]
        assert [name for name, _s, _t in current] == ["ch001.xhtml", "ch002.xhtml", "ch003.xhtml", "ch004.xhtml"]
        assert current[0][2] == "completed" and current[3][2] == ""
        assert tab.after_list.items == [] and not tab.counts_text.visible and tab.update_button.disabled

        comparison = await tab.pick()
        assert comparison is not None and files.calls[0]["initial_directory"] == str(raw.parent)
        status = {r.name: r.status for r in comparison.current}
        assert status == {"ch001.xhtml": "unchanged", "ch002.xhtml": "overwritten", "ch003.xhtml": "deleted",
                          "ch004.xhtml": "unchanged"}
        after = {r.name: r.status for r in comparison.after}
        assert after == {"ch001.xhtml": "unchanged", "ch002.xhtml": "overwritten", "ch004.xhtml": "unchanged",
                         "ch005.xhtml": "new", "ch006.xhtml": "new"}
        assert tab.counts_text.value == "2 new · 1 overwritten · 1 deleted · 2 unchanged"
        assert tab.warning_text.visible and tab.warning_text.color == "#e8890c"
        assert tab.warning_text.value == ("Warning: 1 current HTML file will be overwritten with different content"
                                          " (1 translated).")
        assert not tab.update_button.disabled and not tab.loader.visible
        colours = {}
        for side, rows in (("current", tab.current_list), ("after", tab.after_list)):
            for row in rows.items:
                control = rows.controls[rows.key_of(row)]
                colours[(side, row.name)] = control.content.controls[0].color
        assert colours[("current", "ch002.xhtml")] == colours[("after", "ch002.xhtml")] == "#e8890c"
        assert colours[("current", "ch003.xhtml")] == "#d93a3a"
        assert colours[("after", "ch005.xhtml")] == colours[("after", "ch006.xhtml")] == "#2e9e44"
        assert colours[("current", "ch001.xhtml")] is None and colours[("after", "ch004.xhtml")] is None

        result = await tab.apply()
        assert result is not None
        (title, body), _done = ctx.extras["asked"]
        assert title == "Update EPUB" and body == comparison.confirm_text
        assert body.startswith("2 new · 1 overwritten · 1 deleted · 2 unchanged\nWarning: 1 current HTML file")
        assert "Current file: Book.epub (4 chapters)" in body
        # the Current panel is read again from the new file; the After panel is empty until the next pick
        assert [r.name for r in tab.comparison.current] == NEW_CHAPTERS
        assert tab.comparison.plan is None and tab.after_list.items == [] and tab.update_button.disabled
        rows = {r.filename: r for r in screen.progress.rows if r.filename}
        assert {"ch005.xhtml", "ch006.xhtml"} <= set(rows)
        screen.dispose()

    asyncio.run(scenario())
    assert raw.read_bytes() == new.read_bytes()
    assert not list((tmp_path / "Inbox").iterdir())  # the Inbox copy is removed
    assert threads and all(not on_main for _kind, on_main in threads), threads
    assert [kind for kind, _m in threads][:2] == ["current", "compare"]


@needs_flet
def test_cancel_keeps_the_pick_and_changes_nothing(real_env, tmp_path):
    _UE._needs_cores()
    if _TLU._core("source_update", "compare_update") is None:
        pytest.skip("source_update (comparison) not importable")
    service = real_env["service"]
    raw = Path(real_env["raw"])
    before = raw.read_bytes()
    new = _new_epub(tmp_path / "Downloads" / "Book new.epub")

    async def scenario():
        await service.refresh()
        screen, ctx, _files = _screen(real_env, tmp_path, ["cancel"], picked=new, tab="chapters")
        await screen.load()
        tab = screen.update_tab
        assert not tab.loaded  # read when the tab is entered, not with the page
        screen.set_tab("update")
        for _ in range(200):
            if tab.loaded and not tab.busy:
                break
            await asyncio.sleep(0.02)
        assert tab.loaded and len(tab.comparison.current) == 4
        assert await tab.pick() is not None
        assert await tab.apply() is None
        assert tab.comparison.plan is not None and not tab.update_button.disabled  # the panels stay
        screen.dispose()

    asyncio.run(scenario())
    assert raw.read_bytes() == before and not Path(str(raw) + ".bak").exists()
    assert not list((tmp_path / "Inbox").iterdir())  # leaving the page removes the Inbox copy


@needs_flet
def test_a_refused_second_pick_goes_back_to_the_current_panel(real_env, tmp_path):
    """The second pick is the book's own file (refused): the first pick's plan is not left to apply."""
    _UE._needs_cores()
    if _TLU._core("source_update", "compare_update") is None:
        pytest.skip("source_update (comparison) not importable")
    service = real_env["service"]
    raw = Path(real_env["raw"])
    before = raw.read_bytes()
    new = _new_epub(tmp_path / "Downloads" / "Book new.epub")

    async def scenario():
        await service.refresh()
        screen, ctx, files = _screen(real_env, tmp_path, ["ok"], picked=new)
        await screen.load()
        tab = screen.update_tab
        assert await tab.pick() is not None and tab.comparison.plan is not None
        files.picked = raw
        assert await tab.pick() is None
        assert ctx.extras["asked"][-1][0] == "Update EPUB"
        assert tab.comparison is not None and tab.comparison.plan is None
        assert len(tab.comparison.current) == 4 and tab.after_list.items == [] and tab.update_button.disabled
        assert await tab.apply() is None
        screen.dispose()

    asyncio.run(scenario())
    assert raw.read_bytes() == before and not Path(str(raw) + ".bak").exists()


@needs_flet
def test_running_job_refuses_before_the_picker_but_the_panel_shows(real_env, tmp_path):
    _UE._needs_cores()
    if _TLU._core("source_update", "current_files") is None:
        pytest.skip("source_update (comparison) not importable")
    service = real_env["service"]

    async def scenario():
        await service.refresh()
        screen, ctx, files = _screen(real_env, tmp_path, ["ok"], picked=None)
        service.jobs = types.SimpleNamespace(any_busy=lambda: True)
        await screen.load()
        tab = screen.update_tab
        assert len(tab.comparison.current) == 4 and tab.error == ""
        assert await tab.pick() is None
        assert ctx.extras["asked"] == [("Update EPUB", "A translation or glossary job is running. "
                                                       "Stop it or wait for it to finish, then update the EPUB.")]
        assert files.calls == []
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_no_tab_for_a_book_without_a_raw_epub(real_env, tmp_path):
    _UE._needs_cores()
    service = real_env["service"]

    async def scenario():
        await service.refresh()
        book = service.snapshot.in_progress[0]
        original = dict(book)
        book_without = {**original, "raw_source_path": "", "missing_raw_file": True}
        service.book_for_bid = lambda _bid: book_without
        screen, _ctx, _files = _screen(real_env, tmp_path, [], tab="update")
        assert "update" not in screen.tab_names and screen.current_tab == "overview"
        assert "update" not in screen.tab_bodies
        screen.dispose()

    asyncio.run(scenario())
    assert os.path.isfile(real_env["raw"])
