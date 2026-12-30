"""Tools > Interactive Images > Characters on mobile: the layout and the scroll position (owner 2026-12-18: "why does
clicking regenerate art affect my scroll position" / "move the settings and reference image to the left, and the
profiles to the right").

Wide windows (>= 1200 dp, the desktop ``ReferencesEditor``): the settings ("Which characters") and Art style in a
left column (40 % of the main area, at least 380 dp), the toolbar above a list that holds only the cards on the
right. Phones keep one list. Nothing above the cards changes height during a job (the toolbar is out of the cards
list on wide windows; its status keeps one line in the phone list), and a profile box being written by a job is
read-only, not disabled (Flutter hands a disabled field's focus to another field, which scrolls the list to it).

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_characters_layout_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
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

ft = pytest.importorskip("flet")
pytest.importorskip("interactive_images_core")


def _chars():
    """The Characters tab tests' helpers (book, base screen, _find)."""
    name = "_glossarion_interactive_images_characters"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_characters_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _ix():
    from glossarion_mobile.ui.tools import interactive_images as ix

    return ix


def _screen(tmp_path, folder, width):
    """The screen on a fake page ``width`` dp wide, mounted, on the Characters tab, with the book chosen."""
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import targets as tg

    u7 = _chars()._base()._u7()
    _conn, session = u7._tb()._fake_session("android")
    session.apply_page_patch({"width": width, "height": 900})
    page = session.page
    jobs = u7.U7Jobs()
    ctx = u7._tools_ctx(page, store={}, jobs=jobs)
    screen = _ix().InteractiveImagesScreen(parse_route("/tools/interactive-images?tab=characters"), ctx)
    u7._tools()._mount(page, screen.get_body())
    screen.did_show()
    screen.set_target(tg.ToolTarget(title="Lantern", folder=str(folder), bid="0123456789ab"))
    return screen, session, jobs


def _cards(screen):
    return [screen.cards[name].control for name in screen.cards]


def _one_list(screen):
    return [*screen.characters_top, screen.selection_bar, *_cards(screen), *screen.characters_bottom]


def test_phones_keep_one_list_with_a_one_line_status(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    ix = _ix()

    async def scenario():
        screen, session, jobs = _screen(tmp_path, folder, 400)
        try:
            await screen.load_references()
            assert not screen.characters_wide and screen.characters_settings is None
            page = screen.characters_page
            assert screen.characters_layout.content.controls[1] is page and page.key == "ix-references"
            assert screen.characters_layout.content.controls[0].content is screen.search_bar   # always in sight
            assert page.controls == _one_list(screen)
            # the status above the cards keeps one line: a long one does not push the cards down
            assert screen.refs_status.max_lines == 1 and screen.refs_status.overflow == ft.TextOverflow.ELLIPSIS
            job_id = await screen.card_generate("Mira", "art")
            assert screen.refs_status.value == "Working…" and screen.refs_status.tooltip == "Working…"
            jobs.finish(job_id, result={"references": {"profiles": 0, "images": 1, "failed": 2,
                                                       "no_image_model": "x" * 200}})
            await asyncio.sleep(0.2)
            status = screen.refs_status
            assert status.value.startswith("Done: 0 profile(s), 1 picture(s), 2 failed") and status.max_lines == 1
            assert status.tooltip == status.value
            assert page.controls == _one_list(screen)
            session.page.update()
            assert ix.SETTINGS_COLUMN(400) == 380
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_wide_windows_put_the_settings_left_and_the_cards_right(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    ix = _ix()
    find = _chars()._find

    async def scenario():
        screen, session, jobs = _screen(tmp_path, folder, 1700)
        try:
            await screen.load_references()
            assert screen.characters_wide
            row = screen.characters_layout.content
            assert isinstance(row, ft.Row) and row.controls[0] is screen.characters_left
            filter_card, toolbar = screen.characters_top
            # left: Which characters, then Art style (its picture and the book's art-style images)
            assert screen.characters_left.content is screen.characters_settings
            assert screen.characters_settings.controls == [filter_card, *screen.characters_bottom]
            assert find(screen.characters_settings, "ix-style-ref-thumb") is not None
            assert find(screen.characters_settings, "ix-pick") is not None
            # the left column: 40 % of the main area, never under 380 dp
            from glossarion_mobile.ui.components import surface

            main = surface.main_width(session.page)
            assert screen.characters_left.width == int(max(380, min(640, main * 0.4)))
            # right: the toolbar (fixed), then a list of the cards and nothing else
            right = row.controls[1]
            assert right.controls[0].content.controls == [toolbar, screen.search_bar, screen.selection_bar]
            assert right.controls[1] is screen.characters_page
            assert screen.characters_page.controls == _cards(screen)
            assert screen.refs_status.max_lines is None   # out of the cards list: it may wrap
            session.page.update()
            # Regenerate art, its progress and its end: the cards list still holds only the cards
            mira = screen.cards["Mira"]
            mira.art_button.on_click(None)
            await asyncio.sleep(0.1)
            job_id = screen.refs_job
            assert job_id and screen.characters_page.controls == _cards(screen)
            assert mira.art_button.disabled and screen.refs_status.value == "Working…"
            jobs.finish(job_id, result={"references": {"profiles": 0, "images": 1}})
            await asyncio.sleep(0.2)
            assert screen.characters_page.controls == _cards(screen) and screen.cards["Mira"] is mira
            session.page.update()
            # the window is resized: the column follows; a narrower one is held at 380 dp
            assert screen.fit_room(900) and screen.characters_left.width == 380
            assert not screen.fit_room(900)
            assert screen.fit_room(1300) and screen.characters_left.width == 520
            assert screen.fit_room(2000) and screen.characters_left.width == 640
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_layout_follows_the_size_class_and_keeps_the_cards(tmp_path):
    from glossarion_mobile.ui import responsive

    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, session, _jobs = _screen(tmp_path, folder, 1300)
        try:
            await screen.load_references()
            mira = screen.cards["Mira"]
            screen.set_card_open("Mira", True)
            screen.profile_changed("Mira", "A draft being typed")
            assert screen.characters_wide
            screen.apply_size_class(responsive.SizeClass.PHONE)
            session.page.update()
            page = screen.characters_page
            assert not screen.characters_wide and screen.characters_layout.content.controls[1] is page
            assert page.key == "ix-references-2"   # a fresh key: Flet freezes a list re-rendered under the old one
            assert page.controls == _one_list(screen)
            assert screen.cards["Mira"] is mira and mira.open and mira.profile.value == "A draft being typed"
            assert screen.refs_status.max_lines == 1
            screen.apply_size_class(responsive.SizeClass.PHONE)   # same class: nothing rebuilt
            assert screen.characters_page is page
            screen.apply_size_class(responsive.SizeClass.EXTRA_WIDE)
            session.page.update()
            assert screen.characters_wide and screen.characters_page.key == "ix-references-3"
            assert screen.characters_page.controls == _cards(screen)
            # the mounted cards still take updates after the moves
            mira.set_open(False)
            screen._render_refs()
            session.page.update()
            assert not hasattr(mira.control, "_frozen")
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_profile_box_a_job_writes_is_read_only_not_disabled(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _session, jobs = _screen(tmp_path, folder, 400)
        try:
            await screen.load_references()
            screen.set_card_open("Mira", True)
            screen.set_card_open("Tomas", True)
            mira, tomas = screen.cards["Mira"], screen.cards["Tomas"]
            job_id = await screen.card_generate("Mira", "profile")
            assert mira.profile.read_only and not mira.profile.disabled
            assert not tomas.profile.read_only and not tomas.profile.disabled
            jobs.finish(job_id, result={"references": {}})
            await asyncio.sleep(0.2)
            assert not mira.profile.read_only and not mira.profile.disabled
        finally:
            screen.dispose()

    asyncio.run(scenario())
