"""The Reader's bars hide on their own after every interaction, and a wide (unfolded foldable) screen is a
real reader: the Chapters button is in the top bar at every width and opens a side panel that can be shown
and hidden.

Owner reports: (1) after a swipe turned the page, a centre tap showed the bars but they did not fade out
about a second later; (2) on an unfolded Galaxy Z Fold (about 2176x1812 px, an 800-900 dp wide, nearly square
screen) the Reader kept the chapters list hidden and did not behave like a regular reader.

Run from src/mobile (mobile venv):
    python -m pytest -p no:cacheprovider -W ignore tests_host/test_reader_menus_foldable.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

needs_flet = pytest.mark.skipif(importlib.util.find_spec("flet") is None, reason="flet not installed")

ROUTE = "/reader/ab12cd34ef56"


def _screen(width: float = 412, height: float = 915):
    import flet as ft

    from glossarion_mobile.ui.reader.reader_view import ReaderDeps, ReaderScreen
    from glossarion_mobile.ui.router import parse_route

    page = types.SimpleNamespace(width=width, height=height, views=[], platform=None, web=False,
                                 media=types.SimpleNamespace(padding=ft.Padding(left=0, top=24, right=0, bottom=48)),
                                 show_dialog=lambda d: None, pop_dialog=lambda: None)
    state = types.SimpleNamespace(text_scale=types.SimpleNamespace(value=1.0), system_text_scale=None)
    screen = ReaderScreen(parse_route(ROUTE), ReaderDeps(page=page, webview_ok=lambda: False,
                                                         extras={"state": state}))
    screen.build_view(ROUTE)
    return screen


def _chrome(auto_hide: float = 0.1, can_hide=None):
    from glossarion_mobile.ui.reader.chrome import ReaderChrome

    noop = lambda *a: None  # noqa: E731
    return ReaderChrome(on_back=noop, on_mode=noop, on_search=noop, on_more=noop, on_prev=noop, on_next=noop,
                        on_chapters=noop, on_aa=noop, on_translate=noop, on_slider=noop, auto_hide=auto_hide,
                        can_hide=can_hide)


# ---- auto-hide -------------------------------------------------------------------------------------------


@needs_flet
def test_the_bars_hide_by_themselves_after_the_delay():
    async def scenario():
        chrome = _chrome(0.1)
        chrome.set_visible(True)
        await asyncio.sleep(0.03)
        assert chrome.visible
        await asyncio.sleep(0.2)
        assert not chrome.visible and chrome.top.opacity == 0.0 and chrome.top.ignore_interactions

    asyncio.run(scenario())


@needs_flet
def test_each_interaction_restarts_the_wait_and_a_finger_on_a_bar_pauses_it():
    async def scenario():
        chrome = _chrome(0.12)
        chrome.set_visible(True)
        for _ in range(4):  # touches 0.06 s apart keep the bars up well past the 0.12 s delay
            await asyncio.sleep(0.06)
            chrome.touch()
        assert chrome.visible
        chrome.hold()  # a finger is down (a long press, a slider drag)
        await asyncio.sleep(0.25)
        assert chrome.visible
        chrome.release()
        await asyncio.sleep(0.04)
        assert chrome.visible
        await asyncio.sleep(0.25)
        assert not chrome.visible

    asyncio.run(scenario())


@needs_flet
def test_a_control_press_touches_and_the_slider_drag_holds():
    async def scenario():
        chrome = _chrome(0.1)
        chrome.set_visible(True)
        await asyncio.sleep(0.07)
        chrome.chapters_button.on_click(None)  # a press: the wait starts again
        await asyncio.sleep(0.07)
        assert chrome.visible
        chrome.slider.on_change_start(None)
        await asyncio.sleep(0.25)
        assert chrome.visible  # dragging the page slider
        chrome.slider.on_change_end(types.SimpleNamespace(control=types.SimpleNamespace(value=0)))
        await asyncio.sleep(0.3)
        assert not chrome.visible
        # the press guard around each bar: finger down holds, lift releases
        guard = chrome.top.content.content
        chrome.set_visible(True)
        guard.on_tap_down(None)
        await asyncio.sleep(0.25)
        assert chrome.visible
        guard.on_tap_up(None)
        await asyncio.sleep(0.3)
        assert not chrome.visible

    asyncio.run(scenario())


@needs_flet
def test_the_bars_stay_while_something_else_needs_them():
    async def scenario():
        busy = {"value": True}
        chrome = _chrome(0.05, can_hide=lambda: not busy["value"])
        chrome.set_visible(True)
        await asyncio.sleep(0.2)
        assert chrome.visible  # a selection is open / the book is still loading
        chrome.set_visible(False)
        await asyncio.sleep(0.1)
        assert not chrome.visible

    asyncio.run(scenario())


@needs_flet
def test_a_tap_after_a_swipe_shows_the_bars_and_they_hide_again():
    async def scenario():
        screen = _screen()
        screen.state = "ready"
        screen.chrome.auto_hide = 0.1
        screen.current_doc = "d1"
        screen.deduper.set_document("d1", 0)
        screen.chrome.set_visible(False)
        await asyncio.sleep(0.1)
        screen.handle_payload({"type": "page", "seq": 1, "page": 1, "count": 6, "chapter": 0})  # the swipe
        assert not screen.chrome.visible
        screen.handle_payload({"type": "tap", "seq": 2, "chapter": 0})  # the centre tap
        assert screen.chrome.visible
        await asyncio.sleep(0.35)
        assert not screen.chrome.visible
        # a page turn while the bars are up pushes the hide back
        screen.chrome.set_visible(True)
        await asyncio.sleep(0.07)
        screen.handle_payload({"type": "page", "seq": 3, "page": 2, "count": 6, "chapter": 0})
        await asyncio.sleep(0.07)
        assert screen.chrome.visible
        await asyncio.sleep(0.3)
        assert not screen.chrome.visible
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_reader_uses_a_one_second_delay():
    from glossarion_mobile.ui.reader.reader_view import CHROME_AUTO_HIDE

    assert CHROME_AUTO_HIDE == 1.0
    assert _screen().chrome.auto_hide == CHROME_AUTO_HIDE


# ---- wide screens ----------------------------------------------------------------------------------------

# (name, dp width, dp height): phones, a Z Fold 8 unfolded (about 2176x1812 px at 2.6x), a tablet
WIDTHS = [("phone", 412, 915), ("large phone", 600, 900), ("fold unfolded", 837, 697), ("tablet", 1280, 800)]


@needs_flet
@pytest.mark.parametrize("name,width,height", WIDTHS, ids=[w[0] for w in WIDTHS])
def test_the_chapters_button_is_in_the_top_bar_at_every_width(name, width, height):
    import flet as ft

    screen = _screen(width, height)
    chrome = screen.chrome
    top_row = chrome.top.content.content.content.controls[0]
    assert chrome.toc_button in top_row.controls and chrome.toc_button.key == "reader-toc"
    keys = [getattr(c, "key", None) for c in top_row.controls]
    assert keys[0] == "reader-back" and "reader-search" in keys and "reader-more" in keys
    assert isinstance(chrome.top.content, ft.SafeArea)
    # the bottom bar keeps the progress slider and the page text
    assert chrome.slider in chrome.bottom.content.content.content.controls[0].controls


@needs_flet
def test_a_foldable_inner_screen_gets_the_side_panel_that_shows_and_hides():
    from glossarion_mobile.ui.reader.reader_view import TOC_PANEL_MIN_WIDTH, TOC_PANEL_WIDTH

    assert TOC_PANEL_MIN_WIDTH <= 800  # the unfolded Z Fold (about 840 dp) is not a phone
    for width, height, panel in [(412, 915, False), (600, 900, False), (837, 697, True), (1280, 800, True)]:
        screen = _screen(width, height)
        assert screen.tablet_layout() is panel, width
        if not panel:
            continue
        assert not screen.panel_open and not screen.side_panel.visible  # hidden until asked for
        asyncio.run(screen.open_chapters())  # ☰ in the top bar
        assert screen.panel_open and screen.side_panel.visible and screen.side_panel.content is screen.toc.box
        assert screen._page_size()[0] == width - TOC_PANEL_WIDTH
        asyncio.run(screen.open_chapters())  # ☰ again: hidden
        assert not screen.panel_open and not screen.side_panel.visible
        assert screen._page_size()[0] == width


@needs_flet
def test_the_panel_gives_way_to_the_drawer_when_the_fold_closes():
    screen = _screen(837, 697)
    screen.session, screen.state = types.SimpleNamespace(), "ready"
    screen.layout = screen._effective_layout()
    screen.toggle_side_panel(True)
    assert screen.panel_open
    screen.page.width, screen.page.height = 374, 842  # folded: the cover screen
    screen._on_width()
    assert not screen.panel_open and not screen.side_panel.visible
    assert screen.toc.box in screen.toc.drawer.controls
