"""The Reader's bars stay until a centre tap (no auto-hide), and a wide (unfolded foldable) screen is a
real reader: the Chapters button is in the top bar at every width and opens a side panel that can be shown
and hidden.

Owner reports: (1) the bars faded out by themselves without a tap (the 1 s auto-hide is gone); (2) on an unfolded Galaxy Z Fold (about 2176x1812 px, an 800-900 dp wide, nearly square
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


def _chrome():
    from glossarion_mobile.ui.reader.chrome import ReaderChrome

    noop = lambda *a: None  # noqa: E731
    return ReaderChrome(on_back=noop, on_mode=noop, on_search=noop, on_more=noop, on_chapters=noop,
                        on_settings=noop, on_slider=noop)


# ---- the bars stay until a centre tap --------------------------------------------------------------------


@needs_flet
def test_the_bars_do_not_hide_by_themselves():
    """Owner report (v9.15.26): the menu faded out without a tap. The bars now wait for a centre tap."""
    async def scenario():
        chrome = _chrome()
        chrome.set_visible(True)
        await asyncio.sleep(1.6)  # longer than the old 1 s auto-hide plus its fade
        assert chrome.visible and chrome.top.visible and chrome.bottom.visible
        assert chrome.top.opacity == 1.0 and not chrome.top.ignore_interactions
        for name in ("auto_hide", "arm", "hold", "release", "touch"):
            assert not hasattr(chrome, name), name

    asyncio.run(scenario())


@needs_flet
def test_the_bars_stay_through_page_events_and_a_centre_tap_toggles_them():
    async def scenario():
        screen = _screen()
        screen.state = "ready"
        screen.current_doc = "d1"
        screen.deduper.set_document("d1", 0)
        assert screen.chrome.visible  # up while the book opens
        await asyncio.sleep(1.4)
        assert screen.chrome.visible
        screen.handle_payload({"type": "page", "seq": 1, "page": 1, "count": 6, "chapter": 0})  # a swipe
        await asyncio.sleep(1.4)
        assert screen.chrome.visible  # a swipe neither hides nor re-arms anything
        screen.handle_payload({"type": "tap", "seq": 2, "chapter": 0})  # the centre tap
        assert not screen.chrome.visible
        await asyncio.sleep(0.4)
        assert not screen.chrome.top.visible and not screen.chrome.bottom.visible
        screen.handle_payload({"type": "tap", "seq": 3, "chapter": 0})
        assert screen.chrome.visible and screen.chrome.top.visible
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_reader_has_no_auto_hide_setting_or_delay():
    from glossarion_mobile.ui.reader import chrome as chrome_module
    from glossarion_mobile.ui.reader import reader_view

    assert not hasattr(reader_view, "CHROME_AUTO_HIDE") and not hasattr(chrome_module, "AUTO_HIDE_SECONDS")


# ---- wide screens ----------------------------------------------------------------------------------------

# (name, dp width, dp height): phones, a Z Fold 8 unfolded (about 2176x1812 px at 2.6x), a tablet
WIDTHS = [("phone", 412, 915), ("large phone", 600, 900), ("fold unfolded", 837, 697), ("tablet", 1280, 800)]


@needs_flet
@pytest.mark.parametrize("name,width,height", WIDTHS, ids=[w[0] for w in WIDTHS])
def test_the_chapters_button_is_in_the_top_bar_at_every_width(name, width, height):
    import flet as ft

    screen = _screen(width, height)
    chrome = screen.chrome
    top_row = chrome.top.content.content.controls[0]
    assert chrome.toc_button in top_row.controls and chrome.toc_button.key == "reader-toc"
    keys = [getattr(c, "key", None) for c in top_row.controls]
    assert keys[0] == "reader-back" and "reader-search" in keys and "reader-more" in keys
    assert isinstance(chrome.top.content, ft.SafeArea)
    # the bottom bar: the chapter title and page text, and the slider under them
    assert chrome.slider in chrome.bottom.content.content.controls[1].content.controls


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
