"""The Reader's bars (Lithium layout) fit every phone and carry the right controls.

Owner request (v9.15.26): lay the bars out like the Lithium EPUB reader, with proper icons and without the
redundant bottom row. Top bar: back, then (right) search, the mode menu, reader settings (TT with a cog),
chapters and more, with the book title under them. Bottom bar: one strip with the chapter title, the page position
and the chapter slider. There is no previous / Chapters / Aa / Translate / next row any more.

These tests build the real ReaderScreen on a stand-in page at each width and check that the icon row's
fixed 48 dp targets fit the bar (a 320 dp phone included, which the old action row did not), the bottom
strip's title cannot push the page position off, and the removed controls are gone.

Run from src/mobile (mobile venv):
    python -m pytest -p no:cacheprovider -W ignore tests_host/test_reader_chrome_fit.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

needs_flet = pytest.mark.skipif(importlib.util.find_spec("flet") is None, reason="flet not installed")

ROUTE = "/reader/ab12cd34ef56"
# (width, height, (left, top, right, bottom) insets): small phones, the folded Fold cover screen,
# common phones, the unfolded Fold, a landscape phone with a cutout
SCREENS = [
    ("320x640", 320, 640, (0, 24, 0, 48)),
    ("344x882 fold cover", 344, 882, (0, 32, 0, 24)),
    ("360x740", 360, 740, (0, 24, 0, 48)),
    ("412x915", 412, 915, (0, 52, 0, 48)),
    ("840x1000 fold open", 840, 1000, (0, 32, 0, 24)),
    ("740x360 landscape", 740, 360, (48, 24, 0, 0)),
]
HIT = 48.0


def _screen(width: float, height: float, insets: tuple, scale: float = 1.0) -> Any:
    import flet as ft

    from glossarion_mobile.ui.reader.reader_view import ReaderDeps, ReaderScreen
    from glossarion_mobile.ui.router import parse_route

    left, top, right, bottom = insets
    page = types.SimpleNamespace(width=width, height=height, views=[], platform=None, web=False,
                                 media=types.SimpleNamespace(padding=ft.Padding(left=left, top=top, right=right,
                                                                                bottom=bottom)),
                                 show_dialog=lambda d: None, pop_dialog=lambda: None)
    state = types.SimpleNamespace(text_scale=types.SimpleNamespace(value=scale), system_text_scale=None)
    screen = ReaderScreen(parse_route(ROUTE), ReaderDeps(page=page, webview_ok=lambda: False,
                                                         extras={"state": state}))
    screen.build_view(ROUTE)
    return screen


def _icon_row(chrome: Any) -> Any:
    return chrome.top.content.content.controls[0]  # SafeArea > Column > the icon row


@needs_flet
def test_the_top_bar_is_back_then_search_mode_settings_chapters_more_over_the_book_title():
    import flet as ft

    screen = _screen(412, 915, (0, 52, 0, 48))
    chrome = screen.chrome
    row = _icon_row(chrome)
    keys = [getattr(c, "key", None) for c in row.controls]
    # search left of the translate (mode) icon (owner request)
    assert keys == ["reader-back", None, "reader-search", "reader-mode", "reader-settings", "reader-toc",
                    "reader-more"], keys
    assert isinstance(row.controls[1], ft.Container) and row.controls[1].expand  # pushes the rest to the right
    glyph = chrome.settings_button.icon  # TT with a small cog over its corner
    assert isinstance(glyph, ft.Stack) and glyph.controls[0].icon == ft.Icons.FORMAT_SIZE
    assert chrome.settings_badge.content.icon == ft.Icons.SETTINGS
    # the Stack does not take the button's icon_color, so both icons get the bar's icon colour (emulator: the TT
    # drew in the theme grey next to the other icons)
    chrome.set_colours("#2e2e2e", "#d4d4d4", dark=True)
    assert chrome.settings_button.icon_color == "#d4d4d4"
    assert glyph.controls[0].color == "#d4d4d4" and chrome.settings_badge.content.color == "#d4d4d4"
    assert chrome.toc_button.icon == ft.Icons.FORMAT_LIST_BULLETED
    assert chrome.more_button.icon == ft.Icons.MORE_VERT and chrome.mode_button.icon == ft.Icons.TRANSLATE
    # row 2 is the book title, in a title style
    title_row = chrome.top.content.content.controls[1]
    assert title_row.content is chrome.book_title
    assert chrome.book_title.theme_style == ft.TextThemeStyle.TITLE_MEDIUM
    # proper icons everywhere: icon buttons with a tooltip, no emoji text labels
    # the more and mode buttons open a card under the bar (like the Aa panel), not a popup menu over it
    for button in (chrome.back_button, chrome.search_button, chrome.settings_button, chrome.toc_button,
                   chrome.more_button, chrome.mode_button):
        assert isinstance(button, ft.IconButton) and button.tooltip


def test_whole_book_pages_are_estimated_from_each_chapters_text():
    from glossarion_mobile.ui.reader import model as rm

    assert rm.text_weight("<p>ab c</p><script>var x=1</script>") == 3
    # chapter 1 is open with 10 pages for 100 characters: the others get 0.1 page per character
    pages = rm.book_pages([200, 100, 55, 1], 1, 10)
    assert pages == [20, 10, 6, 1]
    assert rm.book_page(pages, 0, 0) == 1 and rm.book_page(pages, 1, 0) == 21 and rm.book_page(pages, 3, 0) == 37
    assert rm.book_page_target(pages, 1) == (0, 0.0)
    assert rm.book_page_target(pages, 20) == (0, 1.0)
    assert rm.book_page_target(pages, 21) == (1, 0.0)
    assert rm.book_page_target(pages, 37) == (3, 0.0)
    assert rm.book_pages([], 0, 5) == [] and rm.book_pages([5], 0, 0) == []


@needs_flet
def test_paged_layouts_count_pages_of_the_whole_book_not_of_the_chapter():
    screen = _screen(412, 915, (0, 52, 0, 48))
    chrome = screen.chrome
    calls = []
    chrome.on_slider = lambda *args: calls.append(args)
    chrome.set_progress(index=1, total=3, page=2, count=10, paged=True, percent=40, weights=[100, 100, 300])
    assert chrome.book_pages == [10, 10, 30]
    assert chrome.page_text.value == "13/50"
    assert chrome.slider.min == 1 and chrome.slider.max == 50 and chrome.slider.value == 13
    # releasing the thumb on book page 30 opens chapter 3 at the right fraction
    chrome._on_slider(types.SimpleNamespace(control=types.SimpleNamespace(value=30.2)))
    assert calls[-1] == (2, 9 / 29)
    # scroll layouts keep the chapter slider and the book percent
    chrome.set_progress(index=1, total=3, page=None, count=None, paged=False, percent=40, weights=None)
    assert chrome.book_pages == [] and chrome.page_text.value == "40%" and chrome.slider.max == 2
    chrome._on_slider(types.SimpleNamespace(control=types.SimpleNamespace(value=2)))
    assert calls[-1] == (2,)


@needs_flet
def test_there_is_no_bottom_action_row_and_no_separate_progress_lines():
    screen = _screen(412, 915, (0, 52, 0, 48))
    chrome = screen.chrome
    for name in ("action_row", "middle_actions", "prev_button", "next_button", "chapters_button", "aa_button",
                 "translate_button", "progress_text", "details_button", "segments", "mode_buttons"):
        assert not hasattr(chrome, name), name
    column = chrome.bottom.content.content
    assert len(column.controls) == 2  # the title / page strip and the slider under it
    strip, slider_row = (c.content for c in column.controls)  # each row in a fixed-height box (BOTTOM_BAR_HEIGHT)
    assert strip.controls == [chrome.bookmark_icon, chrome.chapter_title, chrome.page_text] and slider_row.controls == [chrome.slider]


@needs_flet
@pytest.mark.parametrize("name,width,height,insets", SCREENS, ids=[s[0] for s in SCREENS])
def test_every_top_control_fits_the_bar(name, width, height, insets):
    from glossarion_mobile.ui.reader import chrome as ch

    screen = _screen(width, height, insets)
    chrome = screen.chrome
    chrome.set_modes({"original": True, "translated": True, "bilingual": True}, "translated", show=True)
    row = _icon_row(chrome)
    assert row.spacing == 0
    fixed = [c for c in row.controls if not getattr(c, "expand", False) and c.visible is not False]
    assert len(fixed) == 6  # back, mode, search, settings, chapters, more
    for control in fixed:
        constraints = getattr(control, "size_constraints", None)
        if constraints is not None:
            assert constraints.min_width == HIT and constraints.min_height == HIT, control.key  # thumb-sized
    left, _top, right, _bottom = screen._page_insets()
    inner = screen._size()[0] - left - right - 2 * ch.BAR_PADDING  # the bar's SafeArea keeps the side insets clear
    assert len(fixed) * HIT <= inner, (name, len(fixed) * HIT, inner)


@needs_flet
def test_the_bottom_strip_cannot_push_the_page_position_off():
    import flet as ft

    screen = _screen(320, 640, (0, 24, 0, 48), 2.0)
    chrome = screen.chrome
    assert chrome.chapter_title.expand and chrome.chapter_title.overflow == ft.TextOverflow.ELLIPSIS
    assert chrome.chapter_title.max_lines == 1 and chrome.page_text.max_lines == 1
    assert chrome.book_title.max_lines == 1 and chrome.book_title.overflow == ft.TextOverflow.ELLIPSIS


@needs_flet
def test_the_settings_panel_starts_under_the_top_bar():
    from glossarion_mobile.ui.reader.chrome import BAR_PADDING, BOOK_TITLE_HEIGHT, TOP_BAR_HEIGHT

    assert TOP_BAR_HEIGHT == 2 * BAR_PADDING + 48 + BOOK_TITLE_HEIGHT
    screen = _screen(412, 915, (0, 52, 0, 48))
    screen.open_aa()
    assert screen.settings_slot.visible and screen.settings_slot.top == 52 + TOP_BAR_HEIGHT + 4
    screen.close_aa()
    assert not screen.settings_slot.visible
