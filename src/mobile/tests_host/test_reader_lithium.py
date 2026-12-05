"""The Reader after the Lithium-style rework (owner request on v9.15.26).

* Pages turn only by swiping: "Tap edges to turn pages" is off by default, and a stored ``tap_zones: true``
  from before is dropped once (``model.migrate_reader_prefs``).
* The reader settings card (``AaSheet``): Flow tiles, as many Theme circles as fit led by Default (⋯ opens the
  Themes page), Text size as a percent, "All settings" (no chevron: the rest is on the Settings page).
* Themes are interactive style presets: the Book circle keeps the book's own CSS, a preset circle replaces it
  (also on a book with no style of its own); nothing touches config.json's ``epub_reader_theme`` or
  ``interactive_css_preset``.
* The mode menu, and Translate / Live view / Book Details / Share on the Settings page.

Run from src/mobile (mobile venv):
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_reader_lithium.py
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
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from glossarion_mobile.ui.reader import model as rm  # noqa: E402
from test_reader import cores, novel, DESKTOP_THEMES  # noqa: E402,F401  (the Reader's own fixtures)
from test_reader_interactive_content import THEME, _add_interactive_content, _chat_book, _session  # noqa: E402

needs_flet = pytest.mark.skipif(importlib.util.find_spec("flet") is None, reason="flet not installed")


# ---- tap zones off, migrated once ---------------------------------------------------------------------


def test_tap_zones_are_off_by_default():
    assert rm.MOBILE_DEFAULTS["tap_zones"] is False
    assert rm.resolve_settings({}.get).tap_zones is False
    assert rm.ReaderSettings().tap_zones is False
    # a stored choice still wins
    assert rm.resolve_settings({}.get, None, {"tap_zones": True, "version": rm.READER_PREFS_VERSION}).tap_zones


def test_a_stored_tap_zones_true_is_dropped_once():
    migrated = rm.migrate_reader_prefs({"tap_zones": True, "keep_screen_on": True})
    assert migrated == {"keep_screen_on": True, "version": rm.READER_PREFS_VERSION}
    assert rm.migrate_reader_prefs(migrated) is None  # done: the version is stored
    # the reader turns it on again afterwards: kept
    again = dict(migrated, tap_zones=True)
    assert rm.migrate_reader_prefs(again) is None and rm.resolve_settings({}.get, None, again).tap_zones
    # nothing stored at all: still marked, so a later choice is never dropped
    assert rm.migrate_reader_prefs(None) == {"version": rm.READER_PREFS_VERSION}
    assert rm.migrate_reader_prefs({"version": "junk", "tap_zones": True}) == {"version": rm.READER_PREFS_VERSION}


@needs_flet
def test_the_reader_screen_migrates_the_prefs_on_open_and_a_side_tap_only_toggles_the_bars(novel):
    from test_reader import _screen

    prefs_file = novel.tmp / "mobile_state.json"
    import json

    prefs_file.write_text(json.dumps({"reader_prefs": {"tap_zones": True, "follow_app_theme": True}}),
                          encoding="utf-8")

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        assert screen.settings.tap_zones is False and screen.settings.follow_app_theme is True
        assert screen.deps.prefs.get("reader_prefs") == {"follow_app_theme": True, "version": rm.READER_PREFS_VERSION}
        await screen.open()
        assert screen.chrome.visible
        screen._on_fallback_tap("next")  # the bottom-right tap of the owner's report: no page turn
        assert screen.index == 1 and not screen.chrome.visible
        screen._on_fallback_tap("prev")
        assert screen.index == 1 and screen.chrome.visible
        screen.dispose()

    asyncio.run(scenario())


# ---- the settings panel -------------------------------------------------------------------------------


def _panel(settings=None, *, double=False, book=False, changes=None, config=None, **kwargs):
    from glossarion_mobile.ui.reader.aa_sheet import AaSheet

    sink = [] if changes is None else changes
    return AaSheet(settings or rm.ReaderSettings(), DESKTOP_THEMES, double_allowed=double, has_book_style=book,
                   presets=rm.style_preset_choices(config or {}),
                   book_colours=("#1f1418", "#f6e7ea") if book else None,
                   on_change=lambda c, scope: sink.append((c, scope)), **kwargs), sink


def _walk(control):
    """Every control under ``control`` (content / controls / leading / trailing / title)."""
    out = [control]
    for name in ("content", "leading", "trailing", "title", "subtitle"):
        child = getattr(control, name, None)
        if child is not None and not isinstance(child, (str, int, float)):
            out += _walk(child)
    for child in getattr(control, "controls", None) or []:
        out += _walk(child)
    return out


@needs_flet
def test_flow_tiles_follow_the_layouts_we_have():
    import flet as ft

    sheet, changes = _panel()
    assert [t.key for t in sheet.flow_row.controls] == ["aa-flow-single_page", "aa-flow-scroll", "aa-flow-all_scroll"]
    labels = [t.content.controls[1].value for t in sheet.flow_row.controls]
    assert labels == ["Paged", "Scrolled", "Scroll all"]
    assert sheet.flow_row.controls[0].bgcolor == ft.Colors.PRIMARY_CONTAINER  # the selected tile is filled
    assert sheet.flow_row.controls[1].bgcolor != ft.Colors.PRIMARY_CONTAINER
    sheet.flow_row.controls[1].on_click(None)
    assert changes == [({"layout": "scroll"}, "all")]
    sheet.apply_settings(rm.ReaderSettings(layout="scroll"))
    assert sheet.flow_row.controls[1].bgcolor == ft.Colors.PRIMARY_CONTAINER
    tablet, _ = _panel(double=True)
    assert [t.key for t in tablet.flow_row.controls][1] == "aa-flow-double_page"


def _checked(control):
    import flet as ft

    return isinstance(control.content, ft.Icon) and control.content.icon == ft.Icons.CHECK


@needs_flet
def test_theme_circles_fit_the_card_default_first_then_the_one_in_use_and_the_recent_ones():
    import flet as ft
    import interactive_css_presets as icp

    from glossarion_mobile.ui.reader.aa_sheet import PANEL_WIDTH, circles_in_view

    opened = []
    sheet, changes = _panel(book=True, on_themes=lambda: opened.append("themes"))
    names = list(icp.BUILTIN_PRESET_NAMES)
    keys = [c.key for c in sheet.swatch_row.controls]
    assert len(keys) == circles_in_view(PANEL_WIDTH) == 5  # a fixed number that fits: no sideways scrolling
    assert sheet.swatch_row.scroll is None
    assert keys == ["aa-theme-book"] + [f"aa-theme-{i}" for i in range(4)]  # then the colour themes in order
    book = sheet.swatch_row.controls[0]
    assert book.bgcolor == "#1f1418" and book.tooltip == "Default" and _checked(book)  # nothing forced
    sheet._pick_preset("Classic Book")
    assert changes == [({"style_preset": "Classic Book"}, "all")]
    sheet.apply_settings(rm.ReaderSettings(style_preset="Classic Book"))
    circles = sheet.swatch_row.controls
    assert len(circles) == 5 and circles[1].key == f"aa-preset-{names.index('Classic Book')}"  # the one in use
    assert _checked(circles[1]) and circles[1].bgcolor == "#fbf8f1" and not _checked(circles[0])
    assert [_checked(c) for c in circles].count(True) == 1
    circles[0].on_click(None)  # back to the book's own CSS
    assert changes[-1] == ({"style_preset": ""}, "all")
    # while the card is open the circles keep their places: the pick never jumps from under the finger
    sheet.apply_settings(rm.ReaderSettings(), recent=[rm.style_token("p", "Classic Book")])
    assert [c.key for c in sheet.swatch_row.controls] == [c.key for c in circles]
    assert _checked(sheet.swatch_row.controls[0])
    # the circles picked last follow the one in use (the card opened again)
    sheet, changes = _panel(book=True, on_themes=lambda: opened.append("themes"),
                            recent=[rm.style_token("p", "Halgakos Rose"), rm.style_token("t", DESKTOP_THEMES[3]["name"])])
    keys = [c.key for c in sheet.swatch_row.controls]
    assert keys[:3] == ["aa-theme-book", f"aa-preset-{names.index('Halgakos Rose')}", "aa-theme-3"]
    assert _checked(sheet.swatch_row.controls[0])
    # a preset the Library no longer has (a deleted user preset) counts as Default
    sheet.apply_settings(rm.ReaderSettings(style_preset="Gone"))
    assert _checked(sheet.swatch_row.controls[0])
    # ⋯ at the row's end opens the Themes page
    assert sheet.theme_more.icon == ft.Icons.MORE_HORIZ and sheet.theme_more.tooltip == "Themes"
    sheet.theme_more.on_click(None)
    assert opened == ["themes"]


@needs_flet
def test_a_book_without_its_own_style_has_a_default_circle_that_picks_the_first_colour_theme():
    sheet, changes = _panel(rm.ReaderSettings(theme=2))
    book = sheet.swatch_row.controls[0]
    # Default stands for the plain reader colours (the first colour theme), which is not listed a second time
    assert book.key == "aa-theme-book" and book.bgcolor == DESKTOP_THEMES[0]["bg"] and not _checked(book)
    keys = [c.key for c in sheet.swatch_row.controls]
    assert "aa-theme-0" not in keys and "aa-theme-2" in keys and _checked(sheet.swatch_row.controls[1])
    book.on_click(None)  # a pick that does something: the first theme, no forced style
    assert changes == [({"theme": 0, "follow_app_theme": False, "style_preset": ""}, "all")]
    sheet.apply_settings(rm.ReaderSettings(theme=0))
    assert _checked(sheet.swatch_row.controls[0])
    assert [_checked(c) for c in sheet.swatch_row.controls].count(True) == 1


@needs_flet
def test_the_card_keeps_only_flow_brightness_theme_and_text_size_with_no_chevron():
    import flet as ft

    opened = []
    sheet, _ = _panel(on_all_settings=lambda: opened.append("all"))
    labels = [c.value for c in sheet.column.controls if isinstance(c, ft.Text)]
    assert labels == ["Flow", "Theme"]  # no brightness service on the host; Text size sits in its row
    assert not hasattr(sheet, "expand_button") and not hasattr(sheet, "rest") and not hasattr(sheet, "theme_list")
    icons = {getattr(c, "icon", None) for c in _walk(sheet.container)}
    assert ft.Icons.EXPAND_MORE not in icons and ft.Icons.EXPAND_LESS not in icons  # no chevron
    keys = {getattr(c, "key", None) for c in _walk(sheet.container)}
    for gone in ("aa-spacing", "aa-margins", "aa-zones", "aa-page-turn", "aa-awake", "aa-progress", "aa-follow",
                 "aa-scope"):
        assert gone not in keys, gone
    assert sheet.all_settings.visible and sheet.all_settings.key == "aa-all-settings"
    sheet.all_settings.on_click(None)
    assert opened == ["all"]
    plain, _ = _panel()
    assert not plain.all_settings.visible  # optional: only where the Reader has a Settings page


@needs_flet
def test_text_size_is_a_percent_of_14_pt_and_the_setting_stays_in_pt():
    sheet, changes = _panel(rm.ReaderSettings(font_size=14))
    assert sheet.size_pill.value == "100%" and rm.percent_for_size(21) == 150 and rm.percent_for_size(8) == 57
    sheet.larger.on_click(None)
    assert changes[-1] == ({"font_size": 15}, "all") and sheet.size_pill.value == "107%"
    sheet.smaller.on_click(None)
    assert changes[-1][0]["font_size"] == 13  # from the panel's own settings (the Reader applies and refreshes it)
    sheet.apply_settings(rm.ReaderSettings(font_size=28))
    assert sheet.size_pill.value == "200%"


@needs_flet
def test_the_panel_opens_closes_and_keeps_the_scope_contract(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        assert screen.settings_scrim.visible is False and screen.aa_sheet is None
        screen.chrome.settings_button.on_click(None)  # the settings icon opens it ...
        assert screen.aa_sheet is not None and screen.settings_slot.visible and screen.settings_scrim.visible
        assert screen.settings_slot.content is screen.aa_sheet.container and screen.settings_slot.right == 8
        assert screen.stack.controls.index(screen.settings_scrim) < screen.stack.controls.index(screen.top_slot)
        screen.chrome.settings_button.on_click(None)  # ... and closes it
        assert screen.aa_sheet is None and not screen.settings_slot.visible and not screen.settings_scrim.visible
        screen.open_aa()
        screen.settings_scrim.on_tap(None)  # a tap outside
        assert screen.aa_sheet is None
        screen.open_aa()
        await screen._on_confirm_pop()  # Android back closes the panel first and keeps the bars and the book
        assert screen.aa_sheet is None and screen.chrome.visible and not screen.disposed
        # on_change / scope: "This book" overrides stay out of config.json
        screen.open_aa()
        sheet = screen.aa_sheet
        screen._on_scope("book")  # picked on the Settings page: the card follows
        assert sheet.scope == "book"
        sheet._pick_theme(4)
        screen._flush_style()
        assert screen.settings.theme == 4 and screen.settings.style_preset == ""
        assert screen.deps.prefs.reader_book_settings("ab12cd34ef56") == {"theme": 4, "follow_app_theme": False,
                                                                           "style_preset": ""}
        assert not any("epub_reader_theme" in w for w in screen.deps.config.writes)
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_picking_a_preset_builds_the_page_again_and_is_saved_in_the_reader_prefs_not_in_config(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        renders = []
        real_render = screen.render

        async def spy(index, **kwargs):
            renders.append(kwargs)
            return await real_render(index, **kwargs)

        screen.render = spy
        screen.open_aa()
        sheet = screen.aa_sheet
        names = [p["name"] for p in sheet.presets]
        sheet._pick_preset("Classic Book")
        await asyncio.sleep(0.05)
        assert screen.settings.style_preset == "Classic Book" and len(renders) == 1  # the page is built again
        assert screen.theme["bg"] == "#fbf8f1" and screen.theme["fg"] == "#2b2620"  # the strips around it follow
        circle = sheet.swatch_row.controls[1]
        assert circle.key == f"aa-preset-{names.index('Classic Book')}" and _checked(circle)  # the check moved
        assert screen._recent_styles()[0] == rm.style_token("p", "Classic Book")  # remembered for the card
        screen._flush_style()
        assert screen.deps.prefs.get("reader_prefs")["style_preset"] == "Classic Book"
        assert not any(k in w for w in screen.deps.config.writes
                       for k in ("epub_reader_theme", "interactive_css_preset", "interactive_css_enabled"))
        sheet.swatch_row.controls[0].on_click(None)  # the Book: its own CSS again
        await asyncio.sleep(0.05)
        assert screen.settings.style_preset == "" and screen.theme["bg"] == DESKTOP_THEMES[0]["bg"]
        assert len(renders) == 2
        screen._on_scope("book")  # "This book": a book override, nothing in the All books prefs
        sheet._pick_preset("Dark Fantasy")
        screen._flush_style()
        assert screen.deps.prefs.reader_book_settings("ab12cd34ef56") == {"style_preset": "Dark Fantasy"}
        # the Default pick made for All books before the switch was saved there, not folded into This book
        assert screen.deps.prefs.get("reader_prefs")["style_preset"] == ""
        screen.dispose()

    asyncio.run(scenario())


# ---- interactive style presets replace the book's CSS ----------------------------------------------------


def test_preset_helpers_read_the_page_colours_from_the_presets_own_css():
    import interactive_css_presets as icp

    choices = rm.style_preset_choices({})
    assert [c["name"] for c in choices] == list(icp.BUILTIN_PRESET_NAMES)
    by_name = {c["name"]: c for c in choices}
    assert (by_name["Halgakos Rose"]["bg"], by_name["Halgakos Rose"]["fg"]) == ("#1f1418", "#f6e7ea")
    assert (by_name["Classic Book"]["bg"], by_name["Classic Book"]["fg"]) == ("#fbf8f1", "#2b2620")
    assert all(len(c["bg"]) == 7 and len(c["fg"]) == 7 for c in choices)
    user = {"interactive_css_user_presets": {"Short": ".glx-book { background-color: #123; }",
                                              "Named": ".glx-book { background-color: navy; }"}}
    extra = {c["name"]: c for c in rm.style_preset_choices(user)}
    assert extra["Short"]["bg"] == "#112233" and extra["Short"]["fg"] == "#ffffff"  # #rgb widened, text from contrast
    assert extra["Named"]["bg"] == "#808080"  # a colour name is not read: a grey circle
    assert rm.page_colours("p { color: red; }") is None and rm.page_colours("") is None
    assert rm.preset_stylesheet({}, "") == "" and rm.preset_stylesheet({}, "No such style") == ""
    text = rm.preset_stylesheet({}, "Classic Book")
    assert text == icp.stylesheet_text(icp.BUILTIN_PRESETS["Classic Book"])[0]
    assert "html:root body" in text and text.startswith(".glx-book")  # what a book's own stylesheet would hold


def test_stylesheet_text_is_what_write_book_stylesheet_writes(tmp_path):
    import interactive_css_presets as icp

    path, _ = icp.write_book_stylesheet(str(tmp_path), icp.BUILTIN_PRESETS["Dark Fantasy"])
    assert Path(path).read_text(encoding="utf-8") == icp.stylesheet_text(icp.BUILTIN_PRESETS["Dark Fantasy"])[0]
    assert icp.page_colours(icp.scope_css(icp.BUILTIN_PRESETS["Dark Fantasy"])[0]) == ("#1c1b1e", "#ddd6c8")
    assert icp.page_colours(".glx-book { background-image: linear-gradient(#000, #111); }") == (None, None)


def _live_css(html):
    return html.split('<style id="glrdr-live">')[1].split("</style>")[0]


def test_a_forced_preset_replaces_the_books_own_stylesheet_in_the_page(novel):
    _add_interactive_content(novel.workspace)  # the book's own style: Halgakos Rose
    session = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    from glossarion_mobile.ui.reader.document import DocumentBuilder

    builder = DocumentBuilder(session, lambda key, source=None: "/t/img/x")
    black = dict(DESKTOP_THEMES[0], bg="#000000", fg="#e0e0e0")

    def page(**settings):
        built = builder.build(0, settings=rm.ReaderSettings(**settings), layout=rm.LAYOUT_SCROLL, theme=black,
                              doc_id="d1", event_url="/t/__ev", hint={"fraction": 0.0})
        return built.html

    own = page()  # Book: the book's own CSS, no theme colours over it
    assert builder.has_book_style() and builder.style_in_force()
    assert "#f4b6bf" in own and "#1f1418" in own and "#fbf8f1" not in own
    assert "html, body {" not in _live_css(own)
    forced = page(style_preset="Classic Book")
    assert "#fbf8f1" in forced and "#2b2620" in forced  # the preset's page and text colours
    assert "#f4b6bf" not in forced and "#1f1418" not in forced and "@keyframes glx-sfx-shake" not in forced
    assert "html, body {" not in _live_css(forced)  # no plain theme colours painted over the preset
    assert builder.forced_style and builder.has_book_style()  # the book's own style is still known (the Book circle)
    assert builder.book_css() == rm_book_css(novel).replace("<", "\\3C ")  # as the page carries it
    assert "#f4b6bf" in page(style_preset="")  # picking Book again brings the book's CSS back
    assert not builder.forced_style
    assert "#fbf8f1" not in page(style_preset="")


def rm_book_css(novel):
    import interactive_css_presets as icp

    return Path(novel.workspace / icp.INTERACTIVE_FOLDER / icp.STYLESHEET_FILENAME).read_text(encoding="utf-8")


def test_a_preset_is_injected_on_a_book_with_no_style_and_the_theme_stays_out(novel):
    _add_interactive_content(novel.workspace, style=False)
    session = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    from glossarion_mobile.ui.reader.document import DocumentBuilder

    builder = DocumentBuilder(session, lambda key, source=None: "/t/img/x")
    black = dict(DESKTOP_THEMES[0], bg="#000000", fg="#e0e0e0")

    def page(**settings):
        return builder.build(0, settings=rm.ReaderSettings(**settings), layout=rm.LAYOUT_SCROLL, theme=black,
                             doc_id="d1", event_url="/t/__ev", hint={"fraction": 0.0}).html

    plain = page()
    assert "#fbf8f1" not in plain and "html, body { background: #000000 !important" in _live_css(plain)
    forced = page(style_preset="Classic Book")
    assert not builder.has_book_style() and builder.style_in_force()
    assert ".glx-book h1" in forced and "#fbf8f1" in forced  # its page, body and heading rules are in the page
    assert "html, body { background: #000000" not in _live_css(forced) and "h1, h2, h3" not in _live_css(forced)
    assert "font-size" in _live_css(forced)  # Aa's typography still applies


def test_a_preset_also_replaces_the_stylesheet_an_epub_carries_in_its_embedded_css(tmp_path, cores):
    """A compiled EPUB's embedded CSS holds every .css file in it, the interactive one too: forcing a preset
    cuts it out, so none of the book's rules stay under the preset's."""
    import zipfile

    import interactive_css_presets as icp
    from glossarion_mobile.diagnostics.fixtures import build_tiny_epub
    from glossarion_mobile.ui.reader import session as rs
    from glossarion_mobile.ui.reader.document import DocumentBuilder

    epub = build_tiny_epub(tmp_path / "Book.epub", chapters=2)
    own = icp.stylesheet_text(icp.BUILTIN_PRESETS["Halgakos Rose"])[0]
    with zipfile.ZipFile(epub, "a") as zf:
        zf.writestr("OEBPS/css/glossarion_interactive.css", own)
    engine = rs.DocEngine()
    session = rs.ReaderSession(rs.plan_open({"name": "Book", "path": str(epub)}, engine=engine), engine=engine,
                               cache_dir=str(tmp_path / "cache"))
    session.load()
    builder = DocumentBuilder(session, lambda key, source=None: "/t/img/x")

    def page(**settings):
        return builder.build(0, settings=rm.ReaderSettings(**settings), layout=rm.LAYOUT_SCROLL, theme=THEME,
                             doc_id="d1", event_url="/t/__ev", hint={"fraction": 0.0}).html

    assert page().count("#f4b6bf") >= 2  # in the embedded CSS and in the style block
    forced = page(style_preset="Classic Book")
    assert "#f4b6bf" not in forced and "#e18f98" not in forced and "#fbf8f1" in forced


# ---- the mode menu and ⋯ ----------------------------------------------------------------------------------


def _chrome():
    from glossarion_mobile.ui.reader.chrome import ReaderChrome

    noop = lambda *a: None  # noqa: E731
    return ReaderChrome(on_back=noop, on_mode=noop, on_search=noop, on_chapters=noop, on_settings=noop,
                        on_slider=noop)


@needs_flet
def test_the_mode_menu_is_shown_with_a_second_flavour_and_checks_the_current_mode():
    import flet as ft

    chrome = _chrome()
    # an icon button: its menu opens as a card under the top bar (``menu_card("mode")``), like ⋮
    assert chrome.mode_button.visible is False and isinstance(chrome.mode_button, ft.IconButton)
    chosen = []
    chrome.on_mode = chosen.append
    chrome.set_modes({"original": True, "translated": True, "bilingual": False}, "original", show=True,
                     bilingual_reason="Needs both versions of this chapter")
    assert chrome.mode_button.visible and chrome.mode == "original"
    assert [chrome.mode_items[m].checked for m in ("original", "translated", "bilingual")] == [True, False, False]
    assert [i.content for i in chrome.mode_menu_items] == ["Original", "Translated", "Bilingual"]
    assert chrome.mode_items["bilingual"].disabled and chrome.mode_items["bilingual"].tooltip
    card = chrome.menu_card("mode")
    assert card.key == "reader-mode-card" and [r.key for r in card.content.controls] == [
        "reader-mode-original", "reader-mode-translated", "reader-mode-bilingual"]
    assert card.content.controls[2].on_click is None  # a disabled mode is inert in the card
    chrome.mode_items["translated"].on_click(None)
    assert chosen == ["translated"]
    chrome.set_modes({"original": True, "translated": True, "bilingual": True}, "bilingual", show=True)
    assert chrome.mode == "bilingual" and not chrome.mode_items["bilingual"].disabled
    chrome.set_modes({"original": False, "translated": True, "bilingual": False}, "original", show=False)
    assert not chrome.mode_button.visible and chrome.mode == "translated"  # an unavailable mode falls back


@needs_flet
def test_the_bottom_strip_shows_the_page_or_the_percent_and_the_slider_moves_the_chapter():
    chrome = _chrome()
    chrome.set_progress(index=1, total=25, page=0, count=5, paged=True, percent=31)
    assert chrome.page_text.value == "1/5" and chrome.slider.value == 1 and chrome.slider.max == 24
    chrome.set_progress(index=1, total=25, page=None, count=None, paged=False, percent=31)
    assert chrome.page_text.value == "31%"
    chrome.set_progress(index=1, total=25, page=None, count=None, paged=False, percent=31, show_percent=False)
    assert chrome.page_text.value == ""
    moved = []
    chrome.on_slider = moved.append
    chrome.slider.value = 7
    chrome._on_slider(types.SimpleNamespace(control=chrome.slider))
    assert moved == [7]


@needs_flet
def test_the_settings_page_has_translate_live_view_book_details_and_share(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        labels = [i.label for i in screen.reader_actions()]
        assert labels == ["Translate this chapter", "Open Book Details", "Share chapter"]  # ch 2 not translated yet
        translate = screen.reader_actions()[0]
        assert translate.icon == "TRANSLATE" and translate.key == "reader-more-translate"
        screen.live = types.SimpleNamespace(active=True, panel=types.SimpleNamespace(show=lambda *a: None))
        live = screen.reader_actions()[0]
        assert live.label == "Live view" and live.key == "reader-more-live"
        screen.live = None
        page = screen.open_settings_page()
        assert [i.label for i in page.items] == labels
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_brightness_is_offered_only_where_flet_has_a_screen_brightness_service(novel, monkeypatch):
    """Android / iOS: ``ft.ScreenBrightness`` (the app window's brightness, no permission); the slider sets it and
    closing the Reader gives the system value back. Elsewhere there is no Brightness row."""
    import flet as ft
    from test_reader import _screen

    calls = []

    class FakeBrightness:
        async def get_application_screen_brightness(self):
            return 0.4

        async def set_application_screen_brightness(self, value):
            calls.append(("set", value))

        async def reset_application_screen_brightness(self):
            calls.append(("reset",))

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        screen.open_aa()
        assert screen.aa_sheet.brightness_row is None  # the host page is no phone
        screen.close_aa()
        monkeypatch.setattr(ft, "ScreenBrightness", FakeBrightness)
        screen.page.platform = types.SimpleNamespace(value="android")
        screen.open_aa()
        sheet = screen.aa_sheet
        assert sheet.brightness_row is not None and sheet.brightness_slider.key == "aa-brightness"
        await asyncio.sleep(0.05)
        assert sheet.brightness_slider.value == pytest.approx(0.4)  # starts at the brightness in use
        sheet._on_brightness(types.SimpleNamespace(control=types.SimpleNamespace(value=0.8)))
        await asyncio.sleep(0.05)
        assert calls == [("set", 0.8)]
        screen.dispose()
        await asyncio.sleep(0.05)
        assert calls == [("set", 0.8), ("reset",)]

    asyncio.run(scenario())


def test_a_preset_with_a_closing_style_tag_cannot_break_out_of_the_pages_style_block(novel):
    _add_interactive_content(novel.workspace, style=False)
    session = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    from glossarion_mobile.ui.reader.document import DocumentBuilder

    config = session.engine.config
    config["interactive_css_user_presets"] = {"Evil": ".glx-book { background-color: #123456; } .glx-book::after { content: \"</style><b id=x>\"; }"}
    builder = DocumentBuilder(session, lambda key, source=None: "/t/img/x")
    black = dict(DESKTOP_THEMES[0], bg="#000000", fg="#e0e0e0")
    html = builder.build(0, settings=rm.ReaderSettings(style_preset="Evil"), layout=rm.LAYOUT_SCROLL, theme=black,
                         doc_id="d1", event_url="/t/__ev", hint={"fraction": 0.0}).html
    assert "#123456" in html and "<b id=x>" not in html
    assert html.count("</style>") == html.count("<style")  # only the page's own tags
    assert "\\3C /style>" in html


# ---- v2: the bars take the page's colours, the status bar follows, the page sits between the bars ------------


def test_bar_colours_shift_the_page_colour_and_keep_its_text_colour():
    bar, ink = rm.bar_colours("#0b0b12", "#d9e6f2")  # Cyberpunk Neon: a little lighter, still dark
    assert ink == "#d9e6f2" and bar != "#0b0b12" and rm.colour_is_dark(bar) and bar > "#0b0b12"
    bar, ink = rm.bar_colours("#fbf8f1", "#2b2620")  # Classic Book: a little darker, still light
    assert ink == "#2b2620" and bar < "#fbf8f1" and not rm.colour_is_dark(bar)
    assert rm.bar_colours("#ffffff")[1] == "#000000" and rm.bar_colours("#000000")[1] == "#ffffff"  # no text colour
    assert rm.bar_colours("#1f1418cc", "#f6e7eacc") == (rm.bar_colours("#1f1418")[0], "#f6e7ea")  # opaque
    assert len(rm.bar_colours("junk")[0]) == 7


class _ThemedPage(types.SimpleNamespace):
    def update(self):
        self.updates = getattr(self, "updates", 0) + 1


def _themed(screen):
    import flet as ft

    from glossarion_mobile.ui.theme import build_theme

    light, dark = build_theme(dark=False), build_theme(dark=True)
    page = _ThemedPage(**vars(screen.page), theme=light, dark_theme=dark, theme_mode=ft.ThemeMode.LIGHT)
    screen.page = page
    return page, light, dark


@needs_flet
def test_the_bars_and_the_card_take_the_colours_of_a_preset_the_book_style_and_the_theme(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        screen.get_body()
        chrome = screen.chrome
        # the reader theme (no preset, no book style): the theme's bg / fg
        theme = DESKTOP_THEMES[screen.settings.theme]
        assert chrome.colours == rm.bar_colours(theme["bg"], theme["fg"])
        assert chrome.top.bgcolor == chrome.bottom.bgcolor == chrome.colours[0]
        assert chrome.back_button.icon_color == chrome.colours[1] and chrome.book_title.color == chrome.colours[1]
        assert chrome.top.theme is not None and chrome.top.theme.color_scheme_seed == theme["bg"]
        # a preset picked in the card: bars, card and strips take its page colour live
        screen.open_aa()
        sheet = screen.aa_sheet
        assert sheet.colours == chrome.colours and sheet.container.bgcolor == chrome.colours[0]
        sheet._pick_preset("Cyberpunk Neon")
        await asyncio.sleep(0.05)
        neon = rm.bar_colours("#0b0b12", "#d9e6f2")
        assert chrome.colours == neon and chrome.top.bgcolor == neon[0] and chrome.chapter_title.color == neon[1]
        assert chrome.top.theme_mode.value == "dark" and chrome.slider.active_color == neon[1]
        assert sheet.colours == neon and sheet.container.theme_mode.value == "dark"
        assert screen.page_slot.bgcolor == "#0b0b12" and screen.body.bgcolor == "#0b0b12"
        sheet._pick_preset("Classic Book")
        await asyncio.sleep(0.05)
        assert chrome.colours == rm.bar_colours("#fbf8f1", "#2b2620") and chrome.top.theme_mode.value == "light"
        # back to Book on a book with its own style (the Book circle colour): the bars take the book's colours
        sheet.swatch_row.controls[0].on_click(None)
        await asyncio.sleep(0.05)
        assert chrome.colours == rm.bar_colours(theme["bg"], theme["fg"])
        screen.renderer = "webview"
        screen.builder = types.SimpleNamespace(book_css=lambda: ".glx-book { background: #1f1418; color: #f6e7ea; }",
                                               close=lambda: None)
        screen._note_book_colours()
        screen._paint_background()
        assert screen._page_colours() == ("#1f1418", "#f6e7ea")
        assert chrome.colours == rm.bar_colours("#1f1418", "#f6e7ea") and screen.page_slot.bgcolor == "#1f1418"
        # a forced preset still wins over the book's own style
        sheet._pick_preset("Classic Book")
        await asyncio.sleep(0.05)
        assert screen._page_colours() == ("#fbf8f1", "#2b2620")
        screen.builder = None
        screen.renderer = "native"
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_status_bar_icons_follow_the_page_and_the_apps_style_comes_back(novel):
    import flet as ft

    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        page, light, dark = _themed(screen)
        await screen.open()
        screen.did_show()
        style = page.theme.system_overlay_style
        dark_page = rm.colour_is_dark(screen._page_bg())
        assert style is not None and page.dark_theme.system_overlay_style == style
        assert style.status_bar_icon_brightness == (ft.Brightness.LIGHT if dark_page else ft.Brightness.DARK)
        assert page.theme.text_theme == light.text_theme  # only the overlay style changed
        screen._apply_settings({"style_preset": "Classic Book"}, "all", save=False)  # a light page: dark icons
        assert page.theme.system_overlay_style.status_bar_icon_brightness == ft.Brightness.DARK
        assert page.theme.system_overlay_style.status_bar_brightness == ft.Brightness.LIGHT
        screen._apply_settings({"style_preset": "Cyberpunk Neon"}, "all", save=False)  # a dark page: light icons
        assert page.theme.system_overlay_style.status_bar_icon_brightness == ft.Brightness.LIGHT
        assert page.theme.system_overlay_style.system_navigation_bar_icon_brightness == ft.Brightness.LIGHT
        screen.did_cover()  # Book Details over the Reader: the app's own style
        assert page.theme is light and page.dark_theme is dark
        screen._apply_settings({"style_preset": "Classic Book"}, "all", save=False)
        assert page.theme is light  # covered: nothing set until it is on top again
        screen.did_uncover()
        assert page.theme.system_overlay_style.status_bar_icon_brightness == ft.Brightness.DARK
        screen.dispose()  # the Reader closes: the app's own themes again
        assert page.theme is light and page.dark_theme is dark and light.system_overlay_style is None

    asyncio.run(scenario())


@needs_flet
def test_the_page_sits_between_the_bars_and_a_toggle_never_resizes_it(novel):
    import flet as ft

    from glossarion_mobile.ui.reader.chrome import BOTTOM_BAR_HEIGHT, TOP_BAR_HEIGHT
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        assert BOTTOM_BAR_HEIGHT == 76 and TOP_BAR_HEIGHT == 84
        slot = screen.page_slot
        assert slot.padding == ft.Padding.only(top=TOP_BAR_HEIGHT, bottom=BOTTOM_BAR_HEIGHT)
        bottom_rows = screen.chrome.bottom.content.content.controls
        assert sum(c.height for c in bottom_rows) + screen.chrome.bottom.padding.top == BOTTOM_BAR_HEIGHT
        width, height = screen._size()
        size = screen._page_size()
        assert size == (width, height - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT)
        assert (screen.fallback.width, screen.fallback.height) == size
        hint = rm.capture_hint(screen.page_no, screen.page_count)
        for _ in range(2):  # the bars hide and show again: same page area, same position, no re-render
            screen.chrome.toggle()
            assert slot.padding == ft.Padding.only(top=TOP_BAR_HEIGHT, bottom=BOTTOM_BAR_HEIGHT)
            assert screen._page_size() == size
        assert rm.capture_hint(screen.page_no, screen.page_count) == hint and screen.chrome.visible
        screen.dispose()

    asyncio.run(scenario())


def test_the_theme_row_shows_as_many_circles_as_fit_and_never_scrolls():
    from glossarion_mobile.ui.reader import aa_sheet
    from glossarion_mobile.ui.reader.aa_sheet import PANEL_WIDTH, circles_in_view

    assert circles_in_view(PANEL_WIDTH) == 5  # 360 dp card: padding, the ⋯ button, five whole circles
    assert circles_in_view(412 - 16) == 6 and circles_in_view(300 - 16) == 4 and circles_in_view(100) == 1
    assert not hasattr(aa_sheet, "reveal_offset")  # the scroll workaround is gone


@needs_flet
def test_the_card_shows_fewer_circles_on_a_narrow_phone_and_any_selection_is_in_view(novel):
    from test_reader import _screen

    async def scenario():
        screen = _screen(novel, route="/reader/ab12cd34ef56?ch=1")
        await screen.open()
        names = [p["name"] for p in rm.style_preset_choices({})]
        screen._apply_settings({"style_preset": "Gothic Horror"}, "all", save=False)  # far down the preset list
        screen.open_aa()
        sheet = screen.aa_sheet
        assert sheet.card_width == 360 and len(sheet.swatch_row.controls) == 5
        assert sheet.selected_index() == 1 and sheet.swatch_row.controls[1].key == f"aa-preset-{names.index('Gothic Horror')}"
        screen.close_aa()
        screen.page.width = 300  # a narrow phone: the card is the screen less its margins
        screen.open_aa()
        assert screen.aa_sheet.card_width == 300 - 16 and screen.aa_sheet.container.width is None
        assert len(screen.aa_sheet.swatch_row.controls) == 4
        screen.close_aa()
        screen.dispose()

    asyncio.run(scenario())
