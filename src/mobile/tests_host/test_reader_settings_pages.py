"""The Reader's compact ⋮ menu, its full-screen Settings / Themes / Search pages, the bars' auto-hide and the merged
Settings › Reader & Library page (owner requests on the Lithium-style Reader).

1. ⋮ is a small menu at the top right with exactly "Add bookmark" (or "Remove bookmark") and "Settings".
2. ⋮ › Settings is a full-screen page in the page's colours: the former ⋮ options (Lightweight reader, Translate /
   Live view, Open Book Details, Share chapter), Text & layout, Theme, Navigation, Display and the app's Reader
   settings; every row goes through the Reader's own ``_apply_settings`` (the card's path).
3. The card keeps Flow, brightness, the theme circles and text size (no chevron) and opens "All settings".
4. ⋮ › Bookmarks is gone: the drawer's Bookmarks tab is the list.
5. Search is a full-screen page at the top: back arrow, a borderless "Search" field that takes the focus, ✕ clear,
   the results under it; a result jumps there and closes the page.
6. Top bar: search, translate, TT with a cog, chapters, ⋮ (test_reader_chrome_fit.py).
7. Settings › Reader & Library: one row ("15 settings · N changed") opening one page with the tabs Library ·
   Reader · Progress Manager; the section ids, routes and search hits still work.
8. The bars hide after "Hide bars after" (Off / 3 / 4 / 6 / 10 s, 4 by default) with nothing touched; any touch
   starts the wait again; never while a menu, the card, a page, the drawer, a selection, a slider drag, a sheet or
   another screen is up (the full wait again once it closes); a centre tap still toggles; parked in the
   background; cancelled on dispose.
9. The theme row never scrolls: ⋯ opens the Themes page with the colour themes (built-in and the reader's own:
   + New, rename, duplicate, delete, colours, dark interface, Preview, ACTIVE, reset; config
   ``epub_reader_custom_themes``) and the interactive styles (Default + the presets, the card's apply path).

Run from src/mobile (mobile venv):
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_reader_settings_pages.py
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

needs_flet = pytest.mark.skipif(importlib.util.find_spec("flet") is None, reason="flet not installed")
ROUTE = "/reader/ab12cd34ef56?ch=1"


def _walk(control):
    stack, seen = [control], set()
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen or isinstance(node, (str, int, float)):
            continue
        seen.add(id(node))
        yield node
        for attr in ("content", "controls", "title", "subtitle", "trailing", "leading", "items", "actions"):
            child = getattr(node, attr, None)
            if isinstance(child, (list, tuple)):
                stack.extend(child)
            elif child is not None:
                stack.append(child)


def _key(root, key):
    return next((c for c in _walk(root) if getattr(c, "key", None) == key), None)


def _screen(novel, **kw):
    from test_reader import _screen as make

    return make(novel, route=ROUTE, **kw)


def _change(value):
    return types.SimpleNamespace(control=types.SimpleNamespace(value=value), data=value)


# ---- 1. the ⋮ menu ---------------------------------------------------------------------------------------------


@needs_flet
def test_more_is_a_compact_menu_at_the_top_right_with_bookmark_and_settings(novel):
    import flet as ft

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        button = screen.chrome.more_button
        assert isinstance(button, ft.IconButton) and button.key == "reader-more" and button.icon == ft.Icons.MORE_VERT
        # ⋮ opens a card under the top bar in the settings card's slot (owner, 2026-12-05), not a menu over the bar
        button.on_click(None)
        assert screen.more_open and screen.settings_slot.visible and screen.settings_scrim.visible
        card = screen.settings_slot.content
        assert card.key == "reader-more-card"
        assert [r.key for r in card.content.controls] == ["reader-more-bookmark", "reader-more-tts",
                                                          "reader-more-settings"]  # bookmark, read aloud, settings
        from glossarion_mobile.ui.reader import reader_view as rv
        assert screen.settings_slot.top >= rv.TOP_BAR_HEIGHT
        screen.settings_scrim.on_tap(None)  # a tap outside closes it
        assert not screen.more_open and not screen.settings_slot.visible
        more = type("M", (), {"items": screen.chrome.more_items})()
        assert [i.content for i in more.items] == ["Add bookmark", "Read aloud", "Settings"]
        more.items[0].on_click(None)  # Add bookmark
        assert len(screen.deps.prefs.bookmarks("ab12cd34ef56")) == 1 and screen.chrome.bookmarked
        assert more.items[0].content == "Remove bookmark" and more.items[0].icon == ft.Icons.BOOKMARK_REMOVE
        more.items[0].on_click(None)  # Remove bookmark
        assert screen.deps.prefs.bookmarks("ab12cd34ef56") == [] and more.items[0].content == "Add bookmark"
        more.items[2].on_click(None)  # Settings
        assert screen.settings_page is not None and screen.pages == [screen.settings_page]
        assert screen.page_layer.visible and screen.page_layer.content is screen.settings_page.control
        assert not hasattr(screen, "open_more")
        screen.dispose()

    asyncio.run(scenario())


# ---- 2. the Settings page ----------------------------------------------------------------------------------------


@needs_flet
def test_the_settings_page_lists_the_reader_options_and_every_row_calls_the_readers_own_apply_path(novel):
    import flet as ft

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        calls = []
        real = screen._apply_settings

        def spy(changes, scope, **kw):
            calls.append((dict(changes), scope))
            return real(changes, scope, save=False)

        screen._apply_settings = spy
        page = screen.open_settings_page()
        assert page.title_text.value == "Settings" and page.back_button.icon == ft.Icons.ARROW_BACK
        # the former ⋮ rows first, with the Reader's own handlers and reasons
        assert page.lightweight_switch.value is False and page.lightweight_switch.disabled  # no page view here
        assert page.lightweight_row.subtitle.value == "The page view needs Android, iOS, macOS or the Windows app"
        assert [i.label for i in page.items] == ["Translate this chapter", "Open Book Details", "Share chapter"]
        assert [t.key for t in page.action_tiles] == ["reader-more-translate", "reader-more-details",
                                                      "reader-more-share"]
        share = page.item("Share chapter")
        assert share.disabled_reason == "No translated file for this chapter"
        page.action_tiles[2].on_click(None)  # unavailable: the reason, nothing runs
        assert page.explained is share
        # sections in order
        headers = [c.content.value for c in page.list_view.controls
                   if isinstance(getattr(c, "content", None), ft.Text) and c.content.color == ft.Colors.PRIMARY]
        assert headers == ["Text & layout", "Theme", "Navigation", "Display"]
        # every row: the card's change path (``_apply_settings``) with the page's scope
        page.family.items[[k for k, _ in page.family.data["options"]].index("Serif")].on_click(None)
        page.spacing_slider.on_change_end(_change(2.4))
        page.margin_slider.on_change_end(_change(30))
        for switch, value in ((page.turn_switch, False), (page.progress_switch, False), (page.zones_switch, True),
                              (page.awake_switch, False), (page.follow_switch, True)):
            switch.on_change(_change(value))
        page.hide_bars.items[[k for k, _ in page.hide_bars.data["options"]].index(6)].on_click(None)
        names = [list(c)[0] for c, _scope in calls]
        assert names == ["font_family", "line_spacing", "margins", "page_turn", "show_progress", "tap_zones",
                         "keep_screen_on", "follow_app_theme", "hide_bars_after"]
        assert calls[-2][0] == {"follow_app_theme": True, "style_preset": ""}
        s = screen.settings
        assert (s.font_family, s.line_spacing, s.margins, s.page_turn, s.show_progress, s.tap_zones,
                s.keep_screen_on, s.follow_app_theme, s.hide_bars_after) == ("Serif", 2.4, 30, False, False, True,
                                                                              False, True, 6)
        # the rows show the new values (one apply path for the card, the page and pinch)
        assert page.family.data["subtitle"].value == "Serif" and page.spacing_label.value == "Line spacing 2.4"
        assert page.hide_bars.data["subtitle"].value == "6 s"
        assert [i.checked for i in page.hide_bars.items] == [False, False, False, True, False]
        screen._apply_settings({"line_spacing": 1.6}, "all")  # from elsewhere (the card, pinch): the page follows
        assert page.spacing_slider.value == 1.6
        # scope: This book goes to the book's own settings, and the card follows the choice
        page.scope_buttons.selected = ["book"]
        page._on_scope(types.SimpleNamespace(control=page.scope_buttons))
        assert screen.scope == "book"
        page.margin_slider.on_change_end(_change(12))
        assert calls[-1] == ({"margins": 12}, "book")
        # the Themes row opens the Themes page over it; back returns to the Settings page
        page.themes_row.on_click(None)
        assert screen.pages == [page, screen.themes_page]
        await screen._on_confirm_pop()
        assert screen.pages == [page] and screen.page_layer.content is page.control and not screen.disposed
        page.back_button.on_click(None)
        assert screen.pages == [] and screen.settings_page is None and not screen.page_layer.visible
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_settings_page_follows_book_details_and_explains_the_app_rows(novel):
    """Review: the reader options were built once; a Book Details lookup that finished while the page was open
    still showed the old row."""
    from glossarion_mobile.ui.reader.settings_page import APP_ROWS_HINT

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        screen.details = (None, "Not in your Library")
        page = screen.open_settings_page()
        assert page.item("Open Book Details").disabled_reason == "Not in your Library"
        tiles_before = page.action_tiles
        screen.details = ("ab12cd34ef56", "")
        screen._refresh_reader_actions()
        assert page.item("Open Book Details").disabled_reason is None
        assert page.action_tiles is not tiles_before and page.actions_column.controls is page.action_tiles
        assert page.action_tiles[[i.label for i in page.items].index("Open Book Details")].subtitle is None
        page.set_actions(screen.reader_actions())  # same rows: the tiles stay, the handlers are new
        assert page.action_tiles is page.actions_column.controls
        assert "defaults for every book" in APP_ROWS_HINT
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_card_stops_under_the_top_bar_when_it_is_taller_than_the_room():
    from glossarion_mobile.ui.reader.aa_sheet import AaSheet

    roomy = AaSheet(rm.ReaderSettings(), DESKTOP_THEMES, on_brightness=lambda v: None, max_height=800)
    assert roomy.container.height is None  # its own height
    short = AaSheet(rm.ReaderSettings(), DESKTOP_THEMES, on_brightness=lambda v: None, max_height=240)
    assert short.estimated_height() > 240 and short.container.height == 240  # the column scrolls inside


@needs_flet
def test_lightweight_and_the_reader_options_run_their_handlers_and_make_way(novel):
    async def scenario():
        screen = _screen(novel)
        screen.deps.webview_ok = lambda: True  # the page view could run
        await screen.open()
        page = screen.open_settings_page()
        assert not page.lightweight_switch.disabled and page.lightweight_row.subtitle.value.startswith("Plain text")
        applied = []
        screen._apply_settings = lambda changes, scope, **kw: applied.append((dict(changes), scope))
        page.lightweight_switch.on_change(_change(True))
        assert applied == [({"lightweight": True}, "all")]  # All books, whatever the scope (as in ⋮ before)
        opened = []

        async def details():
            opened.append("details")

        screen.open_book_details = details
        page._on_action(page.item("Open Book Details"))
        await asyncio.sleep(0.01)
        assert opened == ["details"] and screen.pages == []  # the page made way for the Book page
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_settings_page_shows_the_apps_reader_settings_rows_and_a_change_applies(novel, tmp_path):
    import test_settings_tabs_and_hidden_rows as ST

    _page, _schema, store, ctx, _nav = ST._setup(tmp_path)

    async def scenario():
        screen = _screen(novel)
        screen.deps.extras["settings_ctx"] = lambda: ctx
        screen.deps.config = store  # the Reader reads the same store the rows write
        await screen.open()
        page = screen.open_settings_page()
        assert _key(page.list_view, "rs-section-app") is not None
        assert len(screen._app_rows) == len(page.app_rows) >= 4  # the shared make_tile rows of Settings › Reader
        assert screen._app_unsub is not None
        store.set("epub_reader_line_spacing", 2.6)
        screen._on_app_setting("epub_reader_line_spacing")
        assert screen.settings.line_spacing == 2.6 and page.spacing_slider.value == 2.6
        page.close()
        assert screen._app_unsub is None and screen._app_rows == []
        screen.dispose()

    asyncio.run(scenario())
    store._saver.close()


# ---- 3 + 9. the card and the Themes page --------------------------------------------------------------------------


@needs_flet
def test_the_card_opens_the_themes_page_and_all_settings_and_shows_what_the_pages_changed(novel):
    async def scenario():
        screen = _screen(novel)
        await screen.open()
        screen.open_aa()
        card = screen.aa_sheet
        assert card.all_settings.visible
        card.theme_more.on_click(None)  # ⋯
        assert screen.aa_sheet is None and screen.themes_page is not None and screen.pages == [screen.themes_page]
        themes = screen.themes_page
        themes.activate(3)  # a colour theme from the Themes page ...
        themes.pick_style("Classic Book")  # ... then an interactive style
        assert screen.settings.style_preset == "Classic Book"
        themes.close()
        screen.open_aa()
        card = screen.aa_sheet
        keys = [c.key for c in card.swatch_row.controls]
        names = [p["name"] for p in card.presets]
        # the card shows the change: the style in use, then the theme picked before it (recent circles)
        assert keys[1] == f"aa-preset-{names.index('Classic Book')}" and card.selected_index() == 1
        assert keys[2] == "aa-theme-3"
        card.all_settings.on_click(None)
        assert screen.aa_sheet is None and screen.pages == [screen.settings_page]
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_custom_themes_are_made_renamed_coloured_duplicated_deleted_and_stored_in_the_config(novel):
    from glossarion_mobile.ui.reader.themes_page import BUILTIN_COLOURS_REASON

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        page = screen.open_themes_page()
        builtin = len(screen.builtin_themes)
        assert _key(page.control, "themes-new") is not None and _key(page.control, "themes-reset") is not None
        page.select(1)
        assert _key(page.detail, "themes-rename").disabled  # a built-in theme keeps its name and colours
        assert _key(page.detail, "themes-dark").disabled and _key(page.detail, "themes-preview") is not None
        page.set_colour("bg", "#123456")
        assert screen.themes[1]["bg"] == DESKTOP_THEMES[1]["bg"] and page.last_dialog.body == BUILTIN_COLOURS_REASON
        index = page.new_theme()  # + New: a copy of the picked colours, selected for editing
        assert index == builtin and len(screen.themes) == builtin + 1 and page.selected == builtin
        stored = screen.deps.config.data[rm.CUSTOM_THEMES_KEY]
        assert stored == [{"name": "Custom", "bg": DESKTOP_THEMES[1]["bg"], "fg": DESKTOP_THEMES[1]["fg"],
                           "link": stored[0]["link"], "dark": rm.colour_is_dark(DESKTOP_THEMES[1]["bg"])}]
        assert page.rename("Night Tea")
        page.set_colour("bg", "#101418")
        page.set_colour("fg", "#e0d8c8")
        page.set_colour("link", "#88aaff")
        page.set_dark(True)
        assert screen.deps.config.data[rm.CUSTOM_THEMES_KEY] == [
            {"name": "Night Tea", "bg": "#101418", "fg": "#e0d8c8", "link": "#88aaff", "dark": True}]
        assert screen.themes[builtin]["name"] == "Night Tea" and screen.themes[builtin]["custom"]
        page.activate()  # ACTIVE: the page takes it
        assert screen.settings.theme == builtin and _key(page.detail, "themes-active") is not None
        assert screen._page_colours() == ("#101418", "#e0d8c8")
        assert page.duplicate() == builtin + 1 and screen.themes[builtin + 1]["name"] == "Night Tea copy"
        # the reader's own themes survive a new Reader (config.json, so the config backups keep them)
        again = _screen(novel)
        again.deps.config = screen.deps.config
        again.themes = rm.theme_list(again.builtin_themes, again._config_get(rm.CUSTOM_THEMES_KEY, []))
        assert [t["name"] for t in again.themes[builtin:]] == ["Night Tea", "Night Tea copy"]
        # delete: the theme in use moves with the list (and falls back when it is the one deleted)
        page.select(builtin)
        assert page.delete()
        page.select(builtin)
        assert screen.settings.theme == 0 and [t["name"] for t in screen.themes[builtin:]] == ["Night Tea copy"]
        assert not page.delete(1)  # a built-in theme cannot be deleted
        dialog = page.ask_delete()
        assert dialog is not None and "Night Tea copy" in dialog.title
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_new_duplicate_and_delete_show_the_theme_they_picked_editable(novel):
    """Review: + New / Duplicate redrew the pane while the old (built-in) theme was still selected, so the new theme
    showed up with rename, the colours and the dark box disabled until its circle was tapped."""
    async def scenario():
        screen = _screen(novel)
        await screen.open()
        page = screen.open_themes_page()
        builtin = len(screen.builtin_themes)
        page.select(1)  # a built-in theme: nothing to edit
        assert _key(page.detail, "themes-rename").disabled
        page.new_theme()
        assert page.selected == builtin
        assert _key(page.detail, "themes-name").value == "Custom"
        assert _key(page.detail, "themes-rename").disabled is False and _key(page.detail, "themes-dark").disabled is False
        page.select(2)
        page.duplicate()
        assert _key(page.detail, "themes-name").value == f"{DESKTOP_THEMES[2]['name']} copy"
        assert _key(page.detail, "themes-rename").disabled is False
        page.set_colour("bg", "#202830")  # editable straight away: no "a built-in theme keeps its colours"
        assert page.last_dialog is None and screen.themes[builtin + 1]["bg"] == "#202830"
        page.delete()  # the pane shows the theme before it, without a tap
        assert page.selected == builtin and _key(page.detail, "themes-name").value == "Custom"
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_deleting_or_resetting_custom_themes_moves_every_stored_choice_with_the_list(novel):
    """Review: theme choices are list indexes; a delete only moved the current scope's one, so All books (under
    This book) and the other books' overrides pointed at another theme or past the list."""
    from glossarion_mobile.ui.reader.reader_view import BOOK_SETTINGS_PREF

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        page = screen.open_themes_page()
        builtin = len(screen.builtin_themes)
        for _ in range(3):
            page.select(1)
            page.new_theme()
        assert len(screen.themes) == builtin + 3
        prefs = screen.deps.prefs
        screen.deps.config.set_many({"epub_reader_theme": builtin + 2})  # All books: the third custom theme
        prefs.set_reader_book_settings("otherbook01", {"theme": builtin + 1, "font_size": 20})
        prefs.set_reader_book_settings("otherbook02", {"theme": builtin})
        prefs.set_reader_book_settings("otherbook03", {"theme": 2})
        screen._on_scope("book")
        screen._apply_settings({"theme": builtin + 1}, "book")  # This book: the second one
        screen._flush_style()
        page.delete(builtin)  # the first custom theme goes
        assert screen.deps.config.get("epub_reader_theme") == builtin + 1  # still the same (third) theme
        assert prefs.reader_book_settings("otherbook01") == {"theme": builtin, "font_size": 20}
        assert prefs.reader_book_settings("otherbook02") == {"theme": 0}  # it used the deleted one
        assert prefs.reader_book_settings("otherbook03") == {"theme": 2}  # a built-in theme stays
        assert screen.settings.theme == builtin and prefs.reader_book_settings(screen.bid)["theme"] == builtin
        assert screen.themes[screen.settings.theme]["custom"]
        assert BOOK_SETTINGS_PREF == "reader_book_settings"
        # Reset under This book: nothing points past the built-in themes any more
        screen.reset_themes()
        assert len(screen.themes) == builtin
        assert screen.deps.config.get("epub_reader_theme") == 0
        assert prefs.reader_book_settings("otherbook01")["theme"] == 0
        assert prefs.reader_book_settings("otherbook03") == {"theme": 2}
        assert screen.settings.theme == 0
        screen.dispose()

    asyncio.run(scenario())


def test_a_light_custom_theme_gets_light_code_and_border_colours():
    light, dark = rm.custom_themes([{"name": "Paper", "bg": "#f4ecd8", "fg": "#333333"},
                                    {"name": "Ink", "bg": "#101418", "fg": "#e0e0e0"}])
    assert rm.colour_is_dark(dark["code_bg"]) and rm.colour_is_dark(dark["border"])
    assert not rm.colour_is_dark(light["code_bg"]) and not rm.colour_is_dark(light["border"])
    assert light["code_bg"] != "#252530" and light["border"] != "#333333"  # not the built-in Dark theme's
    assert light["border"] < light["bg"] and dark["border"] > dark["bg"]  # darker / lighter than the page
    # nothing extra is stored: they come from the page colour again
    assert set(rm.stored_custom_themes([light])[0]) == {"name", "bg", "fg", "link", "dark"}


@needs_flet
def test_page_texts_outside_list_tiles_take_the_page_palette(novel):
    """Emulator: a bare Text or a Checkbox label takes the app's DefaultTextStyle, not the page's nested theme, so
    "Changes apply to", the slider titles and "Use dark interface" drew dark red on the dark page."""
    import flet as ft

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        page = screen.open_settings_page()
        assert page.spacing_label.theme_style and page.margin_label.theme_style
        scope_row = next(c for c in page.list_view.controls
                         if isinstance(getattr(c, "content", None), ft.Row) and page.scope_buttons in c.content.controls)
        assert scope_row.content.controls[0].value == "Changes apply to" and scope_row.content.controls[0].theme_style
        themes = screen.open_themes_page()
        box = _key(themes.detail, "themes-dark")
        assert box.label_style is not None and box.label_style.color == ft.Colors.ON_SURFACE
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_dark_interface_flag_paints_the_bars_and_the_status_bar(novel):
    async def scenario():
        screen = _screen(novel)
        await screen.open()
        page = screen.open_themes_page()
        page.select(2)  # a light built-in theme (Sepia)
        page.new_theme()
        custom = len(screen.builtin_themes)
        page.activate(custom)
        light_page = screen._page_colours()[0]
        assert not rm.colour_is_dark(light_page)
        assert screen.chrome.colours == rm.bar_colours(*screen._page_colours())  # bars follow the light page
        page.set_dark(True)  # "Use dark interface": dark bars on the light page
        assert screen._interface_dark() is True and screen._bars_dark()
        assert screen.chrome.colours[0] == rm.DARK_INTERFACE_BARS[0] and screen._palette_dark
        assert screen._page_surface() == (rm.DARK_INTERFACE_BARS[0], True)  # the pages too
        assert screen._page_colours()[0] == light_page  # the page itself keeps its colours
        screen._apply_settings({"style_preset": "Classic Book"}, "all", save=False)  # a style paints the page
        assert screen._interface_dark() is None and screen.chrome.colours == rm.bar_colours("#fbf8f1", "#2b2620")
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_interactive_style_list_uses_the_cards_path_explains_the_combination_and_reset(novel):
    import interactive_css_presets as icp

    from glossarion_mobile.ui.reader.themes_page import STYLE_NOTE, TAB_STYLES

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        page = screen.open_themes_page(TAB_STYLES)
        assert page.tab == TAB_STYLES and page.content_slot.content is page.styles_list
        keys = [c.key for c in page.styles_list.controls if getattr(c, "key", "") not in (None, "", "themes-style-note")]
        assert keys == ["themes-style-default"] + [f"themes-style-{i}" for i in range(len(icp.BUILTIN_PRESET_NAMES))]
        assert len(icp.BUILTIN_PRESET_NAMES) == 23
        assert STYLE_NOTE in [getattr(c.content, "value", None) for c in page.styles_list.controls
                              if hasattr(c, "content")]
        _key(page.styles_list, "themes-style-3").on_click(None)
        assert screen.settings.style_preset == icp.BUILTIN_PRESET_NAMES[3]  # the card circle's change
        _key(page.styles_list, "themes-style-default").on_click(None)
        assert screen.settings.style_preset == ""
        # Reset: the first built-in theme, the Default style, Follow app theme off, no themes of one's own
        page.select_tab("Colours")
        page.new_theme()
        screen._apply_settings({"theme": 2, "follow_app_theme": True, "style_preset": "Classic Book"}, "all")
        dialog = page.ask_reset()
        dialog.on_confirm()
        s = screen.settings
        assert (s.theme, s.style_preset, s.follow_app_theme) == (0, "", False)
        assert screen.deps.config.data[rm.CUSTOM_THEMES_KEY] == [] and len(screen.themes) == len(screen.builtin_themes)
        assert screen._recent_styles() == []
        screen.dispose()

    asyncio.run(scenario())


# ---- 4. bookmarks: the drawer tab -----------------------------------------------------------------------------------


@needs_flet
def test_bookmarks_open_the_drawers_bookmarks_tab(novel):
    from glossarion_mobile.ui.reader import sheets

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        screen.open_settings_page()
        assert screen.open_bookmarks() is True
        await asyncio.sleep(0.01)
        assert screen.toc.tab == "bookmarks" and screen.pages == []
        assert not hasattr(sheets, "BookmarksSheet")
        screen.dispose()

    asyncio.run(scenario())


# ---- 5. the search page ---------------------------------------------------------------------------------------------


@needs_flet
def test_search_is_a_full_screen_page_at_the_top_and_a_result_jumps_and_closes_it(novel):
    import flet as ft

    from glossarion_mobile.ui.reader import search_page

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        screen.chrome.search_button.on_click(None)
        page = screen.search_page
        assert isinstance(page, search_page.ReaderSearchPage) and screen.pages == [page]
        assert page.back_button.icon == ft.Icons.ARROW_BACK
        field = page.field
        assert field.autofocus and field.hint_text == "Search" and field.border == ft.InputBorder.NONE
        assert page.clear_button.icon == ft.Icons.CLOSE and page.results.expand
        assert not hasattr(search_page, "ReaderSearchSheet")
        page.start("sword")
        assert await _until(lambda: page.state in ("results", "none"))
        assert page.state == "results" and page.rows
        page.field.value = "x"
        page.clear()
        assert page.field.value == "" and page.rows == [] and page.state == "idle"
        page.start("sword")
        assert await _until(lambda: page.state == "results")
        jumped = []
        screen._on_search_pick = lambda row: jumped.append(row)
        page.on_pick = screen._on_search_pick
        page._pick(page.rows[0])
        assert jumped == [page.rows[0]] and screen.pages == [] and screen.search_page is None
        screen.open_search()
        await screen._on_confirm_pop()  # Android back closes it and keeps the book
        assert screen.pages == [] and not screen.disposed
        screen.dispose()

    asyncio.run(scenario())


async def _until(predicate, timeout=5.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return predicate()


# ---- 8. the bars' auto-hide -----------------------------------------------------------------------------------------


def _fast(monkeypatch, screen, delay=0.15):
    from glossarion_mobile.ui.reader import reader_view as rv

    monkeypatch.setattr(rv, "HIDE_POLL_SECONDS", 0.02)
    screen.settings = screen.settings.with_changes(hide_bars_after=delay)


def test_hide_bars_after_is_a_reader_setting_with_choices_and_a_4_s_default():
    assert rm.MOBILE_DEFAULTS["hide_bars_after"] == 4 and rm.ReaderSettings().hide_bars_after == 4
    assert rm.HIDE_BARS_CHOICES == (0, 3, 4, 6, 10)
    assert [rm.hide_bars_label(s) for s in rm.HIDE_BARS_CHOICES] == ["Off", "3 s", "4 s", "6 s", "10 s"]
    assert rm.coerce_setting("hide_bars_after", 5) == 4 and rm.coerce_setting("hide_bars_after", "junk") == 4
    assert rm.coerce_setting("hide_bars_after", 0) == 0
    assert rm.resolve_settings({}.get, None, {"hide_bars_after": 10}).hide_bars_after == 10


@needs_flet
def test_the_bars_hide_after_the_delay_and_any_touch_starts_it_again(novel, monkeypatch):
    async def scenario():
        screen = _screen(novel)
        await screen.open()
        assert screen.chrome.visible and screen._hide_task is not None  # armed once the first page is up
        _fast(monkeypatch, screen, 0.25)
        screen._bars_touched()
        for _ in range(4):  # page events keep them up
            await asyncio.sleep(0.12)
            screen.handle_payload({"type": "scroll", "seq": next(_seq), "fraction": 0.1, "chapter": 1})
            assert screen.chrome.visible
        assert await _until(lambda: not screen.chrome.visible, 2)
        assert screen._hide_task is None
        screen._toggle_bars()  # a centre tap shows them: the wait starts again
        assert screen.chrome.visible and screen._hide_task is not None
        screen._toggle_bars()  # and hides them
        assert not screen.chrome.visible and screen._hide_task is None
        screen.set_bars(True)
        screen.chrome._wrap(lambda e: None)(None)  # a bar button counts as a touch
        await asyncio.sleep(0.15)
        assert screen.chrome.visible
        assert await _until(lambda: not screen.chrome.visible, 2)
        screen.dispose()

    asyncio.run(scenario())


_seq = iter(range(100, 10_000))


@needs_flet
def test_the_bars_never_hide_while_something_is_open_and_get_the_full_wait_after(novel, monkeypatch):
    async def scenario():
        screen = _screen(novel)
        await screen.open()
        _fast(monkeypatch, screen, 0.2)
        holds = [
            ("card", screen.open_aa, screen.close_aa),
            ("settings page", screen.open_settings_page, lambda: screen.close_page()),
            ("themes page", screen.open_themes_page, lambda: screen.close_page()),
            ("search page", screen.open_search, lambda: screen.close_page()),
            ("menu", lambda: screen.chrome._menu(True), lambda: screen.chrome._menu(False)),
            ("slider", lambda: screen.chrome._on_slider_start(None),
             lambda: setattr(screen.chrome, "slider_dragging", False)),
            ("drawer", lambda: setattr(screen, "_drawer_open", True), screen._on_drawer_dismiss),
            ("selection", lambda: screen.selection.show("rain", original_mode=False, target_language="en",
                                                        rect=None, height=800), screen.selection.hide),
            ("other screen", screen.did_cover, screen.did_uncover),
            ("dialog", lambda: setattr(screen.page, "_dialogs",
                                       types.SimpleNamespace(controls=[types.SimpleNamespace(open=True)])),
             lambda: setattr(screen.page, "_dialogs", types.SimpleNamespace(controls=[]))),
        ]
        for name, open_, close in holds:
            screen.set_bars(True)
            open_()
            await asyncio.sleep(0.5)
            assert screen.chrome.visible, f"the bars hid under the {name}"
            close()
            await asyncio.sleep(0.1)
            assert screen.chrome.visible, f"the bars hid at once after the {name} closed"
            assert await _until(lambda: not screen.chrome.visible, 2), name
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_the_tablet_side_panel_does_not_keep_the_bars_up(novel, monkeypatch):
    """Review: the side panel stays open while reading on a tablet, so it must not hold the bars like the drawer."""
    async def scenario():
        screen = _screen(novel)
        await screen.open()
        _fast(monkeypatch, screen, 0.2)
        screen.panel_open = True
        screen.set_bars(True)
        assert not screen._bars_held()
        assert await _until(lambda: not screen.chrome.visible, 2)
        screen._drawer_open = True  # the phone drawer still does
        assert screen._bars_held()
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_android_back_closes_the_chapters_drawer_and_keeps_the_bars(novel):
    """Emulator: back with the drawer out hid the bars behind it and left the drawer open."""
    async def scenario():
        screen = _screen(novel)
        await screen.open()
        closed = []
        close_drawer = screen._close_drawer

        async def recording_close():
            closed.append(True)
            await close_drawer()

        screen._close_drawer = recording_close
        screen.set_bars(True)
        screen._drawer_open = True
        await screen._on_confirm_pop()
        assert closed == [True] and not screen._drawer_open
        assert screen.chrome.visible and not screen.disposed
        await screen._on_confirm_pop()  # the next back hides the bars as before
        assert not screen.chrome.visible
        screen.dispose()

    asyncio.run(scenario())


@needs_flet
def test_off_never_hides_and_backgrounding_and_dispose_stop_the_wait(novel, monkeypatch):
    from glossarion_mobile.ui.reader import reader_view as rv

    async def scenario():
        screen = _screen(novel)
        await screen.open()
        screen.set_bars(True)
        screen._apply_settings({"hide_bars_after": 0}, "all", save=False)  # Off
        assert screen._hide_task is None
        await asyncio.sleep(0.3)
        assert screen.chrome.visible
        # in the background the wait parks (poll_sleep); back in front, the full wait again
        parks = []
        real = rv.poll_sleep

        async def parked(page, seconds):
            await asyncio.sleep(seconds)
            if not parks:
                parks.append(True)
                await asyncio.sleep(0.3)  # the app was away this long
                return True
            return False

        monkeypatch.setattr(rv, "poll_sleep", parked)
        _fast(monkeypatch, screen, 0.2)
        screen._bars_touched()
        await asyncio.sleep(0.4)
        assert parks and screen.chrome.visible  # the time away did not count
        assert await _until(lambda: not screen.chrome.visible, 2)
        monkeypatch.setattr(rv, "poll_sleep", real)
        screen.set_bars(True)
        task = screen._hide_task
        assert task is not None and not task.done()
        screen.dispose()
        await asyncio.sleep(0.05)
        assert task.done() and screen._hide_task is None

    asyncio.run(scenario())


# ---- 7. Settings › Reader & Library ------------------------------------------------------------------------------


@needs_flet
def test_reader_and_library_is_one_row_opening_one_page_with_three_tabs(tmp_path):
    import test_mobile_settings as MS
    import test_settings_tabs_and_hidden_rows as ST

    from glossarion_mobile.ui.settings.integration import IMPLEMENTED_ROUTES
    from glossarion_mobile.ui.settings.merged_tabs import MergedSectionsScreen
    from glossarion_mobile.ui.settings.settings_home import SettingsHome, section_screen_for

    if not MS._importable("settings_schema"):
        pytest.skip("settings_schema is not importable")
    _page, schema, store, ctx, _nav = ST._setup(tmp_path, {"epub_reader_font_size": 18, "epub_library_sort": "author"})
    home = SettingsHome(MS._match("/settings"), ctx, implemented_routes=IMPLEMENTED_ROUTES)
    body = home.get_body()
    keys = ST._keys(body)
    assert "settings-section-library.library" in keys  # the merged row keeps the first section's key
    for gone in ("settings-section-library.reader", "settings-section-progress.manager"):
        assert gone not in keys, gone
    tile = home.section_tiles["library.library"]
    assert tile.title.value == "Reader & Library"
    assert tile.subtitle.value == "15 settings · 2 changed"
    assert set(home.section_tiles) & {"library.reader", "progress.manager"} == set()
    # the page: one tab per section, each the shared SectionPage
    screen = section_screen_for(ctx, MS._match("/settings/s/progress.manager"))
    assert isinstance(screen, MergedSectionsScreen) and screen.title == "Reader & Library"
    screen.get_body()
    # each tab label carries its changed count
    assert [t.label for t in screen.tab_bar.tabs] == ["Library · 1", "Reader · 1", "Progress Manager"]
    assert screen.tabs.selected_index == 2 and screen.section_id == "progress.manager"
    assert screen.body_slot.content is screen.current.get_body()
    screen.did_show()
    assert len(screen._unsubs) == 1  # the labels follow config changes while the page is up
    # an edit made before the Library tab is first shown: that tab's Discard still goes back to the page's opening
    store.unset(schema.path_of("epub_library_sort"))
    screen.refresh_tab_labels()
    assert [t.label for t in screen.tab_bar.tabs] == ["Library", "Reader · 1", "Progress Manager"]
    screen._on_tab(types.SimpleNamespace(data=0))
    assert screen.current.opened_snapshot is screen.opened_snapshot
    assert "epub_library_sort" in str(screen.current.discard_changes())
    assert store.get(schema.path_of("epub_library_sort")) == "author"
    screen.refresh_tab_labels()
    assert screen.tab_bar.tabs[0].label == "Library · 1"
    screen._on_tab(types.SimpleNamespace(data=1))
    assert screen.section_id == "library.reader" and screen.tabs.selected_index == 1
    assert set(screen.current.keys) == set(schema.section("library.reader").keys)
    actions = screen.actions()
    assert [getattr(a, "key", None) for a in actions] == ["merged-settings-search", "merged-settings-menu"]
    # a deep link to a setting opens its tab with the setting in view
    linked = section_screen_for(ctx, MS._match("/settings/s/library.reader#epub_reader_theme"))
    linked.get_body()
    assert linked.section_id == "library.reader" and linked.current.focus_target == "epub_reader_theme"
    # a search hit in another tab switches tabs on the same page
    asyncio.run(_hit(screen))
    assert screen.section_id == "library.library"
    # reset / discard act on the tab shown
    assert screen.current.section_id == "library.library"
    screen.dispose()
    store._saver.close()


async def _hit(screen):
    screen.current._open_hit(types.SimpleNamespace(section_id="library.library", key="epub_library_sort"))
    await asyncio.sleep(0.01)
