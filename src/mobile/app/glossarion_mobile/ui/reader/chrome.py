"""ReaderChrome + SelectionChipRow (UI_SPEC §3.11 "Chrome" / "Selection", §5.8).

Laid out like the Lithium EPUB reader. Top bar: back arrow on the left; on the right search, Original /
Translated / Bilingual (a translate icon opening a small menu with a check on the current mode; shown
only when the book has a second flavour, like the desktop Raw pill), reader settings (TT with a small cog
over its corner), Chapters and more (⋮); under them the book title. ⋮ opens a small card under the
bar, top right (where the reader settings card opens): Add bookmark (Remove bookmark while the page on screen has one) and Settings (the
Reader's full-screen Settings page). Bottom bar: one compact strip, the chapter title with the page position
("3/9" in paged layouts, the book percent in scroll layouts) and the chapter ``Slider`` under it. Previous /
next chapter are a swipe past the chapter's edge, the slider and the Chapters list.

A centre tap shows / hides both bars (``toggle``: a 150 ms fade). The Reader hides them by itself after a few
seconds without a tap (Settings › Navigation › Hide bars after); every use of a bar control reports to
``on_interaction`` so that wait starts again, and ``menu_open`` / ``slider_dragging`` say a menu or the slider
is in use (the bars never hide then). Both bars have a fixed height (``TOP_BAR_HEIGHT`` / ``BOTTOM_BAR_HEIGHT``
below / above the system bars): the Reader keeps the page between them at all times. ``set_colours`` paints
them from the page in use (``model.bar_colours``).

A small bookmark icon leads the bottom strip while the page on screen has a bookmark (``set_bookmarked``).

``SelectionChipRow`` is the menu that floats at the selection, a pill like the system's own on a phone: Copy ·
Highlight · Add to auto redaction · Google Translate → {language} (Original mode) or Define on web · Add to glossary ·
Highlight with note · Ask in chat. What does not fit the window is in a list behind ⋮, with the highlight colours.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.reader import model as rm
from glossarion_mobile.ui.reader.annotations import DEFAULT_COLOUR, HIGHLIGHT_COLOURS
from glossarion_mobile.ui.reader.sheets import colour_dot, paint_page_colours
from glossarion_mobile.ui.theme import HIT_TARGET

__all__ = ["BAR_PADDING", "BOTTOM_BAR_HEIGHT", "MENU_ITEM_HEIGHT", "ReaderChrome", "SelectionChipRow",
           "TOP_BAR_HEIGHT", "settings_glyph"]

FADE_MS = tokens.MOTION["state_ms"]  # 150 ms
BAR_PADDING = 4  # the bars' left / right padding
BOOK_TITLE_HEIGHT = 28  # the book title row under the icon row
#: The top bar below the status bar: padding, the 48 dp icon row, the title row (the settings panel hangs under it).
TOP_BAR_HEIGHT = 2 * BAR_PADDING + int(tokens.SIZES["hit_target"]) + BOOK_TITLE_HEIGHT
BOTTOM_TOP_PADDING = 8
TITLE_ROW_HEIGHT = 24  # the chapter title + page position row
SLIDER_ROW_HEIGHT = 44  # the chapter slider row
#: The bottom bar above the navigation bar: padding, the title row, the slider row.
BOTTOM_BAR_HEIGHT = BOTTOM_TOP_PADDING + TITLE_ROW_HEIGHT + SLIDER_ROW_HEIGHT
SEL_HANDLE_CLEARANCE = 32  # below the selection: the system's drag handles hang about 24 dp under it
SEL_SYSTEM_TOOLBAR_CLEARANCE = 64  # above the selection: the system text toolbar (48 dp + its gap) sits there
SEL_ROW_HEIGHT = 52  # the selection menu's pill
SEL_TILE_HEIGHT = 46  # a row of the list behind its ⋮
SEL_LIST_WIDTH = 264
SEL_MORE_WIDTH = 48  # HIT_TARGET
SEL_BUTTON_PADDING = 12
SEL_PILL_MAX = 640  # a wide window shows more actions on the pill, not all of them in one long line
MODE_ICON = ft.Icons.TRANSLATE
MODE_TOOLTIP = "Original / Translated / Bilingual"
ICON_SIZE = 24  # Material's icon size in a 48 dp IconButton
BADGE_SIZE = 11  # the cog over the TT icon (about 45 % of the icon)
MENU_ITEM_HEIGHT = 40  # ⋮ menu rows (compact; Material's default is 48)
ADD_BOOKMARK = "Add bookmark"
REMOVE_BOOKMARK = "Remove bookmark"
SETTINGS_LABEL = "Settings"
READ_ALOUD_LABEL = "Read aloud"


def _icon_button(icon: Any, tooltip: str, handler: Callable[..., Any], key: str) -> ft.IconButton:
    return ft.IconButton(icon=icon, tooltip=tooltip, on_click=handler, size_constraints=HIT_TARGET, key=key)


def settings_glyph() -> tuple:
    """The reader settings icon: TT (``FORMAT_SIZE``) with a small cog over its top-right corner, one glyph at the
    normal icon size (both take the button's icon colour). Returns ``(glyph, badge holder)``: the holder's
    background is the bar colour (``set_colours``), so the cog reads as cut into the TT."""
    badge = ft.Container(
        content=ft.Icon(ft.Icons.SETTINGS, size=BADGE_SIZE),
        width=BADGE_SIZE + 2,
        height=BADGE_SIZE + 2,
        border_radius=(BADGE_SIZE + 2) / 2,
        alignment=ft.Alignment.CENTER,
        right=-3,
        top=-3,
        key="reader-settings-badge",
    )
    glyph = ft.Stack([ft.Icon(ft.Icons.FORMAT_SIZE, size=ICON_SIZE), badge], width=ICON_SIZE, height=ICON_SIZE,
                     clip_behavior=ft.ClipBehavior.NONE, key="reader-settings-glyph")
    return glyph, badge


class ReaderChrome:
    def __init__(
        self,
        *,
        on_back: Callable[..., Any],
        on_mode: Callable[[str], Any],
        on_search: Callable[..., Any],
        on_chapters: Callable[..., Any],
        on_settings: Callable[..., Any],
        on_slider: Callable[[int], Any],
        on_bookmark: Optional[Callable[..., Any]] = None,
        on_open_settings: Optional[Callable[..., Any]] = None,
        on_interaction: Optional[Callable[[], Any]] = None,
        on_read_aloud: Optional[Callable[..., Any]] = None,
        on_more: Optional[Callable[..., Any]] = None,
        on_more_close: Optional[Callable[..., Any]] = None,
    ) -> None:
        #: ⋮ opens / closes the small card under the top bar (the Reader places it, like the reader settings card)
        self.on_more = on_more
        self.on_more_close = on_more_close
        self.on_mode = on_mode
        self.on_slider = on_slider
        self.on_bookmark = on_bookmark
        self.on_open_settings = on_open_settings
        self.on_read_aloud = on_read_aloud
        self.on_interaction = on_interaction
        self.visible = True
        self.menu_open = False  # the ⋮ menu or the mode menu is up
        self.slider_dragging = False
        self._fade_task: Optional[asyncio.Task] = None
        self.chapter_title = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_LARGE, max_lines=1,
                                     overflow=ft.TextOverflow.ELLIPSIS, expand=True, key="reader-chapter-title")
        self.book_title = ft.Text("", theme_style=ft.TextThemeStyle.TITLE_MEDIUM, max_lines=1,
                                  overflow=ft.TextOverflow.ELLIPSIS, key="reader-book-title")
        self.mode_items = {
            mode: ft.PopupMenuItem(content=rm.MODE_LABELS[mode], checked=mode == rm.TRANSLATED,
                                   on_click=lambda e, m=mode: self._on_mode(m), key=f"reader-mode-{mode}")
            for mode in rm.READER_MODES
        }
        # the mode menu opens as a card under the bar too (``menu_card``), like ⋮ and the reader settings card
        self.mode_menu_items = [self.mode_items[m] for m in (rm.ORIGINAL, rm.TRANSLATED, rm.BILINGUAL)]
        self.mode_button = _icon_button(MODE_ICON, MODE_TOOLTIP, lambda e=None: self._open_card("mode"),
                                        "reader-mode")
        self.mode_button.visible = False
        self.back_button = _icon_button(ft.Icons.ARROW_BACK, "Back", on_back, "reader-back")
        self.search_button = _icon_button(ft.Icons.SEARCH, "Search", self._wrap(on_search), "reader-search")
        self.settings_glyph, self.settings_badge = settings_glyph()
        self.settings_button = _icon_button(self.settings_glyph,"Reader settings", self._wrap(on_settings), "reader-settings")
        self.toc_button = _icon_button(ft.Icons.FORMAT_LIST_BULLETED, "Chapters", self._wrap(on_chapters),
                                       "reader-toc")
        self.bookmark_item = ft.PopupMenuItem(content=ADD_BOOKMARK, icon=ft.Icons.BOOKMARK_ADD_OUTLINED,
                                              height=MENU_ITEM_HEIGHT, on_click=self._on_bookmark_item,
                                              key="reader-more-bookmark")
        # read aloud (text-to-speech): shows the floating control strip (ui/reader/tts_view); the top bar has no room
        # for another icon on a 320 dp phone
        self.read_item = ft.PopupMenuItem(content=READ_ALOUD_LABEL, icon=ft.Icons.HEADPHONES, height=MENU_ITEM_HEIGHT,
                                          on_click=self._on_read_item, key="reader-more-tts",
                                          visible=on_read_aloud is not None)
        self.settings_item = ft.PopupMenuItem(content=SETTINGS_LABEL, icon=ft.Icons.SETTINGS_OUTLINED,
                                              height=MENU_ITEM_HEIGHT, on_click=self._on_settings_item,
                                              key="reader-more-settings")
        # ⋮: a small card under the top bar, top right, like the reader settings card (owner, 2026-12-05: Material's
        # popup menu opened over the bar and covered it). The items hold each row's label, icon and handler;
        # ``more_card`` draws them.
        self.more_items = [self.bookmark_item, self.read_item, self.settings_item]
        self.more_button = _icon_button(ft.Icons.MORE_VERT, "More", lambda e=None: self._open_card("more"),
                                        "reader-more")
        self.colours: tuple = (None, None)  # (bar colour, icon / text colour) from ``set_colours``
        self.top = ft.Container(
            bgcolor=ft.Colors.SURFACE,
            padding=ft.Padding.only(left=BAR_PADDING, right=BAR_PADDING, top=BAR_PADDING, bottom=BAR_PADDING),
            animate_opacity=FADE_MS,
            opacity=1.0,
            content=ft.SafeArea(
                content=ft.Column(
                    [
                        ft.Row(
                            [self.back_button, ft.Container(expand=True), self.search_button, self.mode_button,
                             self.settings_button, self.toc_button, self.more_button],
                            vertical_alignment=ft.CrossAxisAlignment.CENTER,
                            spacing=0,
                        ),
                        ft.Container(content=self.book_title, height=BOOK_TITLE_HEIGHT,
                                     padding=ft.Padding.only(left=12, right=12), alignment=ft.Alignment.CENTER_LEFT),
                    ],
                    spacing=0,
                    tight=True,
                ),
                avoid_intrusions_bottom=False,
            ),
            key="reader-top",
        )
        self.slider = ft.Slider(min=0, max=1, value=0, divisions=1, expand=True, label="{value}",
                                on_change_start=self._on_slider_start, on_change=self._on_slider_change,
                                on_change_end=self._on_slider, key="reader-slider")
        self.book_pages: list = []  # set_progress: every chapter's pages while the slider counts book pages
        self.page_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_LARGE, color=ft.Colors.ON_SURFACE_VARIANT,
                                 max_lines=1, key="reader-page")
        self.bookmark_icon = ft.Icon(ft.Icons.BOOKMARK, size=16, visible=False, tooltip="This page has a bookmark",
                                     key="reader-bookmarked")
        self.bottom = ft.Container(
            bgcolor=ft.Colors.SURFACE,
            padding=ft.Padding.only(left=12, right=12, top=BOTTOM_TOP_PADDING, bottom=0),
            animate_opacity=FADE_MS,
            opacity=1.0,
            content=ft.SafeArea(
                content=ft.Column(
                    [
                        ft.Container(content=ft.Row([self.bookmark_icon, self.chapter_title, self.page_text], spacing=12,
                                                    vertical_alignment=ft.CrossAxisAlignment.CENTER),
                                     height=TITLE_ROW_HEIGHT),
                        ft.Container(content=ft.Row([self.slider]), height=SLIDER_ROW_HEIGHT),
                    ],
                    spacing=0,
                    tight=True,
                ),
                avoid_intrusions_top=False,
            ),
            key="reader-bottom",
        )

    # ---- state -----------------------------------------------------------------------------

    def set_colours(self, bg: str, fg: str, theme: Optional[ft.Theme] = None, *, dark: bool = False) -> None:
        """Paint both bars ``bg`` (opaque) with ``fg`` icons and text. ``theme`` (the page's palette) goes on the bars
        as a nested theme for what they hold beyond that (the slider, the menus)."""
        if self.colours == (bg, fg):
            return
        self.colours = (bg, fg)
        mode = ft.ThemeMode.DARK if dark else ft.ThemeMode.LIGHT
        for bar in (self.top, self.bottom):
            bar.bgcolor = bg
            bar.theme = theme
            bar.dark_theme = theme
            bar.theme_mode = mode if theme is not None else None
        for button in (self.back_button, self.search_button, self.settings_button, self.toc_button, self.more_button,
                       self.mode_button):
            button.icon_color = fg
        self.settings_badge.bgcolor = bg  # the cog sits on a disc of the bar colour, cut into the TT
        # a Stack in an IconButton does not take its icon_color (the TT drew in the theme's grey): paint both icons
        self.settings_glyph.controls[0].color = fg
        self.settings_badge.content.color = fg
        self.book_title.color = fg
        self.chapter_title.color = fg
        self.bookmark_icon.color = fg
        self.page_text.color = ft.Colors.with_opacity(0.75, fg)
        self.slider.active_color = fg
        self.slider.thumb_color = fg
        self.slider.inactive_color = ft.Colors.with_opacity(0.25, fg)
        self._push(self.top, self.bottom)

    def set_bookmarked(self, bookmarked: bool) -> None:
        """The bookmark icon at the strip's start (shown while the page on screen has a bookmark) and the ⋮ menu's
        Add bookmark / Remove bookmark row."""
        label = REMOVE_BOOKMARK if bookmarked else ADD_BOOKMARK
        if self.bookmark_item.content != label:
            self.bookmark_item.content = label
            self.bookmark_item.icon = ft.Icons.BOOKMARK_REMOVE if bookmarked else ft.Icons.BOOKMARK_ADD_OUTLINED
            self._push(self.more_button)
        if self.bookmark_icon.visible == bool(bookmarked):
            return
        self.bookmark_icon.visible = bool(bookmarked)
        self._push(self.bookmark_icon)

    @property
    def bookmarked(self) -> bool:
        return bool(self.bookmark_icon.visible)

    def set_titles(self, chapter: str, book: str) -> None:
        self.chapter_title.value = chapter
        self.book_title.value = book
        self._push(self.chapter_title, self.book_title)

    def set_modes(self, available: Mapping[str, bool], selected: str, *, show: bool, bilingual_reason: str = "") -> None:
        """The mode menu: shown with a second flavour, a check on ``selected``, unavailable modes dimmed."""
        current = selected if available.get(selected) else rm.TRANSLATED
        self.mode_button.visible = bool(show)
        for mode, item in self.mode_items.items():
            item.disabled = not available.get(mode, False)
            item.checked = mode == current
        self.mode_items[rm.BILINGUAL].tooltip = bilingual_reason or None
        self._push(self.mode_button)

    @property
    def mode(self) -> str:
        """The mode with the check in the menu."""
        return next((m for m, item in self.mode_items.items() if item.checked), rm.TRANSLATED)

    def set_progress(self, *, index: int, total: int, page: Optional[int], count: Optional[int], paged: bool,
                     percent: int, show_percent: bool = True, weights: Optional[list] = None) -> None:
        """Paged layouts: the slider and the strip's right end count pages of the whole book ("57/412"; the other
        chapters' pages estimated from ``weights``, ``rm.book_pages``). Scroll layouts: the slider is the chapter
        slider and the right end the book percent."""
        if self.slider_dragging:
            return  # a drag owns the slider and the counter until it ends
        total = max(1, int(total))
        pages = rm.book_pages(weights or [], index, count or 0) if paged and count and weights else []
        self.book_pages = pages if len(pages) == total else []
        if self.book_pages:
            all_pages = int(sum(self.book_pages))
            number = rm.book_page(self.book_pages, index, page or 0)
            self.slider.min = 1
            self.slider.max = max(2, all_pages)
            self.slider.divisions = None  # hundreds of pages: no dots
            self.slider.label = None
            self.slider.value = number
            self.slider.disabled = all_pages <= 1
            self.page_text.value = f"{number}/{all_pages}"
        else:
            self.slider.min = 0
            self.slider.max = max(1, total - 1)
            self.slider.divisions = max(1, total - 1)
            self.slider.label = "{value}"
            self.slider.value = max(0, min(int(index), total - 1))
            self.slider.disabled = total <= 1
            if paged and count:
                self.page_text.value = rm.page_position(page or 0, count)
            else:
                self.page_text.value = f"{percent}%" if show_percent else ""
        self._push(self.slider, self.page_text)

    # ---- visibility --------------------------------------------------------------------------

    def toggle(self) -> bool:
        self.set_visible(not self.visible)
        return self.visible

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        if not self.visible:
            self.menu_open = False  # a hidden bar's menu is gone with it
            self.slider_dragging = False
        for bar in (self.top, self.bottom):
            if self.visible:
                bar.visible = True
                bar.opacity = 1.0
                bar.ignore_interactions = False
            else:
                bar.opacity = 0.0
                bar.ignore_interactions = True
        self._push(self.top, self.bottom)
        if not self.visible:
            self._schedule_hide()

    def _schedule_hide(self) -> None:
        async def hide_later() -> None:
            await asyncio.sleep(FADE_MS / 1000.0 + 0.02)
            if not self.visible:
                self.top.visible = False
                self.bottom.visible = False
                self._push(self.top, self.bottom)

        try:
            self._fade_task = asyncio.ensure_future(hide_later())
        except RuntimeError:
            self.top.visible = False
            self.bottom.visible = False

    # ---- events -------------------------------------------------------------------------------

    def _touched(self) -> None:
        call_handler(self.on_interaction)

    def _wrap(self, handler: Callable[..., Any]) -> Callable[..., Any]:
        """A bar button's handler, after telling the Reader the bars are in use."""
        def run(e: Any = None) -> Any:
            self._touched()
            return handler(e)

        return run

    def _menu(self, opened: bool) -> None:
        self.menu_open = bool(opened)
        self._touched()

    def _open_card(self, kind: str) -> None:
        self._touched()
        call_handler(self.on_more, kind)

    def more_card(self) -> ft.Container:
        """The ⋮ card (bookmark, read aloud, settings)."""
        return self.menu_card("more")

    def menu_card(self, kind: str) -> ft.Container:
        """A top-bar menu as a card under the bar (``kind``: "more" = ⋮, "mode" = Original / Translated / Bilingual):
        one compact row per visible item with its label and icon as they are now, a check on the selected mode,
        dimmed and inert when disabled; in the bars' colours."""
        bg, fg = self.colours
        items = self.more_items if kind == "more" else self.mode_menu_items
        rows = []
        for item in items:
            if not item.visible:
                continue
            colour = ft.Colors.with_opacity(0.45, fg) if (item.disabled and fg) else fg
            if kind == "mode":
                lead = ft.Icon(ft.Icons.CHECK, size=20, color=colour, opacity=1 if item.checked else 0)
            else:
                lead = ft.Icon(item.icon, size=22, color=colour)
            rows.append(ft.Container(
                content=ft.Row([lead, ft.Text(str(item.content), color=colour, opacity=0.5 if item.disabled else 1)],
                               spacing=14, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                height=MENU_ITEM_HEIGHT + 8, padding=ft.Padding.symmetric(horizontal=16),
                on_click=None if item.disabled else item.on_click, ink=not item.disabled, key=item.key,
                tooltip=item.tooltip))
        return ft.Container(
            content=ft.Column(rows, spacing=0, tight=True), width=220,
            padding=ft.Padding.symmetric(vertical=4), border_radius=12,
            bgcolor=bg or ft.Colors.SURFACE_CONTAINER_HIGH, clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            shadow=ft.BoxShadow(blur_radius=12, color=ft.Colors.with_opacity(0.35, ft.Colors.BLACK)),
            key=f"reader-{kind}-card")

    def _close_more(self) -> None:
        self._menu(False)
        call_handler(self.on_more_close)

    def _on_bookmark_item(self, e: Any = None) -> None:
        self._close_more()
        call_handler(self.on_bookmark)

    def _on_read_item(self, e: Any = None) -> None:
        self._close_more()
        call_handler(self.on_read_aloud)

    def _on_settings_item(self, e: Any = None) -> None:
        self._close_more()
        call_handler(self.on_open_settings)

    def _on_mode(self, mode: str) -> None:
        self._close_more()
        call_handler(self.on_mode, mode)

    def _on_slider_start(self, e: Any = None) -> None:
        self.slider_dragging = True
        self._touched()

    def _on_slider_change(self, e: Any) -> None:
        """While dragging the book-page slider the counter follows the thumb."""
        if not self.book_pages:
            return
        try:
            number = int(round(float(e.control.value)))
        except (TypeError, ValueError):
            return
        self.page_text.value = f"{number}/{int(sum(self.book_pages))}"
        self._push(self.page_text)

    def _on_slider(self, e: Any) -> None:
        self.slider_dragging = False
        self._touched()
        try:
            value = int(round(float(e.control.value)))
        except (TypeError, ValueError):
            return
        if self.book_pages:
            index, fraction = rm.book_page_target(self.book_pages, value)
            call_handler(self.on_slider, index, fraction)
            return
        call_handler(self.on_slider, value)

    @staticmethod
    def _push(*controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass


class _MenuAction:
    """One action of the selection menu: a word on the pill, or a row of the list behind ⋮."""

    def __init__(self, text: str, icon: Any, run: Callable[[], Any], key: str) -> None:
        self.text, self.icon, self.run, self.key = text, icon, run, key
        self.disabled = False
        self.visible = True

    def button(self) -> ft.TextButton:
        return ft.TextButton(content=ft.Text(self.text, no_wrap=True, size=14, weight=ft.FontWeight.W_500,
                                             color=ft.Colors.ON_SURFACE),
                             on_click=lambda e: self.run(), height=SEL_ROW_HEIGHT - 8, key=self.key,
                             style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=SEL_BUTTON_PADDING)))

    def tile(self) -> ft.Container:
        colour = ft.Colors.with_opacity(0.45, ft.Colors.ON_SURFACE) if self.disabled else ft.Colors.ON_SURFACE
        return ft.Container(
            content=ft.Row([ft.Icon(self.icon, size=18, color=colour),
                            ft.Text(self.text, size=14, color=colour, expand=True)], spacing=12),
            height=SEL_TILE_HEIGHT, padding=ft.Padding.symmetric(horizontal=16), ink=not self.disabled,
            on_click=None if self.disabled else (lambda e: self.run()), key=self.key)

    @property
    def width(self) -> float:
        return sum(14.0 if ord(c) > 0x2E7F else 8.0 for c in self.text) + 2 * SEL_BUTTON_PADDING


class SelectionChipRow:
    """The menu floating at a selection, like the system's own on a phone: a pill of the actions that fit the window,
    the others in a list behind ⋮. Shown for a page selection and for a paragraph of the lightweight reader."""

    def __init__(
        self,
        *,
        on_copy: Callable[[str], Any],
        on_translate: Callable[[str], Any],
        on_define: Callable[[str], Any],
        on_glossary: Callable[[str], Any],
        on_chat: Callable[[str], Any],
        on_highlight: Optional[Callable[[str, str], Any]] = None,  # (text, colour)
        on_note: Optional[Callable[[str, str], Any]] = None,  # (text, colour): highlight and open the note
        on_redact: Optional[Callable[[str], Any]] = None,  # the selected lines go to the Auto Redaction list
        on_redact_list: Optional[Callable[[str], Any]] = None,  # opens the Auto Redaction list
        on_hide: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.text = ""
        self.original_mode = False
        self.colour = DEFAULT_COLOUR  # the colour Highlight and Note use (the last dot tapped)
        self.min_top = 80.0  # the page area's top in the Stack (the Reader sets it): the menu never covers the top bar
        self.above = False  # over the selection; under it where the system's own text toolbar is over it
        self.handlers = {"copy": on_copy, "translate": on_translate, "define": on_define, "glossary": on_glossary,
                         "chat": on_chat, "redact": on_redact, "redact_list": on_redact_list}
        self.on_highlight = on_highlight
        self.on_note = on_note
        self.on_hide = on_hide
        self.expanded = False
        self._rect: Optional[tuple] = None
        self._size = (400.0, 800.0)
        self.dots = [colour_dot(name, on_click=lambda e, n=name: self._highlight(n), key=f"sel-hl-{name}")
                     for name in HIGHLIGHT_COLOURS]
        self.copy_item = _MenuAction("Copy", ft.Icons.CONTENT_COPY, lambda: self._fire("copy"), "sel-copy")
        self.highlight_item = _MenuAction("Highlight", ft.Icons.BORDER_COLOR, lambda: self._highlight(self.colour),
                                          "sel-highlight")
        self.redact_item = _MenuAction("Add to auto redaction", ft.Icons.VISIBILITY_OFF, lambda: self._fire("redact"),
                                       "sel-redact")
        self.redact_list_item = _MenuAction("Open auto redaction menu", ft.Icons.PLAYLIST_REMOVE,
                                            lambda: self._fire("redact_list"), "sel-redact-list")
        self.web_item = _MenuAction("Define on web", ft.Icons.MENU_BOOK,
                                    lambda: self._fire("translate" if self.original_mode else "define"), "sel-web")
        self.glossary_item = _MenuAction("Add to glossary", ft.Icons.PLAYLIST_ADD, lambda: self._fire("glossary"),
                                         "sel-glossary")
        self.note_item = _MenuAction("Highlight with note", ft.Icons.EDIT_NOTE, self._note, "sel-note")
        self.chat_item = _MenuAction("Ask in chat", ft.Icons.CHAT_BUBBLE_OUTLINE, lambda: self._fire("chat"), "sel-chat")
        self.highlight_item.visible = self.note_item.visible = on_highlight is not None
        self.redact_item.visible = on_redact is not None
        self.redact_list_item.visible = on_redact_list is not None
        self.extra: list = []  # this selection's own actions ("Edit highlight …")
        self.pill: list = []  # the actions on the pill
        self.more: list = []  # the ones behind ⋮
        self.more_button = ft.IconButton(icon=ft.Icons.MORE_VERT, icon_color=ft.Colors.ON_SURFACE, tooltip="More",
                                         on_click=lambda e: self.expand(), size_constraints=HIT_TARGET,
                                         key="sel-more")
        self.container = ft.Container(
            left=8,
            top=80,
            visible=False,
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
            border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
            shadow=ft.BoxShadow(blur_radius=12, offset=ft.Offset(0, 4),
                                color=ft.Colors.with_opacity(0.35, ft.Colors.BLACK)),
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            key="sel-row",
        )

    @property
    def actions(self) -> list:
        return [item for item in (self.copy_item, self.highlight_item, self.redact_item, self.redact_list_item,
                                  self.web_item, self.glossary_item, self.note_item, self.chat_item, *self.extra) if item.visible]

    def show(self, text: str, *, original_mode: bool, target_language: str, rect: Optional[tuple],
             height: float, width: float = 400.0, above: bool = False,
             extra: Sequence[tuple] = ()) -> None:
        """``extra``: more actions for this selection, ``(text, icon, run)``."""
        self.text = text
        self.above = bool(above)
        self.expanded = False
        self.original_mode = bool(original_mode)
        self.web_item.text = f"Google Translate → {target_language}" if original_mode else "Define on web"
        self.web_item.icon = ft.Icons.TRANSLATE if original_mode else ft.Icons.MENU_BOOK
        self.extra = [_MenuAction(label, icon, run, f"sel-extra-{i}") for i, (label, icon, run) in enumerate(extra)]
        self.container.visible = True
        self._layout(rect, width, height)

    def expand(self) -> None:
        """⋮: the actions that are not on the pill, as a list where the pill was."""
        self.expanded = True
        self._layout(self._rect, *self._size)

    def _layout(self, rect: Optional[tuple], width: float, height: float) -> None:
        self._rect, self._size = rect, (float(width or 400), float(height or 800))
        room = max(200.0, min(self._size[0] - 16, SEL_PILL_MAX))
        self.pill, used = [], float(SEL_MORE_WIDTH)
        for item in self.actions:
            if item.disabled or used + item.width > room:
                break
            self.pill.append(item)
            used += item.width
        self.more = [item for item in self.actions if item not in self.pill]
        if self.expanded:
            used, tall = SEL_LIST_WIDTH, SEL_TILE_HEIGHT * len(self.more) + 12.0
            rows: list = [item.tile() for item in self.more]
            if self.on_highlight is not None:
                rows.insert(0, ft.Container(ft.Row(self.dots, spacing=0, alignment=ft.MainAxisAlignment.CENTER),
                                            height=SEL_TILE_HEIGHT))
                tall += SEL_TILE_HEIGHT
            tall = min(tall, self._size[1] - self.min_top - 16)
            self.container.content = ft.Column(rows, spacing=0, tight=True, scroll=ft.ScrollMode.HIDDEN)
            self.container.padding = ft.Padding.symmetric(vertical=6)
            self.container.border_radius = 20
        else:
            tall = float(SEL_ROW_HEIGHT)
            self.container.content = ft.Row([*(item.button() for item in self.pill), self.more_button], spacing=0,
                                            tight=True, vertical_alignment=ft.CrossAxisAlignment.CENTER)
            self.container.padding = ft.Padding.symmetric(horizontal=4)
            self.container.border_radius = SEL_ROW_HEIGHT / 2
        self.container.width = used if self.expanded else None
        self.container.height = tall
        middle = (float(rect[0]) + float(rect[2]) / 2) * self._size[0] if rect is not None else self._size[0] / 2
        self.container.left = max(8.0, min(middle - used / 2, self._size[0] - used - 8))
        top = self._top_for(rect, self._size[1], self.min_top, above=self.above)
        self.container.top = max(8.0, min(top, self._size[1] - tall - 8))
        self._push()

    @staticmethod
    def _top_for(rect: Optional[tuple], height: float, min_top: float = 80.0, *, above: bool = False) -> float:
        """The menu's top. ``above``: just over the selection, under it when the top bar is in the way. Otherwise under
        the selection, clear of its drag handles, because the system's own text toolbar (Copy · Share · Select all)
        floats just above a page selection on a phone and covered the menu there; near the bottom it goes over the
        selection, high enough to clear that toolbar too. Never above ``min_top`` (the page area's top) by more than a
        little."""
        height = max(200.0, float(height or 800))
        top = float(min_top)
        if rect is not None:
            y, h = float(rect[1]) * height, float(rect[3]) * height
            below = y + h + SEL_HANDLE_CLEARANCE
            if above:
                top = y - SEL_ROW_HEIGHT - 8
                if top < float(min_top):
                    top = y + h + 8
            else:
                top = below if below <= height - 140 else y - SEL_SYSTEM_TOOLBAR_CLEARANCE - SEL_ROW_HEIGHT
        return max(float(min_top) - 24.0, min(top, height - 140 if not above else height - SEL_ROW_HEIGHT - 8))

    def place(self, rect: Optional[tuple], height: float, width: Optional[float] = None) -> None:
        """Move the menu to the selection (the page reports the rect separately)."""
        self._layout(rect, width or self._size[0], height)

    def hide(self) -> None:
        if not self.container.visible:
            return
        self.text = ""
        self.expanded = False
        self.container.visible = False
        self._push()
        if self.on_hide is not None:
            self.on_hide()

    @property
    def visible(self) -> bool:
        return bool(self.container.visible)

    def set_colours(self, bg: str, theme: Optional[ft.Theme] = None, *, dark: bool = False) -> None:
        """The row in the page's colours, like the bars and the settings card (``paint_page_colours``)."""
        if self.container.bgcolor == bg and self.container.theme is theme:
            return
        paint_page_colours(self.container, bg, theme, dark=dark)
        if self.container.visible:
            self._push()

    def _fire(self, name: str) -> None:
        text = self.text
        if not text:
            return
        call_handler(self.handlers.get(name), text)

    def _highlight(self, colour: str) -> None:
        if not self.text:
            return
        self.colour = colour
        call_handler(self.on_highlight, self.text, colour)

    def _note(self) -> None:
        if self.text:
            call_handler(self.on_note, self.text, self.colour)

    def _push(self) -> None:
        try:
            self.container.update()
        except Exception:
            pass
