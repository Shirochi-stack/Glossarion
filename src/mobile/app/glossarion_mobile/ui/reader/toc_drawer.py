"""ChaptersDrawer (UI_SPEC §3.11 "Chapters drawer", §5.8).

The Reader View's ``end_drawer`` (``NavigationDrawer``; the tablet side panel shows the same ``box``), with
Lithium-style tabs: **Contents · Bookmarks · Highlights**.

* Contents: the chapter list (the reader's chapter titles, or the book's native TOC from ``TOC.txt`` → sidecar
  ``toc.ncx`` → the EPUB's ``toc.ncx`` when "Native TOC" is on, desktop ``_rebuild_toc_sidebar``), each row with
  its translation-status icon from the overlay (``reader_overlay``) and the current chapter highlighted. Above
  it one dense row of small toggle chips, "Native TOC" and "Special files" (``epub_reader_native_toc`` /
  ``epub_details_show_special_files``), and the chapter count. Rows are built lazily.
* Bookmarks: "Bookmark this page" (or "Remove bookmark" when the page on screen has one) and the shared
  ``sheets.BookmarkList``.
* Highlights: the shared ``sheets.HighlightList``.

The tab bar switches one body below it (no ``TabBarView``: its sideways swipe fought the drawer's swipe-to-close
and it dropped the hidden pages). ☰ opens the drawer on Contents. ``set_colours`` paints it in the page's colours,
like the Reader's bars and settings card (``sheets.paint_page_colours``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.components.reason_chip import ReasonChip
from glossarion_mobile.ui.reader.model import TocRow, toc_rows
from glossarion_mobile.ui.reader.sheets import BookmarkList, HighlightList, paint_page_colours
from glossarion_mobile.ui.theme import icon_data, status_color

__all__ = ["ChaptersDrawer", "ChipToggle", "DRAWER_TABS", "TocRow", "toc_rows"]

#: the drawer's tabs, in order
TAB_CONTENTS = "contents"
TAB_BOOKMARKS = "bookmarks"
TAB_HIGHLIGHTS = "highlights"
DRAWER_TABS = (TAB_CONTENTS, TAB_BOOKMARKS, TAB_HIGHLIGHTS)
TAB_LABELS = {TAB_CONTENTS: "Contents", TAB_BOOKMARKS: "Bookmarks", TAB_HIGHLIGHTS: "Highlights"}

_STATUS_KEYS = {"completed", "in_progress", "pending", "failed", "qa_failed", "merged", "skipped", "error",
                "not_translated", "refine_failed"}


class ChipToggle:
    """A small labelled on / off chip (icon + label, filled while on): the compact form of a switch row.

    ``value`` / ``disabled`` read and set it like a ``Switch``; ``on_change(bool)`` fires on a tap."""

    def __init__(self, label: str, icon: Any, *, on_change: Callable[[bool], Any], key: str,
                 tooltip: Optional[str] = None) -> None:
        self.on_change = on_change
        self.control = ft.Chip(
            label=ft.Text(label, size=12, max_lines=1),
            leading=ft.Icon(icon, size=16),
            selected=False,
            show_checkmark=False,
            visual_density=ft.VisualDensity.COMPACT,
            padding=ft.Padding.symmetric(horizontal=2),
            label_padding=ft.Padding.only(left=2, right=4),
            tooltip=tooltip or label,
            on_select=self._on_select,
            key=key,
        )

    @property
    def value(self) -> bool:
        return bool(self.control.selected)

    @value.setter
    def value(self, value: bool) -> None:
        self.control.selected = bool(value)

    @property
    def disabled(self) -> bool:
        return bool(self.control.disabled)

    @disabled.setter
    def disabled(self, value: bool) -> None:
        self.control.disabled = bool(value)

    def _on_select(self, e: Any = None) -> None:
        """The chip's new state: the event's ``data`` (the client sends the new ``selected``) when it carries one,
        else the control's ``selected`` (the client sets it before the event), else the flip of the old value."""
        selected = _event_bool(getattr(e, "data", None))
        if selected is None:
            selected = getattr(getattr(e, "control", None), "selected", None)
        self.control.selected = (not self.value) if selected is None else bool(selected)
        call_handler(self.on_change, self.value)


def _event_bool(data: Any) -> Optional[bool]:
    if isinstance(data, bool):
        return data
    if isinstance(data, str) and data.strip().lower() in ("true", "false"):
        return data.strip().lower() == "true"
    return None


class ChaptersDrawer:
    def __init__(
        self,
        *,
        on_open: Callable[[TocRow], Any],
        on_native_toc: Optional[Callable[[bool], Any]] = None,
        on_special_files: Optional[Callable[[bool], Any]] = None,
        bookmark_label: Optional[Callable[[dict], str]] = None,
        on_bookmark_open: Optional[Callable[[dict], Any]] = None,
        on_bookmark_remove: Optional[Callable[[int], Any]] = None,
        on_bookmark_toggle: Optional[Callable[[], Any]] = None,
        highlight_chapter: Optional[Callable[[dict], str]] = None,
        on_highlight_open: Optional[Callable[[dict], Any]] = None,
        on_highlight_edit: Optional[Callable[[dict], Any]] = None,
        on_highlight_remove: Optional[Callable[[dict], Any]] = None,
        dark: bool = False,
        width: float = 320,
    ) -> None:
        self.on_open = on_open
        self.on_native_toc = on_native_toc
        self.on_special_files = on_special_files
        self.on_bookmark_toggle = on_bookmark_toggle
        self.dark = dark
        self.rows: list[TocRow] = []
        self.current = 0
        self.colours: tuple = (None, None)
        self.count = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                             key="toc-count")
        self.native_switch = ChipToggle("Native TOC", ft.Icons.TOC, on_change=self._on_native, key="toc-native",
                                        tooltip="Use the book's own table of contents")
        self.native_reason = ReasonChip(reason="No native TOC",
                                        detail="No TOC.txt or toc.ncx entries could be matched to this book's chapters.")
        self.native_reason.visible = False
        self.special_switch = ChipToggle("Special files", ft.Icons.INSERT_DRIVE_FILE_OUTLINED,
                                         on_change=self._on_special, key="toc-special",
                                         tooltip="Show special files (cover, info pages)")
        self.toggle_row = ft.Row([self.native_switch.control, self.native_reason, self.special_switch.control,
                                  self.count], spacing=6, run_spacing=2, wrap=True,
                                 vertical_alignment=ft.CrossAxisAlignment.CENTER, key="toc-toggles")
        self.list_view = ft.ListView(controls=[], expand=True, spacing=0, build_controls_on_demand=True,
                                     key="toc-list")
        self.bookmarks = BookmarkList(label_for=bookmark_label or (lambda m: str(m.get("label") or m.get("href"))),
                                      on_open=on_bookmark_open or (lambda m: None),
                                      on_remove=on_bookmark_remove or (lambda i: None))
        self.bookmark_button = ft.FilledTonalButton(content="Bookmark this page", icon=ft.Icons.BOOKMARK_ADD,
                                                    on_click=lambda e: call_handler(self.on_bookmark_toggle),
                                                    key="bookmark-add")
        self.highlights = HighlightList(chapter_for=highlight_chapter or (lambda h: str(h.get("href") or "")),
                                        on_open=on_highlight_open or (lambda h: None),
                                        on_edit=on_highlight_edit or (lambda h: None),
                                        on_remove=on_highlight_remove or (lambda h: None))
        pad = ft.Padding.only(left=12, right=8, top=6)
        self.tab_bodies = {
            TAB_CONTENTS: ft.Column([ft.Container(self.toggle_row, padding=pad), self.list_view], spacing=2,
                                    expand=True, key="toc-tab-contents"),
            TAB_BOOKMARKS: ft.Column([ft.Container(ft.Row([self.bookmark_button]), padding=pad),
                                      ft.Container(self.bookmarks.control, expand=True,
                                                   padding=ft.Padding.only(left=4, right=4))],
                                     spacing=4, expand=True, key="toc-tab-bookmarks"),
            TAB_HIGHLIGHTS: ft.Container(self.highlights.control, expand=True,
                                         padding=ft.Padding.only(left=4, right=4, top=6), key="toc-tab-highlights"),
        }
        self.tab = TAB_CONTENTS
        self.tab_bar = ft.TabBar(tabs=[ft.Tab(label=TAB_LABELS[name]) for name in DRAWER_TABS], key="toc-tabbar")
        self.tab_body = ft.Container(content=self.tab_bodies[TAB_CONTENTS], expand=True, key="toc-tabbody")
        self.tabs = ft.Tabs(
            length=len(DRAWER_TABS),
            selected_index=0,
            on_change=self._on_tab,
            expand=True,
            content=ft.Column([self.tab_bar, self.tab_body], spacing=0, expand=True),
            key="toc-tabs",
        )
        self.box = ft.Container(
            height=640,
            content=ft.SafeArea(content=ft.Column([self.tabs], spacing=0, expand=True), expand=True),
        )
        self.drawer = ft.NavigationDrawer(controls=[self.box], bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, width=width)

    # ---- tabs --------------------------------------------------------------------------------

    def select_tab(self, name: str) -> None:
        if name not in DRAWER_TABS:
            return
        changed = self.tab != name or self.tab_body.content is not self.tab_bodies[name]
        self.tab = name
        self.tabs.selected_index = DRAWER_TABS.index(name)
        self.tab_body.content = self.tab_bodies[name]
        if changed:
            self._push(self.tabs)

    def _on_tab(self, e: Any = None) -> None:
        index = getattr(e, "data", None)  # the client sends the new index
        if isinstance(index, bool) or not isinstance(index, (int, str)) or not str(index).strip().isdigit():
            index = getattr(getattr(e, "control", None), "selected_index", self.tabs.selected_index)
        try:
            index = int(index or 0)
        except (TypeError, ValueError):
            index = 0
        self.select_tab(DRAWER_TABS[max(0, min(index, len(DRAWER_TABS) - 1))])

    # ---- content -------------------------------------------------------------------------

    def set_rows(self, rows: Sequence[TocRow], current: int, *, native_available: bool, native_on: bool,
                 show_special: bool) -> None:
        self.rows = list(rows)
        self.current = int(current)
        self.native_switch.value = bool(native_on and native_available)
        self.native_switch.disabled = not native_available
        self.native_reason.visible = not native_available
        self.special_switch.value = bool(show_special)
        self.count.value = f"{len(self.rows)} chapters" if len(self.rows) != 1 else "1 chapter"
        self.list_view.controls = [self._row(r) for r in self.rows]
        self._push(self.box)

    def set_bookmarks(self, bookmarks: Sequence[dict], *, here: bool = False, available: bool = True) -> None:
        """The Bookmarks tab: the list, and the button for the page on screen (``here``: it has a bookmark)."""
        self.bookmarks.set_items(bookmarks)
        self.bookmark_button.content = "Remove bookmark" if here else "Bookmark this page"
        self.bookmark_button.icon = ft.Icons.BOOKMARK_REMOVE if here else ft.Icons.BOOKMARK_ADD
        self.bookmark_button.disabled = not available
        self._push(self.bookmark_button)

    def set_highlights(self, highlights: Sequence[dict]) -> None:
        self.highlights.set_items(highlights)

    def set_current(self, chapter: int) -> None:
        """Move the highlight: only the rows of the old and the new chapter change."""
        if chapter == self.current:
            return
        previous, self.current = self.current, int(chapter)
        changed = []
        for index, row in enumerate(self.rows):
            if row.chapter in (previous, self.current) and index < len(self.list_view.controls):
                self.list_view.controls[index] = self._row(row)
                changed.append(self.list_view.controls[index])
        if changed:
            self._push(self.list_view)

    def set_height(self, height: Optional[float]) -> None:
        if height:
            self.box.height = max(320.0, float(height))

    def set_colours(self, bg: str, fg: str, theme: Optional[ft.Theme] = None, *, dark: bool = False) -> None:
        """The drawer in the page's colours (``bg`` the bar colour, ``theme`` the page's palette)."""
        if self.colours == (bg, fg):
            return
        self.colours = (bg, fg)
        self.drawer.bgcolor = bg
        paint_page_colours(self.box, bg, theme, dark=dark)
        self._push(self.box, self.drawer)

    def current_row_index(self) -> int:
        for index, row in enumerate(self.rows):
            if row.chapter == self.current:
                return index
        return -1

    def _row(self, row: TocRow) -> ft.Control:
        status = row.status if row.status in _STATUS_KEYS else ""
        leading = None
        if status:
            color = status_color(status, self.dark)
            leading = ft.Icon(icon_data(tokens.status_style(status).icon), color=color, size=18,
                              tooltip=tokens.status_style(status).label)
        title = f"{row.number}. {row.title}" if row.number is not None and row.title else (row.title or f"{row.number}")
        selected = row.chapter == self.current
        return ft.ListTile(
            title=ft.Text(title, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS,
                          weight=ft.FontWeight.W_600 if selected else None),
            leading=leading,
            selected=selected,
            dense=True,
            min_height=tokens.SIZES["hit_target"],
            on_click=lambda e, r=row: call_handler(self.on_open, r),
            key=f"toc-{row.chapter}-{row.fragment}",
        )

    # ---- events -----------------------------------------------------------------------------

    def _on_native(self, value: bool) -> None:
        call_handler(self.on_native_toc, bool(value))

    def _on_special(self, value: bool) -> None:
        call_handler(self.on_special_files, bool(value))

    @staticmethod
    def _push(*controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass
