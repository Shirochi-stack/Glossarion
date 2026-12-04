"""Reader lists and small sheets: the Bookmarks and Highlights lists, the highlight editor, the glossary stub.

* ``BookmarkList`` lists Prefs ``reader_bookmarks`` for the book: tap jumps, the trailing icon removes. The
  chapters drawer's Bookmarks tab and ``BookmarksSheet`` (⋯ › Bookmarks) both show this one list.
* ``BookmarksSheet``: the list in a bottom sheet with "Bookmark this page" / "Remove bookmark".
* ``HighlightList`` lists Prefs ``reader_highlights`` (the Highlights tab): the colour, the highlighted text, the
  chapter and the note; tap jumps to it, the trailing icons edit the note / colour and remove it.
* ``HighlightEditSheet`` is what a tap on a highlight (in the page or ✎ in the list) and the selection's "Note"
  open: the colours, the note, Delete and Save.
* ``GlossaryEntryStub`` is what the selection's "Add to glossary" opens until
  the glossary editor ships (U6): the selected raw term prefilled, a
  translation field, Copy, and a disabled Save with its reason (nothing hidden).

The Reader's sheets take the page's colours (``bg`` the bar colour, ``theme`` the page palette, as the bars, the
settings card and the drawer do: :func:`paint_page_colours`).

A page image is not a sheet: it opens full screen in the app's ``MediaViewer``
(``ReaderScreen.view_image``).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.components.reason_chip import ReasonChip
from glossarion_mobile.ui.reader.annotations import DEFAULT_COLOUR, HIGHLIGHT_COLOURS, highlight_snippet
from glossarion_mobile.ui.theme import HIT_TARGET

__all__ = ["BookmarkList", "BookmarksSheet", "GlossaryEntryStub", "HighlightEditSheet", "HighlightList", "colour_dot",
           "paint_page_colours"]

DOT = 28  # dp: a highlight colour dot
DOT_TAP = 40  # dp: the tap area around a clickable dot


def paint_page_colours(container: Any, bg: Optional[str], theme: Optional[ft.Theme] = None, *,
                       dark: bool = False) -> None:
    """Paint ``container`` in the page's colours: ``bg`` behind it and ``theme`` (the page palette) as a nested theme
    for everything on it (texts, tiles, buttons, fields). Shared by the drawer, the settings card and the sheets."""
    container.bgcolor = bg
    container.theme = theme
    container.dark_theme = theme
    container.theme_mode = (ft.ThemeMode.DARK if dark else ft.ThemeMode.LIGHT) if theme is not None else None


def colour_dot(name: str, *, size: float = DOT, selected: bool = False, on_click: Optional[Callable] = None,
               key: Optional[str] = None) -> ft.Container:
    """A round highlight colour swatch (a check on the selected one); clickable when ``on_click`` is given, then
    inside a :data:`DOT_TAP` tap area (the swatch stays ``size``). Its border follows the theme around it (the page
    palette in the Reader's sheets and bars)."""
    colour = HIGHLIGHT_COLOURS.get(name, HIGHLIGHT_COLOURS[DEFAULT_COLOUR])
    dot = ft.Container(
        width=size,
        height=size,
        border_radius=size / 2,
        bgcolor=colour,
        border=ft.Border.all(2 if selected else 1, ft.Colors.ON_SURFACE if selected else ft.Colors.OUTLINE),
        alignment=ft.Alignment.CENTER,
        content=ft.Icon(ft.Icons.CHECK, size=size * 0.6, color="#000000") if selected else None,
        tooltip=None if on_click is not None else f"Highlight {name}",
        key=None if on_click is not None else key,
    )
    if on_click is None:
        return dot
    tap = max(size, DOT_TAP)
    return ft.Container(
        width=tap,
        height=tap,
        border_radius=tap / 2,
        alignment=ft.Alignment.CENTER,
        content=dot,
        tooltip=f"Highlight {name}",
        ink=True,
        on_click=on_click,
        key=key,
    )


def _push(*controls: Any) -> None:
    for control in controls:
        try:
            control.update()
        except Exception:
            pass


class _Sheet:
    sheet: Any

    def show(self, page: Any) -> None:
        self._page = page
        page.show_dialog(self.sheet)

    def close(self) -> None:
        page = getattr(self, "_page", None)
        close_dialog(page, self.sheet)


class BookmarkList:
    """The book's bookmarks as a list (``control``): tap opens one, the trailing icon removes it."""

    def __init__(
        self,
        bookmarks: Sequence[dict] = (),
        *,
        label_for: Callable[[dict], str],
        on_open: Callable[[dict], Any],
        on_remove: Callable[[int], Any],
    ) -> None:
        self.on_open = on_open
        self.on_remove = on_remove
        self.label_for = label_for
        self.items: list[dict] = []
        self.list_view = ft.ListView(controls=[], spacing=0, expand=True, key="bookmarks-list")
        self.empty = ft.Text("No bookmarks yet.", theme_style=ft.TextThemeStyle.BODY_SMALL,
                             color=ft.Colors.ON_SURFACE_VARIANT, key="bookmarks-empty")
        self.control = ft.Column([self.empty, self.list_view], spacing=4, expand=True)
        self.set_items(bookmarks)

    def set_items(self, bookmarks: Sequence[dict]) -> None:
        self.items = [dict(b) for b in bookmarks]
        self.empty.visible = not self.items
        self.list_view.controls = [
            ft.ListTile(
                leading=ft.Icon(ft.Icons.BOOKMARK),
                title=ft.Text(self.label_for(mark), max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
                subtitle=ft.Text(time.strftime("%Y-%m-%d %H:%M", time.localtime(float(mark.get("created") or 0))),
                                 theme_style=ft.TextThemeStyle.BODY_SMALL),
                trailing=ft.IconButton(icon=ft.Icons.DELETE_OUTLINE, tooltip="Remove bookmark",
                                       size_constraints=HIT_TARGET,
                                       on_click=lambda e, i=index: call_handler(self.on_remove, i)),
                on_click=lambda e, m=mark: call_handler(self.on_open, m),
                min_height=tokens.SIZES["row_two_line"],
                dense=True,
                key=f"bookmark-{index}",
            )
            for index, mark in enumerate(self.items)
        ]
        _push(self.list_view, self.empty)


class BookmarksSheet(_Sheet):
    """⋯ › Bookmarks: the shared ``BookmarkList`` in a sheet, with the button for the page on screen."""

    def __init__(
        self,
        bookmarks: Sequence[dict],
        *,
        label_for: Callable[[dict], str],
        on_open: Callable[[dict], Any],
        on_remove: Callable[[int], Any],
        on_toggle: Callable[[], Any],
        here: bool = False,
        bg: Optional[str] = None,
        theme: Optional[ft.Theme] = None,
        dark: bool = False,
    ) -> None:
        self.on_open = on_open
        self.list = BookmarkList(bookmarks, label_for=label_for, on_open=self._open, on_remove=on_remove)
        self.button = ft.FilledTonalButton(content="", on_click=lambda e: call_handler(on_toggle), key="bookmark-add")
        self.set_here(here)
        body = ft.Container(
            padding=ft.Padding.only(left=16, right=16, bottom=8),
            content=ft.Column(
                [ft.Row([ft.Text("Bookmarks", theme_style=ft.TextThemeStyle.TITLE_MEDIUM, expand=True), self.button]),
                 self.list.control],
                spacing=8,
                expand=True,
            ),
        )
        box = ft.Container(content=body, height=420)
        if bg:
            paint_page_colours(box, bg, theme, dark=dark)
        self.sheet = ft.BottomSheet(content=box, show_drag_handle=True, bgcolor=bg or ft.Colors.SURFACE_CONTAINER_HIGH)

    def set_here(self, here: bool) -> None:
        self.button.content = "Remove bookmark" if here else "Bookmark this page"
        self.button.icon = ft.Icons.BOOKMARK_REMOVE if here else ft.Icons.BOOKMARK_ADD
        _push(self.button)

    def set_items(self, bookmarks: Sequence[dict], *, here: Optional[bool] = None) -> None:
        self.list.set_items(bookmarks)
        if here is not None:
            self.set_here(here)

    def _open(self, mark: dict) -> None:
        self.close()
        call_handler(self.on_open, mark)


class HighlightList:
    """The book's highlights (``control``): colour, text, chapter and note; tap opens one, ✎ edits, 🗑 removes."""

    def __init__(
        self,
        highlights: Sequence[dict] = (),
        *,
        chapter_for: Callable[[dict], str],
        on_open: Callable[[dict], Any],
        on_edit: Callable[[dict], Any],
        on_remove: Callable[[dict], Any],
    ) -> None:
        self.chapter_for = chapter_for
        self.on_open = on_open
        self.on_edit = on_edit
        self.on_remove = on_remove
        self.items: list[dict] = []
        self.list_view = ft.ListView(controls=[], spacing=0, expand=True, key="highlights-list")
        self.empty = ft.Text("No highlights yet. Select text in the page and pick a colour.",
                             theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                             key="highlights-empty")
        self.control = ft.Column([self.empty, self.list_view], spacing=4, expand=True)
        self.set_items(highlights)

    def _row(self, entry: dict) -> ft.Control:
        lines: list = [ft.Text(self.chapter_for(entry), theme_style=ft.TextThemeStyle.BODY_SMALL,
                               color=ft.Colors.ON_SURFACE_VARIANT, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)]
        if entry.get("note"):
            lines.insert(0, ft.Text(f"✎ {entry['note']}", theme_style=ft.TextThemeStyle.BODY_SMALL, max_lines=2,
                                    overflow=ft.TextOverflow.ELLIPSIS, italic=True))
        hid = str(entry.get("id") or "")
        return ft.ListTile(
            leading=colour_dot(str(entry.get("colour") or DEFAULT_COLOUR), size=18),
            title=ft.Text(highlight_snippet(entry), max_lines=3, overflow=ft.TextOverflow.ELLIPSIS),
            subtitle=ft.Column(lines, spacing=0, tight=True),
            trailing=ft.Row([
                ft.IconButton(icon=ft.Icons.EDIT_NOTE, tooltip="Note and colour", size_constraints=HIT_TARGET,
                              on_click=lambda e, h=entry: call_handler(self.on_edit, h), key=f"highlight-edit-{hid}"),
                ft.IconButton(icon=ft.Icons.DELETE_OUTLINE, tooltip="Remove highlight", size_constraints=HIT_TARGET,
                              on_click=lambda e, h=entry: call_handler(self.on_remove, h),
                              key=f"highlight-remove-{hid}"),
            ], spacing=0, tight=True),
            on_click=lambda e, h=entry: call_handler(self.on_open, h),
            dense=True,
            min_height=tokens.SIZES["row_two_line"],
            key=f"highlight-{hid}",
        )

    def set_items(self, highlights: Sequence[dict]) -> None:
        self.items = [dict(h) for h in highlights]
        self.empty.visible = not self.items
        self.list_view.controls = [self._row(entry) for entry in self.items]
        _push(self.list_view, self.empty)


class HighlightEditSheet(_Sheet):
    """One highlight: its colour (the dots), its note, Delete and Save."""

    def __init__(
        self,
        entry: Mapping[str, Any],
        *,
        on_save: Callable[[str, str], Any],  # (colour, note)
        on_delete: Callable[[], Any],
        focus_note: bool = False,
        bg: Optional[str] = None,
        theme: Optional[ft.Theme] = None,
        dark: bool = False,
    ) -> None:
        self.entry = dict(entry)
        self.on_save = on_save
        self.on_delete = on_delete
        self.colour = str(self.entry.get("colour") or DEFAULT_COLOUR)
        self.dots = ft.Row(self._dots(), spacing=10, key="hl-edit-colours")
        self.note = ft.TextField(label="Note", value=str(self.entry.get("note") or ""), multiline=True, min_lines=1,
                                 max_lines=5, dense=True, autofocus=focus_note, key="hl-edit-note")
        body = ft.Container(
            padding=ft.Padding.only(left=16, right=16, bottom=16),
            content=ft.Column(
                [
                    ft.Text(highlight_snippet(self.entry, 240), theme_style=ft.TextThemeStyle.BODY_MEDIUM,
                            italic=True, max_lines=4, overflow=ft.TextOverflow.ELLIPSIS),
                    self.dots,
                    self.note,
                    ft.Row([ft.TextButton(content="Delete", icon=ft.Icons.DELETE_OUTLINE, on_click=self._delete,
                                          key="hl-edit-delete"),
                            ft.Container(expand=True),
                            ft.FilledButton(content="Save", on_click=self._save, key="hl-edit-save")]),
                ],
                spacing=12,
                tight=True,
            ),
        )
        if bg:
            paint_page_colours(body, bg, theme, dark=dark)
        self.sheet = ft.BottomSheet(content=body, show_drag_handle=True, scrollable=True,
                                    bgcolor=bg or ft.Colors.SURFACE_CONTAINER_HIGH)

    def _dots(self) -> list:
        return [colour_dot(name, selected=name == self.colour, on_click=lambda e, n=name: self.pick(n),
                           key=f"hl-edit-colour-{name}") for name in HIGHLIGHT_COLOURS]

    def pick(self, colour: str) -> None:
        if colour in HIGHLIGHT_COLOURS:
            self.colour = colour
            self.dots.controls = self._dots()
            _push(self.dots)

    def _save(self, e: Any = None) -> None:
        self.close()
        call_handler(self.on_save, self.colour, str(self.note.value or "").strip())

    def _delete(self, e: Any = None) -> None:
        self.close()
        call_handler(self.on_delete)


class GlossaryEntryStub(_Sheet):
    """Fallback when the Glossary Manager (GlossaryFeature) is not installed in this session."""

    REASON = "Glossary Manager unavailable"
    DETAIL = ("Adding terms from the Reader opens the Glossary Manager's entry editor, which is not available in "
              "this session. Copy the term for now.")

    def __init__(self, term: str, *, on_copy: Callable[[str], Any], book_title: str = "") -> None:
        self.term = ft.TextField(label="Raw term", value=term, dense=True, key="gloss-raw")
        self.translation = ft.TextField(label="Translation", dense=True, autofocus=True, key="gloss-translation")
        self.save_button = ft.FilledButton(content="Save", disabled=True, key="gloss-save")
        body = ft.Container(
            padding=ft.Padding.only(left=16, right=16, bottom=16),
            content=ft.Column(
                [
                    ft.Text("Add to glossary", theme_style=ft.TextThemeStyle.TITLE_MEDIUM),
                    ft.Text(book_title, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                            visible=bool(book_title)),
                    self.term,
                    self.translation,
                    ft.Row([ReasonChip(reason=self.REASON, detail=self.DETAIL),
                            ft.TextButton(content="Copy term", icon=ft.Icons.CONTENT_COPY,
                                          on_click=lambda e: call_handler(on_copy, self.term.value or "")),
                            self.save_button],
                           alignment=ft.MainAxisAlignment.END, wrap=True),
                ],
                spacing=10,
                tight=True,
            ),
        )
        self.sheet = ft.BottomSheet(content=body, show_drag_handle=True, scrollable=True,
                                    bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH)
