"""Full-screen pages over the Reader: the frame and the row helpers they share (Lithium layout).

The Reader's Settings, Themes and Search pages (``settings_page``, ``themes_page``, ``search_page``) are layers on
the Reader's own Stack (``ReaderScreen.push_page``): the page underneath keeps its place, and Back (the arrow, ✕,
or the system back) closes the top one. Each takes the page's colours like the bars and the settings card
(``set_colours`` → ``sheets.paint_page_colours``).

* ``ReaderPage``: a top bar (back arrow or ✕, a title or any control, trailing actions) over a body.
* ``section_header``: a section title in the accent colour ("Navigation", "Advanced"...).
* ``switch_tile``: a plain row with a trailing switch (a tap on the row flips it).
* ``choice_tile``: a row with the value as its subtitle; a tap opens a compact anchored menu of the choices with a
  check on the current one.
* ``slider_tile``: a row with its value in the title and a slider under it.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.reader.sheets import paint_page_colours
from glossarion_mobile.ui.theme import HIT_TARGET, toggle

__all__ = ["BAR_HEIGHT", "ReaderPage", "choice_tile", "section_header", "slider_tile", "switch_tile"]

BAR_HEIGHT = 56  # dp: a page's top bar
ROW_PADDING = ft.Padding.symmetric(horizontal=16)


class ReaderPage:
    """A full-screen page: ``bar`` (leading button, ``title`` or ``title_control``, ``actions``) over ``body``."""

    def __init__(self, title: str = "", *, body: Optional[ft.Control] = None, on_close: Optional[Callable] = None,
                 close_icon: Any = ft.Icons.ARROW_BACK, close_tooltip: str = "Back", actions: Sequence[ft.Control] = (),
                 title_control: Optional[ft.Control] = None, key: str = "reader-page") -> None:
        self.on_close = on_close
        self.key = key
        self.closed = False
        self.back_button = ft.IconButton(icon=close_icon, tooltip=close_tooltip, size_constraints=HIT_TARGET,
                                         on_click=lambda e: self.close(), key=f"{key}-back")
        self.title_text = ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_LARGE, max_lines=1,
                                  overflow=ft.TextOverflow.ELLIPSIS)
        head = title_control if title_control is not None else self.title_text
        self.bar = ft.Container(
            content=ft.Row([self.back_button, ft.Container(content=head, expand=True), *actions], spacing=4,
                           vertical_alignment=ft.CrossAxisAlignment.CENTER),
            height=BAR_HEIGHT,
            padding=ft.Padding.only(left=4, right=4),
            key=f"{key}-bar",
        )
        self.body_slot = ft.Container(content=body, expand=True, key=f"{key}-body")
        self.control = ft.Container(
            content=ft.SafeArea(content=ft.Column([self.bar, self.body_slot], spacing=0, expand=True), expand=True),
            expand=True,
            key=key,
        )
        self.colours: tuple = (None, None)

    def set_body(self, body: ft.Control) -> None:
        self.body_slot.content = body
        self.push(self.body_slot)

    def set_colours(self, bg: str, theme: Optional[ft.Theme] = None, *, dark: bool = False) -> None:
        """The page in the page's colours (``bg``) with the page palette for what it holds."""
        if self.colours == (bg, id(theme)):
            return
        self.colours = (bg, id(theme))
        paint_page_colours(self.control, bg, theme, dark=dark)
        self.push(self.control)

    def close(self) -> None:
        """The back arrow / ✕: the Reader takes the page off (``on_close(page)``)."""
        call_handler(self.on_close, self)

    def did_close(self) -> None:
        """Called by the Reader once the page is off the screen (stop timers, listeners)."""
        self.closed = True

    @staticmethod
    def push(*controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass


def section_header(text: str, *, key: Optional[str] = None) -> ft.Control:
    """A section title in the accent colour (Lithium: "Navigation", "Accessibility", "Advanced")."""
    return ft.Container(
        content=ft.Text(text, theme_style=ft.TextThemeStyle.TITLE_SMALL, color=ft.Colors.PRIMARY,
                        weight=ft.FontWeight.W_600),
        padding=ft.Padding.only(left=16, right=16, top=16, bottom=4),
        key=key,
    )


def switch_tile(title: str, value: bool, on_change: Callable[[bool], Any], *, key: str,
                subtitle: Optional[str] = None, disabled: bool = False) -> tuple:
    """``(row, switch)``: a plain row with a trailing switch; a tap on the row flips it (``on_change(bool)``)."""
    switch = toggle(value=bool(value), disabled=disabled, key=key,
                    on_change=lambda e: call_handler(on_change, bool(e.control.value)))

    def flip(e: Any = None) -> None:
        if switch.disabled:
            return
        switch.value = not bool(switch.value)
        ReaderPage.push(switch)
        call_handler(on_change, bool(switch.value))

    row = ft.ListTile(
        title=ft.Text(title),
        subtitle=ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL,
                         color=ft.Colors.ON_SURFACE_VARIANT) if subtitle else None,
        trailing=switch,
        on_click=flip,
        content_padding=ROW_PADDING,
        min_height=HIT_TARGET.min_height,
        key=f"{key}-row",
    )
    row.data = switch
    return row, switch


def choice_tile(title: str, options: Sequence[tuple], current: Any, on_pick: Callable[[Any], Any], *,
                key: str, icon: Any = None) -> ft.PopupMenuButton:
    """A row whose subtitle is the current value; a tap opens a compact menu anchored at the row with the choices
    (``options``: ``(value, label)``) and a check on the current one. ``refresh_choice`` updates it."""
    subtitle = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
    row = ft.ListTile(title=ft.Text(title), subtitle=subtitle, content_padding=ROW_PADDING,
                      leading=ft.Icon(icon) if icon is not None else None, min_height=HIT_TARGET.min_height)
    button = ft.PopupMenuButton(content=row, items=[], menu_position=ft.PopupMenuPosition.UNDER, padding=0,
                                tooltip=title, key=key)
    button.data = {"options": [tuple(o) for o in options], "on_pick": on_pick, "subtitle": subtitle, "key": key}
    refresh_choice(button, current)
    return button


def refresh_choice(button: ft.PopupMenuButton, current: Any, options: Optional[Sequence[tuple]] = None) -> None:
    """``choice_tile``'s subtitle and checks for ``current`` (``options`` replaces the list)."""
    data = button.data
    if options is not None:
        data["options"] = [tuple(o) for o in options]
    labels = dict(data["options"])
    data["subtitle"].value = str(labels.get(current, current if current is not None else ""))
    button.items = [ft.PopupMenuItem(content=label, checked=value == current, height=40,
                                     on_click=lambda e, v=value: call_handler(data["on_pick"], v),
                                     key=f"{data['key']}-{value}")
                    for value, label in data["options"]]
    ReaderPage.push(button)


def slider_tile(title: Callable[[float], str], value: float, *, minimum: float, maximum: float, divisions: int,
                on_change_end: Callable[[float], Any], key: str) -> tuple:
    """``(row, label, slider)``: the value in the title (``title(value)``, updated while dragging) and a slider
    under it; ``on_change_end(value)`` when the drag ends."""
    # a bare Text takes the app's DefaultTextStyle, not the page palette (dark red on a dark page): a theme style
    label = ft.Text(title(value), theme_style=ft.TextThemeStyle.BODY_LARGE)
    slider = ft.Slider(min=minimum, max=maximum, divisions=divisions, value=value, key=key,
                       on_change=lambda e: _relabel(label, title, e.control.value),
                       on_change_end=lambda e: call_handler(on_change_end, e.control.value))
    row = ft.Container(content=ft.Column([label, slider], spacing=0, tight=True),
                       padding=ft.Padding.only(left=16, right=8, top=8), key=f"{key}-row")
    return row, label, slider


def _relabel(label: ft.Text, title: Callable[[float], str], value: Any) -> None:
    try:
        label.value = title(float(value))
    except (TypeError, ValueError):
        return
    ReaderPage.push(label)


async def settle(seconds: float = 0.05) -> None:
    """Give the client a frame (focus after a page is mounted)."""
    await asyncio.sleep(seconds)
