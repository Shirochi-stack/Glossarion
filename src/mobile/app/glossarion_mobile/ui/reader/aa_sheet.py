"""AaSheet (UI_SPEC §3.11 "Reader settings", §5.8): the reader's quick settings card.

A compact card like the Lithium reader's settings panel. The Reader hangs it under the top bar at the
top right (most of the width on a phone) and leaves the page undimmed, so every change previews live;
a tap outside it or on the settings icon again closes it. It holds only the essentials, from the top:

* Flow: Paged (Double page only where ``double_allowed``), Scrolled, Scroll all, as icon tiles with
  the current one filled;
* Brightness (only where the Reader can set the screen brightness);
* Theme: as many round circles as fit the card's width (no sideways scrolling, ``circles_in_view``): "Default"
  first (the book's own CSS, nothing forced; the stored value is still ''), then the one in use, the ones picked
  last and the other colour themes / interactive style presets (``model.circle_choices``), a check on the one in
  use; ⋯ at the row's end opens the full-screen Themes page (every theme, custom colour themes, the
  interactive style list). Picking a preset forces it over the book's own CSS (the Reader re-renders the page);
  picking a colour theme clears the preset;
* Text size: a percent (14 pt = 100 %) with − and +;
* "All settings": the Reader's full-screen Settings page (font, spacing, margins, page turns, tap edges, the
  scope switch and the rest).

The card takes the colours of the page in use (``set_colours``, like the Reader's bars). Every change calls
``on_change({name: value}, scope)``; the Reader applies it with ``GLRDR.applyStyle`` (no reload) or re-renders
for layout changes, and saves it for the scope (``model.config_updates`` for All books, Prefs
``reader_book_settings`` for This book) — the same path the Settings page uses, so both always agree.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.reader import model as rm
from glossarion_mobile.ui.reader.sheets import paint_page_colours
from glossarion_mobile.ui.theme import HIT_TARGET

__all__ = ["AaSheet", "DEFAULT_STYLE_LABEL", "FLOW_TILES", "PANEL_WIDTH", "SCOPE_ALL", "SCOPE_BOOK", "SCOPE_LABELS",
           "circles_in_view", "preset_label"]

#: The first theme circle / list row: the book's own style, nothing forced (``style_preset`` '').
DEFAULT_STYLE_LABEL = "Default"


def preset_label(name: str) -> str:
    """How a style preset is called on the card: a user's own preset named like the built-in first circle
    ("Default") is marked as theirs, so the card never shows two "Default"s."""
    text = str(name or "")
    return f"{text} (custom)" if text.strip().casefold() == DEFAULT_STYLE_LABEL.casefold() else text


SCOPE_BOOK = "book"
SCOPE_ALL = "all"
SCOPE_LABELS = {SCOPE_BOOK: "This book", SCOPE_ALL: "All books"}
PANEL_WIDTH = 360  # dp: the card's width on a screen wider than this plus its margins
CIRCLE = 40  # dp: a theme circle
CIRCLE_GAP = 8  # dp: between two circles (the row's spacing)
CARD_PADDING = 16  # dp: the card's left / right padding
ROW_GAP = 10  # dp: Flet's default Row spacing, between the circle row and ⋯
LABEL_HEIGHT = 20  # dp: a LABEL_LARGE line ("Flow", "Theme")
FLOW_HEIGHT = 76  # dp: a Flow tile
COLUMN_GAP = 6  # dp: the card column's spacing
CARD_VERTICAL_PADDING = (12, 8)  # dp: top, bottom
#: layout -> (tile label, icon)
FLOW_TILES = {
    rm.LAYOUT_SINGLE: ("Paged", ft.Icons.AUTO_STORIES),
    rm.LAYOUT_DOUBLE: ("Double page", ft.Icons.VIEW_COLUMN),
    rm.LAYOUT_SCROLL: ("Scrolled", ft.Icons.SWAP_VERT),
    rm.LAYOUT_ALL: ("Scroll all", ft.Icons.VIEW_STREAM),
}


def circles_in_view(card_width: float) -> int:
    """How many theme circles fit the row whole on a card ``card_width`` wide (the row is what the card's padding
    and the ⋯ button leave): the card shows exactly that many, never a scrolling row."""
    row = float(card_width) - 2 * CARD_PADDING - HIT_TARGET.min_width - ROW_GAP
    return max(1, int((row + CIRCLE_GAP) // (CIRCLE + CIRCLE_GAP)))


class AaSheet:
    def __init__(
        self,
        settings: rm.ReaderSettings,
        themes: Sequence[Mapping[str, Any]],
        *,
        scope: str = SCOPE_ALL,
        double_allowed: bool = False,
        on_change: Optional[Callable[[dict, str], Any]] = None,
        width: Optional[float] = None,
        max_height: Optional[float] = None,
        presets: Sequence[Mapping[str, Any]] = (),
        book_colours: Optional[tuple] = None,
        has_book_style: bool = False,
        brightness: Optional[float] = None,
        on_brightness: Optional[Callable[[float], Any]] = None,
        card_width: Optional[float] = None,
        recent: Sequence[str] = (),
        on_themes: Optional[Callable[[], Any]] = None,
        on_all_settings: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.settings = settings
        self.themes = [dict(t) for t in themes] or [{"name": "Dark", "bg": "#1e1e1e", "fg": "#d4d4d4"}]
        self.scope = scope if scope in SCOPE_LABELS else SCOPE_ALL
        self.double_allowed = double_allowed
        self.presets = [dict(p) for p in presets or ()]  # interactive style presets: {"name", "bg", "fg"}
        self.has_book_style = bool(has_book_style)
        self.book_colours = book_colours  # (page, text) of the book's own style, for the "Default" circle
        self.recent = [str(t) for t in recent or ()]
        self.on_change = on_change
        self.on_brightness = on_brightness
        self.on_themes = on_themes
        self.on_all_settings = on_all_settings
        self.max_height = float(max_height or 560)
        self.card_width = float(card_width or width or PANEL_WIDTH)  # the card's real width (the circle row's room)
        self.colours: tuple = (None, None)  # (card colour, text colour) from ``set_colours``
        self.changes: list[dict] = []  # every change emitted (tests, diagnostics)
        self.choices: list[dict] = []  # the circles on the row (``model.circle_choices``)

        self.flow_row = ft.Row(self._flow_tiles(), spacing=8, key="aa-flow")
        self.brightness_row: Optional[ft.Control] = None
        if on_brightness is not None:
            self.brightness_slider = ft.Slider(min=0.05, max=1.0, value=max(0.05, min(1.0, brightness or 0.5)),
                                               expand=True, on_change=self._on_brightness, key="aa-brightness")
            self.brightness_row = ft.Row([ft.Icon(ft.Icons.BRIGHTNESS_LOW, size=20), self.brightness_slider,
                                          ft.Icon(ft.Icons.BRIGHTNESS_HIGH, size=20)],
                                         vertical_alignment=ft.CrossAxisAlignment.CENTER, key="aa-brightness-row")
        self.theme_more = ft.IconButton(icon=ft.Icons.MORE_HORIZ, tooltip="Themes", size_constraints=HIT_TARGET,
                                        on_click=lambda e: call_handler(self.on_themes), key="aa-theme-more")
        # a fixed number of circles that fit: the row never scrolls (owner: no sideways scrolling for themes)
        self.swatch_row = ft.Row(self._circles(), spacing=CIRCLE_GAP, expand=True, key="aa-swatches")
        self.size_pill = ft.Text(f"{rm.percent_for_size(settings.font_size)}%",
                                 theme_style=ft.TextThemeStyle.TITLE_MEDIUM, key="aa-size-pill")
        self.smaller = ft.IconButton(icon=ft.Icons.REMOVE, tooltip="Smaller text", size_constraints=HIT_TARGET,
                                     on_click=lambda e: self._set_size(self.settings.font_size - 1), key="aa-smaller")
        self.larger = ft.IconButton(icon=ft.Icons.ADD, tooltip="Larger text", size_constraints=HIT_TARGET,
                                    on_click=lambda e: self._set_size(self.settings.font_size + 1), key="aa-larger")
        self.all_settings = ft.ListTile(
            title=ft.Text("All settings", theme_style=ft.TextThemeStyle.LABEL_LARGE),
            leading=ft.Icon(ft.Icons.TUNE, size=20),
            trailing=ft.Icon(ft.Icons.CHEVRON_RIGHT, size=20),
            dense=True,
            min_height=HIT_TARGET.min_height,
            content_padding=ft.Padding.symmetric(horizontal=4),
            on_click=lambda e: call_handler(self.on_all_settings),
            visible=on_all_settings is not None,
            key="aa-all-settings",
        )

        label = ft.TextThemeStyle.LABEL_LARGE
        rows: list[ft.Control] = [
            ft.Text("Flow", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT),
            self.flow_row,
        ]
        if self.brightness_row is not None:
            rows += [ft.Text("Brightness", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT), self.brightness_row]
        rows += [
            ft.Text("Theme", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT),
            ft.Row([self.swatch_row, self.theme_more], vertical_alignment=ft.CrossAxisAlignment.CENTER,
                   spacing=ROW_GAP),
            ft.Row([ft.Text("Text size", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT, expand=True),
                    self.smaller, ft.Container(self.size_pill, width=64, alignment=ft.Alignment.CENTER),
                    self.larger],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=0),
            self.all_settings,
        ]
        self.column = ft.Column(rows, spacing=COLUMN_GAP, tight=True, scroll=ft.ScrollMode.AUTO, key="aa-column")
        self.container = ft.Container(
            content=self.column,
            width=width,
            padding=ft.Padding.only(left=CARD_PADDING, right=CARD_PADDING, top=CARD_VERTICAL_PADDING[0],
                                    bottom=CARD_VERTICAL_PADDING[1]),
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
            border_radius=20,
            shadow=ft.BoxShadow(blur_radius=16, color=ft.Colors.with_opacity(0.3, ft.Colors.BLACK),
                                offset=ft.Offset(0, 4)),
            key="aa-panel",
        )
        if self.estimated_height() > self.max_height:
            # more than the room under the top bar (a landscape phone with the brightness row): the card stops
            # there and its column scrolls, instead of running off the screen
            self.container.height = self.max_height

    def estimated_height(self) -> float:
        """The card's natural height: labels, the Flow tiles, the 48 dp rows, the gaps and the padding."""
        rows = self.column.controls
        labels = sum(1 for c in rows if isinstance(c, ft.Text))
        flows = sum(1 for c in rows if c is self.flow_row)
        others = sum(1 for c in rows if not isinstance(c, ft.Text) and c is not self.flow_row
                     and getattr(c, "visible", True) is not False)
        shown = labels + flows + others
        return (labels * LABEL_HEIGHT + flows * FLOW_HEIGHT + others * HIT_TARGET.min_height
                + max(0, shown - 1) * COLUMN_GAP + sum(CARD_VERTICAL_PADDING))

    # ---- sections ------------------------------------------------------------------------

    def _flow_tiles(self) -> list:
        layouts = [rm.LAYOUT_SINGLE, rm.LAYOUT_SCROLL, rm.LAYOUT_ALL]
        if self.double_allowed:
            layouts.insert(1, rm.LAYOUT_DOUBLE)
        current = self.settings.layout if self.settings.layout in layouts else rm.LAYOUT_SINGLE
        tiles = []
        for layout in layouts:
            label, icon = FLOW_TILES[layout]
            selected = layout == current
            fg = ft.Colors.ON_PRIMARY_CONTAINER if selected else ft.Colors.ON_SURFACE_VARIANT
            tiles.append(ft.Container(
                expand=True,
                height=76,
                border_radius=16,
                bgcolor=ft.Colors.PRIMARY_CONTAINER if selected else ft.Colors.SURFACE_CONTAINER_HIGHEST,
                ink=True,
                on_click=lambda e, k=layout: self._emit({"layout": k}),
                content=ft.Column([ft.Icon(icon, size=28, color=fg),
                                   ft.Text(label, size=12, color=fg, text_align=ft.TextAlign.CENTER, max_lines=1,
                                           overflow=ft.TextOverflow.ELLIPSIS)],
                                  spacing=4, alignment=ft.MainAxisAlignment.CENTER,
                                  horizontal_alignment=ft.CrossAxisAlignment.CENTER),
                key=f"aa-flow-{layout}",
            ))
        return tiles

    @property
    def active_preset(self) -> str:
        """The forced preset in use ('' = Default: the book's own CSS, or the plain reader colours without one; a
        name the presets do not have, such as an old build's "Book", is Default too)."""
        name = self.settings.style_preset
        return name if any(p["name"] == name for p in self.presets) else ""

    def _plain_colours(self) -> tuple:
        theme = self.themes[self.settings.theme] if 0 <= self.settings.theme < len(self.themes) else self.themes[0]
        return str(theme.get("bg") or "#1e1e1e"), str(theme.get("fg") or "#ffffff")

    def _book_circle_colours(self) -> Optional[tuple]:
        """The Default circle: the book's own style colours; ``None`` lets ``circle_choices`` use the plain reader
        colours (the first colour theme, which Default activates, when the book has no style of its own)."""
        return self.book_colours if self.has_book_style else None

    def _circle(self, bg: str, fg: str, *, selected: bool, tooltip: str, icon: Any, on_click: Callable,
                key: str) -> ft.Control:
        return ft.Container(
            width=CIRCLE,
            height=CIRCLE,
            border_radius=CIRCLE / 2,
            bgcolor=bg,
            border=ft.Border.all(3 if selected else 1, ft.Colors.PRIMARY if selected else ft.Colors.OUTLINE),
            alignment=ft.Alignment.CENTER,
            ink=True,
            tooltip=tooltip,
            on_click=on_click,
            content=ft.Icon(ft.Icons.CHECK, size=20, color=fg) if selected else (
                ft.Icon(icon, size=18, color=fg) if icon is not None else None),
            key=key,
        )

    def _circles(self) -> list:
        """Default, then as many other themes as fit (``model.circle_choices``)."""
        # while the card is open the circles on the row keep their places (a tapped circle never jumps)
        pinned = [c.get("token") for c in self.choices if c.get("token")]
        self.choices = rm.circle_choices(self.presets, self.themes, self.settings, recent=self.recent,
                                         count=circles_in_view(self.card_width), has_book_style=self.has_book_style,
                                         default_colours=self._book_circle_colours(), pinned=pinned)
        circles = []
        for choice in self.choices:
            kind, index = choice["kind"], choice["index"]
            if kind == "default":
                circles.append(self._circle(choice["bg"], choice["fg"], selected=choice["selected"],
                                            tooltip=DEFAULT_STYLE_LABEL, icon=ft.Icons.MENU_BOOK,
                                            on_click=lambda e: self._pick_default(), key="aa-theme-book"))
            elif kind == "preset":
                circles.append(self._circle(
                    choice["bg"], choice["fg"], selected=choice["selected"], tooltip=preset_label(choice["name"]),
                    icon=None, on_click=lambda e, name=choice["name"]: self._pick_preset(name),
                    key=f"aa-preset-{index}"))
            else:
                circles.append(self._circle(
                    choice["bg"], choice["fg"], selected=choice["selected"], tooltip=choice["name"],
                    icon=ft.Icons.TEXT_FIELDS, on_click=lambda e, i=index: self._pick_theme(i),
                    key=f"aa-theme-{index}"))
        return circles

    def selected_index(self) -> int:
        """The circle with the check (0 = Default)."""
        return next((i for i, c in enumerate(self.swatch_row.controls)
                     if isinstance(c.content, ft.Icon) and c.content.icon == ft.Icons.CHECK), 0)

    def set_colours(self, bg: str, fg: str, theme: Optional[ft.Theme] = None, *, dark: bool = False) -> None:
        """The card in the colours of the page in use (the Reader's bar colour); ``theme`` is the page's palette as a
        nested theme for everything on the card (labels, tiles, sliders)."""
        if self.colours == (bg, fg):
            return
        self.colours = (bg, fg)
        paint_page_colours(self.container, bg, theme, dark=dark)
        self._push(self.container)

    # ---- events --------------------------------------------------------------------------------

    def _on_brightness(self, e: Any) -> None:
        call_handler(self.on_brightness, float(e.control.value))

    def _pill(self, size: int) -> None:
        self.size_pill.value = f"{rm.percent_for_size(size)}%"
        self._push(self.size_pill)

    def _set_size(self, value: Any) -> None:
        size = rm.clamp_font_size(value)
        self._pill(size)
        self._emit({"font_size": size})

    def _pick_theme(self, index: int) -> None:
        self._emit(rm.theme_change(index))

    def _pick_preset(self, name: str) -> None:
        self._emit(rm.style_change(name))

    def _pick_default(self) -> None:
        self._emit(rm.default_change(self.has_book_style))

    def _emit(self, changes: dict) -> None:
        if not changes:
            return
        self.changes.append(dict(changes))
        call_handler(self.on_change, dict(changes), self.scope)

    # ---- external updates (pinch, the Settings / Themes pages, the card's own changes) ------------

    def apply_settings(self, settings: rm.ReaderSettings, *, themes: Optional[Sequence[Mapping[str, Any]]] = None,
                       recent: Optional[Sequence[str]] = None, scope: Optional[str] = None) -> None:
        self.settings = settings
        if themes is not None:
            self.themes = [dict(t) for t in themes] or self.themes
        if recent is not None:
            self.recent = [str(t) for t in recent]
        if scope in SCOPE_LABELS:
            self.scope = scope
        self._pill(settings.font_size)
        self.flow_row.controls = self._flow_tiles()
        self.swatch_row.controls = self._circles()
        self._push(self.flow_row, self.swatch_row)

    @staticmethod
    def _push(*controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass
