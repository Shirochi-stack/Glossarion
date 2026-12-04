"""AaSheet (UI_SPEC §3.11 "Reader settings", §5.8): reader layout, theme and typography.

A compact card like the Lithium reader's settings panel. The Reader hangs it under the top bar at the
top right (most of the width on a phone) and leaves the page undimmed, so every change previews live;
a tap outside it or on the settings icon again closes it. From the top:

* Flow: Paged (Double page only where ``double_allowed``), Scrolled, Scroll all, as icon tiles with
  the current one filled;
* Brightness (only where the Reader can set the screen brightness);
* Theme: round circles led by "Default" (the book's own CSS, nothing forced; the stored value is still '')
  and one per interactive style preset (``interactive_css_presets``, filled with the preset's page colour), a
  check on the one in use; the row swipes sideways with no scrollbar drawn (``ScrollMode.HIDDEN``);
  ⋯ opens the named list (Default, the presets, the plain reader colours), Follow app theme and the scope
  switch **This book · All books**. Picking a preset forces it over the book's own CSS (the Reader
  re-renders the page); picking a plain colour theme clears the preset. When the card opens, the row scrolls only
  when the circle in use would be off its first screen (``reveal_offset``), so Default stays in view otherwise;
* Text size: a percent (14 pt = 100 %) with − and +;
* a chevron expands the rest: font family, line spacing, page margins, page turn animation, tap edges
  to turn pages, keep screen on, show progress %, and the theme extras.

The card takes the colours of the page in use (``set_colours``, like the Reader's bars). Every change calls
``on_change({name: value})``; the Reader applies it with ``GLRDR.applyStyle`` (no
reload) or re-renders for layout and family changes, and saves it for the chosen scope
(``model.config_updates`` for All books, Prefs ``reader_book_settings`` for This book).
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Mapping, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.reader import model as rm
from glossarion_mobile.ui.reader.sheets import paint_page_colours
from glossarion_mobile.ui.theme import HIT_TARGET, toggle

__all__ = ["AaSheet", "DEFAULT_STYLE_LABEL", "FLOW_TILES", "PANEL_WIDTH", "SCOPE_ALL", "SCOPE_BOOK",
           "circles_in_view", "reveal_offset"]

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
LIST_HEIGHT = 220  # dp: the named theme list (it scrolls)
#: layout -> (tile label, icon)
FLOW_TILES = {
    rm.LAYOUT_SINGLE: ("Paged", ft.Icons.AUTO_STORIES),
    rm.LAYOUT_DOUBLE: ("Double page", ft.Icons.VIEW_COLUMN),
    rm.LAYOUT_SCROLL: ("Scrolled", ft.Icons.SWAP_VERT),
    rm.LAYOUT_ALL: ("Scroll all", ft.Icons.VIEW_STREAM),
}


def circles_in_view(card_width: float) -> int:
    """How many theme circles the row shows whole before it scrolls, on a card ``card_width`` wide (the row is what
    the card's padding and the ⋯ button leave)."""
    row = float(card_width) - 2 * CARD_PADDING - HIT_TARGET.min_width - ROW_GAP
    return max(1, int((row + CIRCLE_GAP) // (CIRCLE + CIRCLE_GAP)))


def reveal_offset(index: int, card_width: float) -> Optional[float]:
    """Where the circle row scrolls to when the card opens: ``None`` (stay at the start, Default in view) while circle
    ``index`` is whole on the first screen, else the offset that brings it to the row's end."""
    shown = circles_in_view(card_width)
    if index < shown:
        return None
    return float((index - shown + 1) * (CIRCLE + CIRCLE_GAP))


class AaSheet:
    def __init__(
        self,
        settings: rm.ReaderSettings,
        themes: Sequence[Mapping[str, Any]],
        *,
        scope: str = SCOPE_ALL,
        double_allowed: bool = False,
        on_change: Optional[Callable[[dict, str], Any]] = None,
        on_scope: Optional[Callable[[str], Any]] = None,
        width: Optional[float] = None,
        max_height: Optional[float] = None,
        extra_families: Sequence[str] = (),
        presets: Sequence[Mapping[str, Any]] = (),
        book_colours: Optional[tuple] = None,
        has_book_style: bool = False,
        brightness: Optional[float] = None,
        on_brightness: Optional[Callable[[float], Any]] = None,
        card_width: Optional[float] = None,
    ) -> None:
        self.settings = settings
        self.extra_families = [str(f) for f in extra_families or () if f]  # imported fonts (Load Font…)
        self.themes = [dict(t) for t in themes] or [{"name": "Dark", "bg": "#1e1e1e", "fg": "#d4d4d4"}]
        self.scope = scope if scope in SCOPE_LABELS else SCOPE_ALL
        self.double_allowed = double_allowed
        self.presets = [dict(p) for p in presets or ()]  # interactive style presets: {"name", "bg", "fg"}
        self.has_book_style = bool(has_book_style)
        self.book_colours = book_colours  # (page, text) of the book's own style, for the "Default" circle
        self.on_change = on_change
        self.on_scope = on_scope
        self.on_brightness = on_brightness
        self.max_height = float(max_height or 560)
        self.card_width = float(card_width or width or PANEL_WIDTH)  # the card's real width (the circle row's room)
        self.colours: tuple = (None, None)  # (card colour, text colour) from ``set_colours``
        self.expanded = False
        self.extras_open = False
        self.changes: list[dict] = []  # every change emitted (tests, diagnostics)

        self.flow_row = ft.Row(self._flow_tiles(), spacing=8, key="aa-flow")
        self.brightness_row: Optional[ft.Control] = None
        if on_brightness is not None:
            self.brightness_slider = ft.Slider(min=0.05, max=1.0, value=max(0.05, min(1.0, brightness or 0.5)),
                                               expand=True, on_change=self._on_brightness, key="aa-brightness")
            self.brightness_row = ft.Row([ft.Icon(ft.Icons.BRIGHTNESS_LOW, size=20), self.brightness_slider,
                                          ft.Icon(ft.Icons.BRIGHTNESS_HIGH, size=20)],
                                         vertical_alignment=ft.CrossAxisAlignment.CENTER, key="aa-brightness-row")
        self.theme_more = ft.IconButton(icon=ft.Icons.MORE_HORIZ, tooltip="More theme options",
                                        size_constraints=HIT_TARGET, on_click=lambda e: self._toggle_extras(),
                                        key="aa-theme-more")
        self.swatch_row = ft.Row(self._circles(), scroll=ft.ScrollMode.HIDDEN, spacing=CIRCLE_GAP, expand=True,
                                 key="aa-swatches")
        self.scope_buttons = ft.SegmentedButton(
            segments=[ft.Segment(value=k, label=ft.Text(v)) for k, v in SCOPE_LABELS.items()],
            selected=[self.scope],
            show_selected_icon=False,
            on_change=self._on_scope,
            key="aa-scope",
        )
        self.follow_switch = toggle(label="Follow app theme", value=settings.follow_app_theme,
                                    on_change=lambda e: self._emit(
                                        {"follow_app_theme": bool(e.control.value),
                                         **({"style_preset": ""} if e.control.value else {})}),
                                    key="aa-follow")
        self.theme_list = ft.Column(self._theme_rows(), spacing=0, tight=True, scroll=ft.ScrollMode.AUTO,
                                    key="aa-theme-list")
        self.list_box = ft.Container(self.theme_list, height=LIST_HEIGHT, visible=False, key="aa-theme-list-box")
        self.theme_extras = ft.Column(
            [self.list_box, self.follow_switch,
             ft.Row([self.scope_buttons], alignment=ft.MainAxisAlignment.CENTER)],
            spacing=4, visible=False, key="aa-theme-extras")
        self.size_pill = ft.Text(f"{rm.percent_for_size(settings.font_size)}%",
                                 theme_style=ft.TextThemeStyle.TITLE_MEDIUM, key="aa-size-pill")
        self.smaller = ft.IconButton(icon=ft.Icons.REMOVE, tooltip="Smaller text", size_constraints=HIT_TARGET,
                                     on_click=lambda e: self._set_size(self.settings.font_size - 1), key="aa-smaller")
        self.larger = ft.IconButton(icon=ft.Icons.ADD, tooltip="Larger text", size_constraints=HIT_TARGET,
                                    on_click=lambda e: self._set_size(self.settings.font_size + 1), key="aa-larger")
        self.rest = self._rest()
        self.expand_button = ft.IconButton(icon=ft.Icons.EXPAND_MORE, tooltip="More settings",
                                           size_constraints=HIT_TARGET, on_click=lambda e: self._toggle_expanded(),
                                           key="aa-expand")

        label = ft.TextThemeStyle.LABEL_LARGE
        rows: list[ft.Control] = [
            ft.Text("Flow", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT),
            self.flow_row,
        ]
        if self.brightness_row is not None:
            rows += [ft.Text("Brightness", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT), self.brightness_row]
        rows += [
            ft.Text("Theme", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT),
            ft.Row([self.swatch_row, self.theme_more], vertical_alignment=ft.CrossAxisAlignment.START, spacing=ROW_GAP),
            self.theme_extras,
            ft.Row([ft.Text("Text size", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT, expand=True),
                    self.smaller, ft.Container(self.size_pill, width=64, alignment=ft.Alignment.CENTER),
                    self.larger],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=0),
            self.rest,
            ft.Row([self.expand_button], alignment=ft.MainAxisAlignment.CENTER),
        ]
        self.column = ft.Column(rows, spacing=6, tight=True, key="aa-column")
        self.container = ft.Container(
            content=self.column,
            width=width,
            padding=ft.Padding.only(left=CARD_PADDING, right=CARD_PADDING, top=12, bottom=4),
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
            border_radius=20,
            shadow=ft.BoxShadow(blur_radius=16, color=ft.Colors.with_opacity(0.3, ft.Colors.BLACK),
                                offset=ft.Offset(0, 4)),
            key="aa-panel",
        )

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

    def _book_circle_colours(self) -> tuple:
        """The Default circle: the book's own style colours, else the plain reader colours it falls back to."""
        return self.book_colours or self._plain_colours()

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
        """Default, then one circle per interactive style preset."""
        active = self.active_preset
        bg, fg = self._book_circle_colours()
        circles = [self._circle(bg, fg, selected=not active, tooltip=DEFAULT_STYLE_LABEL, icon=ft.Icons.MENU_BOOK,
                                on_click=lambda e: self._pick_preset(""), key="aa-theme-book")]
        for index, preset in enumerate(self.presets):
            circles.append(self._circle(
                preset["bg"], preset["fg"], selected=preset["name"] == active, tooltip=preset_label(preset["name"]),
                icon=None,
                on_click=lambda e, name=preset["name"]: self._pick_preset(name), key=f"aa-preset-{index}"))
        return circles

    def _row(self, title: str, bg: str, fg: str, selected: bool, on_click: Callable, key: str) -> ft.ListTile:
        dot = ft.Container(width=24, height=24, border_radius=12, bgcolor=bg, border=ft.Border.all(1, ft.Colors.OUTLINE))
        return ft.ListTile(title=ft.Text(title, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS), leading=dot,
                           trailing=ft.Icon(ft.Icons.CHECK, size=20, color=ft.Colors.PRIMARY) if selected else None,
                           dense=True, min_height=44, on_click=on_click, key=key)

    def _theme_rows(self) -> list:
        """The full named list: Default, the interactive style presets, then the plain reader colours."""
        label = ft.TextThemeStyle.LABEL_MEDIUM
        active = self.active_preset
        bg, fg = self._book_circle_colours()
        rows: list[ft.Control] = [
            ft.Text("Interactive styles", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT),
            self._row(DEFAULT_STYLE_LABEL, bg, fg, not active, lambda e: self._pick_preset(""), "aa-list-book"),
        ]
        for index, preset in enumerate(self.presets):
            rows.append(self._row(preset_label(preset["name"]), preset["bg"], preset["fg"], preset["name"] == active,
                                  lambda e, name=preset["name"]: self._pick_preset(name), f"aa-list-preset-{index}"))
        rows.append(ft.Text("Reader colours (for a book without its own style)" if self.has_book_style
                            else "Reader colours", theme_style=label, color=ft.Colors.ON_SURFACE_VARIANT))
        in_use = not active and not self.settings.follow_app_theme
        for index, theme in enumerate(self.themes):
            rows.append(self._row(str(theme.get("name") or f"Theme {index + 1}"), str(theme.get("bg") or "#1e1e1e"),
                                  str(theme.get("fg") or "#ffffff"), in_use and index == self.settings.theme,
                                  lambda e, i=index: self._pick_theme(i), f"aa-list-theme-{index}"))
        return rows

    def _rest(self) -> ft.Control:
        s = self.settings
        # A desktop config may name a system font (the desktop combo lists them): keep it selectable.
        families = list(rm.FONT_FAMILIES) + [f for f in self.extra_families if f not in rm.FONT_FAMILIES]
        if s.font_family not in families:
            families.append(s.font_family)
        self.family = ft.Dropdown(
            label="Font",
            value=s.font_family,
            options=[ft.DropdownOption(key=f, text=f) for f in families],
            on_select=lambda e: self._emit({"font_family": e.control.value}),
            key="aa-family",
        )
        self.spacing_label = ft.Text(f"Line spacing {s.line_spacing:.1f}", theme_style=ft.TextThemeStyle.LABEL_MEDIUM)
        self.spacing_slider = ft.Slider(min=rm.LINE_SPACING_RANGE[0], max=rm.LINE_SPACING_RANGE[1], divisions=20,
                                        value=s.line_spacing, on_change=self._on_spacing_drag,
                                        on_change_end=lambda e: self._emit({"line_spacing": e.control.value}),
                                        key="aa-spacing")
        self.margin_label = ft.Text(f"Margins {s.margins} dp", theme_style=ft.TextThemeStyle.LABEL_MEDIUM)
        self.margin_slider = ft.Slider(min=rm.MARGIN_RANGE[0], max=rm.MARGIN_RANGE[1],
                                       divisions=(rm.MARGIN_RANGE[1] - rm.MARGIN_RANGE[0]) // 2, value=s.margins,
                                       on_change_end=lambda e: self._emit({"margins": e.control.value}),
                                       key="aa-margins")
        self.zones_switch = toggle(label="Tap edges to turn pages", value=s.tap_zones,
                                   on_change=lambda e: self._emit({"tap_zones": bool(e.control.value)}),
                                   key="aa-zones")
        self.turn_switch = toggle(label="Page turn animation", value=s.page_turn,
                                  on_change=lambda e: self._emit({"page_turn": bool(e.control.value)}),
                                  key="aa-page-turn")
        self.awake_switch = toggle(label="Keep screen on", value=s.keep_screen_on,
                                   on_change=lambda e: self._emit({"keep_screen_on": bool(e.control.value)}),
                                   key="aa-awake")
        self.progress_switch = toggle(label="Show progress %", value=s.show_progress,
                                      on_change=lambda e: self._emit({"show_progress": bool(e.control.value)}),
                                      key="aa-progress")
        return ft.Column(
            [ft.Container(self.family, padding=ft.Padding.only(top=4)), self.spacing_label, self.spacing_slider,
             self.margin_label, self.margin_slider, self.zones_switch, self.turn_switch, self.awake_switch,
             self.progress_switch],
            spacing=4, visible=False, key="aa-rest")

    def selected_index(self) -> int:
        """The circle with the check (0 = Default)."""
        return next((i for i, c in enumerate(self.swatch_row.controls)
                     if isinstance(c.content, ft.Icon) and c.content.icon == ft.Icons.CHECK), 0)

    async def reveal_selected(self) -> None:
        """Scroll the circle row only when the circle in use would be off its first screen (``reveal_offset``):
        otherwise the row stays at its start and Default stays in view."""
        offset = reveal_offset(self.selected_index(), self.card_width)
        if offset is None:
            return
        await asyncio.sleep(0.15)  # the card has to be on screen first
        try:
            await self.swatch_row.scroll_to(offset=offset, duration=0)
        except Exception:
            pass

    def set_colours(self, bg: str, fg: str, theme: Optional[ft.Theme] = None, *, dark: bool = False) -> None:
        """The card in the colours of the page in use (the Reader's bar colour); ``theme`` is the page's palette as a
        nested theme for everything on the card (labels, tiles, switches, sliders)."""
        if self.colours == (bg, fg):
            return
        self.colours = (bg, fg)
        paint_page_colours(self.container, bg, theme, dark=dark)
        self._push(self.container)

    # ---- events --------------------------------------------------------------------------------

    def _toggle_extras(self) -> None:
        self.extras_open = not self.extras_open
        self.theme_extras.visible = self.extras_open or self.expanded
        self.list_box.visible = self.extras_open  # the chevron only adds Follow app theme and the scope
        self._fit()
        self._push(self.list_box, self.theme_extras, self.column, self.container)

    def _toggle_expanded(self) -> None:
        """The chevron: the rest of the settings (and the theme extras) below; the card scrolls when it is
        taller than the screen."""
        self.expanded = not self.expanded
        self.rest.visible = self.expanded
        self.theme_extras.visible = self.expanded or self.extras_open
        self.expand_button.icon = ft.Icons.EXPAND_LESS if self.expanded else ft.Icons.EXPAND_MORE
        self.expand_button.tooltip = "Fewer settings" if self.expanded else "More settings"
        self._fit()
        self._push(self.rest, self.theme_extras, self.expand_button, self.column, self.container)

    def _fit(self) -> None:
        """The card scrolls (and takes the room it has) while it shows more than its compact rows."""
        tall = self.expanded or self.extras_open
        self.column.scroll = ft.ScrollMode.AUTO if tall else None
        self.container.height = self.max_height if tall else None

    def _on_scope(self, e: Any) -> None:
        selected = next(iter(getattr(e.control, "selected", None) or [SCOPE_ALL]))
        self.scope = selected if selected in SCOPE_LABELS else SCOPE_ALL
        call_handler(self.on_scope, self.scope)

    def _on_brightness(self, e: Any) -> None:
        call_handler(self.on_brightness, float(e.control.value))

    def _on_spacing_drag(self, e: Any) -> None:
        self.spacing_label.value = f"Line spacing {rm.clamp_line_spacing(e.control.value):.1f}"
        self._push(self.spacing_label)

    def _pill(self, size: int) -> None:
        self.size_pill.value = f"{rm.percent_for_size(size)}%"
        self._push(self.size_pill)

    def _set_size(self, value: Any) -> None:
        size = rm.clamp_font_size(value)
        self._pill(size)
        self._emit({"font_size": size})

    def _pick_theme(self, index: int) -> None:
        self._emit({"theme": index, "follow_app_theme": False, "style_preset": ""})

    def _pick_preset(self, name: str) -> None:
        self._emit({"style_preset": name})

    def _emit(self, changes: dict) -> None:
        if not changes:
            return
        self.changes.append(dict(changes))
        call_handler(self.on_change, dict(changes), self.scope)

    # ---- external updates (pinch, other sources, the panel's own changes) ------------------------

    def apply_settings(self, settings: rm.ReaderSettings) -> None:
        self.settings = settings
        self._pill(settings.font_size)
        self.spacing_slider.value = settings.line_spacing
        self.spacing_label.value = f"Line spacing {settings.line_spacing:.1f}"
        self.margin_slider.value = settings.margins
        self.margin_label.value = f"Margins {settings.margins} dp"
        self.follow_switch.value = settings.follow_app_theme
        self.zones_switch.value = settings.tap_zones
        self.turn_switch.value = settings.page_turn
        self.awake_switch.value = settings.keep_screen_on
        self.progress_switch.value = settings.show_progress
        self.flow_row.controls = self._flow_tiles()
        self.swatch_row.controls = self._circles()
        self.theme_list.controls = self._theme_rows()
        self._push(self.spacing_slider, self.spacing_label, self.margin_slider, self.margin_label, self.follow_switch,
                   self.zones_switch, self.turn_switch, self.awake_switch, self.progress_switch, self.flow_row,
                   self.swatch_row, self.theme_list)

    @staticmethod
    def _push(*controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass
