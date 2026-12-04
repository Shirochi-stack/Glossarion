"""ReaderSettingsPage: the Reader's full-screen Settings page (⋮ › Settings, the card's "All settings").

Laid out like the Lithium reader's settings: a back arrow and "Settings" over plain rows with trailing switches or
a value subtitle (a tap opens a compact menu of the choices), section headers in the accent colour and dividers
between the sections. In the page's colours (``ReaderPage.set_colours``). From the top:

* the reader options that were in ⋮: Lightweight reader (a switch; unavailable with its reason where the page view
  cannot run), Translate this chapter or Live view, Open Book Details, Share chapter (``actions``: the Reader's
  own ``ActionItem`` rows, with their handlers and reasons: ``ReaderScreen.reader_actions``);
* Text & layout: where changes go (This book · All books), font, line spacing, page margins, page turn animation,
  show progress %;
* Theme: the Themes page (colour themes, custom themes, interactive styles) and Follow app theme;
* Navigation: tap edges to turn pages, hide bars after (Off / 3 / 4 / 6 / 10 s);
* Display: keep screen on;
* Reader defaults: the app's own Reader settings (Settings › Reader & Library › Reader), the shared settings
  rows (``app_rows``: ``settings.tiles.make_tile``), where the app's settings are available.

Every change calls ``on_change({name: value}, scope)``: the Reader's own ``_apply_settings`` path, the one the
quick settings card uses, so both always show the same values (``apply_settings``).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.components.action_sheet import ActionItem, action_tile, explain_item
from glossarion_mobile.ui.reader import model as rm
from glossarion_mobile.ui.reader.aa_sheet import SCOPE_ALL, SCOPE_LABELS
from glossarion_mobile.ui.reader.pages import (ReaderPage, choice_tile, refresh_choice, section_header, slider_tile,
                                               switch_tile)
from glossarion_mobile.ui.theme import HIT_TARGET

__all__ = ["LIGHTWEIGHT_LABEL", "ReaderSettingsPage", "SETTINGS_TITLE"]

SETTINGS_TITLE = "Settings"
LIGHTWEIGHT_LABEL = "Lightweight reader"
LIGHTWEIGHT_HINT = "Plain text pages instead of the book's own page view"
APP_ROWS_HINT = ("The app's defaults for every book (Settings › Reader & Library › Reader). A book with its own "
                 "settings keeps them.")


def _spacing_title(value: float) -> str:
    return f"Line spacing {rm.clamp_line_spacing(value):.1f}"


def _margin_title(value: float) -> str:
    return f"Page margins {int(round(float(value)))} dp"


class ReaderSettingsPage(ReaderPage):
    def __init__(
        self,
        settings: rm.ReaderSettings,
        *,
        scope: str = SCOPE_ALL,
        on_change: Optional[Callable[[dict, str], Any]] = None,
        on_scope: Optional[Callable[[str], Any]] = None,
        on_close: Optional[Callable[[Any], Any]] = None,
        actions: Sequence[ActionItem] = (),
        lightweight_reason: Optional[str] = None,
        extra_families: Sequence[str] = (),
        on_themes: Optional[Callable[[], Any]] = None,
        theme_name: str = "",
        app_rows: Sequence[ft.Control] = (),
        page: Any = None,
    ) -> None:
        self.settings = settings
        self.scope = scope if scope in SCOPE_LABELS else SCOPE_ALL
        self.on_change = on_change
        self.on_scope = on_scope
        self.on_themes = on_themes
        self.page = page
        self.items = list(actions)  # the reader options (former ⋮ rows), in order
        self.extra_families = [str(f) for f in extra_families or () if f]  # imported fonts (Load Font…)
        self.changes: list[dict] = []  # every change emitted (tests, diagnostics)
        self.explained: Optional[ActionItem] = None

        self.lightweight_row, self.lightweight_switch = switch_tile(
            LIGHTWEIGHT_LABEL, settings.lightweight, lambda v: self._emit({"lightweight": v}, SCOPE_ALL),
            subtitle=lightweight_reason or LIGHTWEIGHT_HINT, disabled=lightweight_reason is not None,
            key="rs-lightweight")
        self.action_tiles = self._action_tiles()
        self.actions_column = ft.Column(self.action_tiles, spacing=0, tight=True, key="rs-actions")

        self.scope_buttons = ft.SegmentedButton(
            segments=[ft.Segment(value=k, label=ft.Text(v)) for k, v in SCOPE_LABELS.items()],
            selected=[self.scope],
            show_selected_icon=False,
            on_change=self._on_scope,
            key="rs-scope",
        )
        self.family = choice_tile("Font", self._family_options(), settings.font_family,
                                  lambda v: self._emit({"font_family": v}), key="rs-family")
        self.spacing_row, self.spacing_label, self.spacing_slider = slider_tile(
            _spacing_title, settings.line_spacing, minimum=rm.LINE_SPACING_RANGE[0], maximum=rm.LINE_SPACING_RANGE[1],
            divisions=20, on_change_end=lambda v: self._emit({"line_spacing": v}), key="rs-spacing")
        self.margin_row, self.margin_label, self.margin_slider = slider_tile(
            _margin_title, settings.margins, minimum=rm.MARGIN_RANGE[0], maximum=rm.MARGIN_RANGE[1],
            divisions=(rm.MARGIN_RANGE[1] - rm.MARGIN_RANGE[0]) // 2,
            on_change_end=lambda v: self._emit({"margins": v}), key="rs-margins")
        self.turn_row, self.turn_switch = switch_tile("Page turn animation", settings.page_turn,
                                                      lambda v: self._emit({"page_turn": v}), key="rs-page-turn")
        self.progress_row, self.progress_switch = switch_tile("Show progress %", settings.show_progress,
                                                              lambda v: self._emit({"show_progress": v}),
                                                              key="rs-progress")
        self.themes_row = ft.ListTile(
            title=ft.Text("Themes"),
            subtitle=ft.Text(theme_name, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
            trailing=ft.Icon(ft.Icons.CHEVRON_RIGHT),
            on_click=lambda e: call_handler(self.on_themes),
            content_padding=ft.Padding.symmetric(horizontal=16),
            min_height=HIT_TARGET.min_height,
            key="rs-themes",
        )
        self.follow_row, self.follow_switch = switch_tile(
            "Follow app theme", settings.follow_app_theme,
            lambda v: self._emit({"follow_app_theme": v, **({"style_preset": ""} if v else {})}), key="rs-follow")
        self.zones_row, self.zones_switch = switch_tile("Tap edges to turn pages", settings.tap_zones,
                                                        lambda v: self._emit({"tap_zones": v}), key="rs-zones")
        self.hide_bars = choice_tile("Hide bars after", [(s, rm.hide_bars_label(s)) for s in rm.HIDE_BARS_CHOICES],
                                     settings.hide_bars_after, lambda v: self._emit({"hide_bars_after": v}),
                                     key="rs-hide-bars")
        self.awake_row, self.awake_switch = switch_tile("Keep screen on", settings.keep_screen_on,
                                                        lambda v: self._emit({"keep_screen_on": v}), key="rs-awake")
        self.app_rows = list(app_rows)

        rows: list[ft.Control] = [self.lightweight_row, self.actions_column, ft.Divider(height=1)]
        rows += [section_header("Text & layout", key="rs-section-text"),
                 ft.Container(content=ft.Row([ft.Text("Changes apply to", theme_style=ft.TextThemeStyle.BODY_LARGE,
                                                          expand=True), self.scope_buttons]),
                              padding=ft.Padding.symmetric(horizontal=16, vertical=4)),
                 self.family, self.spacing_row, self.margin_row, self.turn_row, self.progress_row,
                 ft.Divider(height=1)]
        rows += [section_header("Theme", key="rs-section-theme"), self.themes_row, self.follow_row,
                 ft.Divider(height=1)]
        rows += [section_header("Navigation", key="rs-section-navigation"), self.zones_row, self.hide_bars,
                 ft.Divider(height=1)]
        rows += [section_header("Display", key="rs-section-display"), self.awake_row]
        if self.app_rows:
            rows += [ft.Divider(height=1), section_header("Reader defaults", key="rs-section-app"),
                     ft.Container(content=ft.Text(APP_ROWS_HINT, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                                  color=ft.Colors.ON_SURFACE_VARIANT),
                                  padding=ft.Padding.symmetric(horizontal=16, vertical=4), key="rs-app-hint"),
                     ft.Container(content=ft.Column(self.app_rows, spacing=4, tight=True),
                                  padding=ft.Padding.symmetric(horizontal=8))]
        self.list_view = ft.ListView(controls=rows, expand=True, spacing=0, padding=ft.Padding.only(bottom=24),
                                     key="rs-list")
        super().__init__(SETTINGS_TITLE, body=self.list_view, on_close=on_close, key="reader-settings-page")

    # ---- rows -------------------------------------------------------------------------------------

    def _family_options(self) -> list:
        # A desktop config may name a system font (the desktop combo lists them): keep it selectable.
        families = list(rm.FONT_FAMILIES) + [f for f in self.extra_families if f not in rm.FONT_FAMILIES]
        if self.settings.font_family not in families:
            families.append(self.settings.font_family)
        return [(f, f) for f in families]

    def _action_tiles(self) -> list:
        return [action_tile(item, lambda e, it=item: self._on_action(it),
                            content_padding=ft.Padding.symmetric(horizontal=16))
                for item in self.items]

    def set_actions(self, actions: Sequence[ActionItem]) -> None:
        """The reader options again (Book Details found, a live run started or ended, another chapter)."""
        items = list(actions)
        if [(i.label, i.disabled_reason) for i in items] == [(i.label, i.disabled_reason) for i in self.items]:
            self.items = items  # same rows: only the handlers (they read the chapter in use)
            for tile, item in zip(self.action_tiles, items):
                tile.on_click = lambda e, it=item: self._on_action(it)
            return
        self.items = items
        self.action_tiles = self._action_tiles()
        self.actions_column.controls = self.action_tiles
        self.push(self.actions_column)

    def item(self, label: str) -> ActionItem:
        for candidate in self.items:
            if candidate.label == label:
                return candidate
        raise KeyError(label)

    def _on_action(self, item: ActionItem) -> None:
        if item.disabled_reason is not None:
            self.explained = item
            explain_item(self.page, item)
            return
        call_handler(item.on_select)

    # ---- events ---------------------------------------------------------------------------------------

    def _on_scope(self, e: Any) -> None:
        selected = next(iter(getattr(e.control, "selected", None) or [SCOPE_ALL]))
        self.scope = selected if selected in SCOPE_LABELS else SCOPE_ALL
        call_handler(self.on_scope, self.scope)

    def _emit(self, changes: dict, scope: Optional[str] = None) -> None:
        if not changes:
            return
        self.changes.append(dict(changes))
        call_handler(self.on_change, dict(changes), scope or self.scope)

    # ---- external updates (the card, pinch, the Themes page) ---------------------------------------------

    def apply_settings(self, settings: rm.ReaderSettings, *, theme_name: Optional[str] = None,
                       scope: Optional[str] = None) -> None:
        self.settings = settings
        if scope in SCOPE_LABELS:
            self.scope = scope
            self.scope_buttons.selected = [scope]
        self.lightweight_switch.value = settings.lightweight
        refresh_choice(self.family, settings.font_family, self._family_options())
        self.spacing_slider.value = settings.line_spacing
        self.spacing_label.value = _spacing_title(settings.line_spacing)
        self.margin_slider.value = settings.margins
        self.margin_label.value = _margin_title(settings.margins)
        self.turn_switch.value = settings.page_turn
        self.progress_switch.value = settings.show_progress
        self.follow_switch.value = settings.follow_app_theme
        self.zones_switch.value = settings.tap_zones
        refresh_choice(self.hide_bars, settings.hide_bars_after)
        self.awake_switch.value = settings.keep_screen_on
        if theme_name is not None and isinstance(self.themes_row.subtitle, ft.Text):
            self.themes_row.subtitle.value = theme_name
        self.push(self.list_view)
