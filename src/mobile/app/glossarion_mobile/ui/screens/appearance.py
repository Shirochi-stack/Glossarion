"""Appearance (``/settings/appearance``; UI_SPEC §4.15 General › Appearance, §6).

Theme System / Light / Dark / AMOLED, accent (Halgakos Rose · Desktop Blue ·
Library Violet · Gold, whose dark theme is a whole palette · Custom, where the user sets every colour with a
picker or a hex code and sees a preview), text scale 50–130 % (default 85 %), reduce motion and haptics. These are
mobile-only, so they live in ``mobile_state.json`` (``Prefs`` key ``appearance``),
never in the shared config.json. The desktop "Auto DPI / GUI scale" settings have
no row (the OS scales the UI); their config values round-trip untouched.

``apply_appearance`` re-themes the page (``theme.apply_theme``), sets the app text
scale signal (layout uses it) and the haptics switch; the app calls it at start
(``AccountsProfilesFeature``) and the page calls it on every change.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import flet as ft

from glossarion_mobile.ui import motion, tokens
from glossarion_mobile.ui.screens.page_base import PageScreen, section
from glossarion_mobile.ui.theme import Appearance, apply_theme, toggle

__all__ = [
    "ACCENT_LABELS",
    "APPEARANCE_PREF",
    "AppearanceScreen",
    "DEFAULT_APPEARANCE",
    "DEFAULT_TEXT_SCALE",
    "TEXT_SCALE_RANGE",
    "apply_appearance",
    "normalize_appearance",
]

APPEARANCE_PREF = "appearance"
#: Owner #31: the default is 85 % (at 100 % the Theme row's "System" wrapped onto a second line on phones)
#: and the size can go down to 50 %; the slider moves in 5 % steps.
TEXT_SCALE_RANGE = (0.50, 1.30)
TEXT_SCALE_STEP = 0.05
DEFAULT_TEXT_SCALE = 0.85
ACCENT_LABELS = {"halgakos_rose": "Halgakos Rose", "desktop_blue": "Desktop Blue", "library_violet": "Library Violet",
                 "gold": "Gold",  # Gold: its own dark palette (tokens.GOLD_DARK), owner 2026-12-07
                 "custom": "Custom"}  # Custom: every colour the user's own (tokens.CUSTOM_FIELDS), 2026-12-07
CUSTOM_ACCENT = "custom"
PREVIEW_HEIGHT = 290
THEME_LABELS = {"system": "System", "light": "Light", "dark": "Dark", "amoled": "AMOLED"}
DEFAULT_APPEARANCE = {"theme": "system", "accent": "halgakos_rose", "text_scale": DEFAULT_TEXT_SCALE, "reduce_motion": False,
                      "haptics": True}
#: Desktop scaling settings that do not apply on a phone (shown disabled, values kept).
DESKTOP_SCALING_KEYS = ("auto_dpi_scale", "gui_scale_factor", "gui_font_scale")


def normalize_appearance(value: Any) -> dict:
    """Validated appearance prefs (unknown values fall back to the defaults)."""
    data = dict(DEFAULT_APPEARANCE)
    if isinstance(value, Mapping):
        theme = str(value.get("theme") or "").lower()
        if theme in THEME_LABELS:
            data["theme"] = theme
        accent = str(value.get("accent") or "")
        if accent in tokens.ACCENTS or accent == CUSTOM_ACCENT:
            data["accent"] = accent
        if accent == CUSTOM_ACCENT or isinstance(value.get("custom"), Mapping):
            # kept while another accent is chosen, so switching back finds the user's colours
            data["custom"] = tokens.custom_palette(dict(value.get("custom") or {}))
        try:
            scale = round(float(value.get("text_scale", DEFAULT_TEXT_SCALE)), 2)
            data["text_scale"] = min(TEXT_SCALE_RANGE[1], max(TEXT_SCALE_RANGE[0], scale))
        except (TypeError, ValueError):
            pass
        data["reduce_motion"] = bool(value.get("reduce_motion", False))
        data["haptics"] = bool(value.get("haptics", True))
    return data


def apply_appearance(page: Any, value: Any, *, state: Any = None, haptics: Any = None, update: bool = True) -> dict:
    """Apply appearance prefs to the page / app state / haptics; returns the normalised prefs.

    Reduce motion switches the route transitions off here and sets ``ui.motion`` for every
    other animation: shimmer and rotations become cross-fades (UI_SPEC §6.3)."""
    prefs = normalize_appearance(value)
    motion.set_reduce_motion(prefs["reduce_motion"])
    if page is not None:
        if prefs["accent"] == CUSTOM_ACCENT:
            colors = prefs["custom"]
            apply_theme(page, Appearance(prefs["theme"]), seed=colors["accent"], text_scale=prefs["text_scale"],
                        palette=tokens.custom_roles(colors))
        else:
            apply_theme(page, Appearance(prefs["theme"]), seed=tokens.ACCENTS[prefs["accent"]],
                        text_scale=prefs["text_scale"])
        from glossarion_mobile.ui.components import surface

        refresh = getattr(surface.host_for(page), "refresh_pane_colors", None)
        if callable(refresh):
            refresh()  # the Gold palette gives the sidebar / side panel their own colour
        if prefs["reduce_motion"]:
            for theme in (getattr(page, "theme", None), getattr(page, "dark_theme", None)):
                if theme is not None:
                    theme.page_transitions = ft.PageTransitionsTheme(
                        android=ft.PageTransitionTheme.NONE, ios=ft.PageTransitionTheme.NONE,
                        macos=ft.PageTransitionTheme.NONE, windows=ft.PageTransitionTheme.NONE,
                        linux=ft.PageTransitionTheme.NONE)
    if state is not None and hasattr(state, "text_scale"):
        try:
            state.text_scale.set(float(prefs["text_scale"]))
        except Exception:
            pass
    if haptics is not None:
        haptics.enabled = bool(prefs["haptics"])
    if update and page is not None:
        try:
            page.update()
        except Exception:
            pass
    return prefs


class AppearanceScreen(PageScreen):
    title = "Appearance"

    def __init__(self, match: Any, ctx: Any, *, state: Any = None, haptics: Any = None) -> None:
        super().__init__(match, ctx)
        self.state = state
        self.haptics = haptics
        self.values = normalize_appearance(self.prefs.get(APPEARANCE_PREF) if self.prefs is not None else None)

    def build_body(self) -> ft.Control:
        values = self.values
        self.theme_buttons = ft.SegmentedButton(
            segments=[ft.Segment(value=k, label=ft.Text(v)) for k, v in THEME_LABELS.items()],
            selected=[values["theme"]],
            show_selected_icon=False,  # the check mark took the room "System" needs on a phone (owner #31)
            on_change=lambda e: self.set_value("theme", next(iter(e.control.selected or ["system"]))),
            key="appearance-theme",
        )
        self.theme_note = ft.Text("Custom colours pick light or dark from their main background.",
                                  theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                  visible=values["accent"] == CUSTOM_ACCENT)
        self.theme_buttons.disabled = values["accent"] == CUSTOM_ACCENT
        self.accent_chips = {
            key: ft.Chip(
                label=ft.Text(label),
                leading=ft.Container(width=14, height=14, border_radius=7, bgcolor=self._accent_swatch(key)),
                selected=key == values["accent"],
                on_select=lambda e, k=key: self.set_value("accent", k),
                key=f"accent-{key}",
            )
            for key, label in ACCENT_LABELS.items()
        }
        self.custom_card = self._custom_card()
        self.scale_label = ft.Text(f"Text size {int(round(values['text_scale'] * 100))}%",
                                   theme_style=ft.TextThemeStyle.LABEL_MEDIUM)
        self.scale_slider = ft.Slider(min=TEXT_SCALE_RANGE[0], max=TEXT_SCALE_RANGE[1],
                                      divisions=round((TEXT_SCALE_RANGE[1] - TEXT_SCALE_RANGE[0]) / TEXT_SCALE_STEP),
                                      value=values["text_scale"], key="appearance-scale",
                                      on_change_end=lambda e: self.set_value("text_scale", e.control.value))
        self.motion_switch = toggle(label="Reduce motion", value=values["reduce_motion"],
                                       on_change=lambda e: self.set_value("reduce_motion", bool(e.control.value)))
        self.haptics_switch = toggle(label="Haptic feedback", value=values["haptics"],
                                        on_change=lambda e: self.set_value("haptics", bool(e.control.value)))
        # The desktop "Auto DPI / GUI scale" (DESKTOP_SCALING_KEYS) has no row: the phone scales the interface,
        # Text size replaces it, and its config.json values are kept untouched (owner 2026-11-18: no
        # "Not available on mobile" rows).
        return self.scaffold([
            section("Theme", [self.theme_buttons, self.theme_note], key="appearance-theme-card"),
            section("Accent", [ft.Row(list(self.accent_chips.values()), wrap=True, spacing=6)]),
            self.custom_card,
            section("Text", [self.scale_label, self.scale_slider]),
            section("Motion & feedback", [self.motion_switch, self.haptics_switch]),
        ])

    # -- Custom colours ---------------------------------------------------------------------------------------------

    def _colors(self) -> dict:
        return tokens.custom_palette(self.values.get("custom"))

    def _accent_swatch(self, key: str) -> str:
        return self._colors()["accent"] if key == CUSTOM_ACCENT else tokens.ACCENTS[key]

    def _custom_card(self) -> ft.Control:
        """Custom colours: one row per colour (a swatch that opens the picker, its name, its hex code), Reset, and a
        preview of the colours on a small mock of the app."""
        colors = self._colors()
        self.color_swatches: dict = {}
        self.color_fields: dict = {}
        rows: list = []
        for key, label, _roles in tokens.CUSTOM_FIELDS:
            swatch = ft.Container(width=32, height=32, border_radius=8, bgcolor=colors[key],
                                  border=ft.Border.all(1, ft.Colors.OUTLINE), tooltip=f"Pick {label.lower()}",
                                  on_click=lambda e, k=key: self.open_picker(k), key=f"custom-swatch-{key}")
            field = ft.TextField(value=colors[key], dense=True, width=120,
                                 text_style=ft.TextStyle(font_family=tokens.mono_family(None)),
                                 on_submit=lambda e, k=key: self.commit_hex(k), on_blur=lambda e, k=key: self.commit_hex(k),
                                 key=f"custom-hex-{key}")
            self.color_swatches[key], self.color_fields[key] = swatch, field
            rows.append(ft.Row([swatch, ft.Text(label, expand=True), field], spacing=10,
                               vertical_alignment=ft.CrossAxisAlignment.CENTER))
        starts = ft.Row([
            ft.TextButton(content="Start from dark", icon=ft.Icons.DARK_MODE_OUTLINED, on_click=lambda e: self.reset_custom(),
                          key="custom-reset"),
            ft.TextButton(content="Start from light", icon=ft.Icons.LIGHT_MODE_OUTLINED,
                          on_click=lambda e: self.reset_custom(light=True), key="custom-light"),
        ], spacing=4, wrap=True, alignment=ft.MainAxisAlignment.END)
        self.preview = ft.Container(content=self._preview(colors), key="custom-preview")
        self.custom_section = section("Custom colours", [*rows, starts,
                                                         ft.Text("Preview", theme_style=ft.TextThemeStyle.LABEL_LARGE),
                                                         self.preview], key="appearance-custom-card")
        return ft.Container(content=self.custom_section, visible=self.values["accent"] == CUSTOM_ACCENT)

    @staticmethod
    def _preview(colors: Mapping) -> ft.Control:
        """A small mock of the app in the given colours: a sidebar with a selected row, and a card with text, a
        link, a success chip, an input and buttons. It uses the hex values themselves, so it shows the colours
        even before they are applied."""
        roles = tokens.custom_roles(colors)
        text, muted = colors["text"], colors["text_secondary"]

        def side_row(label: str, selected: bool = False) -> ft.Control:
            return ft.Container(content=ft.Text(label, size=12, color=text if selected else muted),
                                bgcolor=colors["selected"] if selected else None, border_radius=8,
                                padding=ft.Padding.symmetric(horizontal=10, vertical=6))

        sidebar = ft.Container(
            width=120, bgcolor=colors["sidebar"], padding=8,
            content=ft.Column([ft.Text("Glossarion", size=13, weight=ft.FontWeight.W_600, color=text),
                               side_row("Chat", True), side_row("Library"), side_row("Glossary"), side_row("Settings")],
                              spacing=4),
        )
        card = ft.Container(
            bgcolor=colors["card"], border=ft.Border.all(1, colors["border"]), border_radius=12, padding=12,
            content=ft.Column([
                ft.Text("Chapter 12 translated", size=14, weight=ft.FontWeight.W_600, color=text),
                ft.Text("2,431 words · glossary applied", size=12, color=muted),
                ft.Text("Open the output folder", size=12, color=colors["link"],
                        style=ft.TextStyle(decoration=ft.TextDecoration.UNDERLINE)),
                ft.Container(content=ft.Text("Done", size=11, color=roles["on_tertiary"]), bgcolor=colors["success"],
                             border_radius=999, padding=ft.Padding.symmetric(horizontal=10, vertical=3)),
                ft.Container(content=ft.Text("Ask about this chapter…", size=12, color=muted),
                             border=ft.Border.all(1, colors["input_border"]), border_radius=8,
                             padding=ft.Padding.symmetric(horizontal=10, vertical=8)),
                ft.Row([
                    ft.Container(content=ft.Text("Translate", size=12, weight=ft.FontWeight.W_600, color=roles["on_primary"]),
                                 bgcolor=colors["accent"], border_radius=999,
                                 padding=ft.Padding.symmetric(horizontal=14, vertical=7)),
                    ft.Container(content=ft.Text("Cancel", size=12, color=colors["accent"]),
                                 border=ft.Border.all(1, colors["input_border"]), border_radius=999,
                                 padding=ft.Padding.symmetric(horizontal=14, vertical=7)),
                ], spacing=8, wrap=True),
            ], spacing=8, tight=True),
        )
        main = ft.Container(bgcolor=colors["background"], padding=12, expand=True, content=card)
        # a fixed height: the row stretches its two panes, which a list (unbounded height) cannot lay out
        return ft.Container(
            height=PREVIEW_HEIGHT, border=ft.Border.all(1, colors["border"]), border_radius=12,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            content=ft.Row([sidebar, main], spacing=0, vertical_alignment=ft.CrossAxisAlignment.STRETCH),
        )

    def open_picker(self, key: str) -> Any:
        from glossarion_mobile.ui.components.color_picker import ColorPickerDialog

        label = next(label for k, label, _roles in tokens.CUSTOM_FIELDS if k == key)
        return self.show(ColorPickerDialog(title=label, value=self._colors()[key],
                                           on_pick=lambda value: self.set_color(key, value)))

    def commit_hex(self, key: str) -> None:
        field = self.color_fields.get(key)
        if field is None:
            return
        value = tokens.normalize_hex(field.value)
        if value is None:
            field.error = "Use #RRGGBB"
            self.push(field)
            return
        field.error = None
        if value != self._colors()[key]:
            self.set_color(key, value)
        else:
            field.value = value
            self.push(field)

    def set_color(self, key: str, value: str) -> dict:
        colors = self._colors()
        colors[key] = tokens.normalize_hex(value) or colors[key]
        return self.set_value("custom", colors)

    def reset_custom(self, light: bool = False) -> dict:
        """Every colour back to a starting point: the Gold palette (dark) or ``tokens.CUSTOM_LIGHT``."""
        return self.set_value("custom", dict(tokens.CUSTOM_LIGHT if light else tokens.CUSTOM_DEFAULTS))

    def _sync_custom(self) -> None:
        colors = self._colors()
        for key, swatch in getattr(self, "color_swatches", {}).items():
            swatch.bgcolor = colors[key]
            field = self.color_fields[key]
            field.value, field.error = colors[key], None
        if hasattr(self, "preview"):
            self.preview.content = self._preview(colors)
        chip = getattr(self, "accent_chips", {}).get(CUSTOM_ACCENT)
        if chip is not None:
            chip.leading.bgcolor = colors["accent"]
        self.push(getattr(self, "custom_card", None), chip)

    def set_value(self, key: str, value: Any) -> dict:
        values = dict(self.values)
        values[key] = value
        self.values = normalize_appearance(values)
        if self.prefs is not None:
            self.prefs.set(APPEARANCE_PREF, dict(self.values))
        if key == "custom":
            self._sync_custom()
        if key == "accent":
            for name, chip in getattr(self, "accent_chips", {}).items():
                chip.selected = name == self.values["accent"]
                self.push(chip)
            custom = self.values["accent"] == CUSTOM_ACCENT
            if hasattr(self, "custom_card"):
                self.custom_card.visible = custom
                self.theme_buttons.disabled = custom
                self.theme_note.visible = custom
                self.push(self.custom_card, self.theme_buttons, self.theme_note)
        if key == "text_scale" and hasattr(self, "scale_label"):
            self.scale_label.value = f"Text size {int(round(self.values['text_scale'] * 100))}%"
            self.push(self.scale_label)
        apply_appearance(self.page, self.values, state=self.state, haptics=self.haptics)
        return self.values

    def current(self) -> Optional[dict]:
        return dict(self.values)
