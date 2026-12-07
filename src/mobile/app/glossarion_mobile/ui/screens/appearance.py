"""Appearance (``/settings/appearance``; UI_SPEC §4.15 General › Appearance, §6).

Theme System / Light / Dark / AMOLED, accent (Halgakos Rose · Desktop Blue ·
Library Violet · Gold, whose dark theme is a whole palette), text scale 50–130 % (default 85 %), reduce motion and haptics. These are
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
                 "gold": "Gold"}  # Gold: its own dark palette (tokens.GOLD_DARK), owner 2026-12-07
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
        if accent in tokens.ACCENTS:
            data["accent"] = accent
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
        apply_theme(page, Appearance(prefs["theme"]), seed=tokens.ACCENTS[prefs["accent"]], text_scale=prefs["text_scale"])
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
        self.accent_chips = {
            key: ft.Chip(
                label=ft.Text(label),
                leading=ft.Container(width=14, height=14, border_radius=7, bgcolor=tokens.ACCENTS[key]),
                selected=key == values["accent"],
                on_select=lambda e, k=key: self.set_value("accent", k),
                key=f"accent-{key}",
            )
            for key, label in ACCENT_LABELS.items()
        }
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
            section("Theme", [self.theme_buttons], key="appearance-theme-card"),
            section("Accent", [ft.Row(list(self.accent_chips.values()), wrap=True, spacing=6)]),
            section("Text", [self.scale_label, self.scale_slider]),
            section("Motion & feedback", [self.motion_switch, self.haptics_switch]),
        ])

    def set_value(self, key: str, value: Any) -> dict:
        values = dict(self.values)
        values[key] = value
        self.values = normalize_appearance(values)
        if self.prefs is not None:
            self.prefs.set(APPEARANCE_PREF, dict(self.values))
        if key == "accent":
            for name, chip in getattr(self, "accent_chips", {}).items():
                chip.selected = name == self.values["accent"]
                self.push(chip)
        if key == "text_scale" and hasattr(self, "scale_label"):
            self.scale_label.value = f"Text size {int(round(self.values['text_scale'] * 100))}%"
            self.push(self.scale_label)
        apply_appearance(self.page, self.values, state=self.state, haptics=self.haptics)
        return self.values

    def current(self) -> Optional[dict]:
        return dict(self.values)
