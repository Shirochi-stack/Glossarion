"""ColorPickerDialog: pick one colour (Appearance › Custom colours).

Flet 1.0.3 has no colour picker, so this dialog builds one: a large swatch of the colour being picked, hue /
saturation / lightness sliders, a hex field and a row of preset swatches. Nothing changes until Apply, which
calls ``on_pick("#RRGGBB")``; Cancel leaves the colour as it was.
"""

from __future__ import annotations

import colorsys
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.dialogs import close_dialog, dialog_body

__all__ = ["ColorPickerDialog", "PRESET_COLORS", "hex_to_hsl", "hsl_to_hex"]

#: quick picks: greys from black to white, then a spread of hues (Gold's colours among them)
PRESET_COLORS = (
    "#000000", "#0E0F12", "#1B1D21", "#232528", "#3E4046", "#5F646D", "#9EA2A9", "#C3C6CB", "#FCFCFC", "#FFFFFF",
    "#E18F98", "#D7BC6D", "#75DBFF", "#A0D5AB", "#5A9FD4", "#6C63FF", "#F28B82", "#FDD663", "#81C995", "#C58AF9",
    "#B3261E", "#E8710A", "#188038", "#1967D2", "#9334E6", "#F8BBD0", "#FFE0B2", "#C8E6C9", "#BBDEFB", "#E1BEE7",
)


def hex_to_hsl(value: str) -> tuple[float, float, float]:
    """(hue 0..360, saturation 0..100, lightness 0..100)."""
    text = (tokens.normalize_hex(value) or "#000000").lstrip("#")
    r, g, b = (int(text[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return h * 360, s * 100, l * 100


def hsl_to_hex(h: float, s: float, l: float) -> str:
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360, max(0.0, min(100.0, l)) / 100, max(0.0, min(100.0, s)) / 100)
    return "#" + "".join(f"{round(c * 255):02X}" for c in (r, g, b))


class ColorPickerDialog:
    def __init__(self, *, title: str, value: str, on_pick: Optional[Callable[[str], Any]] = None) -> None:
        self.on_pick = on_pick
        self.value = tokens.normalize_hex(value) or "#000000"
        self._page: Any = None
        h, s, l = hex_to_hsl(self.value)
        self.swatch = ft.Container(height=56, border_radius=tokens.RADII["card"],
                                   bgcolor=self.value, border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
                                   key="color-picker-swatch")
        self.hue = self._slider("Hue", 0, 360, h)
        self.saturation = self._slider("Saturation", 0, 100, s)
        self.lightness = self._slider("Lightness", 0, 100, l)
        self.hex_field = ft.TextField(value=self.value, label="Hex", dense=True, width=140, on_change=self._typed, on_submit=self._typed,
                                      key="color-picker-hex")
        self.presets = ft.Row(
            [ft.Container(width=24, height=24, border_radius=12, bgcolor=color, tooltip=color,
                          border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
                          on_click=lambda e, c=color: self.set_color(c), key=f"color-preset-{color[1:]}")
             for color in PRESET_COLORS],
            wrap=True, spacing=6, run_spacing=6,
        )
        self.dialog = ft.AlertDialog(
            modal=True,
            scrollable=True,
            title=ft.Text(title),
            # dialog_column, stretched: the sliders take the dialog's width
            content=dialog_body(ft.Column([
                self.swatch,
                self._labelled("Hue", self.hue), self._labelled("Saturation", self.saturation),
                self._labelled("Lightness", self.lightness),
                ft.Row([self.hex_field]),
                self.presets,
            ], spacing=6, tight=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)),
            actions=[ft.TextButton(content="Cancel", on_click=self._cancel),
                     ft.FilledButton(content="Apply", on_click=self._apply, key="color-picker-apply")],
            actions_alignment=ft.MainAxisAlignment.END,
        )

    def _slider(self, label: str, low: float, high: float, value: float) -> ft.Slider:
        return ft.Slider(min=low, max=high, value=round(value, 1), on_change=lambda e: self._slid())

    @staticmethod
    def _labelled(label: str, slider: ft.Slider) -> ft.Column:
        # the label over the slider: next to it (``expand`` in the dialog's tight column) the slider got a third of the row
        return ft.Column([ft.Text(label, theme_style=ft.TextThemeStyle.LABEL_MEDIUM), slider], spacing=0, tight=True,
                         horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def show(self, page: Any) -> None:
        self._page = page
        page.show_dialog(self.dialog)

    def set_color(self, value: str, *, from_sliders: bool = False, from_field: bool = False) -> None:
        color = tokens.normalize_hex(value)
        if color is None:
            return
        self.value = color
        self.swatch.bgcolor = color
        if not from_sliders:
            h, s, l = hex_to_hsl(color)
            self.hue.value, self.saturation.value, self.lightness.value = round(h, 1), round(s, 1), round(l, 1)
        if not from_field:
            self.hex_field.value = color
        self.hex_field.error = None
        self._push()

    def _slid(self) -> None:
        self.set_color(hsl_to_hex(self.hue.value or 0, self.saturation.value or 0, self.lightness.value or 0),
                       from_sliders=True)

    def _typed(self, e: Any = None) -> None:
        text = self.hex_field.value or ""
        if tokens.normalize_hex(text) is None:
            self.hex_field.error = "Use #RRGGBB" if len(text.lstrip("#")) >= 6 else None
            self._push()
            return
        self.set_color(text, from_field=True)

    def _push(self) -> None:
        try:
            self.dialog.update()
        except Exception:  # not mounted (tests)
            pass

    def _cancel(self, e: Any = None) -> None:
        close_dialog(self._page, self.dialog)

    def _apply(self, e: Any = None) -> None:
        close_dialog(self._page, self.dialog)
        if self.on_pick is not None:
            self.on_pick(self.value)
