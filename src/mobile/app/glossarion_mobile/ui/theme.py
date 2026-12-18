"""Material 3 theme for the app (UI_SPEC §6): Halgakos Rose seed, compact density.

``build_theme`` turns ``tokens`` into an ``ft.Theme``; ``apply_theme`` sets the
page's light/dark themes and theme mode for an ``Appearance`` choice
(System / Light / Dark / AMOLED). Semantic and status colours are app
constants (Flet themes have no custom roles); ``status_color``/``semantic``
resolve them for the current brightness, including theme-role references
such as ``"role:outline"`` -> ``ft.Colors.OUTLINE``.

Hit targets: Material 3 compact density shrinks visuals, never touch areas;
``HIT_TARGET`` constraints keep every icon button at 48 x 48 dp (§0 item 4).
"""

from __future__ import annotations

from enum import Enum
import sys
from typing import Any, Optional

import flet as ft

from glossarion_mobile.ui import tokens

__all__ = [
    "Appearance",
    "HIT_TARGET",
    "TEXT_THEME_COLOR",
    "TOOLTIP_MAX_WIDTH",
    "apply_theme",
    "build_theme",
    "build_text_theme",
    "hit_target",
    "icon_data",
    "is_dark",
    "log_text",
    "mono_family",
    "number_keyboard",
    "page_platform",
    "resolve_color",
    "semantic",
    "status_color",
    "text_style",
]


class Appearance(str, Enum):
    SYSTEM = "system"
    LIGHT = "light"
    DARK = "dark"
    AMOLED = "amoled"


def hit_target() -> ft.BoxConstraints:
    size = tokens.SIZES["hit_target"]
    return ft.BoxConstraints(min_width=size, min_height=size)


HIT_TARGET = hit_target()
#: the widest a tooltip grows before its text wraps (Flutter lets a tooltip run across the whole window)
TOOLTIP_MAX_WIDTH = 420


@ft.control("GlossarionScaledSwitch")
class ScaledSwitch(ft.Switch):
    """A native switch whose track follows the current theme text size."""


_switch_type = ft.Switch


def configure_switches(page: Any) -> None:
    global _switch_type
    try:
        from flet_glossarion_native import native_widgets_available
    except ImportError:
        _switch_type = ft.Switch
        return
    _switch_type = ScaledSwitch if sys.platform in ("android", "ios") and native_widgets_available(page) else ft.Switch


def toggle(**kwargs: Any) -> ft.Switch:
    return _switch_type(**kwargs)


_WEIGHTS = {
    400: ft.FontWeight.W_400,
    500: ft.FontWeight.W_500,
    600: ft.FontWeight.W_600,
    700: ft.FontWeight.W_700,
}


def text_style(name: str, *, scale: float = 1.0, color: Optional[str] = None, family: Optional[str] = None) -> ft.TextStyle:
    """``ft.TextStyle`` for a token name (``"label_small"``, ``"mono"``, ``"ribbon"``, ...)."""
    if name == "mono":
        spec = tokens.MONO_STYLE
    elif name == "ribbon":
        spec = tokens.RIBBON_STYLE
    else:
        spec = tokens.TYPE_SCALE[name]
    return ft.TextStyle(
        size=round(spec.size * scale, 2),
        height=round(spec.line / spec.size, 4),
        weight=_WEIGHTS.get(spec.weight, ft.FontWeight.NORMAL),
        letter_spacing=spec.letter_spacing,
        color=color,
        font_family=family,
    )


#: Text theme colour. Flet's ``parseTextTheme`` replaces each Flutter default style
#: with ours (``textTheme.copyWith(bodyLarge: <ours>, ...)``), so a style without a
#: colour loses the brightness-aware default and renders near-black in dark mode
#: (AppBar titles, ReasonChip labels). The role name is resolved against the theme
#: being built for each brightness (Flet ``parseColor(value, theme)``), so one value
#: serves light, dark and AMOLED. Widgets that set their own foreground (buttons,
#: chips) still override it through DefaultTextStyle.
TEXT_THEME_COLOR = ft.Colors.ON_SURFACE


def build_text_theme(scale: float = 1.0) -> ft.TextTheme:
    return ft.TextTheme(
        **{name: text_style(name, scale=scale, color=TEXT_THEME_COLOR) for name in tokens.TYPE_SCALE}
    )


def build_theme(
    *,
    dark: bool = False,
    amoled: bool = False,
    seed: str = tokens.SEED_COLOR,
    text_scale: float = 1.0,
    desktop: bool = False,
    palette: Optional[dict] = None,
) -> ft.Theme:
    """Theme for one brightness. ``amoled`` only applies to the dark theme. ``desktop`` (a desktop window:
    a mouse, no touch scrolling): scrollbars stay visible on every scrolling list. ``palette``: Material role
    overrides for the whole theme (the Custom colours, ``tokens.custom_roles``); the seed fills the rest."""
    scheme_overrides: dict[str, Any] = {}
    if not dark and seed == tokens.SEED_COLOR and not palette:
        scheme_overrides["tertiary"] = tokens.TERTIARY_LIGHT  # Horn Plum; tertiaryContainer is generated
    full_palette = dict(palette) if palette else (dict(tokens.GOLD_DARK) if dark and seed == tokens.GOLD_ACCENT else None)
    if full_palette:
        scheme_overrides.update(full_palette)  # Gold's dark palette as given, or the Custom colours
    if dark and amoled and not palette:
        for key in ("surface", "surface_container_lowest", "surface_container_low", "surface_container"):
            scheme_overrides[key] = tokens.AMOLED[key]
    return ft.Theme(
        color_scheme_seed=seed,
        color_scheme=ft.ColorScheme(**scheme_overrides) if scheme_overrides else None,
        use_material3=True,
        visual_density=ft.VisualDensity.COMPACT,
        text_theme=build_text_theme(text_scale),
        scaffold_bgcolor=(tokens.AMOLED["scaffold"] if (dark and amoled and not palette) else
                          full_palette["surface"] if full_palette else None),
        scrollbar_theme=ft.ScrollbarTheme(thumb_visibility=True, thickness=8, radius=4) if desktop else None,
        # a long tooltip wraps at this width instead of running across the window (the desktop wrapped tooltips)
        tooltip_theme=ft.TooltipTheme(size_constraints=ft.BoxConstraints(max_width=TOOLTIP_MAX_WIDTH)),
        page_transitions=ft.PageTransitionsTheme(
            android=ft.PageTransitionTheme.FADE_FORWARDS,  # fade-through (§6.3 motion)
            ios=ft.PageTransitionTheme.CUPERTINO,
            macos=ft.PageTransitionTheme.CUPERTINO,
            windows=ft.PageTransitionTheme.FADE_FORWARDS,
            linux=ft.PageTransitionTheme.FADE_FORWARDS,
        ),
    )


#: the colour role of the persistent panes (sidebar, drawer, side panel); ``apply_theme`` sets it
_PANE_ROLE: list = [ft.Colors.SURFACE_CONTAINER_LOW]


def pane_bgcolor() -> Any:
    """The sidebar / drawer / side panel background: the cards' role for every accent, except Gold and Custom,
    whose palettes give the sidebar its own colour (``surface_container_lowest``)."""
    return _PANE_ROLE[0]


def apply_theme(
    page: Any,
    appearance: Appearance = Appearance.SYSTEM,
    *,
    seed: str = tokens.SEED_COLOR,
    text_scale: float = 1.0,
    palette: Optional[dict] = None,
) -> None:
    """Set ``page.theme``/``dark_theme``/``theme_mode`` (no ``update()``).

    ``palette`` (the Custom colours' Material roles): both themes take it, and the theme mode follows its
    background (a dark background is the dark theme), so the System / Light / Dark choice does not apply."""
    from glossarion_mobile import desktop_window

    appearance = Appearance(appearance)
    _PANE_ROLE[0] = (ft.Colors.SURFACE_CONTAINER_LOWEST if (palette or seed == tokens.GOLD_ACCENT)
                     else ft.Colors.SURFACE_CONTAINER_LOW)
    desktop = bool(desktop_window.desktop_platform(page))
    page.theme = build_theme(dark=False, seed=seed, text_scale=text_scale, desktop=desktop, palette=palette)
    page.dark_theme = build_theme(dark=True, amoled=appearance is Appearance.AMOLED, seed=seed, text_scale=text_scale,
                                  desktop=desktop, palette=palette)
    if palette:
        page.theme_mode = ft.ThemeMode.DARK if tokens.is_dark_color(palette["surface"]) else ft.ThemeMode.LIGHT
        return
    page.theme_mode = {
        Appearance.SYSTEM: ft.ThemeMode.SYSTEM,
        Appearance.LIGHT: ft.ThemeMode.LIGHT,
        Appearance.DARK: ft.ThemeMode.DARK,
        Appearance.AMOLED: ft.ThemeMode.DARK,
    }[appearance]


def is_dark(page: Any) -> bool:
    mode = getattr(page, "theme_mode", None)
    if mode == ft.ThemeMode.DARK:
        return True
    if mode == ft.ThemeMode.LIGHT:
        return False
    return getattr(page, "platform_brightness", None) == ft.Brightness.DARK


_ROLE_COLORS = {
    "outline": ft.Colors.OUTLINE,
    "outlineVariant": ft.Colors.OUTLINE_VARIANT,
    "error": ft.Colors.ERROR,
    "primary": ft.Colors.PRIMARY,
    "tertiary": ft.Colors.TERTIARY,
    "onSurfaceVariant": ft.Colors.ON_SURFACE_VARIANT,
}


def resolve_color(value: str) -> str:
    """Hex values pass through; ``"role:<name>"`` becomes the ``ft.Colors`` role."""
    if value.startswith("role:"):
        return _ROLE_COLORS.get(value[5:], ft.Colors.OUTLINE)
    return value


def status_color(status: str, dark: bool = False) -> str:
    return resolve_color(tokens.status_color(status, dark))


def semantic(role: str, dark: bool = False) -> str:
    return tokens.semantic_color(role, dark)


def icon_data(name: Any) -> Any:
    """``ft.Icons`` member for a token icon name (``"CHECK_CIRCLE"``); IconData passes through."""
    if isinstance(name, str):
        return getattr(ft.Icons, name.upper(), ft.Icons.HELP_OUTLINE)
    return name


def page_platform(page: Any) -> str:
    platform = getattr(page, "platform", None)
    return str(getattr(platform, "value", platform) or "")


def number_keyboard() -> ft.KeyboardType:
    """``TextField.keyboard_type`` of a number field (owner #29).

    On iOS ``NUMBER`` is the number pad, which has no Return key and no decimal point: the keyboard of a
    chunk-size / temperature field could not be closed (``on_submit`` never fired, Flet 1.0.3 has no blur())
    and a float could not be typed. ``DATETIME`` is iOS's numbers-and-punctuation keyboard (digits, ``.``,
    ``-`` and Return). Other platforms keep ``NUMBER``."""
    from glossarion_mobile.runtime_bootstrap import detect_platform

    return ft.KeyboardType.DATETIME if detect_platform() == "ios" else ft.KeyboardType.NUMBER


def mono_family(page: Any = None) -> str:
    return tokens.mono_family(page_platform(page) if page is not None else None)


def log_text(value: str = "", *, page: Any = None, family: Optional[str] = None, **kwargs: Any) -> ft.Text:
    """Selectable log-line ``Text`` (UI_SPEC §6.2 log: 8/11, mono family). The line height is
    pinned to the token (11/8) so it does not inherit bodyMedium's ratio; the ``TextStyle`` is
    built fresh for every call. ``family`` overrides the platform mono family of ``page``."""
    spec = tokens.LOG_STYLE
    return ft.Text(
        value,
        selectable=True,
        font_family=family or mono_family(page),
        size=spec.size,
        style=ft.TextStyle(height=round(spec.line / spec.size, 4)),
        **kwargs,
    )
