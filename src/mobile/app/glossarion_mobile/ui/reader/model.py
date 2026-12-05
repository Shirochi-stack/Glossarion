"""Reader model (UI_SPEC §3.11): settings, scopes, CSS overrides, positions, labels.

Pure Python (no Flet, no backend import), host-tested on 3.10+.

Settings
  The desktop reader persists ``epub_reader_font_size`` (14), ``_line_spacing``
  (1.8), ``_theme`` (0 = Dark), ``_font_family`` ("Embedded CSS"), ``_layout``
  (``single_page``), ``_show_raw`` and ``_native_toc`` in ``config.json``
  (epub_library ``EpubReaderDialog.__init__``). The Aa sheet's scope switch
  writes those keys for **All books** (sparse ``MobileConfigStore.set_many``) and
  a per-book override for **This book** (Prefs ``reader_book_settings``).
  Mobile-only switches (follow app theme, tap-zone paging, page-turn animation,
  keep screen on, show progress %, lightweight reader) live in Prefs ``reader_prefs`` and never reach
  ``config.json``. Clamps are the desktop ones: size 8-32 pt
  (``_change_font_size``), spacing 1.0-3.0 (``_on_spacing_changed``).

Layout values are the desktop config values (``LAYOUT_SINGLE = "single_page"``,
``LAYOUT_DOUBLE``, ``LAYOUT_SCROLL``, ``LAYOUT_ALL``). Double page needs a
tablet in landscape (>= 900 dp wide and wider than tall); elsewhere it reads as
Single page without rewriting the saved value.

Positions
  ``capture_hint``/``page_from_hint`` are the desktop proportional page hint
  (``_capture_position_hint``/``_apply_pending_page_hint``: the last page stays
  the last page, otherwise ``round(page / (pages - 1) * (count - 1))``), used for
  Original/Translated/Bilingual switches, saved positions and style changes;
  ``clamp_page`` is ``_clamp_page_for_layout`` (spreads start on even pages).
  The page applies a position where the page count is measured: the shared
  ``reader_doc`` mobile shell starts at ``initial_page`` / ``#f=<fraction>``
  (``bridge.position_fragment``) and the Reader's extras restyle with the hint
  rule above.
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Mapping, Optional, Sequence

__all__ = [
    "BILINGUAL",
    "CONFIG_KEYS",
    "DEFAULTS",
    "FONT_FAMILIES",
    "FONT_SIZE_RANGE",
    "LAYOUT_ALL",
    "LAYOUT_DOUBLE",
    "LAYOUT_LABELS",
    "LAYOUT_SCROLL",
    "LAYOUT_SINGLE",
    "LAYOUTS",
    "LINE_SPACING_RANGE",
    "MOBILE_DEFAULTS",
    "ORIGINAL",
    "Position",
    "READER_MODES",
    "ReaderSettings",
    "TocRow",
    "TRANSLATED",
    "book_percent",
    "capture_hint",
    "chapter_label",
    "clamp_font_size",
    "clamp_line_spacing",
    "clamp_page",
    "coerce_setting",
    "config_updates",
    "CUSTOM_FONT_EXTENSIONS",
    "custom_font_families",
    "double_page_allowed",
    "EMBEDDED_CSS",
    "MARGIN_RANGE",
    "PAGE_TURN_MS",
    "MODE_LABELS",
    "MODE_SHORT_LABELS",
    "effective_layout",
    "font_face_css",
    "font_stack",
    "is_paged",
    "mode_availability",
    "migrate_reader_prefs",
    "percent_for_size",
    "highlight_css",
    "style_preset_choices",
    "preset_stylesheet",
    "page_colours",
    "bar_colours",
    "colour_is_dark",
    "circle_choices",
    "custom_themes",
    "CUSTOM_THEMES_KEY",
    "HIDE_BARS_CHOICES",
    "hide_bars_label",
    "RECENT_STYLES_KEY",
    "remember_style",
    "stored_custom_themes",
    "style_token",
    "theme_dark",
    "theme_list",
    "unique_theme_name",
    "BASE_FONT_SIZE",
    "READER_PREFS_VERSION",
    "override_css",
    "page_from_hint",
    "page_position",
    "py_round",
    "resolve_settings",
    "resume_label",
    "spread_for",
    "theme_for",
    "toc_rows",
]

# ---- layouts and modes -------------------------------------------------------------------

LAYOUT_SCROLL = "scroll"  # one chapter, scrollable
LAYOUT_SINGLE = "single_page"  # one chapter, viewport-paginated
LAYOUT_DOUBLE = "double_page"  # two pages side by side (tablet landscape)
LAYOUT_ALL = "all_scroll"  # all chapters concatenated, scrollable
LAYOUTS = (LAYOUT_SINGLE, LAYOUT_DOUBLE, LAYOUT_SCROLL, LAYOUT_ALL)
LAYOUT_LABELS = {
    LAYOUT_SINGLE: "Single page",
    LAYOUT_DOUBLE: "Double page",
    LAYOUT_SCROLL: "Scroll",
    LAYOUT_ALL: "Scroll all",
}

ORIGINAL = "original"
TRANSLATED = "translated"
BILINGUAL = "bilingual"
READER_MODES = (ORIGINAL, TRANSLATED, BILINGUAL)  # the route's ``mode`` enum
MODE_LABELS = {ORIGINAL: "Original", TRANSLATED: "Translated", BILINGUAL: "Bilingual"}
MODE_SHORT_LABELS = {ORIGINAL: "Orig", TRANSLATED: "Trans", BILINGUAL: "Both"}  # under 400 dp

FONT_SIZE_RANGE = (8, 32)
LINE_SPACING_RANGE = (1.0, 3.0)
EMBEDDED_CSS = "Embedded CSS"

#: Aa › Text font families: the desktop "Embedded CSS" plus generic families that exist on
#: every phone (the desktop combo lists the Windows/macOS system fonts by name); the fonts imported
#: with Tools › Converter › Load Font… follow (``custom_font_families``, served as ``@font-face``).
FONT_FAMILIES = (EMBEDDED_CSS, "Serif", "Sans", "Mono")
#: Font files ``custom_font_families`` lists (output_tools_core.FONT_EXTS).
CUSTOM_FONT_EXTENSIONS = (".ttf", ".otf", ".woff", ".woff2")


def custom_font_families(fonts_dir: str) -> list:
    """Blocking: ``[(family, path)]`` of the imported fonts (the file stem names the family; the first
    file of a stem wins), sorted by family."""
    out: dict = {}
    try:
        names = sorted(os.listdir(fonts_dir), key=str.casefold)
    except (OSError, TypeError):
        return []
    for name in names:
        stem, ext = os.path.splitext(name)
        if ext.lower() not in CUSTOM_FONT_EXTENSIONS:
            continue
        family = _clean_family(stem)
        path = os.path.join(fonts_dir, name)
        if family and family.lower() not in {f.lower() for f in out} and os.path.isfile(path):
            out[family] = path
    return sorted(out.items(), key=lambda item: item[0].casefold())


def _clean_family(text: str) -> str:
    return "".join(c for c in str(text or "") if c not in "'\";{}<>\\").strip()


def font_face_css(family: str, font_faces: Optional[Mapping[str, str]]) -> str:
    """``@font-face`` for an imported family (``font_faces``: family -> served URL), else ''."""
    url = (font_faces or {}).get(family)
    if not url:
        return ""
    return f"@font-face {{ font-family: '{_clean_family(family)}'; src: url('{url}'); font-display: swap; }}"
_FONT_STACKS = {
    "serif": "Georgia, 'Noto Serif', 'Times New Roman', serif",
    "sans": "-apple-system, Roboto, 'Helvetica Neue', 'Noto Sans', Arial, sans-serif",
    "mono": "Menlo, 'Roboto Mono', 'Droid Sans Mono', Consolas, monospace",
}

#: Reader settings stored in config.json (shared with the desktop reader) and their defaults.
CONFIG_KEYS = {
    "font_size": "epub_reader_font_size",
    "line_spacing": "epub_reader_line_spacing",
    "theme": "epub_reader_theme",
    "font_family": "epub_reader_font_family",
    "layout": "epub_reader_layout",
    "show_raw": "epub_reader_show_raw",
    "native_toc": "epub_reader_native_toc",
}
DEFAULTS = {
    "font_size": 14,
    "line_spacing": 1.8,
    "theme": 0,
    "font_family": EMBEDDED_CSS,
    "layout": LAYOUT_SINGLE,
    "show_raw": False,
    "native_toc": False,
}
#: Mobile-only reader switches (Prefs ``reader_prefs``; never written to config.json).
MOBILE_DEFAULTS = {
    "follow_app_theme": False,
    "style_preset": "",  # an interactive style preset forced over the book's own CSS ("" = the Book's own)
    "tap_zones": False,  # pages turn by swiping; a side tap only shows / hides the bars unless this is on
    "page_turn": True,  # slide the page on a turn (UI "Page turn animation"; off under Reduce motion too)
    "keep_screen_on": False,
    "show_progress": True,
    "lightweight": False,
    "margins": 16,  # dp of horizontal page padding (UI_SPEC: 16-20 dp)
    "hide_bars_after": 4,  # seconds without a tap before the bars hide (0: never; ``HIDE_BARS_CHOICES``)
}
MARGIN_RANGE = (8, 40)
#: Settings › Navigation › "Hide bars after": Off, then seconds.
HIDE_BARS_CHOICES = (0, 3, 4, 6, 10)
#: config.json: the reader's own colour themes (``custom_themes``), after the built-in ``READER_THEMES``.
CUSTOM_THEMES_KEY = "epub_reader_custom_themes"
#: Prefs ``reader_prefs``: the theme circles picked last, newest first (``style_token``), for the card's row.
RECENT_STYLES_KEY = "recent_styles"
MAX_RECENT_STYLES = 8
MAX_CUSTOM_THEMES = 40
READER_PREFS_VERSION = 2  # 2: tap-zone paging became opt-in (see ``migrate_reader_prefs``)
BASE_FONT_SIZE = 14  # pt; the text-size control shows the size as a percent of this (14 pt = 100 %)
#: One page turn's slide (the paged page, and a chapter page entering from the side it was turned from).
PAGE_TURN_MS = 260


def clamp_font_size(value: Any) -> int:
    try:
        size = int(round(float(value)))
    except (TypeError, ValueError):
        size = DEFAULTS["font_size"]
    return max(FONT_SIZE_RANGE[0], min(FONT_SIZE_RANGE[1], size))


def clamp_line_spacing(value: Any) -> float:
    try:
        spacing = float(value)
    except (TypeError, ValueError):
        return DEFAULTS["line_spacing"]
    if spacing != spacing:  # NaN
        return DEFAULTS["line_spacing"]
    return round(max(LINE_SPACING_RANGE[0], min(LINE_SPACING_RANGE[1], spacing)), 2)


def _clamp_theme(value: Any, theme_count: int) -> int:
    try:
        index = int(value)
    except (TypeError, ValueError):
        return 0
    return index if 0 <= index < max(1, theme_count) else 0


def _clamp_margin(value: Any) -> int:
    try:
        margin = int(round(float(value)))
    except (TypeError, ValueError):
        margin = MOBILE_DEFAULTS["margins"]
    return max(MARGIN_RANGE[0], min(MARGIN_RANGE[1], margin))


@dataclass(frozen=True)
class ReaderSettings:
    """Effective reader settings for one book (config keys + per-book override + mobile prefs)."""

    font_size: int = DEFAULTS["font_size"]
    line_spacing: float = DEFAULTS["line_spacing"]
    theme: int = DEFAULTS["theme"]
    font_family: str = DEFAULTS["font_family"]
    layout: str = DEFAULTS["layout"]
    show_raw: bool = DEFAULTS["show_raw"]
    native_toc: bool = DEFAULTS["native_toc"]
    follow_app_theme: bool = MOBILE_DEFAULTS["follow_app_theme"]
    style_preset: str = MOBILE_DEFAULTS["style_preset"]
    tap_zones: bool = MOBILE_DEFAULTS["tap_zones"]
    page_turn: bool = MOBILE_DEFAULTS["page_turn"]
    keep_screen_on: bool = MOBILE_DEFAULTS["keep_screen_on"]
    show_progress: bool = MOBILE_DEFAULTS["show_progress"]
    lightweight: bool = MOBILE_DEFAULTS["lightweight"]
    margins: int = MOBILE_DEFAULTS["margins"]
    hide_bars_after: int = MOBILE_DEFAULTS["hide_bars_after"]
    overridden: frozenset = field(default_factory=frozenset)  # keys set for "This book"

    @property
    def embedded_css(self) -> bool:
        return (self.font_family or "").strip() == EMBEDDED_CSS

    def to_dict(self) -> dict:
        data = asdict(self)
        data["overridden"] = sorted(self.overridden)
        return data

    def with_changes(self, **changes: Any) -> "ReaderSettings":
        return replace(self, **changes)


def coerce_setting(key: str, value: Any, theme_count: int = 6) -> Any:
    """One setting value clamped / normalised like the desktop reader does."""
    if key == "font_size":
        return clamp_font_size(value)
    if key == "line_spacing":
        return clamp_line_spacing(value)
    if key == "theme":
        return _clamp_theme(value, theme_count)
    if key == "font_family":
        text = str(value or "").strip()
        return text or EMBEDDED_CSS
    if key == "layout":
        return value if value in LAYOUTS else LAYOUT_SINGLE
    if key == "margins":
        return _clamp_margin(value)
    if key == "style_preset":
        return str(value or "").strip()
    if key == "hide_bars_after":
        try:
            seconds = int(round(float(value)))
        except (TypeError, ValueError):
            return MOBILE_DEFAULTS["hide_bars_after"]
        return seconds if seconds in HIDE_BARS_CHOICES else MOBILE_DEFAULTS["hide_bars_after"]
    return bool(value)


def hide_bars_label(seconds: Any) -> str:
    """"Off" or "4 s" (Settings › Navigation › Hide bars after)."""
    value = coerce_setting("hide_bars_after", seconds)
    return "Off" if value == 0 else f"{value} s"


def resolve_settings(
    config_get: Callable[[str, Any], Any],
    book_overrides: Optional[Mapping[str, Any]] = None,
    mobile_prefs: Optional[Mapping[str, Any]] = None,
    *,
    theme_count: int = 6,
) -> ReaderSettings:
    """Effective settings: per-book override > config.json key > desktop default (+ mobile prefs)."""
    values: dict[str, Any] = {}
    overrides = dict(book_overrides or {})
    for name, key in CONFIG_KEYS.items():
        if name in overrides:
            raw = overrides[name]
        else:
            try:
                raw = config_get(key, DEFAULTS[name])
            except Exception:
                raw = DEFAULTS[name]
            if raw is None:
                raw = DEFAULTS[name]
        values[name] = coerce_setting(name, raw, theme_count)
    mobile = dict(MOBILE_DEFAULTS)
    mobile.update({k: v for k, v in dict(mobile_prefs or {}).items() if k in MOBILE_DEFAULTS})
    for name in MOBILE_DEFAULTS:
        raw = overrides[name] if name in overrides else mobile[name]
        values[name] = coerce_setting(name, raw, theme_count)
    overridden = frozenset(k for k in overrides if k in CONFIG_KEYS or k in MOBILE_DEFAULTS)
    return ReaderSettings(**values, overridden=overridden)


def migrate_reader_prefs(data: Optional[Mapping[str, Any]]) -> Optional[dict]:
    """One-time migration of Prefs ``reader_prefs``: the new dict when it has to be saved, else ``None``.

    Tap-zone paging used to be on by default and turned a page on any side tap. It is off by default
    now, so a stored ``tap_zones: true`` from before this version is dropped once (the reader can turn
    it on again; the choice is kept from then on).
    """
    stored = dict(data or {})
    try:
        version = int(stored.get("version") or 1)
    except (TypeError, ValueError):
        version = 1
    if version >= READER_PREFS_VERSION:
        return None
    stored.pop("tap_zones", None)
    stored["version"] = READER_PREFS_VERSION
    return stored


def percent_for_size(font_size: Any) -> int:
    """The text-size control's value: ``font_size`` pt as a percent of ``BASE_FONT_SIZE``."""
    return int(round(clamp_font_size(font_size) * 100 / BASE_FONT_SIZE))


def config_updates(changes: Mapping[str, Any], *, theme_count: int = 6) -> dict:
    """``{config key: value}`` for the config-backed names in ``changes`` (the "All books" scope)."""
    out = {}
    for name, value in changes.items():
        key = CONFIG_KEYS.get(name)
        if key is not None:
            out[key] = coerce_setting(name, value, theme_count)
    return out


def double_page_allowed(width: Optional[float], height: Optional[float]) -> bool:
    """Double page only on tablets in landscape (>= 900 dp wide and wider than tall)."""
    try:
        w = float(width or 0)
        h = float(height or 0)
    except (TypeError, ValueError):
        return False
    return w >= 900 and w > h


def effective_layout(layout: str, width: Optional[float], height: Optional[float]) -> str:
    if layout == LAYOUT_DOUBLE and not double_page_allowed(width, height):
        return LAYOUT_SINGLE
    return layout if layout in LAYOUTS else LAYOUT_SINGLE


def is_paged(layout: str) -> bool:
    return layout in (LAYOUT_SINGLE, LAYOUT_DOUBLE)


def spread_for(layout: str) -> int:
    return 2 if layout == LAYOUT_DOUBLE else 1


# ---- themes and CSS ------------------------------------------------------------------------


def theme_for(themes: list, settings: ReaderSettings, *, app_dark: Optional[bool] = None) -> dict:
    """The ``READER_THEMES`` entry in use ("Follow app theme" picks Dark / Light by the app's brightness)."""
    if not themes:
        return {"name": "Dark", "bg": "#1e1e1e", "fg": "#d4d4d4", "heading": "#c8c8f0", "link": "#6c9bd2",
                "code_bg": "#252530", "border": "#333333"}
    index = settings.theme
    if settings.follow_app_theme and app_dark is not None:
        wanted = "dark" if app_dark else "light"
        for i, theme in enumerate(themes):
            if str(theme.get("name", "")).strip().lower() == wanted:
                index = i
                break
    if not 0 <= index < len(themes):
        index = 0
    return dict(themes[index])


def font_stack(family: str) -> Optional[str]:
    """CSS font stack for an Aa family (``None`` for Embedded CSS: the book's own CSS decides)."""
    text = (family or "").strip()
    if not text or text == EMBEDDED_CSS:
        return None
    generic = _FONT_STACKS.get(text.lower())
    if generic is not None:
        return generic
    clean = text.replace("'", "").replace('"', "").replace(";", "").replace("{", "").replace("}", "")
    return f"'{clean}', Georgia, 'Noto Serif', serif"


def _css_color(value: Any, fallback: str) -> str:
    text = str(value or "").strip()
    if text.startswith("#") and 4 <= len(text) <= 9 and all(c in "0123456789abcdefABCDEF" for c in text[1:]):
        return text
    return fallback


def _presets() -> Any:
    """The desktop's ``interactive_css_presets`` (bundled with the app; imported when first needed)."""
    import interactive_css_presets

    return interactive_css_presets


def _hex_colour(value: Any) -> Optional[str]:
    """``#rrggbb`` (or ``#rrggbbaa``) for a CSS hex colour, else ``None`` (names, ``rgb()`` and gradients are not read)."""
    text = _css_color(value, "")
    if len(text) in (4, 5):  # #rgb / #rgba
        text = "#" + "".join(c * 2 for c in text[1:])
    return text or None


def _contrast(colour: str) -> str:
    red, green, blue = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#000000" if (red * 299 + green * 587 + blue * 114) / 1000 > 140 else "#ffffff"


def colour_is_dark(colour: Any) -> bool:
    """True for a dark page colour (the one ``_contrast`` gives white text); a colour we cannot read counts as dark."""
    text = _hex_colour(colour)
    return text is None or _contrast(text[:7]) == "#ffffff"


def _mix(colour: str, target: int, amount: float) -> str:
    channels = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(c + (target - c) * amount):02x}" for c in channels)


#: How far the bars move from the page colour: towards white on a dark page, towards black on a light one.
BAR_SHIFT_DARK = 0.07
BAR_SHIFT_LIGHT = 0.05


#: The bars of a theme whose "Use dark interface" flag goes against its page colour (Themes page).
DARK_INTERFACE_BARS = ("#202124", "#e8eaed")
LIGHT_INTERFACE_BARS = ("#f1f3f4", "#202124")


def bar_colours(page: Any, text: Any = None, *, dark: Optional[bool] = None) -> tuple:
    """``(bar colour, icon / text colour)`` for the Reader's bars over a page in ``page`` / ``text``: the page
    colour shifted a little (so the bars still read as bars) and the page's own text colour. Opaque ``#rrggbb``.

    ``dark``: a colour theme's "Use dark interface" flag; when it goes against the page colour (a light page with a
    dark interface) the bars are the plain dark (light) interface colours instead."""
    bg = (_hex_colour(page) or "#1e1e1e")[:7]
    fg = (_hex_colour(text) or _contrast(bg))[:7]
    page_dark = colour_is_dark(bg)
    if dark is not None and bool(dark) != page_dark:
        return DARK_INTERFACE_BARS if dark else LIGHT_INTERFACE_BARS
    return _mix(bg, 255 if page_dark else 0, BAR_SHIFT_DARK if page_dark else BAR_SHIFT_LIGHT), fg


def theme_dark(theme: Mapping[str, Any]) -> bool:
    """A colour theme's interface brightness: its "Use dark interface" flag (custom themes), else its page colour."""
    if isinstance(theme, Mapping) and "dark" in theme:
        return bool(theme.get("dark"))
    return colour_is_dark((theme or {}).get("bg") if isinstance(theme, Mapping) else None)


def _theme_name(value: Any) -> str:
    return " ".join(str(value or "").split())[:40]


def unique_theme_name(names: Sequence[str], base: str = "Custom") -> str:
    """``base``, else ``base 2``, ``base 3``… (case-insensitive against ``names``)."""
    taken = {str(n).casefold() for n in names}
    base = _theme_name(base) or "Custom"
    if base.casefold() not in taken:
        return base
    number = 2
    while f"{base} {number}".casefold() in taken:
        number += 1
    return f"{base} {number}"


def custom_themes(value: Any, builtin_names: Sequence[str] = ()) -> list:
    """The stored ``epub_reader_custom_themes`` list, cleaned: ``[{"name", "bg", "fg", "link", "dark", "custom"}]``
    with readable colours, unique names (a name the built-in themes use gets a number) and at most
    ``MAX_CUSTOM_THEMES``. Anything unreadable is dropped (an older or newer build's value never breaks the Reader)."""
    out: list = []
    names = list(builtin_names)
    for item in value if isinstance(value, (list, tuple)) else ():
        if not isinstance(item, Mapping):
            continue
        bg = (_hex_colour(item.get("bg")) or "")[:7]
        if not bg:
            continue
        fg = (_hex_colour(item.get("fg")) or _contrast(bg))[:7]
        link = (_hex_colour(item.get("link")) or fg)[:7]
        name = unique_theme_name(names, _theme_name(item.get("name")) or "Custom")
        names.append(name)
        dark = bool(item["dark"]) if "dark" in item else colour_is_dark(bg)
        out.append({"name": name, "bg": bg, "fg": fg, "link": link, "heading": fg, "dark": dark, "custom": True,
                    **theme_surfaces(bg)})
        if len(out) >= MAX_CUSTOM_THEMES:
            break
    return out


#: How far a custom theme's code background and border (also the scrollbar thumb) move from its page colour.
CODE_BG_SHIFT = 0.05
BORDER_SHIFT = 0.14


def theme_surfaces(bg: str) -> dict:
    """``code_bg`` / ``border`` for a custom theme, from its page colour (lighter on a dark page, darker on a light
    one), so ``set_theme`` never fills them from the built-in Dark theme on a light custom page."""
    page = (_hex_colour(bg) or "#1e1e1e")[:7]
    target = 255 if colour_is_dark(page) else 0
    return {"code_bg": _mix(page, target, CODE_BG_SHIFT), "border": _mix(page, target, BORDER_SHIFT)}


def stored_custom_themes(themes: Sequence[Mapping[str, Any]]) -> list:
    """What goes to config.json for the custom themes (``custom_themes`` reads it back)."""
    return [{"name": str(t.get("name") or ""), "bg": str(t.get("bg") or ""), "fg": str(t.get("fg") or ""),
             "link": str(t.get("link") or ""), "dark": bool(t.get("dark"))}
            for t in themes if isinstance(t, Mapping) and t.get("custom")]


def theme_list(builtin: Sequence[Mapping[str, Any]], custom: Any) -> list:
    """Every colour theme in index order: the built-in ``READER_THEMES``, then the user's own (``custom_themes``);
    ``epub_reader_theme`` indexes this list (a desktop without the custom themes falls back to its first theme)."""
    base = [dict(t) for t in builtin or ()]
    return base + custom_themes(custom, [str(t.get("name") or "") for t in base])


def theme_change(index: int) -> dict:
    """The change a colour theme pick makes (card circle, Themes page ACTIVE): that theme, no forced interactive style,
    Follow app theme off."""
    return {"theme": int(index), "follow_app_theme": False, "style_preset": ""}


def style_change(name: str) -> dict:
    """The change an interactive style pick makes (card circle, Themes page row); ``''`` is Default."""
    return {"style_preset": str(name or "")}


def default_change(has_book_style: bool) -> dict:
    """The card's Default circle: the book's own style (no forced style) when the book has one, else the first
    built-in colour theme (the plain reader colours)."""
    return style_change("") if has_book_style else theme_change(0)


def shift_theme_index(index: Any, removed: int) -> int:
    """A stored theme choice after the theme at ``removed`` was deleted: the same theme one place down, or the first
    theme when it was the deleted one."""
    try:
        index = int(index)
    except (TypeError, ValueError):
        return 0
    if index == removed:
        return 0
    return index - 1 if index > removed else index


def style_token(kind: str, name: str) -> str:
    """A theme circle's id in the recent list: ``p:<preset>`` (interactive style) or ``t:<colour theme>``."""
    return f"{kind}:{name}"


def remember_style(recent: Sequence[str], token: str) -> list:
    """``token`` first, then the others (no repeats), at most ``MAX_RECENT_STYLES``."""
    out = [token] + [t for t in recent or () if isinstance(t, str) and t != token]
    return out[:MAX_RECENT_STYLES]


def circle_choices(presets: Sequence[Mapping[str, Any]], themes: Sequence[Mapping[str, Any]], settings: "ReaderSettings",
                   *, recent: Sequence[str] = (), count: int = 5, has_book_style: bool = False,
                   default_colours: Optional[tuple] = None, pinned: Sequence[str] = ()) -> list:
    """The settings card's theme circles (no sideways scrolling: ``count`` of them fit): Default (the book's own
    style, else the reader colours) first, then the one in use, the ones picked last (``recent``), then the colour
    themes and the interactive style presets in their order. Each is ``{"kind": "default" | "preset" | "theme",
    "name", "bg", "fg", "index", "selected", "token"}`` (``index``: the preset's / colour theme's place in its list).

    Without a book style, Default stands for the first colour theme (``default_change``), which is then not listed
    again. ``pinned``: the tokens on the row now (while the card is open), kept in their places when the pick is
    among them, so a tapped circle never jumps from under the finger."""
    names = [str(p.get("name") or "") for p in presets]
    active = settings.style_preset if settings.style_preset in names else ""
    theme_index = settings.theme if 0 <= settings.theme < len(themes) else 0
    theme_active = not active and not settings.follow_app_theme and not has_book_style and bool(themes)
    default_is_theme = not has_book_style and bool(themes)  # Default = the first colour theme
    by_token: dict = {}
    for index, preset in enumerate(presets):
        by_token[style_token("p", names[index])] = {"kind": "preset", "name": names[index], "index": index,
                                                     "bg": str(preset.get("bg") or "#808080"),
                                                     "fg": str(preset.get("fg") or "#ffffff")}
    for index, theme in enumerate(themes):
        if index == 0 and default_is_theme:
            continue
        name = str(theme.get("name") or f"Theme {index + 1}")
        by_token.setdefault(style_token("t", name), {"kind": "theme", "name": name, "index": index,
                                                     "bg": str(theme.get("bg") or "#1e1e1e"),
                                                     "fg": str(theme.get("fg") or "#ffffff")})
    picked = ""
    if active:
        picked = style_token("p", active)
    elif theme_active and not (default_is_theme and theme_index == 0):
        picked = style_token("t", str(themes[theme_index].get("name") or f"Theme {theme_index + 1}"))
    shown = [t for t in pinned or () if isinstance(t, str) and t in by_token]
    wanted: list = []
    if shown and (not picked or picked in shown):
        wanted += shown  # the card is open and the pick is on the row: nothing moves
    if picked:
        wanted.append(picked)
    wanted += [t for t in recent or () if isinstance(t, str)]
    wanted += [k for k, v in by_token.items() if v["kind"] == "theme"]
    wanted += [k for k, v in by_token.items() if v["kind"] == "preset"]
    plain = (themes[0] if default_is_theme else themes[theme_index]) if themes else {}
    bg, fg = default_colours or (str(plain.get("bg") or "#1e1e1e"), str(plain.get("fg") or "#ffffff"))
    out = [{"kind": "default", "name": "Default", "index": -1, "bg": bg, "fg": fg, "selected": False, "token": ""}]
    seen: set = set()
    for token in wanted:
        if len(out) >= max(1, int(count)):
            break
        if token in by_token and token not in seen:
            seen.add(token)
            choice = dict(by_token[token], token=token)
            choice["selected"] = (choice["kind"] == "preset" and choice["name"] == active) or (
                choice["kind"] == "theme" and theme_active and choice["index"] == theme_index)
            out.append(choice)
    out[0]["selected"] = not any(c["selected"] for c in out[1:])
    return out


def page_colours(css: str) -> Optional[tuple]:
    """``(page colour, text colour)`` of an interactive style (its ``.glx-book`` rule), or ``None`` when it sets no page colour."""
    page, text = _presets().page_colours(css)
    page, text = _hex_colour(page), _hex_colour(text)
    return (page, text or _contrast(page)) if page else None


def style_preset_choices(config: Optional[Mapping[str, Any]] = None) -> list:
    """The interactive style presets (built-in, then the user's own) as ``[{"name", "bg", "fg"}]``: each preset's
    page colour and text colour, for the theme circles. ``config`` is read for the user's presets."""
    presets = _presets()
    out = []
    for name in presets.preset_names(config):
        css = presets.preset_css(config, name) or ""
        colours = page_colours(presets.stylesheet_text(css)[0])
        out.append({"name": name, "bg": colours[0] if colours else "#808080",
                    "fg": colours[1] if colours else "#ffffff"})
    return out


def preset_stylesheet(config: Optional[Mapping[str, Any]], name: str) -> str:
    """The text a page carries when preset ``name`` is forced over the book's own style (what a book's
    ``glossarion_interactive.css`` would hold); '' for no name or an unknown one."""
    presets = _presets()
    css = presets.preset_css(config, name) if name else None
    return presets.stylesheet_text(css)[0] if css else ""


def highlight_css() -> list:
    """The page rules of the reader's highlights (``annotations.HIGHLIGHT_COLOURS`` at 40 % over the page text,
    a dotted underline on one with a note): part of the live style, so ``applyStyle`` keeps them."""
    from glossarion_mobile.ui.reader.annotations import HIGHLIGHT_COLOURS

    rules = ["mark.glrdr-hl { color: inherit; background: transparent; border-radius: 2px; padding: 0; }",
             'mark.glrdr-hl[data-note] { border-bottom: 2px dotted currentColor; }']
    for name, colour in HIGHLIGHT_COLOURS.items():
        r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
        rules.append(f'mark.glrdr-hl[data-c="{name}"] {{ background: rgba({r}, {g}, {b}, 0.4); }}')
    return rules


def override_css(theme: Mapping[str, Any], settings: ReaderSettings, *, layout: Optional[str] = None,
                 font_faces: Optional[Mapping[str, str]] = None, book_style: bool = False) -> str:
    """The live ``<style id="glrdr-live">`` text: theme colours + typography + page margins.

    Applied with ``GLRDR.applyStyle(css)`` on every Aa change (no reload) and baked into
    every new document, so a re-rendered chapter looks like the live preview.

    ``book_style``: an interactive style is in force: the book's own (``glossarion_interactive.css``) or a
    preset forced over it (``settings.style_preset``). The theme's colours (page, headings, links) are
    left out: this style comes after the style's and its ``!important`` colours would repaint it.
    Typography and margins still follow Aa.
    """
    layout = layout or settings.layout
    bg = _css_color(theme.get("bg"), "#1e1e1e")
    fg = _css_color(theme.get("fg"), "#d4d4d4")
    heading = _css_color(theme.get("heading"), fg)
    link = _css_color(theme.get("link"), fg)
    code_bg = _css_color(theme.get("code_bg"), bg)
    border = _css_color(theme.get("border"), fg)
    px = int(round(settings.font_size * 96 / 72))  # desktop: px = pt * 96 / 72
    spacing = clamp_line_spacing(settings.line_spacing)
    stack = font_stack(settings.font_family)
    margin = _clamp_margin(settings.margins)
    text_target = "#columns" if is_paged(layout) else "body"
    typography = f"font-size: {px}px !important; line-height: {spacing} !important;"
    if stack:
        typography += f" font-family: {stack} !important;"
    rules = [] if book_style else [
        f"html, body {{ background: {bg} !important; color: {fg} !important; }}",
    ]
    face = font_face_css(settings.font_family, font_faces)
    if face:
        rules.insert(0, face)
    rules.append(f"{text_target} {{ {typography} }}")
    if not book_style:
        rules += [
            f"h1, h2, h3, h4, h5, h6 {{ color: {heading} !important; }}",
            f"a {{ color: {link} !important; }}",
            f"code {{ background: {code_bg} !important; }}",
            f"hr {{ border-color: {border} !important; }}",
        ]
    rules.append("mark.glrdr-hit { background: #ffd54f; color: #000; border-radius: 2px; }")
    rules.extend(highlight_css())
    # Page margins never go inside the device's safe area (notches, rounded corners).
    sides = (f"padding-left: max({margin}px, env(safe-area-inset-left)) !important; "
             f"padding-right: max({margin}px, env(safe-area-inset-right)) !important;")
    rules.append(f"{'#content' if is_paged(layout) else 'body'} {{ {sides} }}")
    return "\n".join(rules)


# ---- positions --------------------------------------------------------------------------------


def py_round(value: float) -> int:
    """Python's ``round`` (half to even); the page JS uses the same rule."""
    return int(round(value))


def clamp_page(page: Any, count: Any, spread: int = 1) -> int:
    """``_clamp_page_for_layout``: a valid single page, or a spread start (even page) for double page."""
    try:
        page = int(page)
    except (TypeError, ValueError):
        page = 0
    try:
        count = int(count)
    except (TypeError, ValueError):
        count = 0
    count = max(1, count)
    if spread == 2:
        page = max(0, page - (page % 2))
        last_start = max(0, count - 1)
        last_start -= last_start % 2
        return max(0, min(page, last_start))
    return max(0, min(page, count - 1))


def capture_hint(page: Any, pages: Any) -> dict:
    """``_capture_position_hint``: ``{"last": bool, "fraction": page / (pages - 1)}``."""
    try:
        page = int(page or 0)
        pages = int(pages or 0)
    except (TypeError, ValueError):
        page, pages = 0, 0
    last = pages > 0 and page >= pages - 1
    fraction = max(0.0, min(1.0, page / (pages - 1))) if pages > 1 else 0.0
    return {"last": bool(last), "fraction": float(fraction)}


def page_from_hint(hint: Optional[Mapping[str, Any]], count: Any, spread: int = 1) -> int:
    """``_apply_pending_page_hint``: last page stays last, else ``round(fraction * (count - 1))``."""
    try:
        count = max(1, int(count))
    except (TypeError, ValueError):
        count = 1
    hint = hint or {}
    if hint.get("last"):
        target = count - 1
    elif hint.get("fraction") is not None:
        try:
            fraction = float(hint.get("fraction") or 0.0)
        except (TypeError, ValueError):
            fraction = 0.0
        fraction = 0.0 if fraction != fraction else max(0.0, min(1.0, fraction))
        target = py_round(fraction * (count - 1))
    else:
        target = hint.get("page") or 0
    return clamp_page(target, count, spread)


@dataclass
class Position:
    """Where the reader is: chapter index/href, page within the chapter and its fraction."""

    chapter: int = 0
    href: str = ""
    page: int = 0
    pages: int = 0
    fraction: float = 0.0  # page / (pages - 1) in paged layouts; scroll fraction otherwise
    last: bool = False
    mode: str = TRANSLATED

    def hint(self) -> dict:
        return {"last": bool(self.last), "fraction": float(self.fraction)}

    def to_pref(self) -> dict:
        return {"href": self.href, "fraction": self.fraction, "page": self.page, "mode": self.mode,
                "chapter": self.chapter, "pages": self.pages, "last": self.last}

    @classmethod
    def from_pref(cls, data: Optional[Mapping[str, Any]], filenames: list) -> Optional["Position"]:
        """A saved ``reader_positions`` entry resolved against the book's chapter filenames."""
        if not isinstance(data, Mapping):
            return None
        href = str(data.get("href") or "")
        index = _index_for_href(href, filenames)
        if index is None:
            try:
                index = int(data.get("chapter"))
            except (TypeError, ValueError):
                return None
            if not 0 <= index < len(filenames):
                return None
        try:
            fraction = float(data.get("fraction") or 0.0)
        except (TypeError, ValueError):
            fraction = 0.0
        fraction = 0.0 if fraction != fraction else max(0.0, min(1.0, fraction))
        try:
            page = max(0, int(data.get("page") or 0))
        except (TypeError, ValueError):
            page = 0
        try:
            pages = max(0, int(data.get("pages") or 0))
        except (TypeError, ValueError):
            pages = 0
        mode = data.get("mode") if data.get("mode") in READER_MODES else TRANSLATED
        return cls(chapter=index, href=filenames[index] if index < len(filenames) else href, page=page,
                   pages=pages, fraction=fraction, last=bool(data.get("last")), mode=mode)

    @property
    def at_start(self) -> bool:
        return self.chapter == 0 and self.page == 0 and self.fraction <= 0.0 and not (self.last and self.pages > 1)


def _base(name: Any) -> str:
    return str(name or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def _index_for_href(href: str, filenames: list) -> Optional[int]:
    wanted = _base(href.split("#", 1)[0])
    if not wanted:
        return None
    for index, name in enumerate(filenames):
        if _base(name) == wanted:
            return index
    return None


def book_percent(index: int, fraction: float, total: int) -> int:
    """Whole-book progress (floor), counting the current chapter's fraction."""
    if total <= 0:
        return 0
    value = (max(0, index) + max(0.0, min(1.0, float(fraction or 0.0)))) / float(total)
    return max(0, min(100, int(math.floor(value * 100 + 1e-9))))


_TAG_RE = re.compile(r"<(script|style)\b.*?</\1\s*>|<[^>]+>", re.S | re.I)


def text_weight(html: Any) -> int:
    """How much reading a chapter holds: its visible characters (tags, scripts and spacing left out), at least 1."""
    text = _TAG_RE.sub(" ", str(html or ""))
    return max(1, len(re.sub(r"\s+", "", text)))


def book_pages(weights: Sequence[int], index: int, count: int) -> list:
    """Every chapter's page count for the whole-book page counter: the open chapter's real ``count``, the others
    estimated from their text at the open chapter's pages per character (at least one page each)."""
    weights = [max(1, int(w or 1)) for w in weights]
    if not weights or not 0 <= index < len(weights) or not count:
        return []
    per_char = max(1, int(count)) / float(weights[index])
    pages = [max(1, int(round(w * per_char))) for w in weights]
    pages[index] = max(1, int(count))
    return pages


def book_page(pages: Sequence[int], index: int, page: int) -> int:
    """The 1-based whole-book page of page ``page`` (0-based) of chapter ``index``."""
    if not pages:
        return 1
    index = max(0, min(int(index), len(pages) - 1))
    return int(sum(pages[:index])) + min(pages[index], max(0, int(page or 0)) + 1)


def book_page_target(pages: Sequence[int], number: int) -> tuple:
    """``(chapter index, fraction through it)`` of 1-based whole-book page ``number`` (the slider's release)."""
    if not pages:
        return 0, 0.0
    number = max(1, min(int(number), int(sum(pages))))
    for index, count in enumerate(pages):
        if number <= count:
            return index, ((number - 1) / float(count - 1)) if count > 1 else 0.0
        number -= count
    return len(pages) - 1, 1.0


def page_position(page: int, count: int) -> str:
    """Bottom bar, paged layouts: ``"3/9"`` (1-based; a spread shows its first page)."""
    count = max(1, int(count or 1))
    return f"{min(count, max(0, int(page or 0)) + 1)}/{count}"


def resume_label(display_number: Any, percent: int) -> str:
    """Snackbar text offered on open when a saved position exists."""
    return f"Resume at Ch {display_number} · {percent}%"


def chapter_label(display_number: Any, title: str) -> str:
    title = (title or "").strip()
    return f"{display_number}. {title}" if title else f"Chapter {display_number}"


def mode_availability(*, has_alternate: bool, chapter_has_raw: bool, chapter_has_translation: bool) -> dict:
    """Which of Original / Translated / Bilingual can be chosen for the current chapter.

    Original and Translated exist when the book has a second flavour (an overlay of
    translated responses, a dual raw/compiled path or raw workspace content);
    Bilingual needs both flavours of this chapter.
    """
    return {
        ORIGINAL: bool(has_alternate and chapter_has_raw),
        TRANSLATED: True,
        BILINGUAL: bool(has_alternate and chapter_has_raw and chapter_has_translation),
    }


# ---- chapters drawer rows ---------------------------------------------------------------


@dataclass(frozen=True)
class TocRow:
    chapter: int  # reader chapter index the row opens
    title: str
    number: Any = None  # display number (chapter rows) or None (native TOC rows)
    status: str = ""  # overlay status of that chapter ("" = none)
    fragment: str = ""  # native TOC anchor inside the chapter


def toc_rows(titles: Sequence[str], numbers: Sequence[Any], statuses: Sequence[str],
             native: Optional[Sequence[dict]] = None) -> list[TocRow]:
    """The drawer rows: mapped native TOC entries when given, else one row per chapter."""
    if native:
        rows = []
        for entry in native:
            try:
                index = int(entry.get("chapter_index", 0))
            except (TypeError, ValueError):
                continue
            if not 0 <= index < len(titles):
                continue
            rows.append(TocRow(chapter=index, title=str(entry.get("title") or "Section"),
                               status=statuses[index] if index < len(statuses) else "",
                               fragment=str(entry.get("fragment") or "")))
        return rows
    return [TocRow(chapter=i, title=str(title or ""), number=numbers[i] if i < len(numbers) else i + 1,
                   status=statuses[i] if i < len(statuses) else "") for i, title in enumerate(titles)]


def now() -> float:
    return time.time()
