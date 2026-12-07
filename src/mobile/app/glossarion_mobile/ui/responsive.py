"""Size classes and layout metrics (UI_SPEC §1.1). Pure Python, no Flet import.

| Class       | Width (dp) | Shell                                   | Chat column       |
|-------------|------------|-----------------------------------------|-------------------|
| phone       | < 600      | modal drawer, min(0.8*w, 360) wide      | full, 12 dp gutter|
| large_phone | 600-899    | modal drawer (max 360)                  | max 760, 16 dp    |
| tablet      | >= 900     | persistent 300 dp sidebar + SidePanel   | max 860, 24 dp    |
| wide        | 1200-1599  | 320 dp sidebar, SidePanel can be pinned | max 860, 24 dp    |
| extra_wide  | >= 1600    | 340 dp sidebar, SidePanel can be pinned | max 960, 32 dp    |

``wide`` and ``extra_wide`` are Material 3's *large* and *extra-large* window classes: desktop windows
(Flet Mini) and big tablets. Both lay Settings, the Book page and Manga out master-detail (``SizeClass.wide``,
:func:`is_wide`), cap screen bodies at :func:`content_max_width` (centred, never edge to edge) and use the
desktop :data:`tokens.DENSITY`. Phones, large phones and foldables / tablets (< 1200 dp) keep their layouts.
The live size class (:func:`current_size_class`, set by the shell on every class change, so resizing a
desktop window switches layouts live) picks the density shared components are built with
(:func:`current_density`).

The shell is rebuilt only when the class changes (the composer's output-mode style is
re-applied without a rebuild when only the chat column changes).

The composer's output-mode control sits in its action row (UI_SPEC §2.3 item 3), so it is
sized from the chat column (the composer's own width), not from the window: on tablets the
persistent sidebar takes 300-320 dp and the column is capped at 760 / 860 dp.
``output_row_style`` picks the control for a column width; ``action_row_width`` estimates
the action row (＋ · mode control · token hint · Send) so the rule, and the tests, can check
that the row never overflows.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from glossarion_mobile.ui.chat.output_modes import OUTPUT_MODES  # pure module, no Flet
from glossarion_mobile.ui.tokens import COMPACT_TEXT_SCALE, SIZES, Density, density, gutter

__all__ = [
    "EXTRA_WIDE_MIN",
    "LARGE_PHONE_MIN",
    "TABLET_MIN",
    "WIDE_MIN",
    "Layout",
    "SizeClass",
    "action_row_width",
    "chat_column_width",
    "clamp_pane_width",
    "pane_widths",
    "set_pane_width",
    "content_max_width",
    "current_density",
    "current_size_class",
    "drawer_width",
    "is_wide",
    "layout_for",
    "master_width",
    "mode_control_width",
    "output_row_style",
    "set_current_size_class",
    "size_class_for",
]

LARGE_PHONE_MIN = 600
TABLET_MIN = 900
WIDE_MIN = 1200
EXTRA_WIDE_MIN = 1600

# Composer action row (UI_SPEC §2.3 item 3). Widths in dp; they mirror ui/chat/composer.py
# and ui/chat/output_mode_row.py.
OUTPUT_TOGGLES_MIN = 600  # composer (chat column) width from which the six toggles sit inline
COMPOSER_INSET = 40  # composer margin 8 + padding 12, on both sides
ACTION_ROW_GAP = 4  # Row spacing between ＋ · mode control · pills · token hint · Send
PILL_ROOM = 112  # what the labelled toggles must leave for the option pills (one "Thinking off ×")
TOKEN_HINT_SAMPLE = "≈12.3k tok"  # the widest common token hint (direct_text_rules.token_hint)
MODE_EMOJI_SIZE = 16  # the emoji in the mode chip and in the icon toggles
CHIP_PADDING = (10, 4)  # mode chip visual: left / right padding around emoji + ▾
CHIP_ARROW = 16  # the ▾ icon (an Icon: it does not follow the text scale)
TOGGLE_GAP = 2  # spacing between the six toggles
FULL_TOGGLE_PADDING = 10  # labelled toggle: horizontal padding on each side
_LABEL_MEDIUM = (12, 0.5)  # font size, letter spacing (tokens.TYPE_SCALE["label_medium"])
_LABEL_SMALL = (11, 0.5)  # the token hint


class SizeClass(str, Enum):
    PHONE = "phone"
    LARGE_PHONE = "large_phone"
    TABLET = "tablet"
    WIDE = "wide"
    EXTRA_WIDE = "extra_wide"

    @property
    def persistent_sidebar(self) -> bool:
        return self in (SizeClass.TABLET, SizeClass.WIDE, SizeClass.EXTRA_WIDE)

    @property
    def wide(self) -> bool:
        """Master-detail and capped content widths (>= 1200 dp: Material 3 large and extra-large)."""
        return self in (SizeClass.WIDE, SizeClass.EXTRA_WIDE)

    @property
    def density(self) -> Density:
        return density(self.value)


def is_wide(size_class: Any) -> bool:
    """True for the wide and extra-wide classes; takes a :class:`SizeClass` or its value (screens' handlers
    get either)."""
    value = str(getattr(size_class, "value", size_class) or "")
    return value in (SizeClass.WIDE.value, SizeClass.EXTRA_WIDE.value)


_CURRENT: list = [SizeClass.PHONE]


def set_current_size_class(size_class: Any) -> SizeClass:
    """The shell's live size class (it calls this before it builds or re-arranges for a class)."""
    try:
        value = SizeClass(getattr(size_class, "value", size_class))
    except ValueError:
        value = SizeClass.PHONE
    _CURRENT[0] = value
    return value


def current_size_class() -> SizeClass:
    return _CURRENT[0]


def current_density() -> Density:
    """The density controls built now use (:data:`tokens.DENSITY` of the live size class)."""
    return _CURRENT[0].density


def _width(width: Optional[float]) -> float:
    try:
        return float(width or 0)
    except (TypeError, ValueError):
        return 0.0


def size_class_for(width: Optional[float]) -> SizeClass:
    w = _width(width)
    if w >= EXTRA_WIDE_MIN:
        return SizeClass.EXTRA_WIDE
    if w >= WIDE_MIN:
        return SizeClass.WIDE
    if w >= TABLET_MIN:
        return SizeClass.TABLET
    if w >= LARGE_PHONE_MIN:
        return SizeClass.LARGE_PHONE
    return SizeClass.PHONE


def drawer_width(width: Optional[float]) -> float:
    """Modal drawer width: min(0.8 * w, 360) (phone and large phone)."""
    w = _width(width)
    if w <= 0:
        return float(SIZES["drawer_max"])
    return float(min(0.8 * w, SIZES["drawer_max"]))


#: the persistent panes a drag handle resizes (``set_pane_width``): name -> (min dp, max dp, max share of window)
PANE_LIMITS = {"sidebar": (220, 560, 0.4), "side_panel": (320, 960, 0.5)}
#: the SidePanel's share of a desktop window (wide classes) before the user drags it (owner 2026-12-07: the
#: Chat settings panel was a fixed 380 dp even on a full-screen window)
SIDE_PANEL_SHARE = 0.3
SIDE_PANEL_DEFAULT_MAX = 720
#: what the user dragged a pane to (dp); one per app, like ``_CURRENT``. The shell persists it in Prefs.
_PANE_WIDTHS: dict = {}


def clamp_pane_width(name: str, value: Any, width: Optional[float] = None) -> int:
    """``value`` inside the pane's limits; with a window ``width``, also at most its share of the window."""
    low, high, share = PANE_LIMITS[name]
    w = _width(width)
    if w > 0:
        high = max(low, min(high, int(w * share)))
    return int(max(low, min(high, _width(value))))


def set_pane_width(name: str, value: Optional[Any]) -> None:
    """The width the user dragged a persistent pane to (``None`` forgets it: back to the class default)."""
    if name not in PANE_LIMITS:
        raise KeyError(name)
    if value is None or _width(value) <= 0:
        _PANE_WIDTHS.pop(name, None)
    else:
        _PANE_WIDTHS[name] = clamp_pane_width(name, value)


def pane_widths() -> dict:
    """The dragged widths (a copy), for saving."""
    return dict(_PANE_WIDTHS)


def _sidebar_width(size_class: SizeClass, width: Optional[float] = None) -> int:
    if "sidebar" in _PANE_WIDTHS and size_class.persistent_sidebar:
        return clamp_pane_width("sidebar", _PANE_WIDTHS["sidebar"], width)
    if size_class is SizeClass.EXTRA_WIDE:
        return SIZES["sidebar_extra_wide"]
    return SIZES["sidebar_wide"] if size_class is SizeClass.WIDE else SIZES["sidebar"]


def _side_panel_width(size_class: SizeClass, width: Optional[float] = None) -> int:
    """380 dp on tablets and smaller desktop windows (a 1300 dp window keeps its 600 dp chat column); on an
    extra-wide window (a full-screen desktop) it grows with the window (``SIDE_PANEL_SHARE``) until dragged."""
    if "side_panel" in _PANE_WIDTHS and size_class.persistent_sidebar:
        return clamp_pane_width("side_panel", _PANE_WIDTHS["side_panel"], width)
    base = SIZES["side_panel"]
    if size_class is not SizeClass.EXTRA_WIDE:
        return base
    return int(max(base, min(_width(width) * SIDE_PANEL_SHARE, SIDE_PANEL_DEFAULT_MAX)))


def _chat_max(size_class: SizeClass) -> Optional[int]:
    """The chat column's cap: a phone fills the screen, a large phone / foldable / tablet keeps a centred column,
    and a desktop window (the wide classes) fills the main area too (owner 2026-12-06, Flet Mini: the chat
    "doesn't fully expand on desktop")."""
    if size_class in (SizeClass.PHONE, SizeClass.WIDE, SizeClass.EXTRA_WIDE):
        return None
    if size_class is SizeClass.LARGE_PHONE:
        return SIZES["large_phone_chat_max"]
    return SIZES["chat_max"]


def content_max_width(size_class: Any) -> Optional[int]:
    """The widest a screen body grows in the main area: no cap on any class (owner 2026-12-06, Flet Mini: Tools
    and the other screens "don't fully expand on desktop"; they were centred at 1040 / 1240 dp). Screens with
    their own cap (Welcome: 70 % of the window; a Settings section page) keep it."""
    return None


#: the share of the main area a master-detail list pane takes once that is more than the class's base width
MASTER_SHARE = 0.3


def master_width(size_class: Any, room: Optional[float] = None) -> int:
    """The list pane of a master-detail screen (Settings categories, the Book page Overview, Manga Files).

    ``room``: the main area the two panes share. The pane then grows with the window (``MASTER_SHARE`` of it,
    up to ``SIZES["master_max"]``) instead of staying at the class's base width while the detail pane takes
    every extra dp (owner, Flet Mini: "a fat 3rd column in the settings" that squeezed the others)."""
    value = str(getattr(size_class, "value", size_class) or "")
    base = SIZES["master_extra_wide"] if value == SizeClass.EXTRA_WIDE.value else SIZES["master_wide"]
    share = _width(room) * MASTER_SHARE
    return int(max(base, min(share, SIZES["master_max"])))


def chat_column_width(width: Optional[float], *, side_panel: bool = False) -> float:
    """The chat column (the composer's width with its margins) for a window width: the window
    minus the persistent sidebar on tablets (and the 380 dp SidePanel while it is open,
    ``side_panel``), capped at the class's chat max."""
    w = _width(width)
    size_class = size_class_for(w)
    if size_class.persistent_sidebar:
        window = w
        w -= _sidebar_width(size_class, window)
        if side_panel:
            w -= _side_panel_width(size_class, window)
    chat_max = _chat_max(size_class)
    return float(max(0.0, min(w, chat_max) if chat_max is not None else w))


# ---- action-row estimate ---------------------------------------------------------------------


def _glyph_em(ch: str) -> float:
    """Rough advance of one character in em (Roboto; emoji are wider, joiners take no room)."""
    code = ord(ch)
    if code in (0xFE0F, 0x200D):
        return 0.0
    if code >= 0x1F000 or 0x2600 <= code <= 0x27BF:
        return 1.25
    if ch == " ":
        return 0.28
    if ch.isupper() or ch in "mw":
        return 0.68
    return 0.56


def _text_width(text: str, size: float, text_scale: float, letter_spacing: float = 0.0) -> float:
    return sum(_glyph_em(ch) * size * text_scale + letter_spacing for ch in text if _glyph_em(ch))


def mode_control_width(style: str, text_scale: float = 1.0) -> float:
    """Estimated width of the output-mode control inside the action row (``OutputModeRow`` inline).

    ``chip``: the active mode's emoji + ▾ in one 48 dp target; ``icons``: six 48 dp toggles;
    ``full``: six toggles that also show their label ("📝 Text"); no "Output:" label inline.
    """
    hit = SIZES["hit_target"]
    emoji = max(_text_width(mode.emoji, MODE_EMOJI_SIZE, text_scale) for mode in OUTPUT_MODES)
    if style == "chip":
        return max(float(hit), CHIP_PADDING[0] + emoji + CHIP_ARROW + CHIP_PADDING[1])
    gaps = TOGGLE_GAP * (len(OUTPUT_MODES) - 1)
    if style == "full":
        size, spacing = _LABEL_MEDIUM
        return gaps + sum(
            2 * FULL_TOGGLE_PADDING + _text_width(f"{mode.emoji} {mode.label}", size, text_scale, spacing)
            for mode in OUTPUT_MODES
        )
    return gaps + len(OUTPUT_MODES) * max(float(hit), emoji + 8)


def action_row_width(style: str, text_scale: float = 1.0, *, token_hint: str = TOKEN_HINT_SAMPLE) -> float:
    """Estimated width of the action row's fixed children for a mode-control style.

    ＋ (48) · mode control · [pills: flexible, 0 here] · token hint · Send (48), with the row's
    gaps. The token hint hides at >= 160% text scale (UI_SPEC §7.5), as the composer does.
    """
    hit = SIZES["hit_target"]
    widths = [float(hit), mode_control_width(style, text_scale), 0.0, float(hit)]
    if token_hint and text_scale < COMPACT_TEXT_SCALE:
        size, spacing = _LABEL_SMALL
        widths.insert(3, _text_width(token_hint, size, text_scale, spacing))
    return sum(widths) + ACTION_ROW_GAP * (len(widths) - 1)


def output_row_style(width: Optional[float], text_scale: float = 1.0) -> str:
    """How the composer's output-mode control renders for a chat-column width (§2.3 width rules).

    ``"chip"``: one compact chip (active emoji + ▾) that opens a menu of the six modes
    (< 600 dp, or text scale >= 160%);
    ``"icons"``: the six icon toggles inline in the action row (from 600 dp);
    ``"full"``: toggles that also show their text label, once they fit next to ＋, the token
    hint, Send and room for one option pill (about 810 dp at 100% text: wide screens and
    tablets from about 1110 dp).

    The ＋ sheet's row shows ``"chip"`` as the six icon toggles (``OutputModeRow(inline=False)``).
    """
    w = _width(width)
    if text_scale >= COMPACT_TEXT_SCALE or w < OUTPUT_TOGGLES_MIN:
        return "chip"
    room = w - COMPOSER_INSET
    if action_row_width("full", text_scale) + PILL_ROOM <= room:
        return "full"
    if action_row_width("icons", text_scale) <= room:
        return "icons"
    return "chip"


@dataclass(frozen=True)
class Layout:
    size_class: SizeClass
    width: float
    gutter: int
    drawer_width: float
    sidebar_width: int
    chat_max_width: Optional[int]
    side_panel_width: int
    output_row: str
    compact_text: bool
    chat_width: float = 0.0  # the chat column (``chat_column_width``); ``output_row`` is picked for it
    text_scale: float = 1.0  # the effective text scale the layout was computed for
    side_panel: bool = False  # the tablet SidePanel was open (``chat_width`` excludes it)
    content_max_width: Optional[int] = None  # screen bodies (``content_max_width``)

    @property
    def persistent_sidebar(self) -> bool:
        return self.size_class.persistent_sidebar

    @property
    def wide(self) -> bool:
        """Master-detail layouts (Settings, Book page, Manga; UI_SPEC §1.1): wide and extra wide."""
        return self.size_class.wide

    @property
    def density(self) -> Density:
        return self.size_class.density


def layout_for(width: Optional[float], text_scale: float = 1.0, *, side_panel: bool = False) -> Layout:
    """The layout for a window width and the effective text scale (app × system,
    ``ui.text_scale``). ``side_panel``: the tablet SidePanel is open, so the chat column (and the
    composer's output-mode style) is narrower; the size class never depends on it."""
    w = _width(width)
    size_class = size_class_for(w)
    column = chat_column_width(w, side_panel=side_panel)
    return Layout(
        size_class=size_class,
        width=w,
        gutter=gutter(size_class.value),
        drawer_width=drawer_width(w),
        sidebar_width=_sidebar_width(size_class, w),
        chat_max_width=_chat_max(size_class),
        side_panel_width=_side_panel_width(size_class, w),
        output_row=output_row_style(column, text_scale),
        compact_text=text_scale >= COMPACT_TEXT_SCALE,
        chat_width=column,
        text_scale=float(text_scale or 1.0),
        side_panel=bool(side_panel and size_class.persistent_sidebar),
        content_max_width=content_max_width(size_class),
    )
