"""Design tokens (UI_SPEC §6): colours, type scale, spacing, radii, sizes, motion.

Pure data, no Flet import, so host tests and non-UI code can read it. ``theme.py``
turns these into ``ft.Theme`` objects and resolves the theme-role references
(``"role:outline"``) to ``ft.Colors`` values.

Flet themes have no custom colour roles, so the semantic colours (success,
warning, info, locked) and the status palette are app constants keyed by
brightness: ``(light, dark)`` pairs. Status is always rendered as icon + text +
colour, never colour alone (§6.1 rule), hence ``STATUS_STYLES`` carries an icon
name and a label for every status.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional, Union

__all__ = [
    "ACCENTS",
    "AMOLED",
    "COMPACT_TEXT_SCALE",
    "DENSITY",
    "Density",
    "MONO_FAMILIES",
    "MOTION",
    "RADII",
    "SEED_COLOR",
    "SEMANTIC_COLORS",
    "SIZES",
    "SPACING",
    "STATUS_PALETTE",
    "STATUS_STYLES",
    "TERTIARY_LIGHT",
    "SECONDARY_HINT",
    "TYPE_SCALE",
    "LOG_STYLE",
    "MONO_STYLE",
    "RIBBON_STYLE",
    "TypeStyle",
    "StatusStyle",
    "density",
    "gutter",
    "mono_family",
    "semantic_color",
    "status_color",
    "status_style",
]

# --------------------------------------------------------------------------
# Colour (§6.1)
# --------------------------------------------------------------------------

SEED_COLOR = "#E18F98"  # "Halgakos Rose": measured from assets/Halgakos.png
TERTIARY_LIGHT = "#5B3D57"  # "Horn Plum": tertiary override in the light theme; brand ink
SECONDARY_HINT = "#404765"  # "Skirt Navy": secondary hint

GOLD_ACCENT = "#D7BC6D"

ACCENTS = {
    "halgakos_rose": SEED_COLOR,
    "desktop_blue": "#5A9FD4",  # Direct Text accent
    "library_violet": "#6C63FF",
    "gold": GOLD_ACCENT,
}

#: The Gold accent's dark palette (owner 2026-12-07): the dark theme takes these colours as they are instead of
#: tones generated from the seed; the light theme is seeded with the gold. Material roles:
GOLD_DARK = {
    "surface": "#1B1D21",                    # main background
    "surface_container_lowest": "#0E0F12",   # sidebar, drawer and side panel (theme.pane_bgcolor)
    "surface_container_low": "#232528",      # panels and cards
    "surface_container": "#232528",
    "surface_container_high": "#3E4046",     # selected and hover backgrounds
    "surface_container_highest": "#3E4046",
    "secondary_container": "#3E4046",
    "on_secondary_container": "#FCFCFC",
    "on_surface": "#FCFCFC",                 # main text
    "on_surface_variant": "#C3C6CB",         # secondary text
    "primary": GOLD_ACCENT,                  # gold accent and primary buttons
    "on_primary": "#1B1D21",
    "primary_container": "#5C4E22",
    "on_primary_container": "#F5E3AE",
    "secondary": "#75DBFF",                  # blue links and secondary accents
    "on_secondary": "#0E0F12",
    "tertiary": "#A0D5AB",                   # green success indicators
    "on_tertiary": "#0E0F12",
    "outline_variant": "#5F646D",            # borders
    "outline": "#9EA2A9",                    # input borders
}

# AMOLED dark: surfaces forced to pure black / near black.
AMOLED = {
    "surface": "#000000",
    "surface_container_lowest": "#000000",
    "surface_container_low": "#0A0A0A",
    "surface_container": "#0A0A0A",
    "scaffold": "#000000",
}

ColorPair = tuple[str, str]  # (light, dark)

SEMANTIC_COLORS: dict[str, ColorPair] = {
    "success": ("#2E7D4F", "#6FD49A"),
    "warning": ("#B26A00", "#FFB74D"),
    "info": ("#0E7C8C", "#5FD0DF"),
    "locked": ("#7C3AED", "#B388FF"),  # desktop purple lock
    # AI prompt placeholders marked like links (UI_SPEC §5.5): the desktop's link blues
    # (qt_widget_helpers PLACEHOLDER_LINK_COLOR_ON_LIGHT / PLACEHOLDER_LINK_COLOR)
    "link": ("#1F5FA8", "#5A9FD4"),
}

# A palette entry is a (light, dark) pair, "semantic:<name>" or "role:<flet color role>".
PaletteValue = Union[ColorPair, str]

STATUS_PALETTE: dict[str, PaletteValue] = {
    "completed": ("#2E7D4F", "#27AE60"),  # success; #27AE60 = desktop dark parity
    "merged": ("#0E7C8C", "#17A2B8"),  # info; #17A2B8 = desktop parity
    "in_progress": ("#F59E0B", "#F59E0B"),
    "pending": "role:outline",
    "not_translated": ("#2B6CB0", "#7FB2F0"),
    "not_refined": ("#8A63D2", "#B79CFF"),
    "no_tts": ("#8A63D2", "#B79CFF"),
    "refine_failed": ("#7F5F00", "#D8B24A"),
    "failed": "role:error",
    "qa_failed": "role:error",
    "skipped": ("#9AA0A6", "#9AA0A6"),
    "cooling": "semantic:warning",
    "disabled": "role:outlineVariant",
    # Job / generic states used by chips and the JobStrip
    "running": ("#F59E0B", "#F59E0B"),
    "queued": "role:outline",
    "done": "semantic:success",
    "stopped": "semantic:warning",
    "interrupted": "semantic:warning",
    "info": "semantic:info",
    "locked": "semantic:locked",
}


class StatusStyle(NamedTuple):
    icon: str  # Material icon name (ft.Icons member)
    label: str


# Default icon + label per status. Labels for Progress/Library statuses come from
# progress_core.present in U5; these are the generic fallbacks.
STATUS_STYLES: dict[str, StatusStyle] = {
    "completed": StatusStyle("CHECK_CIRCLE", "Completed"),
    "merged": StatusStyle("CALL_MERGE", "Merged"),
    "in_progress": StatusStyle("HOURGLASS_TOP", "In Progress"),
    "pending": StatusStyle("SCHEDULE", "Pending"),
    "not_translated": StatusStyle("TRANSLATE", "Not Translated"),
    "not_refined": StatusStyle("AUTO_FIX_OFF", "Not Refined"),
    "no_tts": StatusStyle("VOLUME_OFF", "No TTS"),
    "refine_failed": StatusStyle("AUTO_FIX_HIGH", "Refine Failed"),
    "failed": StatusStyle("ERROR", "Failed"),
    "qa_failed": StatusStyle("REPORT", "QA Failed"),
    "skipped": StatusStyle("SKIP_NEXT", "Skipped"),
    "cooling": StatusStyle("AC_UNIT", "Cooling"),
    "disabled": StatusStyle("BLOCK", "Disabled"),
    "running": StatusStyle("PLAY_CIRCLE", "Running"),
    "queued": StatusStyle("QUEUE", "Queued"),
    "done": StatusStyle("TASK_ALT", "Done"),
    "stopped": StatusStyle("STOP_CIRCLE", "Stopped"),
    "interrupted": StatusStyle("RESTART_ALT", "Interrupted"),
    "info": StatusStyle("INFO_OUTLINE", "Info"),
    "locked": StatusStyle("LOCK", "Locked"),
}


def semantic_color(role: str, dark: bool) -> str:
    light_value, dark_value = SEMANTIC_COLORS[role]
    return dark_value if dark else light_value


def status_color(status: str, dark: bool) -> str:
    """Hex colour or ``"role:<flet role>"`` for ``status`` (unknown -> outline role)."""
    value = STATUS_PALETTE.get(status, "role:outline")
    if isinstance(value, tuple):
        return value[1] if dark else value[0]
    if value.startswith("semantic:"):
        return semantic_color(value.split(":", 1)[1], dark)
    return value


def status_style(status: str) -> StatusStyle:
    return STATUS_STYLES.get(status, StatusStyle("INFO_OUTLINE", status.replace("_", " ").title()))


# --------------------------------------------------------------------------
# Typography (§6.2): size / line height (sp) / weight
# --------------------------------------------------------------------------


class TypeStyle(NamedTuple):
    size: float
    line: float
    weight: int
    letter_spacing: Optional[float] = None


TYPE_SCALE: dict[str, TypeStyle] = {
    "headline_small": TypeStyle(22, 28, 600),
    "title_large": TypeStyle(18, 24, 600),
    "title_medium": TypeStyle(16, 22, 600),
    "title_small": TypeStyle(14, 20, 600),
    "body_large": TypeStyle(15, 22, 400),
    "body_medium": TypeStyle(14, 20, 400),
    "body_small": TypeStyle(12, 16, 400),
    "label_large": TypeStyle(14, 20, 600),
    "label_medium": TypeStyle(12, 16, 600),
    "label_small": TypeStyle(11, 14, 500),
}
RIBBON_STYLE = TypeStyle(10, 12, 700, 0.6)  # caps
MONO_STYLE = TypeStyle(13, 18, 400)  # code, editors, error text
# log lines (owner, post-U8 device test): LogConsole, the log-file viewer, the env-check lines and
# the Reader live thinking/log pane, in the mono family through ``theme.log_text``. A fixed sp
# size: the system font scale still multiplies it, Appearance › Text size does not.
LOG_STYLE = TypeStyle(8, 11, 400)

MONO_FAMILIES = {
    "android": "monospace",
    "ios": "Menlo",
    "macos": "Menlo",
    "windows": "Consolas",
    "linux": "monospace",
}


def mono_family(platform: Optional[str]) -> str:
    return MONO_FAMILIES.get(str(platform or "").lower(), "monospace")


# Text scale at which compact fallbacks kick in (§7.5: subtitle -> model only,
# output-mode row icons only, option pills -> "Options (n)").
COMPACT_TEXT_SCALE = 1.6

# --------------------------------------------------------------------------
# Spacing, radii, sizes, motion (§6.3)
# --------------------------------------------------------------------------

SPACING = {
    "none": 0,
    "xxs": 2,
    "xs": 4,
    "sm": 8,
    "md": 12,
    "lg": 16,
    "xl": 20,
    "xxl": 24,
    "xxxl": 32,
    "card_padding": 12,
    "sheet_padding": 16,
    "list_item_v": 8,
    "list_item_h": 12,
}

RADII = {
    "badge": 6,
    "chip": 8,
    "field": 8,
    "cover": 8,
    "card": 12,
    "tile": 12,
    "job_strip": 12,
    "plan_card": 16,
    "user_file_card": 16,
    "bubble": 18,
    "sheet": 20,
    "composer": 24,
    "full": 999,
}

SIZES = {
    "hit_target": 48,  # minimum touch target everywhere (§0 item 4)
    "icon_button_visual": 40,
    "send_visual": 40,
    "chip": 32,
    "composer_chip": 28,
    "app_bar": 56,
    "composer_row": 40,
    "row_one_line": 48,
    "row_two_line": 60,
    "chapter_row_min": 64,
    "drawer_row_visual": 44,
    "drawer_header": 56,
    "drawer_footer": 56,
    "drawer_max": 360,
    "job_strip": 44,
    "bottom_bar": 64,
    "sidebar": 300,
    "sidebar_wide": 320,
    "sidebar_extra_wide": 340,
    "side_panel": 380,
    "chat_max": 860,
    "large_phone_chat_max": 760,
    "chat_max_extra_wide": 960,
    "content_max_wide": 1040,  # screen bodies on desktop windows (responsive.content_max_width)
    "content_max_extra_wide": 1240,
    "master_wide": 300,  # master-detail list pane (responsive.master_width)
    "master_extra_wide": 340,
    "master_max": 440,  # the list pane grows with the window up to this (responsive.master_width(room=...))
    "settings_page_max": 880,  # a Settings section page's cards (the compact reference: ~860)
    "settings_page_max_wide": 1080,  # ... grown with a wide detail pane (settings_home.SETTINGS_PAGE_SHARE)
    "dialog_max": 560,
    "avatar_small": 28,
    "empty_state_art": 64,
}

MOTION = {
    "state_ms": 150,
    "sheet_ms": 200,
    "send_morph_ms": 200,
    "route_ms": 250,
}

_GUTTERS = {"phone": 12, "large_phone": 16, "tablet": 24, "wide": 24, "extra_wide": 32}


def gutter(size_class: str) -> int:
    """Page gutter for a size class value (``responsive.SizeClass``)."""
    return _GUTTERS.get(str(getattr(size_class, "value", size_class)), 12)


# --------------------------------------------------------------------------
# Density (compact settings look, owner 2026-12-04): one table per size class
# --------------------------------------------------------------------------


class Density(NamedTuple):
    """Spacing and type sizes of the shared rows, cards and lists for one size class.

    The look follows the owner's compact reference: grouped settings in rounded bordered cards with a
    small bold header, thin dividers between rows, a title and a one-line grey description on the left
    and the control on the right. Phones stay touch-sized (rows never under 48 dp, icon buttons keep
    ``SIZES["hit_target"]``); foldables and tablets sit in between; desktop windows (wide, extra wide)
    are the most compact and get the widest padding.
    """

    name: str
    row_min: int  # a setting / list row with its description
    row_v: int  # vertical padding inside a row
    row_h: int  # horizontal padding inside a row (and a card header)
    card_padding: int  # padding of a card whose children are not divided rows
    card_gap: int  # space between cards in a list
    header_v: int  # vertical padding of a card's header strip
    title_size: int  # card header
    body_size: int  # row title
    desc_size: int  # row description
    nav_row: int  # a row of a navigation list (Settings categories, the sidebar)


DENSITY: dict[str, Density] = {
    "phone": Density("touch", row_min=48, row_v=4, row_h=12, card_padding=10, card_gap=10, header_v=8,
                     title_size=13, body_size=14, desc_size=12, nav_row=48),
    "large_phone": Density("touch", row_min=48, row_v=4, row_h=14, card_padding=10, card_gap=10, header_v=8,
                           title_size=13, body_size=14, desc_size=12, nav_row=48),
    "tablet": Density("medium", row_min=48, row_v=6, row_h=16, card_padding=12, card_gap=12, header_v=10,
                      title_size=13, body_size=14, desc_size=12, nav_row=44),
    "wide": Density("desktop", row_min=48, row_v=8, row_h=20, card_padding=12, card_gap=16, header_v=10,
                    title_size=13, body_size=14, desc_size=12, nav_row=38),
    "extra_wide": Density("desktop", row_min=50, row_v=9, row_h=20, card_padding=14, card_gap=16, header_v=11,
                          title_size=13, body_size=14, desc_size=12, nav_row=40),
}


def density(size_class: Any) -> Density:
    """The :class:`Density` of a size class (enum or value); unknown classes get the phone's."""
    return DENSITY.get(str(getattr(size_class, "value", size_class) or ""), DENSITY["phone"])
