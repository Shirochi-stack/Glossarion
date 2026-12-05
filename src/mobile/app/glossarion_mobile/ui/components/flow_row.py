"""FlowRow: a row of chips that scrolls sideways on phones and wraps onto more lines on wider windows.

A phone's chip rows (Settings' Modified · Locked · Advanced · Save · Backup · Move, the Log's filters, the API key
pools, the model sheet's chips) scroll sideways: a swipe moves them and nothing is drawn for it. On a desktop
window Flutter draws a horizontal scroll bar under such a row as soon as it overflows its pane, although the window
has room for a second line (owner, Flet Mini on Windows: "Unnecessary horizontal scroll bar. Desktop has enough
space to fit all contents"). From the tablet class on (>= 900 dp: tablets, unfolded foldables, desktop windows)
the same row wraps instead.

:func:`flow_row` builds the row for the live size class (``responsive.current_size_class``); the shell calls
:func:`reflow` when the class changes (``AppShell._apply_class``), so a resized window switches every live row.
:func:`set_flow` applies the rule to a Row that was built elsewhere (a Row a shared component already made).
"""

from __future__ import annotations

import weakref
from typing import Any, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.responsive import SizeClass, current_size_class

__all__ = ["flow_row", "live_rows", "reflow", "set_flow", "wraps"]

_ROWS: "weakref.WeakSet[ft.Row]" = weakref.WeakSet()


def wraps(size_class: Any = None) -> bool:
    """True from the tablet class on (a persistent sidebar: >= 900 dp), where chip rows wrap."""
    if size_class is None:
        size_class = current_size_class()
    try:
        value = SizeClass(getattr(size_class, "value", size_class))
    except ValueError:
        return False
    return value.persistent_sidebar


def set_flow(row: ft.Row, size_class: Any = None, *, run_spacing: Optional[float] = None) -> ft.Row:
    """Make ``row`` wrap (wide classes) or scroll sideways (phones) and keep it following the class."""
    wrap = wraps(size_class)
    row.wrap = wrap
    row.scroll = None if wrap else ft.ScrollMode.AUTO
    if run_spacing is not None:
        row.run_spacing = run_spacing
    elif row.run_spacing is None:
        row.run_spacing = row.spacing
    _ROWS.add(row)
    return row


def flow_row(controls: Sequence[ft.Control] = (), *, spacing: float = 6, run_spacing: Optional[float] = None,
             **kwargs: Any) -> ft.Row:
    """A chip row that wraps on wide classes and scrolls sideways on phones (module docstring)."""
    row = ft.Row(list(controls), spacing=spacing, run_spacing=spacing if run_spacing is None else run_spacing,
                 **kwargs)
    return set_flow(row)


def reflow(size_class: Any = None) -> int:
    """Every live flow row follows ``size_class`` (default: the live one); returns how many changed."""
    wrap = wraps(size_class)
    changed = 0
    for row in list(_ROWS):
        if bool(row.wrap) == wrap:
            continue
        row.wrap = wrap
        row.scroll = None if wrap else ft.ScrollMode.AUTO
        changed += 1
        try:
            row.update()
        except Exception:  # not mounted (built offscreen, tests) / client gone
            pass
    return changed


def live_rows() -> list:
    return list(_ROWS)
