"""Right-click opens the long-press menu (desktop windows, a mouse or a trackpad on a tablet).

Touch screens open a row's actions with a long press; a mouse has no long press worth the wait, so the
rows that have one also answer a right-click (``GestureDetector.on_secondary_tap``) with the same handler.
:func:`context_menu` wraps the row's *content* (a card's column, a ListTile's title), so the row itself,
its key, ``on_click``, ink and ``on_long_press`` stay as they were: touch is unchanged and a primary click
still reaches the row (a GestureDetector with only secondary-tap callbacks never enters the primary tap's
gesture arena).
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui.components._handlers import call_handler

__all__ = ["context_menu"]


def context_menu(content: Any, handler: Optional[Callable[..., Any]]) -> Any:
    """``content`` in a GestureDetector whose right-click runs ``handler`` (called with the event, like
    ``on_long_press``); ``content`` itself when there is no handler or no content."""
    if handler is None or content is None:
        return content
    detector = ft.GestureDetector(content=content, on_secondary_tap=lambda e: call_handler(handler, e))
    detector.context_menu_handler = handler  # tests and callers can tell the row has one
    return detector
