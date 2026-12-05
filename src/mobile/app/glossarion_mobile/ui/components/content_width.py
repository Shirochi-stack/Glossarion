"""MaxWidthBox: a screen body that stops growing at a maximum width and stays centred (desktop windows).

Flet 1.0.3's ``Container`` has no max-width constraint, so the box holds its content in a Container that is
``expand`` while the room is narrower than the cap and ``width=cap`` (centred in a Row) once it is wider.
The room changes with every resize inside a size class, so the shell calls :func:`refit` from its resize
handler (``AppShell._apply_layout``) and whenever the SidePanel opens or closes: every live box takes the
new room (``main``: the shell's main area; ``page``: a full-screen View, the window width).

``card=True`` (the Welcome flow) draws the capped content as a centred bordered card with a margin, so a
phone column does not stretch across a desktop window; below the cap the content fills the room as before.

On phones and foldables nothing changes: the shell only caps bodies from the wide class on
(``responsive.content_max_width``), and screens with their own cap (Welcome) are narrower than the cap there.
"""

from __future__ import annotations

import weakref
from typing import Any, Optional

import flet as ft

from glossarion_mobile.ui import tokens

__all__ = ["FluidCap", "MaxWidthBox", "refit", "live_boxes", "track"]

_BOXES: "weakref.WeakSet[MaxWidthBox]" = weakref.WeakSet()
#: Other things that follow the room before the boxes do (``track``: a master-detail list pane's width, which
#: the detail pane's box takes off its room)
_FITTERS: "weakref.WeakSet[Any]" = weakref.WeakSet()
#: Space a card keeps around itself (top / bottom and from the window edges) once capped.
CARD_MARGIN = 24


class FluidCap:
    """A cap that grows with the room: ``share`` of it, never below ``base`` nor above ``maximum`` (the Welcome
    card: a phone column on a small window, most of a large desktop display; owner, Flet Mini: "The first page
    of the welcome screen didn't auto fill for my display")."""

    def __init__(self, base: float, share: float, maximum: float) -> None:
        self.base, self.share, self.maximum = float(base), float(share), float(maximum)

    def __call__(self, room: float) -> float:
        return float(max(self.base, min(self.maximum, room * self.share)))

    def __float__(self) -> float:
        return self.base


class MaxWidthBox:
    def __init__(self, content: ft.Control, max_width: Any, *, room: str = "main",
                 available: Optional[float] = None, card: bool = False, key: Optional[str] = None,
                 offset: Any = 0.0) -> None:
        self.content = content
        # a number, or a callable of the room (``FluidCap``)
        self.cap = max_width if callable(max_width) else (float(max_width) if max_width else None)
        self.max_width = float(max_width) if max_width else None
        self.room = room
        # taken off the room (a master-detail detail pane: the master's width); a callable follows a live width
        self._offset = offset if callable(offset) else float(offset or 0)
        self.card = bool(card)
        self.capped = False
        self.inner = ft.Container(content=content, expand=True)
        self.control = ft.Row([self.inner], spacing=0, expand=True, alignment=ft.MainAxisAlignment.CENTER,
                              vertical_alignment=ft.CrossAxisAlignment.STRETCH, key=key)
        self.control._max_width_box = self  # the box lives as long as its control (``refit`` holds it weakly)
        _BOXES.add(self)
        if available is not None:
            self.fit(available, push=False)

    @property
    def offset(self) -> float:
        try:
            return float(self._offset() if callable(self._offset) else self._offset)
        except Exception:
            return 0.0

    def fit(self, available: Optional[float], *, push: bool = True) -> bool:
        """Cap (or release) the content for ``available`` dp of room; True when that changed."""
        try:
            room = float(available or 0) - self.offset
        except (TypeError, ValueError):
            room = 0.0
        margin = 2 * CARD_MARGIN if self.card else 0
        if callable(self.cap):
            self.max_width = float(self.cap(max(0.0, room - margin)))
        capped = bool(self.max_width) and room > self.max_width + margin
        if capped == self.capped and (not capped or self.inner.width == self.max_width):
            return False
        self.capped = capped
        inner = self.inner
        if capped:
            inner.width, inner.expand = self.max_width, False
        else:
            inner.width, inner.expand = None, True
        if self.card:
            inner.border = ft.Border.all(1, ft.Colors.OUTLINE_VARIANT) if capped else None
            inner.border_radius = tokens.RADII["card"] if capped else None
            inner.margin = ft.Margin.symmetric(vertical=CARD_MARGIN) if capped else None
            inner.bgcolor = ft.Colors.SURFACE_CONTAINER_LOWEST if capped else None
            inner.clip_behavior = ft.ClipBehavior.ANTI_ALIAS if capped else None
        if push:
            try:
                self.control.update()
            except Exception:  # not mounted yet (built offscreen) / client gone
                pass
        return True


def refit(*, main: Optional[float] = None, page: Optional[float] = None) -> int:
    """Every tracked fitter, then every live box, takes its new room; returns how many boxes changed."""
    changed = 0
    if main is not None:
        for fitter in list(_FITTERS):
            try:
                fitter.fit_room(main)
            except Exception:  # a fitter whose screen is gone
                pass
    for box in list(_BOXES):
        room = main if box.room == "main" else page
        if room is not None and box.fit(room):
            changed += 1
    return changed


def track(fitter: Any) -> Any:
    """``fitter.fit_room(main)`` runs on every ``refit`` with a main room, before the boxes (held weakly)."""
    _FITTERS.add(fitter)
    return fitter


def live_boxes() -> list:
    return list(_BOXES)
