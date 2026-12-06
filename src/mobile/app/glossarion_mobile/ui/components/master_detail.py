"""MasterDetail (UI_SPEC §1.1, §5.1): list pane + detail pane at >= 1200 dp.

Wide screens lay Settings (sections | section page), the Book page (Overview | Chapters ·
Glossary · Output) and Manga (Files | Editor · Settings) out side by side. Narrower classes
keep the single pane the screen always had: ``show_detail`` then returns False and the caller
navigates as before.

``control`` is a Container whose content is either the master alone or
``Row[master (fixed width), detail (expand)]``; ``set_two_pane`` swaps it when the size class
changes (``Screen.apply_size_class``) without rebuilding the master or the detail. The detail
pane has a title row (title · actions) over the content; replacing the detail runs the previous
detail's ``on_close`` (a section page disposes). Each detail gets a fresh wrapper key: Flet
1.0.3 freezes a subtree re-rendered under the key of the one it replaces.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import motion, tokens

__all__ = ["MASTER_WIDTH", "MasterDetail"]

log = logging.getLogger("glossarion.ui")

MASTER_WIDTH = 380


class MasterDetail:
    def __init__(
        self,
        master: ft.Control,
        *,
        placeholder: Optional[ft.Control] = None,
        two_pane: bool = False,
        master_width: float = MASTER_WIDTH,
        key: str = "md",
        fluid: bool = False,
        collapse_empty: bool = False,
    ) -> None:
        self.master = master
        #: two panes, nothing shown yet: the list takes the whole width and the detail pane (its placeholder) is
        #: left out until ``show_detail`` (owner 2026-12-06, Flet Mini Settings: no empty right pane)
        self.collapse_empty = bool(collapse_empty)
        self.placeholder = placeholder or ft.Container()
        self.master_width = float(master_width)
        #: the list pane follows the main area on every resize (``responsive.master_width(room=...)``), so the
        #: detail pane does not take every extra dp of a wide window (``fit_room``, run by ``content_width.refit``)
        self.fluid = bool(fluid)
        if self.fluid:
            from glossarion_mobile.ui.components import content_width

            content_width.track(self)
        self.key = key
        self.two_pane = bool(two_pane)
        self.detail: Optional[ft.Control] = None
        self.detail_owner: Any = None
        self.detail_title = ""
        self._on_close: Optional[Callable[[], Any]] = None
        self.shown = 0
        self.title_text = ft.Text("", theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                                  expand=True, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS)
        self.actions_row = ft.Row([], spacing=0, tight=True)
        #: an optional bar under the detail (Settings: "Auto-saved" · Backups · Reset section)
        self.footer = ft.Container(visible=False, border=ft.Border.only(top=ft.BorderSide(1, ft.Colors.OUTLINE_VARIANT)),
                                   padding=ft.Padding.symmetric(horizontal=16, vertical=8))
        self.header = ft.Container(
            content=ft.Row([self.title_text, self.actions_row], spacing=4,
                           vertical_alignment=ft.CrossAxisAlignment.CENTER),
            padding=ft.Padding.only(left=16, right=4, top=4, bottom=4),
            visible=False,
        )
        self.switcher = ft.AnimatedSwitcher(
            content=self.placeholder,
            duration=motion.duration(tokens.MOTION["state_ms"]),
            reverse_duration=motion.duration(tokens.MOTION["state_ms"]),
            transition=ft.AnimatedSwitcherTransition.FADE,
            expand=True,
        )
        self.detail_pane = ft.Container(
            content=ft.Column([self.header, ft.Container(content=self.switcher, expand=True), self.footer], spacing=0,
                              expand=True),
            expand=True,
            bgcolor=ft.Colors.SURFACE,
        )
        self.master_pane = ft.Container(width=self.master_width, bgcolor=ft.Colors.SURFACE_CONTAINER_LOW)
        self.control = ft.Container(expand=True, key=key)
        self._layout()

    # ---- layout --------------------------------------------------------------------------------

    @property
    def collapsed(self) -> bool:
        """Two panes with nothing in the detail and ``collapse_empty``: the list alone, full width."""
        return self.two_pane and self.collapse_empty and self.detail is None

    def _layout(self) -> None:
        if self.two_pane:
            self.master_pane.content = self.master
            self.control.content = ft.Row([self.master_pane, self.detail_pane], spacing=0, expand=True,
                                          vertical_alignment=ft.CrossAxisAlignment.STRETCH)
        else:
            self.master_pane.content = None
            self.control.content = self.master
        self._apply_collapse()

    def _apply_collapse(self) -> None:
        collapsed = self.collapsed
        self.detail_pane.visible = not collapsed
        self.master_pane.width = None if collapsed else self.master_width
        self.master_pane.expand = True if collapsed else None
        # the full-width list sits on the page background; beside a detail it keeps its pane colour
        self.master_pane.bgcolor = None if collapsed else ft.Colors.SURFACE_CONTAINER_LOW

    def set_master_width(self, width: float) -> bool:
        """The list pane's width (``responsive.master_width`` follows the size class); True when it changed."""
        width = float(width)
        if width == self.master_width:
            return False
        self.master_width = width
        if not self.collapsed:
            self.master_pane.width = width
        self._push()
        return True

    def fit_room(self, main: Optional[float]) -> bool:
        """A fluid master-detail's list pane takes its share of the main area ``main``; True when it changed."""
        if not self.fluid or not self.two_pane or not main:
            return False
        from glossarion_mobile.ui.responsive import current_size_class, master_width

        return self.set_master_width(master_width(current_size_class(), main))

    def set_footer(self, content: Optional[ft.Control]) -> None:
        """Show ``content`` in the bar under the detail (None hides the bar)."""
        self.footer.content = content
        self.footer.visible = content is not None
        self._push()

    def set_two_pane(self, two_pane: bool) -> bool:
        """Swap between one and two panes; True when it changed. Leaving two panes keeps the
        detail (its owner is closed only by ``clear_detail`` / ``dispose``)."""
        two_pane = bool(two_pane)
        if two_pane == self.two_pane:
            return False
        self.two_pane = two_pane
        self._layout()
        self._push()
        return True

    # ---- detail ----------------------------------------------------------------------------------

    def show_detail(
        self,
        title: str,
        content: ft.Control,
        *,
        actions: Sequence[ft.Control] = (),
        owner: Any = None,
        on_close: Optional[Callable[[], Any]] = None,
    ) -> bool:
        """Show ``content`` in the detail pane; False in single-pane mode (the caller navigates)."""
        if not self.two_pane:
            return False
        self._release()
        self.shown += 1
        self.detail = content
        self.detail_owner = owner if owner is not None else content
        self.detail_title = title
        self._on_close = on_close
        self.title_text.value = title
        self.actions_row.controls = list(actions)
        self.header.visible = True
        self.switcher.content = ft.Container(content=content, expand=True, key=f"{self.key}-detail-{self.shown}")
        self._apply_collapse()
        self._push()
        return True

    def shows(self, owner: Any) -> bool:
        return owner is not None and self.detail_owner is owner

    def clear_detail(self) -> None:
        self._release()
        self.detail = None
        self.detail_owner = None
        self.detail_title = ""
        self.header.visible = False
        self.actions_row.controls = []
        self.switcher.content = self.placeholder
        self._apply_collapse()
        self._push()

    def dispose(self) -> None:
        self._release()

    def _release(self) -> None:
        callback, self._on_close = self._on_close, None
        if callback is not None:
            try:
                callback()
            except Exception:
                log.exception("master-detail close callback failed")

    def _push(self) -> None:
        try:
            self.control.update()
        except Exception:  # not mounted (tests) / the screen is gone
            pass
