"""The turning Halgakos: the Stop button's mascot (``ui.chat.send_button``) and ``HalgakosLoader``, the
"Loading…" display of a page whose content is still being read in the background."""

from __future__ import annotations

import math
from dataclasses import field
from typing import Any

import flet as ft

from glossarion_mobile.ui import motion, tokens
from glossarion_mobile.ui.components.empty_state import HALGAKOS_ASSET

__all__ = ["HalgakosLoader", "SPIN_TURNS", "SPIN_TURN_MS", "spin_image", "spin_more"]

#: One turn per SPIN_TURN_MS. Each linear rotation covers SPIN_TURNS turns; its ``on_animation_end`` queues the
#: next, so the client turns the image smoothly and the server only hears from it once per SPIN_TURNS turns.
SPIN_TURN_MS = 1600
SPIN_TURNS = 8


def spin_image(size: float, *, label: str = "Halgakos", on_end: Any = None, key: Any = None) -> ft.Image:
    """The mascot at angle 0, ready to turn (``spin_more`` once the client has it)."""
    return ft.Image(src=HALGAKOS_ASSET, width=size, height=size, fit=ft.BoxFit.CONTAIN, semantics_label=label,
                    gapless_playback=True, rotate=ft.Rotate(angle=0),
                    animate_rotation=motion.spin_animation(SPIN_TURN_MS * SPIN_TURNS), on_animation_end=on_end, key=key)


def spin_more(image: Any) -> None:
    """Queue the next SPIN_TURNS turns of ``image`` (not under reduce motion)."""
    if image is None or motion.reduced():
        return
    before = image.rotate
    image.rotate = ft.Rotate(angle=float(getattr(before, "angle", 0) or 0) + SPIN_TURNS * 2 * math.pi)
    try:
        image.update()
    except Exception:  # not mounted (yet / any more): turn from the angle the client has once mounted
        image.rotate = before


@ft.control
class HalgakosLoader(ft.Container):
    """The mascot turning beside ``text``; ``column``: above it, centred (an empty page)."""

    text: str = field(default="Loading…", metadata={"skip": True})
    size: float = field(default=36, metadata={"skip": True})
    column: bool = field(default=False, metadata={"skip": True})

    def init(self) -> None:
        super().init()
        # (not ``image``: that is the Container's own background picture)
        self.mascot = spin_image(self.size, on_end=self._turn)
        self.label = ft.Text(self.text, color=ft.Colors.ON_SURFACE_VARIANT,
                             theme_style=ft.TextThemeStyle.BODY_MEDIUM if self.size >= 28 else ft.TextThemeStyle.BODY_SMALL)
        layout = ft.Column if self.column else ft.Row
        self.content = layout([self.mascot, self.label], spacing=tokens.SPACING["sm"], tight=True,
                              alignment=ft.MainAxisAlignment.CENTER)
        if self.column:
            self.content.horizontal_alignment = ft.CrossAxisAlignment.CENTER
            self.alignment = ft.Alignment.CENTER

    def did_mount(self) -> None:
        super().did_mount()
        self.mascot.rotate = ft.Rotate(angle=0)
        spin_more(self.mascot)

    def _turn(self, e: Any = None) -> None:
        if self.visible is not False:
            spin_more(self.mascot)

    def set_text(self, text: str) -> None:
        self.text = self.label.value = text
        try:
            self.label.update()
        except Exception:  # not mounted
            pass
