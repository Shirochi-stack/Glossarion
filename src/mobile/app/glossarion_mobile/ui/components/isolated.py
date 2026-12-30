"""``IsolatedContainer``: a Container Flet compares on its own.

``control.update()`` compares the whole subtree below the control, so updating a list of 150 cards costs 150 card
comparisons even when one row was added. An isolated card is left out of its list's update: change something in it and
update the card itself."""

from __future__ import annotations

import flet as ft

__all__ = ["IsolatedContainer"]


@ft.control(isolated=True)
class IsolatedContainer(ft.Container):
    pass
