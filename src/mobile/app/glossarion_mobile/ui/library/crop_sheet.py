"""✂ Crop…: a picture with a selection to drag (mouse or finger). The answer is a box of fractions of the upright
picture (``interactive_images_core.coerce_crop_box``); the picture file is never changed."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.components.loader import HalgakosLoader

__all__ = ["CropBox", "CropSheet"]

log = logging.getLogger("glossarion.library.ui")

WHOLE = (0.0, 0.0, 1.0, 1.0)
PREVIEW = 1400      # the shown copy's longest side
MARGIN = 16         # room around the picture, so a handle on its edge can be grabbed from outside
GRAB = 24           # how far from an edge or corner a press still takes it (a finger's reach)
HANDLE = 12
MIN_SIDE = 32       # the smallest selection on screen


class CropBox:
    """The selection in screen units over a ``width`` x ``height`` picture (no Flet: the geometry alone)."""

    def __init__(self, width: float, height: float, box: Any = None) -> None:
        self.width, self.height = float(width), float(height)
        self.set(box)

    def set(self, box: Any = None) -> None:
        left, top, right, bottom = box or WHOLE
        self.rect = (left * self.width, top * self.height, right * self.width, bottom * self.height)

    def fractions(self) -> tuple:
        left, top, right, bottom = self.rect
        return left / self.width, top / self.height, right / self.width, bottom / self.height

    def grab(self, x: float, y: float) -> str:
        """What a press at (x, y) takes: the edges' letters ("l", "tr"…), "move" inside, '' outside."""
        left, top, right, bottom = self.rect
        if not (left - GRAB <= x <= right + GRAB and top - GRAB <= y <= bottom + GRAB):
            return ""
        # a small selection keeps a middle to move it by
        reach_x, reach_y = min(GRAB, (right - left) / 4), min(GRAB, (bottom - top) / 4)
        across = "l" if x < left + reach_x else "r" if x > right - reach_x else ""
        down = "t" if y < top + reach_y else "b" if y > bottom - reach_y else ""
        return (down + across) or "move"

    def drag(self, start: tuple, what: str, dx: float, dy: float) -> None:
        """The selection ``start`` after ``what`` was dragged by (dx, dy)."""
        left, top, right, bottom = start
        side_x, side_y = min(MIN_SIDE, self.width), min(MIN_SIDE, self.height)
        if what == "move":
            dx = min(max(dx, -left), self.width - right)
            dy = min(max(dy, -top), self.height - bottom)
            self.rect = (left + dx, top + dy, right + dx, bottom + dy)
            return
        if "l" in what:
            left = min(max(left + dx, 0.0), max(0.0, right - side_x))
        if "r" in what:
            right = max(min(right + dx, self.width), min(self.width, left + side_x))
        if "t" in what:
            top = min(max(top + dy, 0.0), max(0.0, bottom - side_y))
        if "b" in what:
            bottom = max(min(bottom + dy, self.height), min(self.height, top + side_y))
        self.rect = (left, top, right, bottom)


class CropSheet:
    """The crop dialog of picture ``path``, starting from ``box`` (None = the whole picture). ``on_save(box)`` (async)
    gets the new box, None for the whole picture; :meth:`choose` waits for the answer instead. ``hint``: a line under the
    title; ``save``: the Save button's text."""

    def __init__(self, ctx: Any, path: str, box: Any = None, *, on_save: Optional[Callable[[Any], Any]] = None,
                 title: str = "Crop", key: str = "ix-crop", hint: str = "", save: str = "Save") -> None:
        self.ctx, self.path, self.key = ctx, str(path), key
        self.start_box = tuple(box) if box else None
        self._on_save = on_save
        self._answer: Any = None   # what :meth:`choose` waits for
        self._page: Any = None
        self.size = (0, 0)
        self.crop: Optional[CropBox] = None
        self._grabbed, self._from, self._start = "", (0.0, 0.0), WHOLE
        self.loading: Any = None   # the task that reads the picture
        self.size_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                 key=f"{key}-size")
        self.host = ft.Container(content=HalgakosLoader(text="Loading the picture…", column=True), height=220,
                                 alignment=ft.Alignment.CENTER, key=f"{key}-picture")
        self.reset_button = ft.TextButton(content="Reset", tooltip="The whole picture", disabled=True,
                                          key=f"{key}-reset", on_click=lambda e: self.reset())
        self.save_button = ft.FilledButton(content=save, disabled=True, key=f"{key}-save",
                                           on_click=lambda e: ctx.spawn(self.save()))
        self.cancel_button = ft.TextButton(content="Cancel", key=f"{key}-cancel", on_click=lambda e: self.close())
        page = getattr(ctx, "page", None)
        self.area = (max(200.0, min(1000.0, float(getattr(page, "width", 0) or 720)) - 2 * MARGIN - 24),
                     max(180.0, float(getattr(page, "height", 0) or 760) * 0.62 - 2 * MARGIN))
        self.column = ft.Column([
            ft.Row([ft.Text(f"✂ {title}", theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600),
                    self.size_text], spacing=12, run_spacing=0, wrap=True, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            *([ft.Text(hint, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                       key=f"{key}-hint")] if hint else []),
            self.host,
            ft.Row([self.reset_button, self.cancel_button, self.save_button], tight=True, spacing=6),
        ], tight=True, spacing=6, horizontal_alignment=ft.CrossAxisAlignment.CENTER)
        self.sheet = ft.BottomSheet(
            content=ft.Container(content=self.column, padding=ft.Padding.only(left=12, right=12, top=12, bottom=12)),
            scrollable=True, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
            size_constraints=ft.BoxConstraints(max_width=1000), on_dismiss=lambda e: self._dismissed())

    # ---- the picture --------------------------------------------------------------------------------

    def _read(self) -> tuple:
        from io import BytesIO

        import interactive_images_core as core

        picture = core.crop_picture(self.path, WHOLE).convert("RGB")
        size = picture.size
        picture.thumbnail((PREVIEW, PREVIEW))
        buffer = BytesIO()
        picture.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue(), size

    async def load(self) -> bool:
        try:
            data, self.size = await self.ctx.io(self._read)
        except Exception as exc:
            log.debug("the picture to crop could not be read", exc_info=True)
            self.host.content = ft.Text(f"{os.path.basename(self.path)} could not be read: {exc}")
            self._push(self.host)
            return False
        scale = min(self.area[0] / self.size[0], self.area[1] / self.size[1])
        width, height = max(1.0, self.size[0] * scale), max(1.0, self.size[1] * scale)
        self.crop = CropBox(width, height, self.start_box)
        dim = ft.Colors.with_opacity(0.55, ft.Colors.BLACK)
        self.shades = [ft.Container(bgcolor=dim) for _side in range(4)]
        self.frame = ft.Container(border=ft.Border.all(2, ft.Colors.PRIMARY))
        self.handles = {what: ft.Container(width=HANDLE, height=HANDLE, border_radius=HANDLE, bgcolor=ft.Colors.PRIMARY,
                                           border=ft.Border.all(1.5, ft.Colors.WHITE))
                        for what in ("tl", "t", "tr", "l", "r", "bl", "b", "br")}
        self.stack = ft.Stack([ft.Image(src=data, left=MARGIN, top=MARGIN, width=width, height=height,
                                        fit=ft.BoxFit.FILL),
                               *self.shades, self.frame, *self.handles.values()],
                              width=width + 2 * MARGIN, height=height + 2 * MARGIN)
        self._place()
        self.host.height = height + 2 * MARGIN
        self.host.content = ft.GestureDetector(
            content=self.stack, drag_interval=16, mouse_cursor=ft.MouseCursor.MOVE, key=f"{self.key}-gestures",
            on_pan_down=lambda e: self.press(e.local_position.x, e.local_position.y),
            on_pan_update=lambda e: self.drag_to(e.local_position.x, e.local_position.y))
        self.reset_button.disabled = self.save_button.disabled = False
        self._push()
        return True

    def _place(self) -> None:
        """Put the frame, its handles and the dimmed rest where the selection is."""
        left, top, right, bottom = (value + MARGIN for value in self.crop.rect)
        width, height = self.crop.width, self.crop.height

        def put(control: Any, x: float, y: float, w: float, h: float) -> None:
            control.left, control.top, control.width, control.height = x, y, max(0.0, w), max(0.0, h)

        put(self.shades[0], MARGIN, MARGIN, width, top - MARGIN)
        put(self.shades[1], MARGIN, bottom, width, MARGIN + height - bottom)
        put(self.shades[2], MARGIN, top, left - MARGIN, bottom - top)
        put(self.shades[3], right, top, MARGIN + width - right, bottom - top)
        put(self.frame, left, top, right - left, bottom - top)
        for what, handle in self.handles.items():
            x = left if "l" in what else right if "r" in what else (left + right) / 2
            y = top if "t" in what else bottom if "b" in what else (top + bottom) / 2
            handle.left, handle.top = x - HANDLE / 2, y - HANDLE / 2
        a, b, c, d = self.crop.fractions()
        self.size_text.value = (f"{round((c - a) * self.size[0])} × {round((d - b) * self.size[1])} of "
                                f"{self.size[0]} × {self.size[1]} px")

    # ---- dragging -----------------------------------------------------------------------------------

    def press(self, x: float, y: float) -> str:
        self._from, self._start = (x, y), self.crop.rect
        self._grabbed = self.crop.grab(x - MARGIN, y - MARGIN)
        return self._grabbed

    def drag_to(self, x: float, y: float) -> None:
        if self._grabbed:
            self.crop.drag(self._start, self._grabbed, x - self._from[0], y - self._from[1])
            self._place()
            self._push(self.stack, self.size_text)

    def reset(self) -> None:
        self.crop.set()
        self._place()
        self._push(self.stack, self.size_text)

    # ---- the sheet ----------------------------------------------------------------------------------

    async def save(self) -> Any:
        import interactive_images_core as core

        if self.crop is None:
            return None
        box = core.coerce_crop_box(self.crop.fractions())
        self._reply((box,))
        self.close()
        if self._on_save is not None:
            await self._on_save(box)
        return box

    async def choose(self, page: Any) -> Optional[tuple]:
        """Show the dialog and wait: ``(box,)`` (box None: the whole picture), or None when it was cancelled."""
        self._answer = asyncio.get_running_loop().create_future()
        self.show(page)
        return await self._answer

    def _reply(self, answer: Optional[tuple]) -> None:
        if self._answer is not None and not self._answer.done():
            self._answer.set_result(answer)

    def _dismissed(self) -> None:
        self._page = None
        self._reply(None)

    def _push(self, *controls: Any) -> None:
        if self._page is not None:
            self.ctx.push(*(controls or (self.column,)))

    def show(self, page: Any) -> "CropSheet":
        self._page = page
        if page is not None:
            page.show_dialog(self.sheet)
        self.loading = self.ctx.spawn(self.load())
        return self

    def close(self) -> None:
        self._reply(None)
        page, self._page = self._page, None
        if page is not None:
            close_dialog(page, self.sheet)
