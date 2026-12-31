"""**🖼 Expanded references…** (Tools › Interactive Images › Characters › Art style; desktop: the same dialog): the
pictures that take turns as the art style, one per character (``interactive_images_core.expanded_references``).

A sheet with one tile per picture: the picture (cropped as it is sent; a tap opens the whole file in ``ImageViewer`` with
◀ ▶ over the gallery), what it is, **Use in rotation**, ✂ Crop… and 🗑 Remove (off the list only, the file stays); above
them 📁 Add pictures…, Select all / Select none. Every change is saved at once by the screen (``change``)."""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.components.sheet import page_width, scroll_sheet
from glossarion_mobile.ui.library import thumbs
from glossarion_mobile.ui.library.images_gallery import SHEET_WIDTH, THUMB_SIZE, ImageViewer, _ThumbFiller, _Tile, small_style

__all__ = ["ExpandedReferences"]

#: the widest a tile gets, the gap between two, the sheet's sides, and a tile's caption line under its 16:9 picture
TILE_WIDTH, TILE_GAP, SIDES, CAPTION = 280, 10, 32, 28


def _core() -> Any:
    import interactive_images_core

    return interactive_images_core


class _Card:
    """One picture's tile."""

    def __init__(self, gallery: "ExpandedReferences", path: str) -> None:
        self.gallery, self.path = gallery, path
        self.missing = False
        gallery.made += 1   # (two folders may hold the same file name: the keys are numbers)
        core, key, ctx = _core(), f"{gallery.key}-{gallery.made}", gallery.ctx
        self.tile = _Tile(path, "", key=f"{key}-picture", on_click=lambda e: gallery.open_viewer(path),
                          fit=ft.BoxFit.CONTAIN)
        self.tick = ft.Checkbox(label=core.EXPANDED_ROTATION_LABEL, label_style=ft.TextStyle(size=12), key=f"{key}-on",
                                on_change=lambda e: gallery.set_on(path, bool(e.control.value)))
        self.crop_button = ft.TextButton(content="✂ Crop…", key=f"{key}-crop", style=small_style(),
                                         tooltip="Use only a part of this picture (the file is not changed)",
                                         on_click=lambda e: gallery.crop(path))
        self.remove_button = ft.TextButton(content="🗑 Remove", key=f"{key}-remove",
                                           style=small_style(color=ft.Colors.ERROR),
                                           tooltip="Take it off this list (the file stays)",
                                           on_click=lambda e: gallery.remove(path))
        width = gallery.tile_width
        self.control = ft.Container(content=ft.Column([
            ft.Container(content=self.tile.control, height=round(width * 9 / 16) + CAPTION),
            self.tick,
            ft.Row([self.crop_button, self.remove_button], spacing=0),
        ], spacing=0, tight=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH), width=width)

    def show(self, row: dict, cropped: bool) -> None:
        self.tick.value = row["on"]
        self.crop_button.disabled = self.missing
        self.tile.text.value = _core().EXPANDED_KIND_LABELS[row["kind"]] + (
            " · file not found" if self.missing else " · cropped" if cropped else "")
        self.tile.text.tooltip = self.path


class ExpandedReferences:
    """``change(edit)`` runs ``edit(config)`` on the settings and saves them (its result is returned); ``pick()``
    (async) adds your own pictures; ``crop(path, done)`` opens the crop sheet, ``done()`` runs after its Save."""

    def __init__(self, ctx: Any, *, change: Callable[[Callable[[dict], Any]], Any], pick: Callable[[], Any],
                 crop: Callable[[str, Callable[[], Any]], Any], key: str = "ix-expanded") -> None:
        self.ctx, self.key = ctx, key
        self._change, self._pick, self._crop = change, pick, crop
        self._page: Any = None
        self.cards: dict = {}       # path -> its tile
        self.shown: list = []       # the tiles in gallery order
        self.made = 0
        self.sheet: Any = None
        self.viewer: Any = None
        self.filler = _ThumbFiller(ctx, lambda: [card.tile for card in self.shown], lambda: self.sheet is not None)
        room = min(float(SHEET_WIDTH), page_width(getattr(ctx, "page", None))) - SIDES
        self.columns = columns = max(1, math.ceil((room + TILE_GAP) / (TILE_WIDTH + TILE_GAP)))
        self.tile_width = math.floor((room - TILE_GAP * (columns - 1)) / columns)
        core = _core()
        muted = ft.Colors.ON_SURFACE_VARIANT
        self.count_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_SMALL, key=f"{key}-count")
        self.add_button = ft.FilledTonalButton(content=core.EXPANDED_ADD_LABEL, key=f"{key}-add", style=small_style(),
                                               on_click=lambda e: self.ctx.spawn(self.add()))
        self.all_button = ft.TextButton(content="Select all", key=f"{key}-all", style=small_style(),
                                        on_click=lambda e: self.set_on(None, True))
        self.none_button = ft.TextButton(content="Select none", key=f"{key}-none", style=small_style(),
                                         on_click=lambda e: self.set_on(None, False))
        self.note = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.TERTIARY, visible=False,
                            key=f"{key}-note")
        self.grid = ft.Row([], wrap=True, spacing=TILE_GAP, run_spacing=TILE_GAP, key=f"{key}-grid")
        self.column = [
            ft.Row([ft.Text(core.EXPANDED_GALLERY_TITLE, theme_style=ft.TextThemeStyle.TITLE_MEDIUM,
                            weight=ft.FontWeight.W_600), self.count_text],
                   spacing=12, run_spacing=0, wrap=True, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            ft.Text(core.EXPANDED_GALLERY_HINT, theme_style=ft.TextThemeStyle.BODY_SMALL, color=muted),
            ft.Row([self.add_button, self.all_button, self.none_button], wrap=True, spacing=4, run_spacing=2),
            self.note, self.grid]

    # ---- the tiles ----------------------------------------------------------------------------------

    def rows(self) -> list:
        return _core().expanded_references(self.ctx.config_snapshot())

    def _read(self, rows: list, crops: Any) -> list:
        """Blocking: ``(the file as it is sent, its state now, cropped)`` of each row."""
        core, out = _core(), []
        for row in rows:
            box = core.style_reference_crop(crops, row["path"])
            shown = core.cropped_style_reference(row["path"], box) if os.path.isfile(row["path"]) else row["path"]
            out.append((shown, thumbs.file_stamp(shown), bool(box)))
        return out

    async def load(self) -> None:
        """Show the list as it is saved now; the thumbnails follow."""
        core = _core()
        crops = core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_CROPS_KEY]
        rows = self.rows()
        read = await self.ctx.io(self._read, rows, crops)
        if rows != self.rows():
            return await self.load()   # changed meanwhile
        cards: dict = {}
        for row, (shown, stamp, cropped) in zip(rows, read):
            card = cards[row["path"]] = self.cards.get(row["path"]) or _Card(self, row["path"])
            card.missing = stamp is None
            if card.tile.path != shown:
                card.tile.path, card.tile.stamp = shown, None
            card.tile.wanted = stamp
            if card.missing:
                card.tile.show(None, None)
            card.show(row, cropped)
        self.cards, self.shown = cards, list(cards.values())
        self.filler.from_memory()
        self.grid.controls = [card.control for card in self.shown]
        self.count_text.value = core.expanded_references_count(self.ctx.config_snapshot())
        self.all_button.disabled = all(row["on"] for row in rows)
        self.none_button.disabled = not any(row["on"] for row in rows)
        self._push(*self.column, *(card.tile.control for card in self.shown))
        self.filler.start()
        if self.viewer is not None and self.viewer._remove_keys is not None:   # it is open: the new set
            self.viewer.refresh_items()

    def _push(self, *controls: Any) -> None:
        if self.sheet is not None:
            self.ctx.push(*controls)

    def say(self, text: str) -> None:
        """The line over the tiles (a snackbar is behind the sheet)."""
        self.note.value, self.note.visible = text, bool(text)
        self._push(self.note)

    # ---- changes (saved at once) ----------------------------------------------------------------------

    def set_on(self, path: Optional[str], on: bool) -> Any:
        """**Use in rotation** of one picture; ``path`` None: Select all / none."""
        self._change(lambda config: _core().set_expanded_reference_on(config, path, on))
        return self.ctx.spawn(self.load())

    def remove(self, path: str) -> Any:
        """**🗑 Remove**: off the list; the file stays."""
        core = _core()
        kind = next((row["kind"] for row in self.rows() if row["path"] == path), None)
        if self._change(lambda config: core.remove_expanded_reference(config, path)):
            self.say(core.expanded_removed_note(kind))
        return self.ctx.spawn(self.load())

    async def add(self) -> None:
        """**📁 Add pictures…**: your own files, ticked."""
        self.say("")
        await self._pick()
        await self.load()

    def crop(self, path: str) -> Any:
        return self._crop(path, self.load)

    # ---- viewer / sheet -------------------------------------------------------------------------------

    def viewer_items(self, _image: Any = None) -> list:
        import interactive_images_progress_core as ipc

        labels = _core().EXPANDED_KIND_LABELS
        return [ipc.viewer_picture(row["path"], labels[row["kind"]])
                for row in self.rows() if os.path.isfile(row["path"])]

    def open_viewer(self, path: str) -> Optional[ImageViewer]:
        image = next((item for item in self.viewer_items() if item.path == path), None)
        if image is None:
            return None
        self.viewer = ImageViewer(self.ctx, image, key=self.key, items=self.viewer_items,
                                  thumb=lambda item: thumbs.cached(item.path, thumbs.file_stamp(item.path), THUMB_SIZE))
        if self._page is not None:
            self.viewer.show(self._page)
        return self.viewer

    def show(self, page: Any) -> "ExpandedReferences":
        self._page = page
        rows = math.ceil(len(self.rows()) / self.columns)
        self.sheet = scroll_sheet(None, self.column, key=f"{self.key}-sheet", spacing=6,
                                  estimate=130 + rows * (self.tile_width * 9 / 16 + 100))
        self.sheet.size_constraints = ft.BoxConstraints(max_width=SHEET_WIDTH)
        self.sheet.on_dismiss = self._dismissed
        if page is not None:
            page.show_dialog(self.sheet)
        self.ctx.spawn(self.load())
        return self

    def _dismissed(self, e: Any = None) -> None:
        if e is None or getattr(e, "control", None) is self.sheet:
            self.sheet = None

    def close(self) -> None:
        sheet, self.sheet = self.sheet, None
        if sheet is not None and self._page is not None:
            close_dialog(self._page, sheet)
