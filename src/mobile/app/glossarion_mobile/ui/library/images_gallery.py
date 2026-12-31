"""Interactive Images gallery (Book page › Images › ⋯ › Gallery, Tools › Interactive Images › Gallery; desktop
``interactive_images_gui.InteractiveImagesGalleryDialog``).

A bottom sheet with a grid of the book's AI images: each card shows the image, its chapter and the characters
present. Filter by character (the glossary's names) and chapter. Long-press a card to start selecting, tap to
add or remove cards, then **Fix selected** / **Regenerate selected** (one job, several pictures at a time) or **Delete
selected**; a tap outside a selection opens the picture viewer (``ImageViewer``: zoom, ◀ ▶ through the filtered list,
Delete · Go to chapter). The sheet opens at once: the pictures' thumbnails follow from the background, the ones on
screen first, and a picture that changed on disk is shown again by itself. Everything is the shared
``interactive_images_progress_core`` (``gallery_images`` / ``gallery_filter`` / ``delete_gallery_images``: the same
text-checked delete the desktop gallery uses).

The Chapter filter's **Reference sheets** item lists the characters' pictures (``gallery_reference_sheets``; "All
chapters" stays the chapter pictures), tiles "<character> (<label>)" with the card's ⋯ menu; the Character filter
applies to them, Delete selected takes them off their cards (◀ Previous brings them back) and Go to chapter is off
for them ("A reference sheet has no chapter").
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.components.isolated import IsolatedContainer
from glossarion_mobile.ui.components.loader import HalgakosLoader
from glossarion_mobile.ui.library import thumbs
from glossarion_mobile.ui.library.fix_image import FIX_GIF_TOOLTIP, FIX_LABEL, FIX_TOOLTIP, config_snapshot
from glossarion_mobile.ui.library.media_export import SAVE_IMAGE_LABEL, save_image
from glossarion_mobile.ui.theme import HIT_TARGET

__all__ = ["ALL_CHAPTERS", "ALL_CHARACTERS", "ImageViewer", "ImagesGallery", "PicturePicker", "THUMB_SIZE"]

log = logging.getLogger("glossarion.library.ui")

THUMB_SIZE = 320
#: the grids' cards: the picture fills the card, one caption line under it
GRID_EXTENT, GRID_RATIO, GRID_GAP = 172, 0.67, 6
THUMB_BATCH = 12      # thumbnails read per step (then the cards show them)
TILE_BATCH = 48       # cards made per step in a long gallery
SHEET_WIDTH = 1180    # the widest a gallery sheet gets on a desktop window
POLL_INTERVAL = 2.0   # seconds between the open sheet's checks for new images (the Book page's poll)
STOPPING_NOTE = "Stopping after the pictures under way…"
ALL_CHARACTERS = "All characters"
ALL_CHAPTERS = "All chapters"
_ANY = "*"   # the dropdowns' "no filter" key (a dropdown option needs a non-empty key)


def _ipc() -> Any:
    import interactive_images_progress_core

    return interactive_images_progress_core


def _core() -> Any:
    import interactive_images_core

    return interactive_images_core


def _caption(image: Any) -> str:
    """The card text; a GIF carries its type icon (``interactive_images_progress_core.MEDIA_ICONS``)."""
    if getattr(image, "media", "image") == "gif":
        return f"{_ipc().MEDIA_ICONS['gif']} {image.caption}"
    return image.caption


def text_color(color: Any) -> dict:
    """A text button's own ``color``, greyed as the others while it is off (a plain colour stays when it is)."""
    return {ft.ControlState.DISABLED: ft.Colors.with_opacity(0.38, ft.Colors.ON_SURFACE), ft.ControlState.DEFAULT: color}


def small_style(**colors: Any) -> ft.ButtonStyle:
    """The compact buttons of the gallery, the viewer and the character cards."""
    if "color" in colors:
        colors["color"] = text_color(colors["color"])
    return ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=8, vertical=4), text_style=ft.TextStyle(size=12),
                          visual_density=ft.VisualDensity.COMPACT, **colors)


def _grid(key: str, **kwargs: Any) -> ft.GridView:
    return ft.GridView(max_extent=GRID_EXTENT, child_aspect_ratio=GRID_RATIO, spacing=GRID_GAP, run_spacing=GRID_GAP,
                       expand=True, key=key, **kwargs)


class _Tile:
    """One picture of a grid: it fills the card, its caption is one line under it. ``corner``: a control over the
    picture's top right corner (hidden while selecting, where the tick is)."""

    def __init__(self, path: str, caption: str, *, key: str, on_click: Any, on_long_press: Any = None,
                 corner: Optional[ft.Control] = None, mark_key: Optional[str] = None,
                 fit: ft.BoxFit = ft.BoxFit.COVER) -> None:
        self.path, self.caption, self.fit = str(path), caption, fit
        self.stamp: Any = None     # the file state the shown picture was read from
        self.wanted: Any = None    # the file state now
        self.picture = ft.Container(content=ft.Icon(ft.Icons.IMAGE_OUTLINED, size=28,
                                                    color=ft.Colors.with_opacity(0.3, ft.Colors.ON_SURFACE)),
                                    alignment=ft.Alignment.CENTER, left=0, top=0, right=0, bottom=0)
        self.mark = ft.Icon(ft.Icons.RADIO_BUTTON_UNCHECKED, size=20)
        self.mark_box = ft.Container(content=self.mark, right=5, top=5, padding=2, border_radius=14, visible=False,
                                     bgcolor=ft.Colors.with_opacity(0.55, ft.Colors.BLACK), key=mark_key)
        self.corner = ft.Container(content=corner, right=3, top=3, border_radius=16,
                                   bgcolor=ft.Colors.with_opacity(0.55, ft.Colors.BLACK)) if corner is not None else None
        self.text = ft.Text(caption, size=11, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, tooltip=caption)
        self.card = ft.Container(
            content=ft.Column([
                ft.Container(content=ft.Stack([self.picture, self.mark_box]
                                              + ([self.corner] if self.corner is not None else [])),
                             expand=True, border_radius=tokens.RADII["chip"], clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
                             bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST),
                ft.Container(content=self.text, padding=ft.Padding.only(left=4, right=4, bottom=2)),
            ], spacing=3, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
            key=key, padding=3, border_radius=tokens.RADII["chip"] + 3, on_click=on_click, on_long_press=on_long_press,
            ink=True)
        # without a key of its own: a new tile for the same picture replaces the old one (Flet merges two objects with
        # one key and freezes the new one, which then never shows its thumbnail)
        self.control = IsolatedContainer(content=self.card)

    def show(self, data: Optional[bytes], stamp: Any) -> None:
        self.stamp = stamp
        if data:
            self.picture.alignment = None
            self.picture.content = ft.Image(src=data, fit=self.fit, gapless_playback=True)
        else:
            self.picture.alignment = ft.Alignment.CENTER
            self.picture.content = ft.Icon(ft.Icons.BROKEN_IMAGE)

    def select(self, selecting: bool, selected: bool) -> None:
        self.mark_box.visible = selecting
        if self.corner is not None:
            self.corner.visible = not selecting
        self.mark.icon = ft.Icons.CHECK_CIRCLE if selected else ft.Icons.RADIO_BUTTON_UNCHECKED
        self.mark.color = ft.Colors.PRIMARY if selected else ft.Colors.WHITE
        self.card.bgcolor = ft.Colors.PRIMARY if selected else None
        self.text.color = ft.Colors.ON_PRIMARY if selected else None


class _ThumbFiller:
    """Shows the thumbnails of a grid's ``tiles()`` as the background reads them, the ones on screen first."""

    def __init__(self, ctx: Any, tiles: Callable[[], Sequence[_Tile]], alive: Callable[[], bool]) -> None:
        self.ctx, self.tiles, self.alive = ctx, tiles, alive
        self.first = 0          # the first tile on screen (the grid's scroll position)
        self.task: Any = None

    def on_scroll(self, e: Any) -> None:
        width = float(getattr(e, "cross_axis_extent", 0) or 0) or self.width()
        columns = max(1, math.ceil(width / (GRID_EXTENT + GRID_GAP)))
        row = (width / columns) / GRID_RATIO + GRID_GAP
        self.first = int(max(0.0, float(getattr(e, "pixels", 0) or 0)) / row) * columns
        try:
            ft.context.mark_update_called()   # nothing to send: no page-wide update per scroll event
        except Exception:
            pass

    def width(self) -> float:
        return min(SHEET_WIDTH, float(getattr(getattr(self.ctx, "page", None), "width", 0) or 720)) - 24

    def missing(self) -> list:
        tiles = list(self.tiles())
        return [tile for tile in tiles[self.first:] + tiles[:self.first] if tile.stamp != tile.wanted]

    def from_memory(self) -> None:
        """What was read before shows with the card itself."""
        for tile in self.missing():
            data = thumbs.cached(tile.path, tile.wanted, THUMB_SIZE)
            if data:
                tile.show(data, tile.wanted)

    def start(self) -> Any:
        if (self.task is None or self.task.done()) and self.missing():
            self.task = self.ctx.spawn(self._run())
        return self.task

    async def _run(self) -> None:
        while self.alive():
            batch = self.missing()[:THUMB_BATCH]
            if not batch:
                return
            wanted = [tile.wanted for tile in batch]
            found = await self.ctx.io(thumbs.read_many, [tile.path for tile in batch], THUMB_SIZE)
            for tile, stamp, data in zip(batch, wanted, found):
                tile.show(data, stamp)
            self.ctx.push(*(tile.control for tile in batch))


class ImagesGallery:
    """The gallery of one book's output ``folder``. ``open_chapter(image)`` opens the image's chapter (the
    caller's Reader / Book page); ``on_changed()`` runs after images were deleted."""

    def __init__(self, ctx: Any, folder: str, *, open_chapter: Optional[Callable[[Any], Any]] = None,
                 on_changed: Optional[Callable[[], Any]] = None, key: str = "ixg", pictures: Any = None,
                 regenerate_image: Optional[Callable[[Any], Any]] = None,
                 fix_image: Optional[Callable[[Any, str], Any]] = None,
                 redraw_images: Optional[Callable[..., Any]] = None) -> None:
        from glossarion_mobile.ui.library.book_pictures import BookPictures

        self.ctx = ctx
        #: ``regenerate(image)`` (async): the viewer's Regenerate image job (None = the button is hidden)
        self._regenerate_image = regenerate_image
        #: ``fix(image, prompt)`` (async): the Fix this image job (None = the viewer's Fix this image… is hidden)
        self._fix_image = fix_image
        #: ``redraw(images, prompt=None)`` (async): one job over several pictures (Fix / Regenerate selected)
        self._redraw_images = redraw_images
        self.fix_sheet: Any = None
        #: follows the Interactive Images jobs of this book, wherever they were started
        self._watch: Any = None
        self._unfollow: Any = None
        self._left_out = ""     # Fix / Regenerate selected: which ticked cards it could not take
        self._progress_seen: Any = None
        self.folder = str(folder or "")
        self.open_chapter = open_chapter
        self.on_changed = on_changed
        self.key = key
        #: the characters' pictures ("Reference sheets"): the Characters screen's (its cards follow the changes),
        #: else this book's references.json read here
        self.pictures = pictures if pictures is not None else BookPictures(ctx, self.folder)
        self.images: list = []
        self.glossary_names: list = []
        self.stamps: dict = {}      # image id -> its file's state when the list was read
        self.tiles: dict = {}       # image id -> its card
        self.shown: list = []       # the cards of the filtered list, in order
        self.filler = _ThumbFiller(ctx, lambda: self.shown, lambda: not self.closed)
        self.closed = False
        self._load_lock = asyncio.Lock()
        self._tile_task: Any = None
        self.filter_character = ""
        self.filter_chapter = ""
        #: a character whose art versions the Chapter filter offers (a card's View versions; '' = none)
        self.versions_of = ""
        self.selected: set = set()
        self.selecting = False
        self.select_mode = False   # started with ☑ Select: unticking the last card does not end it
        self._selection_shown: tuple = (False, frozenset())
        self._waiting: list = []   # images of a long list whose cards are not made yet
        self.sheet: Any = None
        self.viewer: Any = None
        self._page: Any = None
        self.character_dd = ft.Dropdown(label="Character", dense=True, expand=True, key=f"{key}-character",
                                        on_select=lambda e: self.set_character(e.control.value))
        self.chapter_dd = ft.Dropdown(label="Chapter", dense=True, expand=True, key=f"{key}-chapter",
                                      on_select=lambda e: self.set_chapter(e.control.value))
        self.count_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_SMALL, key=f"{key}-count")
        self.stop_button = ft.TextButton(content="⏹ Stop", key=f"{key}-stop", style=small_style(), visible=False,
                                         on_click=lambda e: self.stop_job())
        self.note = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.TERTIARY, visible=False,
                            key=f"{key}-note")
        self.note_row = ft.Row([ft.Container(content=self.note, expand=True), self.stop_button], visible=False, spacing=4,
                               vertical_alignment=ft.CrossAxisAlignment.CENTER, key=f"{key}-note-row")
        self.hint = ft.Text("Long-press a card to select; then tap to add or remove.",
                            theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                            key=f"{key}-hint")
        self.select_text = ft.Text("", size=13, weight=ft.FontWeight.W_600, key=f"{key}-selected")
        self.select_button = ft.TextButton(content="☑ Select", key=f"{key}-select", style=small_style(),
                                           tooltip="Tick pictures to fix, regenerate or delete several at once",
                                           on_click=lambda e: self.start_selection())
        self.select_all_button = ft.TextButton(content="Select all", key=f"{key}-select-all", style=small_style(),
                                               on_click=lambda e: self.select_all())
        self.cancel_button = ft.TextButton(content="Cancel", key=f"{key}-cancel", style=small_style(),
                                           on_click=lambda e: self.exit_selection())
        self.fix_selected_button = ft.FilledTonalButton(
            content="🛠 Fix selected…", key=f"{key}-fix-selected", style=small_style(),
            tooltip="Send the ticked pictures back to the image model with one fix text",
            on_click=lambda e: self.fix_selected())
        self.regenerate_selected_button = ft.FilledTonalButton(
            content="🔄 Regenerate selected", key=f"{key}-regenerate-selected", style=small_style(),
            tooltip="Draw the ticked pictures again; the old pictures are kept as versions",
            on_click=lambda e: self.ctx.spawn(self.regenerate_selected()))
        self.export_button = ft.TextButton(content="🎬 Export clips", key=f"{key}-export", visible=False,
                                           style=small_style(), on_click=lambda e: self.ctx.spawn(self.export_selected()))
        self.delete_button = ft.FilledButton(content="🗑 Delete selected", key=f"{key}-delete",
                                             style=small_style(bgcolor=ft.Colors.ERROR, color=ft.Colors.ON_ERROR),
                                             on_click=lambda e: self.ctx.spawn(self.delete_selected()))
        self.selection_bar = ft.Row([self.select_text, self.select_all_button, self.cancel_button,
                                     self.fix_selected_button, self.regenerate_selected_button, self.export_button,
                                     self.delete_button],
                                    spacing=4, run_spacing=2, wrap=True, visible=False, key=f"{key}-selection",
                                    vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.grid = _grid(f"{key}-grid", on_scroll=self.filler.on_scroll, scroll_interval=150)
        self.loader = ft.Container(content=HalgakosLoader(text="Loading pictures…", column=True, size=48), expand=True,
                                   alignment=ft.Alignment.CENTER, visible=False, key=f"{key}-loading")
        self.empty_text = ft.Text("No images yet. Build the chapters first.", color=ft.Colors.ON_SURFACE_VARIANT,
                                  visible=False, key=f"{key}-empty")
        #: the progress files the grid was read from (``book_signature``): a run that finishes a chapter while
        #: the sheet is open changes it, and the 2 s poll reads the images again
        self.signature: Any = None
        from glossarion_mobile.services.library import Poller

        self.poller = Poller(self._tick, interval=POLL_INTERVAL, visible=lambda: self.sheet is not None,
                             foreground=getattr(ctx, "foreground", None) or (lambda: True),
                             spawn=getattr(ctx, "spawn", None), name="gallery")

    # ---- data -------------------------------------------------------------------------------------

    def _read(self) -> tuple:
        ipc, core = _ipc(), _core()
        signature = ipc.book_signature(self.folder)   # before reading: a write meanwhile reads again
        model = ipc.open_progress(self.folder)
        self.pictures.reload()   # (a copy of its own: read again; the Characters screen's stays its own)
        refs = self.pictures.refs()
        images = ipc.gallery_images(model) + ipc.gallery_reference_sheets(self.folder, refs) + (
            ipc.gallery_art_versions(self.folder, self.versions_of, refs) if self.versions_of else [])
        names = core.character_names(core.load_glossary_entries(
            self.folder, owner=core.glossary_resolver(config_snapshot(self.ctx))))
        return images, names, signature, [thumbs.file_stamp(image.path) for image in images]

    async def load(self) -> list:
        """Read the book's images and glossary names (off the UI thread) and draw the grid; the thumbnails follow."""
        if not self.closed:
            self._adopt_jobs()   # a picture's action may have started one: it can be over before the next poll
        async with self._load_lock:   # one read after the other: the last one started is the last one shown
            return await self._load()

    async def _load(self) -> list:
        images, names, signature, stamps = await self.ctx.io(self._read)
        self.images, self.glossary_names, self.signature = images, names, (signature, stamps)
        self.stamps = {image.id: stamp for image, stamp in zip(images, stamps)}
        self.selected &= set(self.stamps)
        if not self.selected and not self.select_mode:
            self.selecting = False
        self.loader.visible = False
        self._fill_filters()
        self.render()
        self.ctx.push(self.loader)
        if self.viewer is not None and self.viewer._page is not None:
            self.viewer.refresh_items()   # a regenerated picture: the viewer shows the new one and its versions
        return images

    async def _first_load(self) -> None:
        try:
            await self.load()
        except Exception as exc:
            log.exception("the gallery could not be read")
            self.loader.visible = False
            self._say(f"The pictures could not be read: {exc}")
            self.ctx.push(self.loader)

    def _signature(self, paths: Sequence[str]) -> tuple:
        """Blocking: what the open sheet watches. The picture files belong to it: a fix writes the picture and no
        progress file."""
        return _ipc().book_signature(self.folder), [thumbs.file_stamp(path) for path in paths]

    async def _tick(self) -> None:
        """The poll: the images again when a run wrote a progress file or a picture since."""
        if self.sheet is None or not self.folder:
            return
        self._adopt_jobs()
        signature = await self.ctx.io(self._signature, [image.path for image in self.images])
        if signature != self.signature and self.sheet is not None:
            await self.load()

    def _fill_filters(self) -> None:
        ipc = _ipc()
        characters = ipc.gallery_characters(self.images, self.glossary_names)
        chapters = ipc.gallery_chapters(self.images)
        self.character_dd.options = [ft.DropdownOption(key=_ANY, text=ALL_CHARACTERS)] + [
            ft.DropdownOption(key=name, text=name) for name in characters]
        # "All chapters" is the chapter pictures; the characters' pictures are their own item
        if any(getattr(image, "is_sheet", False) for image in self.images):
            chapters = [*chapters, (ipc.GALLERY_SHEETS_KEY, ipc.GALLERY_SHEETS_LABEL)]
        if self.versions_of:   # View versions: the character's art versions are their own item
            chapters = [*chapters, (ipc.gallery_versions_key(self.versions_of),
                                    ipc.gallery_versions_label(self.versions_of))]
        self.chapter_dd.options = [ft.DropdownOption(key=_ANY, text=ALL_CHAPTERS)] + [
            ft.DropdownOption(key=key, text=label) for key, label in chapters]
        if self.filter_character and self.filter_character not in characters:
            self.filter_character = ""
        if self.filter_chapter and self.filter_chapter not in {key for key, _label in chapters}:
            self.filter_chapter = ""
        self.character_dd.value = self.filter_character or _ANY
        self.chapter_dd.value = self.filter_chapter or _ANY

    def visible(self) -> list:
        return _ipc().gallery_filter(self.images, self.filter_character, self.filter_chapter)

    def set_character(self, value: Any) -> None:
        self.filter_character = "" if value in (None, _ANY) else str(value)
        self.render()

    def set_chapter(self, value: Any) -> None:
        self.filter_chapter = "" if value in (None, _ANY) else str(value)
        self.render()

    # ---- the grid ---------------------------------------------------------------------------------

    def _tile(self, image: Any) -> _Tile:
        """The image's card: kept while it is the same picture (its new thumbnail replaces the old one in place)."""
        caption, sheet, version = _caption(image), getattr(image, "is_sheet", False), _is_version(image)
        tile = self.tiles.get(image.id)
        if tile is None or sheet or version or (tile.path, tile.caption) != (str(image.path), caption):
            corner = None
            if sheet:   # a character's picture: its card's ⋯ menu (Rename sheet…, Move, Delete sheet…, Regenerate)
                corner = self._sheet_menu(image)
            elif version:   # a picture of one of a character's art versions: ✔ Use this version
                corner = ft.IconButton(icon=ft.Icons.CHECK_CIRCLE_OUTLINE, icon_size=20, size_constraints=HIT_TARGET,
                                       icon_color=ft.Colors.WHITE,
                                       tooltip=("This is the current version" if image.current else
                                                _core().USE_VERSION_LABEL),
                                       disabled=bool(image.current), key=f"{self.key}-use-{image.id}",
                                       on_click=lambda e, i=image: self.ctx.spawn(self.use_version(i)))
            tile = _Tile(image.path, caption, key=f"{self.key}-card-{image.id}", corner=corner,
                         mark_key=f"{self.key}-mark-{image.id}",
                         on_click=lambda e, i=image.id: self.tap(i), on_long_press=lambda e, i=image.id: self.long_press(i))
        tile.wanted = self.stamps.get(image.id)
        tile.select(self.selecting, image.id in self.selected)
        return tile

    def _sheet_menu(self, image: Any) -> ft.Control:
        """The ⋯ menu of a character's picture tile (the card's picture menu, ``book_pictures.picture_menu_items``)."""
        from glossarion_mobile.ui.library.book_pictures import picture_menu_items

        state = self.pictures.state(image.character, image.file)
        return ft.PopupMenuButton(
            content=ft.Container(content=ft.Text("⋯", size=16, color=ft.Colors.WHITE), width=32, height=28,
                                 alignment=ft.Alignment.CENTER),
            tooltip="Picture actions", key=f"{self.key}-tile-menu-{image.id}",
            items=picture_menu_items(state, lambda what, i=image: self.ctx.spawn(self.sheet_action(i, what)),
                                     key=f"{self.key}-tile-{image.id}",
                                     regenerate=getattr(self.pictures, "can_regenerate", False)))

    async def sheet_action(self, image: Any, what: str, argument: Any = None) -> Any:
        """A tile menu's action on a character's picture; the tiles are read again after a change."""
        if what == "open":
            return self.open_viewer(image)
        if what == "save":
            return await save_image(self.ctx, image.path, self._say)
        result = await self.pictures.run_action(image.character, image.file, what, argument)
        await self.load()
        return result

    def render(self) -> None:
        shown = self.visible()
        kept = {image.id: self.tiles[image.id] for image in self.images if image.id in self.tiles}
        self.tiles, self._waiting = kept, []
        for index, image in enumerate(shown):
            if index >= TILE_BATCH and image.id not in self.tiles:
                self._waiting = shown[index:]   # a long list: the rest of its cards follow
                shown = shown[:index]
                break
            self.tiles[image.id] = self._tile(image)
        self.shown = [self.tiles[image.id] for image in shown]
        shown = shown + self._waiting
        self.filler.from_memory()
        self.grid.controls = [tile.control for tile in self.shown]
        self.grid.visible, self.empty_text.visible = bool(shown), not shown
        self.empty_text.value = ("No images yet. Build the chapters first." if not self.images
                                 else "No image matches the filters.")
        self.count_text.value = f"{len(shown)} of {len(self.images)} images"
        self._sync_selection_bar()
        self.ctx.push(self.grid, self.empty_text, self.count_text, self.character_dd, self.chapter_dd)
        if kept:   # a kept card is not part of the grid's update (IsolatedContainer)
            self.ctx.push(*(tile.control for key, tile in kept.items() if self.tiles.get(key) is tile))
        if self._waiting and (self._tile_task is None or self._tile_task.done()):
            self._tile_task = self.ctx.spawn(self._add_waiting())
        self.filler.start()

    async def _add_waiting(self) -> None:
        """A long gallery's remaining cards, a few at a time so the app stays usable."""
        while self._waiting and not self.closed:
            await asyncio.sleep(0.01)
            batch, self._waiting = self._waiting[:TILE_BATCH], self._waiting[TILE_BATCH:]
            for image in batch:
                self.tiles[image.id] = self._tile(image)
            self.shown = self.shown + [self.tiles[image.id] for image in batch]
            self.filler.from_memory()
            self.grid.controls = [tile.control for tile in self.shown]
            self.ctx.push(self.grid)
            self.filler.start()

    def _sync_selection_bar(self) -> None:
        count = len(self.selected)
        self.selection_bar.visible = self.selecting
        self.hint.visible = not self.selecting and bool(self.images)
        self.select_button.visible = not self.selecting and bool(self.images)
        redraw = len(self.redrawable())
        for button, label in ((self.fix_selected_button, "🛠 Fix selected{}…"),
                              (self.regenerate_selected_button, "🔄 Regenerate selected{}")):
            button.content = label.format(f" ({redraw})" if redraw else "")
            button.visible = self._redraw_images is not None
            button.disabled = not redraw
        self.select_text.value = f"{count} selected"
        self.delete_button.content = f"🗑 Delete selected ({count})" if count else "🗑 Delete selected"
        # a version's pictures are never deleted here
        self.delete_button.disabled = not any(not _is_version(image) for image in self.selected_images())
        self.export_button.visible = bool(self.selected_clips())
        self.ctx.push(self.selection_bar, self.hint, self.select_button)

    # ---- selection --------------------------------------------------------------------------------

    def tap(self, image_id: str) -> Any:
        """A tap: toggles the card while selecting, else opens the image full size."""
        if self.selecting:
            return self.toggle(image_id)
        image = next((i for i in self.images if i.id == image_id), None)
        return self.open_viewer(image) if image is not None else None

    def long_press(self, image_id: str) -> None:
        """A long press starts selecting (and selects that card)."""
        haptic = getattr(self.ctx, "haptic", None)
        if not self.selecting and callable(haptic):
            haptic("medium_impact")
        self.selecting = True
        self.select_mode = False
        self.toggle(image_id, force=True)

    def toggle(self, image_id: str, force: Optional[bool] = None) -> None:
        on = (image_id not in self.selected) if force is None else force
        if on:
            self.selected.add(image_id)
        else:
            self.selected.discard(image_id)
        if not self.selected and not self.select_mode:
            self.selecting = False
        self._show_selection()

    def _show_selection(self) -> None:
        """The cards' ticks and the bar follow the selection (only the cards that changed are sent)."""
        shown = (self.selecting, frozenset(self.selected))
        before, self._selection_shown = self._selection_shown, shown
        changed = [tile for key, tile in self.tiles.items()
                   if before[0] != shown[0] or (key in before[1]) != (key in shown[1])]
        for key, tile in self.tiles.items():
            tile.select(self.selecting, key in self.selected)
        self._sync_selection_bar()
        self.ctx.push(*(tile.control for tile in changed))

    def start_selection(self) -> None:
        """**☑ Select**: taps tick cards until Cancel."""
        self.selecting = self.select_mode = True
        self._show_selection()

    def select_all(self) -> None:
        self.selecting = True
        self.selected = {image.id for image in self.visible()}
        self._show_selection()

    def exit_selection(self) -> None:
        self._clear_selection()
        self._show_selection()

    def _clear_selection(self) -> None:
        self.selecting = self.select_mode = False
        self.selected = set()

    def redrawable(self) -> list:
        """The ticked pictures Fix / Regenerate selected can take: chapter pictures the image model drew."""
        return [image for image in self.selected_images()
                if _is_chapter_picture(image) and getattr(image, "media", "") != "gif"]

    def selected_images(self) -> list:
        return [image for image in self.images if image.id in self.selected]

    def selected_clips(self) -> list:
        """The kept video files of the selected GIFs (the originals before the conversion)."""
        return [image.video for image in self.selected_images() if getattr(image, "video", "")]

    async def export_selected(self) -> Any:
        from glossarion_mobile.ui.library.media_export import export_files

        return await export_files(self.ctx, self.selected_clips())

    # ---- delete / viewer ---------------------------------------------------------------------------

    async def delete_images(self, images: Sequence[Any]) -> int:
        """Delete ``images`` after the confirmation (shared text-checked delete); returns how many went."""
        from glossarion_mobile.ui.glossary.common import ask

        # a version's pictures are never deleted here (every version is kept)
        images = [image for image in images or () if image is not None and not _is_version(image)]
        if not images:
            return 0
        ipc, core = _ipc(), _core()
        # the characters' pictures go from their cards (one art undo step each); the chapter pictures as before
        sheets = [image for image in images if getattr(image, "is_sheet", False)]
        images = [image for image in images if not getattr(image, "is_sheet", False)]
        busy = self.pictures.busy() if sheets else ""
        if busy:
            self._say(busy)
            return 0
        questions = ([ipc.gallery_delete_confirmation(len(images))] if images else []) + (
            [core.picture_delete_confirmation([(sheet.character, sheet.label) for sheet in sheets])] if sheets else [])
        if not await ask(self.ctx, title="Delete Images", body="\n\n".join(questions),
                         confirm="Delete", cancel="Cancel", destructive=True):
            return 0
        removed = await self.pictures.delete([(sheet.character, sheet.file) for sheet in sheets], ask=False) \
            if sheets else 0
        if not images:
            self._clear_selection()
            await self.load()
            return removed
        try:
            result = await self.ctx.io(thumbs.moving_files, ipc.delete_gallery_images, self.folder, images)
        except Exception as exc:
            log.exception("gallery delete failed")
            self.ctx.say(f"Could not delete the images: {exc}")
            return removed
        result.deleted += removed
        if result.skipped:
            self._say(f"{len(result.skipped)} image(s) were kept: " + "; ".join(
                f"{image.file}: {reason}" for image, reason in result.skipped[:2]))
        else:
            self._say("")
        self._clear_selection()
        await self.load()
        if result.deleted and self.on_changed is not None:
            try:
                self.on_changed()
            except Exception:
                log.debug("gallery on_changed failed", exc_info=True)
        return result.deleted

    def _say(self, text: str, *, stop: bool = False) -> None:
        """The note over the grid ('' hides it); ``stop``: with ⏹ Stop of the job it tells about."""
        if (self.note.value, self.note.visible, self.stop_button.visible) == (text, bool(text), stop):
            return
        self.note.value, self.note.visible, self.stop_button.visible = text, bool(text), stop
        self.note_row.visible = bool(text)
        self.ctx.push(self.note_row)

    async def delete_selected(self) -> int:
        return await self.delete_images(self.selected_images())

    def show_versions(self, name: str) -> "ImagesGallery":
        """**View versions** of a card: the Chapter filter on ``name``'s art versions (read at the next load)."""
        self.versions_of = " ".join(str(name or "").split())
        self.filter_character = ""
        self.filter_chapter = _ipc().gallery_versions_key(self.versions_of) if self.versions_of else ""
        return self

    async def use_version(self, image: Any) -> Any:
        """**✔ Use this version**: ``image``'s version becomes its character's art (the card follows)."""
        if not _is_version(image) or getattr(image, "current", False):
            return None
        busy = self.pictures.busy()
        if busy:
            self._say(busy)
            return None
        done = await self.pictures.use_version(image.character, image.version)
        await self.load()
        return done

    def _can_redraw(self, submitter: Any, image: Any) -> bool:
        """Whether a job on this chapter picture can start now (the note says why a busy book cannot)."""
        if submitter is None or not _is_chapter_picture(image) or getattr(image, "media", "") == "gif":
            return False
        busy = self.pictures.busy()
        if busy:
            self._say(busy)
        return not busy

    async def regenerate_image(self, image: Any) -> Any:
        """**🔄 Regenerate image**: the chapter picture drawn again from its own prompt, ratio and references (the
        Interactive Images job; the old picture is kept as a version). The gallery and the open viewer show the new
        picture as soon as it is written. None when it cannot start."""
        if not self._can_redraw(self._regenerate_image, image):
            return None
        job = await self._regenerate_image(image)
        if job:
            self._say(f"🔄 Regenerating {image.file}… (the job list's Stop stops it)", stop=self._watch_job(job))
        return job

    def _show_fix(self, image: Any, start: Callable[..., Any], count: int = 1) -> Any:
        from glossarion_mobile.ui.library.fix_image import FixImageSheet

        sheet, self.fix_sheet = self.fix_sheet, None
        if sheet is not None:
            sheet.close()   # another picture's open sheet is replaced
        self.fix_sheet = FixImageSheet(self.ctx, image, start=start, key=f"{self.key}-fix", count=count)
        page = self._page or getattr(self.ctx, "page", None)
        if page is not None:
            self.fix_sheet.show(page)
        return self.fix_sheet

    def fix_image(self, image: Any) -> Any:
        """**🛠 Fix this image…**: the Fix sheet of a chapter picture (``fix_image.FixImageSheet``); its 🛠 Fix starts
        the job (:meth:`start_fix`). None when it cannot open (no job, not a chapter picture, a GIF, busy)."""
        return self._show_fix(image, self.start_fix) if self._can_redraw(self._fix_image, image) else None

    async def start_fix(self, image: Any, prompt: str) -> Any:
        """The Fix sheet's 🛠 Fix: the Interactive Images job with ``prompt`` exactly as written (the desktop
        ``start_fix``). The gallery and the open viewer show the picture again when it is written. The job id, None
        when it did not start."""
        if not self._can_redraw(self._fix_image, image):
            return None
        job = await self._fix_image(image, prompt)
        if job:
            self._say(f"🛠 Fixing {image.file}… (the job list's Stop stops it)", stop=self._watch_job(job))
        return job

    # ---- several pictures at once ---------------------------------------------------------------------

    def _take_selected(self) -> list:
        """The ticked pictures a redraw can take."""
        images = self.redrawable()
        return images if images and self._can_redraw(self._redraw_images, images[0]) else []

    def fix_selected(self) -> Any:
        """**🛠 Fix selected (N)…**: one Fix sheet whose text goes with every ticked picture."""
        images = self._take_selected()

        async def start(_image: Any, prompt: str) -> Any:
            return await self._start_redraw(images, prompt)

        return self._show_fix(images[0], start, len(images)) if images else None

    async def regenerate_selected(self) -> Any:
        """**🔄 Regenerate selected (N)** (asked first when it is more than one picture)."""
        from glossarion_mobile.ui.glossary.common import ask

        images = self._take_selected()
        if not images:
            return None
        if len(images) > 1 and not await ask(
                self.ctx, title="Regenerate Images", confirm="Regenerate", cancel="Cancel",
                body=f"Draw {len(images)} pictures again? Each one is an image request to your provider. "
                     "The old pictures are kept as versions."):
            return None
        return await self._start_redraw(images)

    async def _start_redraw(self, images: list, prompt: Optional[str] = None) -> Any:
        if not self._can_redraw(self._redraw_images, images[0]):
            return None
        left = len(self.selected) - len(images)
        job = await self._redraw_images(images, prompt)
        if job:
            self._left_out = (f" · {left} left out (only chapter pictures can be redrawn, not GIFs or character pictures)"
                              if left > 0 else "")
            self._say(self._redraw_text(0, len(images), prompt is not None), stop=self._watch_job(job))
            self.exit_selection()
        return job

    def _redraw_text(self, done: int, total: int, fix: bool) -> str:
        return f"{'🛠 Fixing' if fix else '🔄 Regenerating'}: {done} of {total} done{self._left_out}"

    # ---- the book's jobs --------------------------------------------------------------------------------

    def _watch_job(self, job: Any = None) -> bool:
        """Follow ``job`` (None: just listen); False without a job service."""
        from glossarion_mobile.ui.tools.common import JobWatch

        jobs = getattr(self.ctx, "jobs", None)
        if jobs is None:
            return False
        if self._watch is None:
            self._watch = JobWatch(self.ctx, lambda snap: self.ctx.spawn(self.on_job_finished(snap)))
            subscribe = getattr(jobs, "subscribe", None)   # (job progress is not a transition)
            if callable(subscribe):
                self._unfollow = subscribe(lambda _view: self._follow_progress())
        self._watch.watch(job)
        return True

    def _adopt_jobs(self) -> None:
        """Follow this book's jobs that were started elsewhere (the Images tab, a card, before the sheet opened)."""
        from glossarion_mobile.ui.library.book_pictures import KIND, is_book_job

        if self.folder and self._watch_job():
            self._watch.adopt((KIND,), match=lambda snap: is_book_job(snap, self.folder))
            self._follow_progress()

    def _follow_progress(self) -> None:
        """A followed job moved on: its count in the note, and the pictures it wrote."""
        snap = self._watch.active() if self._watch is not None else None
        if snap is None:
            return
        done, total = int(getattr(snap.progress, "completed", 0) or 0), int(getattr(snap.progress, "total", 0) or 0)
        params = getattr(snap.spec, "params", None) or {}
        redraw, sheets = params.get("redraw_images"), _picture_sheets(params)
        if isinstance(redraw, dict) or sheets:
            if str(getattr(snap.state, "value", snap.state)).endswith("STOPPING"):
                self._say(STOPPING_NOTE)   # a picture that still finishes does not take the answer to Stop away
            elif sheets:   # Create reference sheet
                self._say(_core().CREATE_SHEET_DRAWING, stop=True)
            else:
                files = list(redraw.get("files") or ())
                self._say(self._redraw_text(done, total or len(files), redraw.get("prompt") is not None), stop=True)
        if (snap.id, done) != self._progress_seen:
            self._progress_seen = (snap.id, done)
            if done:
                self.ctx.spawn(self.poller.run_once())

    def stop_job(self) -> bool:
        """**⏹ Stop** beside the note: the followed job ends after the requests under way."""
        snap = self._watch.active() if self._watch is not None else None
        if snap is None:
            return False
        self.ctx.jobs.request_stop(snap.id)
        self._say(STOPPING_NOTE)
        return True

    async def on_job_finished(self, snap: Any) -> None:
        """A followed job ended: the new pictures (cards and the open viewer), or why they did not change."""
        result = dict(getattr(snap, "result", None) or {})
        params = getattr(getattr(snap, "spec", None), "params", None) or {}
        state = str(getattr(getattr(snap, "state", ""), "value", getattr(snap, "state", "")) or "")
        note = ""
        if "redraw_images" in params:
            told = result.get("redraw_images") or {}
            failed = [f"{file} ({error})" for file, error in told.get("failed") or ()]
            if failed:
                verb = "fixed" if told.get("fix") else "regenerated"
                note = f"{told.get('done', 0)} of {told.get('total', 0)} pictures {verb}. Failed: " + ", ".join(failed)
                left = told.get("total", 0) - told.get("done", 0) - len(failed)
                note += f". {left} stopped (unchanged)" if left > 0 else ""
            else:
                note = str(told.get("summary") or getattr(snap, "error", "") or "")
            note += self._left_out if note else ""
            self._left_out = ""
        elif _picture_sheets(params):   # Create reference sheet
            note = str((result.get("references") or {}).get("note") or getattr(snap, "error", "")
                       or "Stopped; the picture is unchanged.")
        else:
            for key, noun in (("fix_image", "fix"), ("regenerate_image", "regeneration")):
                if key not in params and key not in result:
                    continue
                one = result.get(key) or {}
                file = str(one.get("file") or (params.get(key) or {}).get("file", "") or "the picture")
                if one.get("stopped") or state == "CANCELLED":
                    note = f"The {noun} of {file} was stopped; the picture is unchanged."
                elif one.get("error") or state == "FAILED":
                    verb = "fixed" if key == "fix_image" else "regenerated"
                    note = f"{file} was not {verb}: {one.get('error') or getattr(snap, 'error', '') or 'failed'}"
        self._say(note)
        await self.load()
        if note and _picture_sheets(params) and self.viewer is not None and self.viewer._remove_keys is not None:
            self.viewer.say(note)   # the gallery's note is behind it

    async def step_picture_version(self, image: Any, delta: int) -> Any:
        """◀ Previous / Next ▶ of a regenerated chapter picture: that version goes into the chapter.
        Returns ``(index, count)`` or None."""
        if not _is_chapter_picture(image) or self.pictures.busy():
            return None
        moved = await self.ctx.io(thumbs.moving_files, _ipc().step_picture_version, self.folder, image.file, int(delta))
        if moved is not None:
            await self.load()
        return moved

    def go_to_chapter(self, image: Any) -> Any:
        if self.open_chapter is None or image is None or getattr(image, "is_sheet", False) or _is_version(image):
            return None   # a reference sheet has no chapter
        self.close_viewer()
        self.close()
        return self.open_chapter(image)

    def open_viewer(self, image: Any) -> Optional["ImageViewer"]:
        if image is None:
            return None
        viewer = ImageViewer(self.ctx, image, key=self.key, go_to_chapter=self.go_to_chapter if self.open_chapter else None,
                             delete=self.delete_images, export=True, items=self.viewer_items, characters=None,
                             pictures=self.pictures, after_change=self.load,
                             thumb=lambda item: thumbs.cached(item.path, thumbs.file_stamp(item.path), THUMB_SIZE),
                             use_version=self.use_version if self.versions_of else None,
                             regenerate_image=self.regenerate_image if self._regenerate_image else None,
                             fix_image=self.fix_image if self._fix_image else None,
                             step_version=self.step_picture_version)
        self.viewer = viewer
        page = self._page or getattr(self.ctx, "page", None)
        if page is not None:
            viewer.show(page)
        return viewer

    def viewer_items(self, image: Any) -> list:
        """The viewer's set: the gallery's current (filtered) list (↑ / ↓ go from character to character only from a
        card), also when ``image`` was replaced or deleted meanwhile (the viewer then shows the one at its place)."""
        items = self.visible()
        return items if any(item.id == image.id for item in items) or not os.path.isfile(image.path) else [image]

    def close_viewer(self) -> None:
        viewer, self.viewer = self.viewer, None
        if viewer is not None:
            viewer.close()

    # ---- sheet ---------------------------------------------------------------------------------------

    def build(self) -> ft.Control:
        page = getattr(self.ctx, "page", None)
        height = float(getattr(page, "height", 0) or 760) * 0.92
        return ft.Container(content=ft.Column([
            ft.Row([ft.Text("🖼 Gallery", theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                            expand=True),
                    self.count_text, self.select_button,
                    ft.IconButton(icon=ft.Icons.CLOSE, tooltip="Close", on_click=lambda e: self.close(),
                                  size_constraints=HIT_TARGET, key=f"{self.key}-close")],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=4),
            ft.Row([self.character_dd, self.chapter_dd], spacing=8),
            self.hint, self.selection_bar, self.note_row,
            self.empty_text, self.loader, self.grid,
        ], spacing=4, expand=True), padding=ft.Padding.only(left=12, right=12, bottom=8), height=height,
            key=f"{self.key}-sheet")

    def show(self, page: Any = None) -> "ImagesGallery":
        self._page = page or getattr(self.ctx, "page", None)
        self.closed = False
        self.loader.visible, self.grid.visible = True, False
        self.sheet = ft.BottomSheet(content=self.build(), scrollable=True,
                                    size_constraints=ft.BoxConstraints(max_width=SHEET_WIDTH),
                                    bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH, on_dismiss=self._dismissed)
        if self._page is not None:
            self._page.show_dialog(self.sheet)
        self._adopt_jobs()
        self.ctx.spawn(self._first_load())
        self.poller.start()
        return self

    def _dismissed(self, e: Any = None) -> None:
        """Swiped down or tapped outside: the sheet is gone, and so is its poll."""
        if e is None or getattr(e, "control", None) is self.sheet:
            self.sheet = None
            self._stop()

    def _stop(self) -> None:
        self.closed = True
        self.poller.stop()
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.stop()
        unfollow, self._unfollow = self._unfollow, None
        if unfollow is not None:
            unfollow()

    def close(self) -> None:
        self._stop()
        sheet, self.sheet = self.sheet, None
        if sheet is not None and self._page is not None:
            close_dialog(self._page, sheet)


#: the viewer's key hint, the zoom label's tooltip (desktop ``VIEWER_HINT``; here a pinch zooms too)
VIEWER_HINT = ("Pinch, the wheel or + / − zoom · drag to pan · double-tap or 0 fits · 1 = 100%\n← / → pictures · "
               "↑ / ↓ characters · Ctrl+S saves · Esc closes")
#: what the viewer needs beside the picture: its rows above and below, its sides, and the narrowest it gets
VIEWER_CHROME, VIEWER_SIDE, VIEWER_NARROW = 190, 16, 560
VIEWER_PROMPT_HEIGHT = 96
_LEFT, _RIGHT, _UP, _DOWN = ("arrow left", "left"), ("arrow right", "right"), ("arrow up", "up"), ("arrow down", "down")
_ZOOM_IN_KEYS = ("+", "=", "equal", "plus", "add", "numpad add")
_ZOOM_OUT_KEYS = ("-", "minus", "subtract", "numpad subtract", "−")
_FIT_KEYS = ("0", "digit 0", "numpad 0")
_ACTUAL_KEYS = ("1", "digit 1", "numpad 1")


def _image_id(image: Any) -> str:
    return str(getattr(image, "id", "") or getattr(image, "path", ""))


def _is_sheet(image: Any) -> bool:
    return bool(getattr(image, "is_sheet", False))


def _is_version(image: Any) -> bool:
    return bool(getattr(image, "is_version", False))


def _is_chapter_picture(image: Any) -> bool:
    return image is not None and getattr(image, "kind", "image") == "image"


def _picture_sheets(params: Any) -> Any:
    """The pictures of a Create reference sheet job (its ``params``); None for every other job."""
    references = (params or {}).get("references")
    return references.get("pictures") if isinstance(references, dict) else None


def _read_picture(path: str) -> tuple:
    """Blocking: ``(bytes or None, (width, height))`` of the picture ((0, 0) when it cannot be read)."""
    try:
        data = thumbs.file_bytes(path)
    except OSError:
        return None, (0, 0)
    size = _size_of(data)
    return (data, size) if all(size) else (None, (0, 0))


def _size_of(data: Optional[bytes]) -> tuple:
    try:
        from io import BytesIO

        from safe_image import open_image

        with open_image(BytesIO(data)) as picture:
            width, height = picture.size   # (the client shows a turned photo upright)
            return (height, width) if thumbs.turned(picture) >= 5 else (width, height)
    except Exception:
        return 0, 0


class ImageViewer:
    """The picture viewer (desktop ``ImageViewerDialog``): the gallery's pictures and the Characters cards' pictures.

    The sheet is as large as the picture (within the window) and its prompt is folded away. The picture's file is read
    in the background (``thumb(image)``: a small copy to show meanwhile, or None). A pinch, the wheel or − Fit 100% + zoom (5 % to 800 %, or 4 steps above
    the fit size), a drag pans, a double tap or 0 fits it again, 1 shows it at its own size. ◀ ▶ (← / →) walk the set
    (``items(image)``: a card's pictures of that character in card order, the gallery's filtered list), ↑ / ↓ the
    characters (``characters()``: the cards' names with pictures; None = no ↑ / ↓), Esc closes. The title is
    "<character> — <label> (n / m)" for a character picture, "<file> - <caption> (n / m)" for a chapter picture.

    A character picture (``image.is_sheet``) offers the sheet actions of ``pictures`` (``book_pictures.BookPictures``):
    Regenerate sheet, Regenerate sheet from…, Rename, Move left / right (Alt+← / →), Delete sheet… (Delete key); a
    chapter picture Go to chapter, 🛠 Fix this image… (``fix_image(image)``: the gallery's Fix sheet), 🔄 Regenerate
    image, the exports and Delete (``delete([image])``, async, the count deleted). A button
    whose callback is missing is hidden. ``after_change()`` (async) runs after a sheet action before the set is read
    again (the gallery reads its tiles). **💾 Save image…** (Ctrl+S) is there for every picture: its file under a
    name you choose."""

    def __init__(self, ctx: Any, image: Any, *, key: str = "ixg", go_to_chapter: Optional[Callable[[Any], Any]] = None,
                 delete: Optional[Callable[[Sequence[Any]], Any]] = None, export: bool = False,
                 items: Optional[Callable[[Any], Sequence[Any]]] = None,
                 characters: Optional[Callable[[], Optional[Sequence[str]]]] = None,
                 pictures: Any = None, after_change: Optional[Callable[[], Any]] = None,
                 use_version: Optional[Callable[[Any], Any]] = None,
                 regenerate_image: Optional[Callable[[Any], Any]] = None,
                 step_version: Optional[Callable[[Any, int], Any]] = None,
                 fix_image: Optional[Callable[[Any], Any]] = None,
                 thumb: Optional[Callable[[Any], Optional[bytes]]] = None) -> None:
        self.ctx = ctx
        self.key = key
        self._thumb = thumb
        #: the task reading the shown picture, and the state of the file it shows
        self.loading: Any = None
        self._load_serial = 0
        self._stamp: Any = None
        self._shown_path = ""
        self._said = ("", "")   # the picture and what :meth:`say` told about it
        self._delete = delete
        self._use_version = use_version
        self._regenerate_image = regenerate_image
        self._fix_image = fix_image
        self._step_version = step_version
        self._items = items
        self._characters = characters
        self.pictures = pictures
        self._after_change = after_change
        self._go_to_chapter = go_to_chapter
        self._export = export
        self._page: Any = None
        self._remove_keys: Any = None
        self.image = image
        self.items: list = [image]
        self.clip = ""
        self.size: tuple = (0, 0)
        self.fit_scale = 1.0
        self.zoom = 1.0          # the InteractiveViewer's scale: 1.0 = fitted
        self._pinch = 1.0
        page = getattr(ctx, "page", None)
        room = float(getattr(page, "width", 0) or 720)
        narrow = room < VIEWER_NARROW + 2 * VIEWER_SIDE   # a phone: a pinch zooms, no zoom buttons
        self.area = (max(240.0, room - 2 * VIEWER_SIDE),
                     max(220.0, float(getattr(page, "height", 0) or 760) - VIEWER_CHROME - (90 if narrow else 0)))
        muted = ft.Colors.ON_SURFACE_VARIANT
        style = small_style()
        self.title = ft.Text("", weight=ft.FontWeight.W_600, expand=True, max_lines=1,
                             overflow=ft.TextOverflow.ELLIPSIS, key=f"{key}-viewer-title")
        over = {"icon_color": ft.Colors.WHITE, "bgcolor": ft.Colors.with_opacity(0.4, ft.Colors.BLACK)}
        self.prev_button = ft.IconButton(icon=ft.Icons.CHEVRON_LEFT, tooltip="Previous picture (←)", **over,
                                         size_constraints=HIT_TARGET, key=f"{key}-viewer-prev",
                                         on_click=lambda e: self.step(-1))
        self.next_button = ft.IconButton(icon=ft.Icons.CHEVRON_RIGHT, tooltip="Next picture (→)", **over,
                                         size_constraints=HIT_TARGET, key=f"{key}-viewer-next",
                                         on_click=lambda e: self.step(1))
        self.zoom_label = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_SMALL, color=muted, tooltip=VIEWER_HINT,
                                  key=f"{key}-viewer-zoom")
        core = _core()
        self.zoom_out_button = ft.TextButton(content="−", style=style, width=32, visible=not narrow,
                                             tooltip="Zoom out (−)", key=f"{key}-viewer-zoom-out",
                                             on_click=lambda e: self.zoom_by(1 / core.VIEWER_ZOOM_STEP))
        self.fit_button = ft.TextButton(content="Fit", style=style, width=44, visible=not narrow,
                                        tooltip="Fit the picture (0 or double-tap)",
                                        key=f"{key}-viewer-fit", on_click=lambda e: self.fit())
        self.actual_button = ft.TextButton(content="100%", style=style, width=56, visible=not narrow,
                                           tooltip="The picture at its own size (1)",
                                           key=f"{key}-viewer-actual", on_click=lambda e: self.set_zoom(1.0))
        self.zoom_in_button = ft.TextButton(content="+", style=style, width=32, visible=not narrow,
                                            tooltip="Zoom in (+)", key=f"{key}-viewer-zoom-in",
                                            on_click=lambda e: self.zoom_by(core.VIEWER_ZOOM_STEP))
        self.picture_box = ft.Container(alignment=ft.Alignment.CENTER, border_radius=tokens.RADII["chip"],
                                        clip_behavior=ft.ClipBehavior.HARD_EDGE, key=f"{key}-viewer-box")
        self.interactive: Optional[ft.InteractiveViewer] = None
        self.picture: Optional[ft.Image] = None
        self.info = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=muted, expand=True, max_lines=1,
                            overflow=ft.TextOverflow.ELLIPSIS, key=f"{key}-viewer-info")
        self.prompt = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, selectable=True, color=muted,
                              key=f"{key}-viewer-prompt")
        # the prompt is long: folded until asked for, and it scrolls on its own
        self.prompt_open = False
        self.prompt_box = ft.Container(content=ft.Column([self.prompt], scroll=ft.ScrollMode.AUTO),
                                       height=VIEWER_PROMPT_HEIGHT, visible=False, key=f"{key}-viewer-prompt-box")
        self.prompt_button = ft.TextButton(content="Prompt ▸", style=style, key=f"{key}-viewer-prompt-toggle",
                                           tooltip="The text the picture was drawn from",
                                           on_click=lambda e: self.show_prompt(not self.prompt_open))
        self.save_button = ft.TextButton(content=SAVE_IMAGE_LABEL, style=style, key=f"{key}-viewer-save",
                                         tooltip="Save this picture's file (Ctrl+S)",
                                         on_click=lambda e: ctx.spawn(self.save_image()))
        # a chapter picture
        self.chapter_button = ft.TextButton(content="📄 Go to chapter", style=style, key=f"{key}-viewer-chapter",
                                            on_click=lambda e: self.go_to_chapter())
        self.fix_button = ft.TextButton(content=f"🛠 {FIX_LABEL}", tooltip=FIX_TOOLTIP, style=style, key=f"{key}-viewer-fix",
                                        on_click=lambda e: self.fix_image())
        self.export_video_button = ft.TextButton(content="🎬 Export video", style=style, key=f"{key}-viewer-export-video",
                                                 on_click=lambda e: ctx.spawn(self.export(self.clip)))
        self.export_gif_button = ft.TextButton(content="🎞 Export GIF", style=style, key=f"{key}-viewer-export-gif",
                                               on_click=lambda e: ctx.spawn(self.export(self.image.path)))
        self.delete_button = ft.TextButton(content="🗑 Delete", key=f"{key}-viewer-delete",
                                           style=small_style(color=ft.Colors.ERROR),
                                           on_click=lambda e: ctx.spawn(self.delete()))
        # a character picture (reference sheet or your own image)
        self.regenerate_button = ft.TextButton(content=f"🔄 {core.REGENERATE_SHEET_LABEL}",
                                               style=style, key=f"{key}-viewer-regenerate",
                                               on_click=lambda e: ctx.spawn(self.sheet_action("regenerate")))
        self.regenerate_from_button = ft.TextButton(content=core.REGENERATE_SHEET_FROM_LABEL,
                                                    style=style, key=f"{key}-viewer-regenerate-from",
                                                    on_click=lambda e: ctx.spawn(self.sheet_action("regenerate_from")))
        self.create_sheet_button = ft.TextButton(content=core.PICTURE_SHEET_LABEL, style=style,
                                                 key=f"{key}-viewer-create-sheet",
                                                 on_click=lambda e: ctx.spawn(self.sheet_action("create_sheet")))
        self.rename_button = ft.TextButton(content=f"✏ {core.RENAME_SHEET_LABEL}", style=style, key=f"{key}-viewer-rename",
                                           tooltip=core.RENAME_PICTURE_TIP,
                                           on_click=lambda e: ctx.spawn(self.sheet_action("rename")))
        self.move_left_button = ft.TextButton(content=f"◀ {core.MOVE_LEFT_LABEL}", style=style, key=f"{key}-viewer-left",
                                              tooltip="Move it left on the card (Alt+←)",
                                              on_click=lambda e: ctx.spawn(self.sheet_action("left")))
        self.move_right_button = ft.TextButton(content=f"{core.MOVE_RIGHT_LABEL} ▶", style=style, key=f"{key}-viewer-right",
                                               tooltip="Move it right on the card (Alt+→)",
                                               on_click=lambda e: ctx.spawn(self.sheet_action("right")))
        self.delete_sheet_button = ft.TextButton(content=f"🗑 {core.DELETE_SHEET_LABEL}",
                                                 key=f"{key}-viewer-delete-sheet",
                                                 style=small_style(color=ft.Colors.ERROR),
                                                 tooltip="Delete it (Delete key; ◀ Previous on the card brings it back)",
                                                 on_click=lambda e: ctx.spawn(self.sheet_action("delete")))
        self.regenerate_image_button = ft.TextButton(content=core.REGENERATE_IMAGE_LABEL,
                                                     tooltip=core.REGENERATE_IMAGE_TIP,
                                                     style=style, key=f"{key}-viewer-regenerate-image",
                                                     on_click=lambda e: ctx.spawn(self.regenerate_image()))
        # a regenerated chapter picture's versions (the old pictures are kept)
        self.previous_version_button = ft.TextButton(content=core.PREVIOUS_VERSION_LABEL,
                                                     style=style, key=f"{key}-viewer-previous-version",
                                                     on_click=lambda e: ctx.spawn(self.step_picture_version(-1)))
        self.picture_version_text = ft.Text("", weight=ft.FontWeight.W_600, key=f"{key}-viewer-version")
        self.next_version_button = ft.TextButton(content=core.NEXT_VERSION_LABEL, style=style, key=f"{key}-viewer-next-version",
                                                 on_click=lambda e: ctx.spawn(self.step_picture_version(1)))
        self.version_row = ft.Row([self.previous_version_button, self.picture_version_text, self.next_version_button],
                                  spacing=0, tight=True, visible=False, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                  key=f"{key}-viewer-versions")
        self.chapter_buttons = (self.chapter_button, self.fix_button, self.regenerate_image_button,
                                self.export_video_button,
                                self.export_gif_button, self.delete_button)
        self.sheet_buttons = (self.regenerate_button, self.regenerate_from_button, self.create_sheet_button, self.rename_button,
                              self.move_left_button, self.move_right_button, self.delete_sheet_button)
        # a picture of one of a character's art versions (View versions): it becomes the character's art
        self.version_button = ft.FilledTonalButton(content=core.USE_VERSION_LABEL, style=style, key=f"{key}-viewer-use-version",
                                                   visible=False, on_click=lambda e: ctx.spawn(self.use_version()))
        self.close_button = ft.IconButton(icon=ft.Icons.CLOSE, tooltip="Close (Esc)", size_constraints=HIT_TARGET,
                                          key=f"{key}-viewer-close", on_click=lambda e: self.close())
        # the arrows lie on the picture's sides
        arrow = {"top": 0, "bottom": 0, "width": 48, "alignment": ft.Alignment.CENTER}
        self.stage = ft.Stack([self.picture_box, ft.Container(content=self.prev_button, left=6, **arrow),
                               ft.Container(content=self.next_button, right=6, **arrow)],
                              alignment=ft.Alignment.CENTER)
        self.column = ft.Column([
            # no ``wrap``: an expanding title inside a wrapping row is a Flutter layout error (the whole viewer
            # rendered as a grey box)
            ft.Row([self.title, self.zoom_out_button, self.zoom_label, self.zoom_in_button,
                    self.fit_button, self.actual_button, self.close_button],
                   spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.stage,
            ft.Row([self.version_row, self.info, self.prompt_button], spacing=8,
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.prompt_box,
            ft.Row([*self.chapter_buttons, *self.sheet_buttons, self.version_button, self.save_button],
                   alignment=ft.MainAxisAlignment.CENTER, wrap=True, spacing=2, run_spacing=0),
        ], tight=True, spacing=4, horizontal_alignment=ft.CrossAxisAlignment.CENTER)
        self.body = ft.Container(content=self.column, padding=ft.Padding.only(left=VIEWER_SIDE, right=VIEWER_SIDE,
                                                                              top=4, bottom=12))
        self.narrowest = min(VIEWER_NARROW, self.area[0])
        self.sheet = ft.BottomSheet(content=self.body, scrollable=True, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
                                    size_constraints=ft.BoxConstraints(max_width=max(640.0, room)),
                                    on_dismiss=self._dismissed)
        self.show_image(image, push=False)

    # ---- the set ------------------------------------------------------------------------------------

    @property
    def index(self) -> int:
        wanted = _image_id(self.image)
        return next((i for i, item in enumerate(self.items) if _image_id(item) == wanted), 0)

    def _host_items(self, image: Any) -> list:
        try:
            items = list(self._items(image) or ()) if self._items is not None else []
        except Exception:
            log.debug("the viewer's set could not be read", exc_info=True)
            items = []
        return items or [image]

    def show_image(self, image: Any, *, push: bool = True) -> None:
        """Show ``image`` (fitted) with its set, title and actions."""
        self._said = ("", "")
        self.image = image
        self.items = self._host_items(image)
        if not any(_image_id(item) == _image_id(image) for item in self.items):
            self.items = [image] + self.items
        self._load_picture()
        self._show_details()
        if push:
            self._push()

    def refresh_items(self) -> bool:
        """The set changed (a sheet renamed, moved, redrawn or deleted): the same picture again, or the one now at its
        place, or close when the set is empty. False when it closed."""
        index, character = self.index, getattr(self.image, "character", "")
        items = self._host_items(self.image)
        if _is_sheet(self.image):
            items = [item for item in items if os.path.isfile(item.path)]
            own = [item for item in items if character and getattr(item, "character", "") == character]
            if own:   # its place among them
                items = own
                before = [_image_id(item) for item in self.items if getattr(item, "character", "") == character]
                index = before.index(_image_id(self.image)) if _image_id(self.image) in before else 0
        found = next((item for item in items if _image_id(item) == _image_id(self.image)), None)
        if found is None:
            items = [item for item in items if _image_id(item) != _image_id(self.image) and os.path.isfile(item.path)]
            if not items:
                self.close()
                return False
            self.show_image(items[min(index, len(items) - 1)])
            return True
        # the same file, but another version of a regenerated picture in it: read it again
        same_file = (found.path == self.image.path
                     and getattr(found, "picture_version", 0) == getattr(self.image, "picture_version", 0)
                     and getattr(found, "picture_versions", 1) == getattr(self.image, "picture_versions", 1)
                     and thumbs.file_stamp(found.path) == self._stamp)   # a fixed picture: the same file, new bytes
        self.image, self.items = found, items
        if not same_file:
            self._load_picture(keep=found.path == self._shown_path)
        self._show_details()
        self._push()
        return True

    def step(self, delta: int) -> bool:
        """← / → (◀ ▶): the previous / next picture of the set (each starts fitted)."""
        target = self.index + int(delta)
        if 0 <= target < len(self.items):
            self.show_image(self.items[target])
            return True
        return False

    def character_step(self, delta: int) -> bool:
        """↑ / ↓ (from a card): the previous / next character's first picture."""
        try:
            names = list(self._characters() or ()) if self._characters is not None else []
        except Exception:
            names = []
        character = getattr(self.image, "character", "")
        if not names or character not in names or self.pictures is None:
            return False
        target = names.index(character) + int(delta)
        if not 0 <= target < len(names):
            return False
        items = self.pictures.items(names[target])
        if not items:
            return False
        self.show_image(items[0])
        return True

    # ---- the picture --------------------------------------------------------------------------------

    def _load_picture(self, *, keep: bool = False) -> None:
        """Show the picture: its small copy (``keep``: the picture shown now) until its file is read."""
        image = self.image
        self._load_serial += 1
        self._stamp, self._shown_path = thumbs.file_stamp(image.path), image.path
        if not (keep and self.picture is not None):
            small = self._thumb(image) if self._thumb is not None and self._stamp else None
            self._set_picture(small, _size_of(small) if small else (0, 0))
        self.loading = self.ctx.spawn(self._read_file(image, self._load_serial))

    async def _read_file(self, image: Any, serial: int) -> None:
        data, size = await self.ctx.io(_read_picture, image.path)
        if serial != self._load_serial:
            return   # another picture is shown meanwhile
        self._set_picture(data, size, final=True)
        self._push()

    def _set_picture(self, data: Optional[bytes], size: tuple, *, final: bool = False) -> None:
        core = _core()
        width, height = self.size = size
        self.fit_scale = min(self.area[0] / width, self.area[1] / height) if width and height else 1.0
        if final:   # a tiny picture is not blown up to a blur
            self.fit_scale = min(self.fit_scale, core.VIEWER_MAX_ZOOM)
        if data:
            box = (max(1.0, width * self.fit_scale), max(1.0, height * self.fit_scale))
            least = min(1.0, core.VIEWER_MIN_ZOOM / self.fit_scale)
            most = max(1.0, core.clamp_viewer_zoom(float("inf"), self.fit_scale) / self.fit_scale)
            key = f"{self.key}-viewer-zoomer-{_image_id(self.image)}"
            if self.interactive is not None and self.interactive.key == key and self.picture is not None:
                self.picture.src = data   # the same picture, sharper (or redrawn): its zoom stays
                self.picture.width, self.picture.height = box
                self.interactive.min_scale, self.interactive.max_scale = least, most
            else:
                self.zoom, self._pinch = 1.0, 1.0
                self.picture = ft.Image(src=data, fit=ft.BoxFit.CONTAIN, gapless_playback=True,
                                        width=box[0], height=box[1],   # (a small one shows at its own size otherwise)
                                        key=f"{self.key}-viewer-image")
                # each picture its own InteractiveViewer: a new one starts fitted
                self.interactive = ft.InteractiveViewer(
                    content=self.picture, min_scale=least, max_scale=most, pan_enabled=True, scale_enabled=True,
                    expand=True, key=key, on_interaction_update=self._on_interaction_update,
                    on_interaction_end=self._on_interaction_end)
                self.picture_box.content = ft.GestureDetector(content=self.interactive, expand=True,
                                                              on_double_tap=lambda e: self.fit())
        else:
            box = (self.narrowest, min(320.0, self.area[1]))
            self.zoom, self._pinch = 1.0, 1.0
            self.interactive = self.picture = None
            self.picture_box.content = (ft.Text("The image file could not be read.") if final
                                        else HalgakosLoader(text="Loading the picture…", column=True))
        self.picture_box.width, self.picture_box.height = box
        # the sheet is as wide as the picture, with room for the buttons
        self.stage.width = max(box[0], self.narrowest)
        self.body.width = self.stage.width + 2 * VIEWER_SIDE
        self._show_zoom()

    def show_prompt(self, value: bool) -> None:
        """**Prompt ▸**: the text the picture was drawn from, folded by default."""
        self.prompt_open = bool(value)
        self.prompt_button.content = "Prompt ▾" if value else "Prompt ▸"
        self.prompt_box.visible = self.prompt_open and bool(self.prompt.value)
        self._push(self.prompt_button, self.prompt_box)

    def scale(self) -> float:
        """The picture's scale now (1.0 = its own size)."""
        return self.fit_scale * self.zoom

    def fitted(self) -> bool:
        return abs(self.zoom - 1.0) < 0.01

    def _show_zoom(self) -> None:
        self.zoom_label.value = ("Fit · " if self.fitted() else "") + f"{round(self.scale() * 100)}%"

    def _apply(self, factor: Optional[float]) -> None:
        """Zoom the InteractiveViewer by ``factor`` (None = back to fitted)."""
        viewer = self.interactive
        self._show_zoom()
        self._push(self.zoom_label)
        if viewer is None:
            return

        async def run() -> None:
            try:
                if factor is None:
                    await viewer.reset(animation_duration=ft.Duration(milliseconds=150))
                else:
                    await viewer.zoom(factor)
            except Exception as exc:   # not on a page (tests) or the client went away
                log.debug("viewer zoom: %s", exc)

        spawn = getattr(self.ctx, "spawn", None)
        if callable(spawn) and getattr(self.ctx, "page", None) is not None:
            spawn(run())

    def set_zoom(self, scale: float) -> float:
        """Zoom to ``scale`` (1.0 = 100 %), within the viewer's limits. Returns the scale now."""
        target = _core().clamp_viewer_zoom(scale, self.fit_scale) / self.fit_scale
        factor = target / self.zoom if self.zoom else target
        self.zoom = target
        self._apply(factor)
        return self.scale()

    def zoom_by(self, factor: float) -> float:
        return self.set_zoom(self.scale() * float(factor))

    def fit(self) -> None:
        """0 / double tap / Fit: the whole picture again."""
        self.zoom = 1.0
        self._apply(None)

    def _on_interaction_update(self, e: Any) -> None:
        try:
            self._pinch = float(getattr(e, "scale", 1.0) or 1.0)
        except (TypeError, ValueError):
            pass

    def _on_interaction_end(self, e: Any = None) -> None:
        """A pinch (or wheel) ended: keep its zoom, held to the viewer's limits."""
        factor, self._pinch = self._pinch, 1.0
        viewer = self.interactive
        if viewer is None or factor == 1.0:
            return
        self.zoom = min(max(self.zoom * factor, viewer.min_scale), viewer.max_scale)
        self._show_zoom()
        self._push(self.zoom_label)

    # ---- keys ---------------------------------------------------------------------------------------

    def on_key(self, e: Any) -> bool:
        """The viewer's keys (the page gives them here first while it is open); True when one was used."""
        name = str(getattr(e, "key", "") or "").strip().lower()
        ctrl, alt = bool(getattr(e, "ctrl", False) or getattr(e, "meta", False)), bool(getattr(e, "alt", False))
        if ctrl and not alt and name in ("s", "key s"):
            self.ctx.spawn(self.save_image())
            return True
        if ctrl:
            return False   # Ctrl+= / Ctrl+- stay the app's text size
        sheet = _is_sheet(self.image)
        if name in _LEFT or name in _RIGHT:
            delta = -1 if name in _LEFT else 1
            if alt:
                if sheet:
                    self.ctx.spawn(self.sheet_action("left" if delta < 0 else "right"))
                return sheet
            self.step(delta)
            return True
        if alt:
            return False
        if name in _UP or name in _DOWN:
            self.character_step(-1 if name in _UP else 1)
            return True
        if name in ("escape", "esc"):
            self.close()
            return True
        if name == "delete":
            self.ctx.spawn(self.sheet_action("delete") if sheet else self.delete())
            return True
        if name in _ZOOM_IN_KEYS:
            self.zoom_by(_core().VIEWER_ZOOM_STEP)
            return True
        if name in _ZOOM_OUT_KEYS:
            self.zoom_by(1 / _core().VIEWER_ZOOM_STEP)
            return True
        if name in _FIT_KEYS:
            self.fit()
            return True
        if name in _ACTUAL_KEYS:
            self.set_zoom(1.0)
            return True
        return False

    # ---- details and actions ------------------------------------------------------------------------

    def _show_details(self) -> None:
        image = self.image
        count = len(self.items)
        position = f" ({self.index + 1} / {count})" if count > 1 else ""
        sheet = _is_sheet(image)
        if sheet:
            self.title.value = f"{image.character} — {image.label}{position}"
            self.info.value = image.file
            self.prompt.value = ""
        else:
            file = str(getattr(image, "file", "") or "")
            self.title.value = _caption(image) + position
            details = [file] if file else []
            if getattr(image, "picture_version_text", ""):
                details.append(image.picture_version_text)
            if getattr(image, "aspect_ratio", ""):
                details.append(f"Ratio {image.aspect_ratio}")
            self.info.value = " · ".join(details)
            self.prompt.value = str(getattr(image, "prompt", "") or "")
        self.title.tooltip = self.title.value
        self.prompt_button.visible = bool(self.prompt.value)
        self.prompt_box.visible = self.prompt_open and bool(self.prompt.value)
        self.prev_button.disabled = self.index <= 0
        self.next_button.disabled = self.index >= count - 1
        self.prev_button.visible = self.next_button.visible = count > 1
        self.clip = str(getattr(image, "video", "") or "")
        gif = getattr(image, "media", "image") == "gif"
        # another picture (the Art style reference, a version's picture) has no chapter actions
        other = getattr(image, "kind", "image") in ("picture", "version")
        version = _is_version(image)
        if version:
            self.info.value = f"v{image.version + 1}: {image.chapter_title}" + (" (current)" if image.current else "")
        if self._said[0] == image.path:   # read again: what was said stays
            self.info.value = self._said[1]
        self.info.tooltip = self.info.value
        # Go to chapter: a chapter picture's; on a reference sheet (from the gallery) it shows why it cannot
        self.chapter_button.visible = self._go_to_chapter is not None and not other
        self.chapter_button.disabled = sheet
        self.chapter_button.tooltip = _ipc().GALLERY_SHEET_NO_CHAPTER if sheet else "Open the chapter file"
        self.export_video_button.visible = self._export and bool(self.clip) and not sheet and not other
        self.export_gif_button.visible = self._export and gif and not sheet and not other
        self.delete_button.visible = self._delete is not None and not sheet and not other
        chapter_picture = _is_chapter_picture(image)
        busy = self.pictures.busy() if self.pictures is not None else ""
        self.fix_button.visible = self._fix_image is not None and chapter_picture
        self.fix_button.disabled = gif or bool(busy)
        self.fix_button.tooltip = busy or (FIX_GIF_TOOLTIP if gif else FIX_TOOLTIP)
        self.regenerate_image_button.visible = self._regenerate_image is not None and chapter_picture
        self.regenerate_image_button.disabled = gif or bool(busy)
        self.regenerate_image_button.tooltip = busy or ("A GIF is made by the video model: rebuild its chapter "
                                                        "instead" if gif else _core().REGENERATE_IMAGE_TIP)
        count, at = int(getattr(image, "picture_versions", 1) or 1), int(getattr(image, "picture_version", 0) or 0)
        self.version_row.visible = chapter_picture and count > 1 and self._step_version is not None
        if self.version_row.visible:   # (the row says it already)
            self.info.value = " · ".join(part for part in self.info.value.split(" · ")
                                         if part != image.picture_version_text)
        if self.version_row.visible:
            self.picture_version_text.value = image.picture_version_text
            self.previous_version_button.disabled = at <= 0 or bool(busy)
            self.next_version_button.disabled = at >= count - 1 or bool(busy)
            self.previous_version_button.tooltip = f"Show v{at} in the chapter" if at > 0 else \
                "This is the first version"
            self.next_version_button.tooltip = f"Show v{at + 2} in the chapter" if at < count - 1 else \
                "This is the last version"
        self.version_button.visible = version and self._use_version is not None
        self.version_button.disabled = version and bool(image.current)
        for button in self.sheet_buttons:
            button.visible = sheet and self.pictures is not None
        if sheet and self.pictures is not None:
            self._show_sheet_actions()

    async def use_version(self) -> Any:
        """**✔ Use this version**: the shown version becomes its character's art (the gallery's)."""
        if not _is_version(self.image) or self.image.current or self._use_version is None:
            return None
        result = await self._use_version(self.image)
        self.refresh_items()
        return result

    async def regenerate_image(self) -> Any:
        """**🔄 Regenerate image** (the gallery's job); the viewer shows the new picture when the gallery reads it."""
        if self._regenerate_image is None or not _is_chapter_picture(self.image):
            return None
        job = await self._regenerate_image(self.image)
        self._show_details()
        self._push()
        return job

    def fix_image(self) -> Any:
        """**🛠 Fix this image…** (the gallery's Fix sheet over the viewer)."""
        if self._fix_image is None or not _is_chapter_picture(self.image) or getattr(self.image, "media", "") == "gif":
            return None
        return self._fix_image(self.image)

    async def step_picture_version(self, delta: int) -> Any:
        """◀ Previous / Next ▶ of a regenerated chapter picture (the gallery's)."""
        if self._step_version is None or not _is_chapter_picture(self.image):
            return None
        moved = await self._step_version(self.image, delta)
        if moved is not None:
            self.refresh_items()
        return moved

    def _show_sheet_actions(self) -> None:
        core = _core()
        state = self.pictures.state(self.image.character, self.image.file)
        busy = state["busy"]
        noun = core.picture_noun(state)
        can_draw = getattr(self.pictures, "can_regenerate", True)
        can_regenerate = state["drawn"] and can_draw
        self.regenerate_button.visible = self.regenerate_from_button.visible = can_regenerate
        self.regenerate_button.disabled = bool(busy)
        self.regenerate_button.tooltip = busy or (core.REGENERATE_FIRST_SHEET_TIP if state["first"]
                                                  else core.REGENERATE_SHEET_TIP)
        self.regenerate_from_button.disabled = not state["choices"] or bool(busy)
        self.regenerate_from_button.tooltip = core.regenerate_from_tooltip(state)
        self.create_sheet_button.visible = can_draw and not state["drawn"]
        self.create_sheet_button.disabled = bool(busy)
        self.create_sheet_button.tooltip = core.picture_sheet_tooltip(state)
        self.rename_button.content = f"✏ Rename {noun}…"
        self.rename_button.disabled = bool(busy)
        self.move_left_button.disabled = not state["can_left"] or bool(busy)
        self.move_right_button.disabled = not state["can_right"] or bool(busy)
        self.delete_sheet_button.content = f"🗑 Delete {noun}…"
        self.delete_sheet_button.disabled = bool(busy)

    async def sheet_action(self, what: str, argument: Any = None) -> Any:
        """A character picture's action (``BookPictures.run_action``); then the set is shown again."""
        if not _is_sheet(self.image) or self.pictures is None:
            return None
        if what in ("left", "right") and self.pictures.busy():
            return None
        self._said = ("", "")
        result = await self.pictures.run_action(self.image.character, self.image.file, what, argument)
        if self._after_change is not None:
            try:
                outcome = self._after_change()
                if hasattr(outcome, "__await__"):
                    await outcome
            except Exception:
                log.debug("the viewer's host did not refresh", exc_info=True)
        self.refresh_items()
        return result

    def go_to_chapter(self) -> Any:
        if self._go_to_chapter is None or _is_sheet(self.image):
            return None
        return self._go_to_chapter(self.image)

    def say(self, text: str) -> None:
        """``text`` in the line under the picture, until the next picture or action."""
        self._said = (self.image.path, text)
        self.info.value = self.info.tooltip = text
        self._push(self.info)

    async def save_image(self) -> bool:
        """**💾 Save image…**; the line under the picture says how it went (a snackbar is behind the sheet)."""
        image = self.image
        self._said = ("", "")   # how an earlier save went
        self._show_details()

        def say(text: str) -> None:
            if self.image.path == image.path:   # (the same picture may have been read again meanwhile)
                self.say(text)

        name = os.path.basename(str(getattr(image, "file", "") or ""))   # (a cropped copy's own name is a hash)
        same_type = os.path.splitext(name)[1].lower() == os.path.splitext(image.path)[1].lower()
        return await save_image(self.ctx, image.path, say,
                                name if same_type and name != os.path.basename(image.path) else "")

    async def export(self, path: str) -> Any:
        """Per-clip export: the file's export options (share / save), the app's own FileBridge."""
        from glossarion_mobile.ui.library.media_export import export_files

        return await export_files(self.ctx, [path])

    async def delete(self) -> int:
        """Delete a chapter picture (the gallery's question); the next picture of the set is shown."""
        if _is_sheet(self.image):
            return int(await self.sheet_action("delete") or 0)
        if getattr(self.image, "kind", "image") in ("picture", "version"):
            return 0
        index = self.index
        count = await self._delete([self.image]) if self._delete is not None else 0
        if count:
            items = [item for item in self._host_items(self.image)
                     if _image_id(item) != _image_id(self.image) and os.path.isfile(item.path)]
            if len(self.items) <= 1 or not items:
                self.close()
            else:
                self.show_image(items[min(index, len(items) - 1)])
        return count

    def _push(self, *controls: Any) -> None:
        push = getattr(self.ctx, "push", None)
        if callable(push) and self._page is not None:
            try:
                push(*(controls or (self.column,)))
            except Exception:
                log.debug("the viewer could not be redrawn", exc_info=True)

    def show(self, page: Any) -> None:
        from glossarion_mobile.ui.keyboard import push_key_handler

        self._page = page
        page.show_dialog(self.sheet)
        self._remove_keys = push_key_handler(page, self.on_key)

    def _dismissed(self, e: Any = None) -> None:
        remove, self._remove_keys = self._remove_keys, None
        if remove is not None:
            remove()

    def close(self) -> None:
        self._dismissed()
        if self._page is not None:
            close_dialog(self._page, self.sheet)


class PicturePicker:
    """Pick pictures from a list (desktop ``BookImagePicker``): Replace art › From the book's images… / From generated
    images…. A sheet with the gallery's tiles (``paths`` with ``labels``); a tap ticks a picture (one at a time
    unless ``multiple``), **Use** answers the ticked paths, Cancel or a swipe answers []. :meth:`choose` awaits it.
    ``current``: the picture ticked when it opens (the one in use). It opens at once; the thumbnails follow."""

    def __init__(self, ctx: Any, paths: Sequence[str], *, title: str, labels: Optional[Sequence[str]] = None,
                 multiple: bool = True, key: str = "ix-pick", current: Optional[str] = None) -> None:
        self.ctx = ctx
        self.paths = [str(p) for p in paths or ()]
        self.labels = [str(label) for label in labels] if labels else [os.path.basename(p) for p in self.paths]
        self.multiple = multiple
        self.key = key
        self.picked: list = [p for p in self.paths if current and os.path.normcase(os.path.abspath(p))
                             == os.path.normcase(os.path.abspath(str(current)))][:1]
        self.tiles: list = []
        self.filler = _ThumbFiller(ctx, lambda: self.tiles, lambda: self.sheet is not None)
        self._answer: Any = None
        self._page: Any = None
        self.title = ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                             expand=True, key=f"{key}-title")
        self.hint = ft.Text("Tap a picture to pick it" + (" (several are fine)" if multiple else ""),
                            theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                            key=f"{key}-hint")
        self.grid = _grid(f"{key}-grid", on_scroll=self.filler.on_scroll, scroll_interval=150)
        self.use_button = ft.FilledButton(content="Use", key=f"{key}-use", disabled=not self.picked,
                                          on_click=lambda e: self._finish(list(self.picked)))
        self.cancel_button = ft.TextButton(content="Cancel", key=f"{key}-cancel", on_click=lambda e: self._finish([]))
        self.sheet: Any = None

    def render(self) -> None:
        if not self.tiles:
            self.tiles = [_Tile(path, label, key=f"{self.key}-tile-{i}", on_click=lambda e, i=i: self.toggle(i))
                          for i, (path, label) in enumerate(zip(self.paths, self.labels))]
            self.grid.controls = [tile.control for tile in self.tiles]
        for tile in self.tiles:
            tile.select(True, tile.path in self.picked)
        self.use_button.disabled = not self.picked
        self.use_button.content = f"Use ({len(self.picked)})" if self.multiple and self.picked else "Use"
        if self.sheet is not None:
            self.ctx.push(self.use_button, *(tile.control for tile in self.tiles))

    def toggle(self, index: int) -> list:
        path = self.paths[index]
        if path in self.picked:
            self.picked.remove(path)
        elif self.multiple:
            self.picked.append(path)
        else:
            self.picked = [path]
        self.render()
        return list(self.picked)

    def build(self) -> ft.Control:
        page = getattr(self.ctx, "page", None)
        height = float(getattr(page, "height", 0) or 760) * 0.8
        return ft.Container(content=ft.Column([
            ft.Row([self.title], vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.hint, self.grid,
            ft.Row([self.cancel_button, self.use_button], alignment=ft.MainAxisAlignment.END, spacing=6),
        ], spacing=6, expand=True), padding=ft.Padding.symmetric(horizontal=12, vertical=8), height=height,
            key=f"{self.key}-sheet")

    def _finish(self, paths: list) -> None:
        answer, self._answer = self._answer, None
        sheet, self.sheet = self.sheet, None
        if sheet is not None and self._page is not None:
            close_dialog(self._page, sheet)
        if answer is not None and not answer.done():
            answer.set_result(paths)

    async def choose(self) -> list:
        """Show the sheet and answer the picked paths ([] = cancelled)."""
        self._page = getattr(self.ctx, "page", None)
        self._answer = answer = asyncio.get_running_loop().create_future()
        self.render()
        self.sheet = ft.BottomSheet(content=self.build(), scrollable=True,
                                    size_constraints=ft.BoxConstraints(max_width=SHEET_WIDTH), bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
                                    on_dismiss=lambda e: self._finish([]) if self.sheet is not None else None)
        if self._page is not None:
            self._page.show_dialog(self.sheet)
            stamps = await self.ctx.io(lambda: [thumbs.file_stamp(path) for path in self.paths])
            for tile, stamp in zip(self.tiles, stamps):
                tile.wanted = stamp
            self.filler.from_memory()
            self.ctx.push(*(tile.control for tile in self.tiles if tile.stamp is not None))
            self.filler.start()
        else:
            self._finish([])
        return await answer
