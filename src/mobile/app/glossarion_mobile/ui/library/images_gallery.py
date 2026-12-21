"""Interactive Images gallery (Book page › Images › ⋯ › Gallery, Tools › Interactive Images › Gallery; desktop
``interactive_images_gui.InteractiveImagesGalleryDialog``).

A bottom sheet with a grid of the book's AI images: each card shows the image, its chapter and the characters
present. Filter by character (the glossary's names) and chapter. Long-press a card to start selecting, tap to
add or remove cards, then **Delete selected**; a tap outside a selection opens the picture viewer (``ImageViewer``:
zoom, ◀ ▶ through the filtered list, Delete · Go to chapter). Everything is the shared
``interactive_images_progress_core`` (``gallery_images`` / ``gallery_filter`` / ``delete_gallery_images``: the same
text-checked delete the desktop gallery uses).

The Chapter filter's **Reference sheets** item lists the characters' pictures (``gallery_reference_sheets``; "All
chapters" stays the chapter pictures), tiles "<character> (<label>)" with the card's ⋯ menu; the Character filter
applies to them, Delete selected takes them off their cards (◀ Previous version brings them back) and Go to chapter is off
for them ("A reference sheet has no chapter").
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.library.fix_image import FIX_GIF_TOOLTIP, FIX_LABEL, FIX_TOOLTIP, config_snapshot
from glossarion_mobile.ui.theme import HIT_TARGET

__all__ = ["ALL_CHAPTERS", "ALL_CHARACTERS", "ImageViewer", "ImagesGallery", "PicturePicker", "THUMB_SIZE"]

log = logging.getLogger("glossarion.library.ui")

THUMB_SIZE = 256
POLL_INTERVAL = 2.0   # seconds between the open sheet's checks for new images (the Book page's poll)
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


class ImagesGallery:
    """The gallery of one book's output ``folder``. ``open_chapter(image)`` opens the image's chapter (the
    caller's Reader / Book page); ``on_changed()`` runs after images were deleted."""

    def __init__(self, ctx: Any, folder: str, *, open_chapter: Optional[Callable[[Any], Any]] = None,
                 on_changed: Optional[Callable[[], Any]] = None, key: str = "ixg", pictures: Any = None,
                 regenerate_image: Optional[Callable[[Any], Any]] = None,
                 fix_image: Optional[Callable[[Any, str], Any]] = None) -> None:
        from glossarion_mobile.ui.library.book_pictures import BookPictures

        self.ctx = ctx
        #: ``regenerate(image)`` (async): the viewer's Regenerate image job (None = the button is hidden)
        self._regenerate_image = regenerate_image
        #: ``fix(image, prompt)`` (async): the Fix this image job (None = the viewer's Fix this image… is hidden)
        self._fix_image = fix_image
        self.fix_sheet: Any = None
        self._fix_watch: Any = None
        self.folder = str(folder or "")
        self.open_chapter = open_chapter
        self.on_changed = on_changed
        self.key = key
        #: the characters' pictures ("Reference sheets"): the Characters screen's (its cards follow the changes),
        #: else this book's references.json read here
        self.pictures = pictures if pictures is not None else BookPictures(ctx, self.folder)
        self.images: list = []
        self.glossary_names: list = []
        self.thumbs: dict = {}
        self.filter_character = ""
        self.filter_chapter = ""
        #: a character whose art versions the Chapter filter offers (a card's View versions; '' = none)
        self.versions_of = ""
        self.selected: set = set()
        self.selecting = False
        self.sheet: Any = None
        self.viewer: Any = None
        self._page: Any = None
        self.character_dd = ft.Dropdown(label="Character", dense=True, expand=True, key=f"{key}-character",
                                        on_select=lambda e: self.set_character(e.control.value))
        self.chapter_dd = ft.Dropdown(label="Chapter", dense=True, expand=True, key=f"{key}-chapter",
                                      on_select=lambda e: self.set_chapter(e.control.value))
        self.count_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_SMALL, key=f"{key}-count")
        self.note = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.TERTIARY, visible=False,
                            key=f"{key}-note")
        self.hint = ft.Text("Long-press a card to select; then tap to add or remove.",
                            theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                            key=f"{key}-hint")
        self.select_text = ft.Text("", weight=ft.FontWeight.W_600, key=f"{key}-selected")
        self.select_all_button = ft.TextButton(content="Select all", key=f"{key}-select-all",
                                               on_click=lambda e: self.select_all())
        self.cancel_button = ft.TextButton(content="Cancel", key=f"{key}-cancel",
                                           on_click=lambda e: self.exit_selection())
        self.export_button = ft.TextButton(content="🎬 Export clips", key=f"{key}-export", visible=False,
                                           on_click=lambda e: self.ctx.spawn(self.export_selected()))
        self.delete_button = ft.FilledButton(content="🗑 Delete selected", key=f"{key}-delete",
                                             style=ft.ButtonStyle(bgcolor=ft.Colors.ERROR,
                                                                  color=ft.Colors.ON_ERROR),
                                             on_click=lambda e: self.ctx.spawn(self.delete_selected()))
        self.selection_bar = ft.Row([self.select_text, self.select_all_button, self.cancel_button, self.export_button,
                                     self.delete_button],
                                    spacing=4, wrap=True, visible=False, key=f"{key}-selection")
        self.grid = ft.GridView(max_extent=170, child_aspect_ratio=0.78, spacing=8, run_spacing=8, expand=True,
                                key=f"{key}-grid")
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
        self.signature = ipc.book_signature(self.folder)   # before reading: a write meanwhile reads again
        model = ipc.open_progress(self.folder)
        self.pictures.reload()   # (a copy of its own: read again; the Characters screen's stays its own)
        refs = self.pictures.refs()
        images = ipc.gallery_images(model) + ipc.gallery_reference_sheets(self.folder, refs) + (
            ipc.gallery_art_versions(self.folder, self.versions_of, refs) if self.versions_of else [])
        names = core.character_names(core.load_glossary_entries(
            self.folder, owner=core.glossary_resolver(config_snapshot(self.ctx))))
        thumbs = {}
        for image in images:
            data = self.thumbs.get((image.id, os.path.getmtime(image.path)))
            if data is None:
                data = ipc.gallery_thumbnail(image.path, THUMB_SIZE)
            thumbs[(image.id, os.path.getmtime(image.path))] = data
        return images, names, thumbs

    async def load(self) -> list:
        """Read the book's images, glossary names and thumbnails (off the UI thread) and draw the grid."""
        images, names, thumbs = await self.ctx.io(self._read)
        self.images, self.glossary_names, self.thumbs = images, names, thumbs
        ids = {image.id for image in images}
        self.selected &= ids
        if not self.selected:
            self.selecting = False
        self._fill_filters()
        self.render()
        if self.viewer is not None and self.viewer._page is not None:
            self.viewer.refresh_items()   # a regenerated picture: the viewer shows the new one and its versions
        return images

    async def _tick(self) -> None:
        """The poll: the images again when a run wrote the book's images (or translation) progress since."""
        if self.sheet is None or not self.folder:
            return
        signature = await self.ctx.io(_ipc().book_signature, self.folder)
        if signature != self.signature:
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

    def _thumb(self, image: Any) -> Optional[bytes]:
        try:
            return self.thumbs.get((image.id, os.path.getmtime(image.path)))
        except OSError:
            return None

    def _card(self, image: Any) -> ft.Control:
        selected = image.id in self.selected
        data = self._thumb(image)
        picture: ft.Control = (ft.Image(src=data, fit=ft.BoxFit.COVER, expand=True,
                                        border_radius=tokens.RADII["card"]) if data
                               else ft.Container(content=ft.Icon(ft.Icons.BROKEN_IMAGE), expand=True,
                                                 alignment=ft.Alignment.CENTER,
                                                 bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH))
        layers: list = [picture]
        if self.selecting:
            layers.append(ft.Container(
                content=ft.Icon(ft.Icons.CHECK_CIRCLE if selected else ft.Icons.RADIO_BUTTON_UNCHECKED, size=22,
                                color=ft.Colors.PRIMARY if selected else ft.Colors.ON_SURFACE_VARIANT),
                alignment=ft.Alignment.TOP_RIGHT, padding=4, key=f"{self.key}-mark-{image.id}"))
        caption: ft.Control = ft.Text(_caption(image), size=11, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS,
                                      tooltip=_caption(image), expand=True)
        if getattr(image, "is_sheet", False) and not self.selecting:
            # a character's picture: its card's ⋯ menu (Rename sheet…, Move, Delete sheet…, Regenerate sheet)
            caption = ft.Row([caption, self._sheet_menu(image)], spacing=0,
                             vertical_alignment=ft.CrossAxisAlignment.CENTER)
        elif _is_version(image) and not self.selecting:
            # a picture of one of a character's art versions: ✔ Use this version
            use = ft.IconButton(icon=ft.Icons.CHECK_CIRCLE_OUTLINE, tooltip=(
                "This is the current version" if image.current else _core().USE_VERSION_LABEL),
                disabled=bool(image.current), key=f"{self.key}-use-{image.id}", size_constraints=HIT_TARGET,
                on_click=lambda e, i=image: self.ctx.spawn(self.use_version(i)))
            caption = ft.Row([caption, use], spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER)
        return ft.Container(
            content=ft.Column([
                ft.Stack(layers, expand=True),
                caption,
            ], spacing=2),
            key=f"{self.key}-card-{image.id}", padding=4, border_radius=tokens.RADII["card"],
            bgcolor=ft.Colors.SECONDARY_CONTAINER if selected else ft.Colors.SURFACE_CONTAINER_LOW,
            border=ft.Border.all(2, ft.Colors.PRIMARY) if selected else None,
            on_click=lambda e, i=image: self.tap(i.id), on_long_press=lambda e, i=image: self.long_press(i.id),
            ink=True)

    def _sheet_menu(self, image: Any) -> ft.Control:
        """The ⋯ menu of a character's picture tile (the card's picture menu, ``book_pictures.picture_menu_items``)."""
        from glossarion_mobile.ui.library.book_pictures import picture_menu_items

        state = self.pictures.state(image.character, image.file)
        return ft.PopupMenuButton(
            content=ft.Text("⋯", size=16), tooltip="Picture actions", key=f"{self.key}-tile-menu-{image.id}",
            items=picture_menu_items(state, lambda what, i=image: self.ctx.spawn(self.sheet_action(i, what)),
                                     key=f"{self.key}-tile-{image.id}",
                                     regenerate=getattr(self.pictures, "can_regenerate", False)))

    async def sheet_action(self, image: Any, what: str, argument: Any = None) -> Any:
        """A tile menu's action on a character's picture; the tiles are read again after a change."""
        if what == "open":
            return self.open_viewer(image)
        result = await self.pictures.run_action(image.character, image.file, what, argument)
        await self.load()
        return result

    def render(self) -> None:
        shown = self.visible()
        self.grid.controls = [self._card(image) for image in shown]
        self.empty_text.visible = not shown
        self.empty_text.value = ("No images yet. Build the chapters first." if not self.images
                                 else "No image matches the filters.")
        self.count_text.value = f"{len(shown)} of {len(self.images)} images"
        self._sync_selection_bar()
        self.ctx.push(self.grid, self.empty_text, self.count_text, self.character_dd, self.chapter_dd)

    def _sync_selection_bar(self) -> None:
        count = len(self.selected)
        self.selection_bar.visible = self.selecting
        self.hint.visible = not self.selecting and bool(self.images)
        self.select_text.value = f"{count} selected"
        self.delete_button.content = f"🗑 Delete selected ({count})" if count else "🗑 Delete selected"
        # a version's pictures are never deleted here
        self.delete_button.disabled = not any(not _is_version(image) for image in self.selected_images())
        self.export_button.visible = bool(self.selected_clips())
        self.ctx.push(self.selection_bar, self.hint, self.select_text, self.delete_button, self.export_button)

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
        self.toggle(image_id, force=True)

    def toggle(self, image_id: str, force: Optional[bool] = None) -> None:
        on = (image_id not in self.selected) if force is None else force
        if on:
            self.selected.add(image_id)
        else:
            self.selected.discard(image_id)
        if not self.selected:
            self.selecting = False
        self.render()

    def select_all(self) -> None:
        self.selecting = True
        self.selected = {image.id for image in self.visible()}
        self.render()

    def exit_selection(self) -> None:
        self.selecting = False
        self.selected = set()
        self.render()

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
            self.note.value, self.note.visible = busy, True
            self.ctx.push(self.note)
            return 0
        questions = ([ipc.gallery_delete_confirmation(len(images))] if images else []) + (
            [core.picture_delete_confirmation([(sheet.character, sheet.label) for sheet in sheets])] if sheets else [])
        if not await ask(self.ctx, title="Delete Images", body="\n\n".join(questions),
                         confirm="Delete", cancel="Cancel", destructive=True):
            return 0
        removed = await self.pictures.delete([(sheet.character, sheet.file) for sheet in sheets], ask=False) \
            if sheets else 0
        if not images:
            self.selected = set()
            self.selecting = False
            await self.load()
            return removed
        try:
            result = await self.ctx.io(ipc.delete_gallery_images, self.folder, images)
        except Exception as exc:
            log.exception("gallery delete failed")
            self.ctx.say(f"Could not delete the images: {exc}")
            return removed
        result.deleted += removed
        if result.skipped:
            self.note.value = f"{len(result.skipped)} image(s) were kept: " + "; ".join(
                f"{image.file}: {reason}" for image, reason in result.skipped[:2])
            self.note.visible = True
        else:
            self.note.visible = False
        self.ctx.push(self.note)
        self.selected = set()
        self.selecting = False
        await self.load()
        if result.deleted and self.on_changed is not None:
            try:
                self.on_changed()
            except Exception:
                log.debug("gallery on_changed failed", exc_info=True)
        return result.deleted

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
            self.note.value, self.note.visible = busy, True
            self.ctx.push(self.note)
            return None
        done = await self.pictures.use_version(image.character, image.version)
        await self.load()
        return done

    async def regenerate_image(self, image: Any) -> Any:
        """**🔄 Regenerate image**: the chapter picture drawn again from its own prompt, ratio and references (the
        Interactive Images job; the old picture is kept as a version). The poll reads the gallery again when it is
        done, and the open viewer shows the new picture. None when it cannot start."""
        if self._regenerate_image is None or not _is_chapter_picture(image) or getattr(image, "media", "") == "gif":
            return None
        busy = self.pictures.busy()
        if busy:
            self.note.value, self.note.visible = busy, True
            self.ctx.push(self.note)
            return None
        job = await self._regenerate_image(image)
        if job:
            self.note.value, self.note.visible = (f"🔄 Regenerating {image.file}… (the job list's Stop stops it)",
                                                  True)
            self.ctx.push(self.note)
        return job

    def fix_image(self, image: Any) -> Any:
        """**🛠 Fix this image…**: the Fix sheet of a chapter picture (``fix_image.FixImageSheet``); its 🛠 Fix starts
        the job (:meth:`start_fix`). None when it cannot open (no job, not a chapter picture, a GIF, busy)."""
        from glossarion_mobile.ui.library.fix_image import FixImageSheet

        if self._fix_image is None or not _is_chapter_picture(image) or getattr(image, "media", "") == "gif":
            return None
        busy = self.pictures.busy()
        if busy:
            self.note.value, self.note.visible = busy, True
            self.ctx.push(self.note)
            return None
        sheet, self.fix_sheet = self.fix_sheet, None
        if sheet is not None:
            sheet.close()   # another picture's open sheet is replaced
        self.fix_sheet = FixImageSheet(self.ctx, image, start=self.start_fix, key=f"{self.key}-fix")
        page = self._page or getattr(self.ctx, "page", None)
        if page is not None:
            self.fix_sheet.show(page)
        return self.fix_sheet

    async def start_fix(self, image: Any, prompt: str) -> Any:
        """The Fix sheet's 🛠 Fix: the Interactive Images job with ``prompt`` exactly as written (the desktop
        ``start_fix``); the job list's Stop stops it. The gallery and the open viewer show the picture again when it
        ends (the desktop gallery's ``_on_fix_finished``). The job id, None when it did not start."""
        if self._fix_image is None or not _is_chapter_picture(image):
            return None
        busy = self.pictures.busy()
        if busy:
            self.note.value, self.note.visible = busy, True
            self.ctx.push(self.note)
            return None
        job = await self._fix_image(image, prompt)
        if job:
            self.note.value, self.note.visible = (f"🛠 Fixing {image.file}… (the job list's Stop stops it)", True)
            self.ctx.push(self.note)
            self._watch_fix(job, image.file)
        return job

    def _watch_fix(self, job: Any, file: str) -> None:
        from glossarion_mobile.ui.tools.common import JobWatch

        if getattr(self.ctx, "jobs", None) is None:
            return
        if self._fix_watch is None:
            self._fix_watch = JobWatch(self.ctx, lambda snap: self.ctx.spawn(self.on_fix_finished(snap)))
        self._fix_watch.watch(job)

    async def on_fix_finished(self, snap: Any) -> None:
        """A fix ended: the new picture (cards and the open viewer), or why it did not change."""
        result = dict(getattr(snap, "result", None) or {}).get("fix_image") or {}
        file = str(result.get("file") or getattr(getattr(snap, "spec", None), "params", {}).get(
            "fix_image", {}).get("file", "") or "the picture")
        state = str(getattr(getattr(snap, "state", ""), "value", getattr(snap, "state", "")) or "")
        if result.get("stopped") or state == "CANCELLED":
            note = f"The fix of {file} was stopped; the picture is unchanged."
        elif result.get("error") or state == "FAILED":
            note = f"{file} was not fixed: {result.get('error') or getattr(snap, 'error', '') or 'failed'}"
        else:
            note = ""
        self.note.value, self.note.visible = note, bool(note)
        self.ctx.push(self.note)
        await self.load()

    async def step_picture_version(self, image: Any, delta: int) -> Any:
        """◀ Previous version / Next version ▶ of a regenerated chapter picture: that version goes into the chapter.
        Returns ``(index, count)`` or None."""
        if not _is_chapter_picture(image) or self.pictures.busy():
            return None
        moved = await self.ctx.io(_ipc().step_picture_version, self.folder, image.file, int(delta))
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
        card)."""
        items = self.visible()
        return items if any(item.id == image.id for item in items) else [image]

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
                    self.count_text, ft.IconButton(icon=ft.Icons.CLOSE, tooltip="Close", on_click=lambda e: self.close(), size_constraints=HIT_TARGET,
                                                   key=f"{self.key}-close")],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            ft.Row([self.character_dd, self.chapter_dd], spacing=8),
            self.hint, self.selection_bar, self.note,
            self.empty_text, self.grid,
        ], spacing=6, expand=True), padding=ft.Padding.symmetric(horizontal=12, vertical=8), height=height,
            key=f"{self.key}-sheet")

    def show(self, page: Any = None) -> "ImagesGallery":
        self._page = page or getattr(self.ctx, "page", None)
        self.sheet = ft.BottomSheet(content=self.build(), scrollable=True, show_drag_handle=True,
                                    bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH, on_dismiss=self._dismissed)
        if self._page is not None:
            self._page.show_dialog(self.sheet)
        self.ctx.spawn(self.load())
        self.poller.start()
        return self

    def _dismissed(self, e: Any = None) -> None:
        """Swiped down or tapped outside: the sheet is gone, and so is its poll."""
        if e is None or getattr(e, "control", None) is self.sheet:
            self.sheet = None
            self.poller.stop()

    def close(self) -> None:
        self.poller.stop()
        watch, self._fix_watch = self._fix_watch, None
        if watch is not None:
            watch.stop()
        sheet, self.sheet = self.sheet, None
        if sheet is not None and self._page is not None:
            close_dialog(self._page, sheet)


#: the viewer's key hint (desktop ``VIEWER_HINT``; here a pinch zooms too)
VIEWER_HINT = ("Pinch, the wheel or + / − zoom · drag to pan · double-tap or 0 fits · 1 = 100% · ← / → pictures · "
               "↑ / ↓ characters · Esc closes")
VIEWER_AREA = 0.6   # the picture's share of the window height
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


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except (OSError, TypeError):
        return 0.0


def _picture_size(path: str) -> tuple:
    """``(width, height)`` of the picture (0, 0 when it cannot be read)."""
    try:
        from safe_image import open_image

        with open_image(path) as picture:
            return tuple(picture.size)
    except Exception:
        return 0, 0


class ImageViewer:
    """The picture viewer (desktop ``ImageViewerDialog``): the gallery's pictures and the Characters cards' pictures.

    The picture opens fitted to the sheet; a pinch, the wheel or − Fit 100% + zoom (5 % to 800 %, or 4 steps above
    the fit size), a drag pans, a double tap or 0 fits it again, 1 shows it at its own size. ◀ ▶ (← / →) walk the set
    (``items(image)``: a card's pictures of that character in card order, the gallery's filtered list), ↑ / ↓ the
    characters (``characters()``: the cards' names with pictures; None = no ↑ / ↓), Esc closes. The title is
    "<character> — <label> (n / m)" for a character picture, "<file> - <caption> (n / m)" for a chapter picture.

    A character picture (``image.is_sheet``) offers the sheet actions of ``pictures`` (``book_pictures.BookPictures``):
    Regenerate sheet, Regenerate sheet from…, Rename, Move left / right (Alt+← / →), Delete sheet… (Delete key); a
    chapter picture Go to chapter, 🛠 Fix this image… (``fix_image(image)``: the gallery's Fix sheet), 🔄 Regenerate
    image, the exports and Delete (``delete([image])``, async, the count deleted). A button
    whose callback is missing is hidden. ``after_change()`` (async) runs after a sheet action before the set is read
    again (the gallery reads its tiles)."""

    def __init__(self, ctx: Any, image: Any, *, key: str = "ixg", go_to_chapter: Optional[Callable[[Any], Any]] = None,
                 delete: Optional[Callable[[Sequence[Any]], Any]] = None, export: bool = False,
                 items: Optional[Callable[[Any], Sequence[Any]]] = None,
                 characters: Optional[Callable[[], Optional[Sequence[str]]]] = None,
                 pictures: Any = None, after_change: Optional[Callable[[], Any]] = None,
                 use_version: Optional[Callable[[Any], Any]] = None,
                 regenerate_image: Optional[Callable[[Any], Any]] = None,
                 step_version: Optional[Callable[[Any, int], Any]] = None,
                 fix_image: Optional[Callable[[Any], Any]] = None) -> None:
        self.ctx = ctx
        self.key = key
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
        self.area = (max(240.0, float(getattr(page, "width", 0) or 720) - 48),
                     max(220.0, float(getattr(page, "height", 0) or 760) * VIEWER_AREA))
        muted = ft.Colors.ON_SURFACE_VARIANT
        self.title = ft.Text("", weight=ft.FontWeight.W_600, expand=True, max_lines=2,
                             overflow=ft.TextOverflow.ELLIPSIS, key=f"{key}-viewer-title")
        self.prev_button = ft.IconButton(icon=ft.Icons.CHEVRON_LEFT, tooltip="Previous picture (←)",
                                         size_constraints=HIT_TARGET, key=f"{key}-viewer-prev",
                                         on_click=lambda e: self.step(-1))
        self.next_button = ft.IconButton(icon=ft.Icons.CHEVRON_RIGHT, tooltip="Next picture (→)",
                                         size_constraints=HIT_TARGET, key=f"{key}-viewer-next",
                                         on_click=lambda e: self.step(1))
        self.zoom_label = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_SMALL, color=muted,
                                  key=f"{key}-viewer-zoom")
        core = _core()
        self.zoom_out_button = ft.TextButton(content="−", tooltip="Zoom out (−)", key=f"{key}-viewer-zoom-out",
                                             on_click=lambda e: self.zoom_by(1 / core.VIEWER_ZOOM_STEP))
        self.fit_button = ft.TextButton(content="Fit", tooltip="Fit the picture (0 or double-tap)",
                                        key=f"{key}-viewer-fit", on_click=lambda e: self.fit())
        self.actual_button = ft.TextButton(content="100%", tooltip="The picture at its own size (1)",
                                           key=f"{key}-viewer-actual", on_click=lambda e: self.set_zoom(1.0))
        self.zoom_in_button = ft.TextButton(content="+", tooltip="Zoom in (+)", key=f"{key}-viewer-zoom-in",
                                            on_click=lambda e: self.zoom_by(core.VIEWER_ZOOM_STEP))
        self.picture_box = ft.Container(height=self.area[1], alignment=ft.Alignment.CENTER,
                                        border_radius=tokens.RADII["card"], clip_behavior=ft.ClipBehavior.HARD_EDGE,
                                        key=f"{key}-viewer-box")
        self.interactive: Optional[ft.InteractiveViewer] = None
        self.info = ft.Text("", weight=ft.FontWeight.W_600, key=f"{key}-viewer-info")
        self.prompt = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, selectable=True, color=muted,
                              key=f"{key}-viewer-prompt")
        self.hint = ft.Text(VIEWER_HINT, theme_style=ft.TextThemeStyle.LABEL_SMALL, color=muted,
                            key=f"{key}-viewer-hint")
        # a chapter picture
        self.chapter_button = ft.TextButton(content="📄 Go to chapter", key=f"{key}-viewer-chapter",
                                            on_click=lambda e: self.go_to_chapter())
        self.fix_button = ft.TextButton(content=f"🛠 {FIX_LABEL}", tooltip=FIX_TOOLTIP, key=f"{key}-viewer-fix",
                                        on_click=lambda e: self.fix_image())
        self.export_video_button = ft.TextButton(content="🎬 Export video", key=f"{key}-viewer-export-video",
                                                 on_click=lambda e: ctx.spawn(self.export(self.clip)))
        self.export_gif_button = ft.TextButton(content="🎞 Export GIF", key=f"{key}-viewer-export-gif",
                                               on_click=lambda e: ctx.spawn(self.export(self.image.path)))
        self.delete_button = ft.TextButton(content="🗑 Delete", key=f"{key}-viewer-delete",
                                           style=ft.ButtonStyle(color=ft.Colors.ERROR),
                                           on_click=lambda e: ctx.spawn(self.delete()))
        # a character picture (reference sheet or your own image)
        self.regenerate_button = ft.TextButton(content=f"🔄 {core.REGENERATE_SHEET_LABEL}",
                                               key=f"{key}-viewer-regenerate",
                                               on_click=lambda e: ctx.spawn(self.sheet_action("regenerate")))
        self.regenerate_from_button = ft.TextButton(content=core.REGENERATE_SHEET_FROM_LABEL,
                                                    key=f"{key}-viewer-regenerate-from",
                                                    on_click=lambda e: ctx.spawn(self.sheet_action("regenerate_from")))
        self.rename_button = ft.TextButton(content=f"✏ {core.RENAME_SHEET_LABEL}", key=f"{key}-viewer-rename",
                                           tooltip=core.RENAME_PICTURE_TIP,
                                           on_click=lambda e: ctx.spawn(self.sheet_action("rename")))
        self.move_left_button = ft.TextButton(content=f"◀ {core.MOVE_LEFT_LABEL}", key=f"{key}-viewer-left",
                                              tooltip="Move it left on the card (Alt+←)",
                                              on_click=lambda e: ctx.spawn(self.sheet_action("left")))
        self.move_right_button = ft.TextButton(content=f"{core.MOVE_RIGHT_LABEL} ▶", key=f"{key}-viewer-right",
                                               tooltip="Move it right on the card (Alt+→)",
                                               on_click=lambda e: ctx.spawn(self.sheet_action("right")))
        self.delete_sheet_button = ft.TextButton(content=f"🗑 {core.DELETE_SHEET_LABEL}",
                                                 key=f"{key}-viewer-delete-sheet",
                                                 style=ft.ButtonStyle(color=ft.Colors.ERROR),
                                                 tooltip="Delete it (Delete key; ◀ Previous version on the card brings it back)",
                                                 on_click=lambda e: ctx.spawn(self.sheet_action("delete")))
        self.regenerate_image_button = ft.TextButton(content=core.REGENERATE_IMAGE_LABEL,
                                                     tooltip=core.REGENERATE_IMAGE_TIP,
                                                     key=f"{key}-viewer-regenerate-image",
                                                     on_click=lambda e: ctx.spawn(self.regenerate_image()))
        # a regenerated chapter picture's versions (the old pictures are kept)
        self.previous_version_button = ft.TextButton(content=core.PREVIOUS_VERSION_LABEL,
                                                     key=f"{key}-viewer-previous-version",
                                                     on_click=lambda e: ctx.spawn(self.step_picture_version(-1)))
        self.picture_version_text = ft.Text("", weight=ft.FontWeight.W_600, key=f"{key}-viewer-version")
        self.next_version_button = ft.TextButton(content=core.NEXT_VERSION_LABEL, key=f"{key}-viewer-next-version",
                                                 on_click=lambda e: ctx.spawn(self.step_picture_version(1)))
        self.version_row = ft.Row([self.previous_version_button, self.picture_version_text, self.next_version_button],
                                  spacing=4, visible=False, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                  key=f"{key}-viewer-versions")
        self.chapter_buttons = (self.chapter_button, self.fix_button, self.regenerate_image_button,
                                self.export_video_button,
                                self.export_gif_button, self.delete_button)
        self.sheet_buttons = (self.regenerate_button, self.regenerate_from_button, self.rename_button,
                              self.move_left_button, self.move_right_button, self.delete_sheet_button)
        # a picture of one of a character's art versions (View versions): it becomes the character's art
        self.version_button = ft.FilledTonalButton(content=core.USE_VERSION_LABEL, key=f"{key}-viewer-use-version",
                                                   visible=False, on_click=lambda e: ctx.spawn(self.use_version()))
        self.close_button = ft.TextButton(content="Close", key=f"{key}-viewer-close", on_click=lambda e: self.close())
        self.column = ft.Column([
            # no ``wrap``: an expanding title inside a wrapping row is a Flutter layout error (the whole viewer
            # rendered as a grey box)
            ft.Row([self.prev_button, self.next_button, self.title, self.zoom_label, self.zoom_out_button,
                    self.fit_button, self.actual_button, self.zoom_in_button],
                   spacing=2, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.picture_box, self.info, self.version_row, self.prompt, self.hint,
            ft.Row([*self.chapter_buttons, *self.sheet_buttons, self.version_button, self.close_button],
                   alignment=ft.MainAxisAlignment.END, wrap=True, spacing=2, run_spacing=2),
        ], tight=True, scroll=ft.ScrollMode.AUTO, spacing=8)
        self.sheet = ft.BottomSheet(content=ft.Container(content=self.column, padding=16),
                                    show_drag_handle=True, scrollable=True, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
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
            if character:
                items = [item for item in items if getattr(item, "character", "") == character] or items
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
                     and _mtime(found.path) == self._mtime)   # a fixed picture: the same file, new bytes
        self.image, self.items = found, items
        if not same_file:
            self._load_picture()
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

    def _load_picture(self) -> None:
        image = self.image
        data = None
        self._mtime = _mtime(image.path)
        try:
            with open(image.path, "rb") as handle:
                data = handle.read()
        except OSError:
            data = None
        self.size = _picture_size(image.path) if data else (0, 0)
        width, height = self.size
        self.fit_scale = min(self.area[0] / width, self.area[1] / height) if width and height else 1.0
        self.zoom, self._pinch = 1.0, 1.0
        core = _core()
        if data:
            picture = ft.Image(src=data, fit=ft.BoxFit.CONTAIN, key=f"{self.key}-viewer-image")
            # each picture its own InteractiveViewer: a new one starts fitted
            self.interactive = ft.InteractiveViewer(
                content=picture, min_scale=min(1.0, core.VIEWER_MIN_ZOOM / self.fit_scale),
                max_scale=max(1.0, core.clamp_viewer_zoom(float("inf"), self.fit_scale) / self.fit_scale),
                pan_enabled=True, scale_enabled=True, expand=True, key=f"{self.key}-viewer-zoomer-{_image_id(image)}",
                on_interaction_update=self._on_interaction_update, on_interaction_end=self._on_interaction_end)
            self.picture_box.content = ft.GestureDetector(content=self.interactive, expand=True,
                                                          on_double_tap=lambda e: self.fit())
        else:
            self.interactive = None
            self.picture_box.content = ft.Text("The image file could not be read.")
        self._show_zoom()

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
            self.title.value = (f"{file} - " if file else "") + _caption(image) + position
            details = [_caption(image)]
            if getattr(image, "picture_version_text", ""):
                details.append(image.picture_version_text)
            if getattr(image, "aspect_ratio", ""):
                details.append(f"Ratio {image.aspect_ratio}")
            self.info.value = " | ".join(details)
            self.prompt.value = str(getattr(image, "prompt", "") or "")
        self.prompt.visible = bool(self.prompt.value)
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
        """◀ Previous version / Next version ▶ of a regenerated chapter picture (the gallery's)."""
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
        can_regenerate = state["drawn"] and getattr(self.pictures, "can_regenerate", True)
        self.regenerate_button.visible = self.regenerate_from_button.visible = can_regenerate
        self.regenerate_button.disabled = bool(busy)
        self.regenerate_button.tooltip = busy or (core.REGENERATE_FIRST_SHEET_TIP if state["first"]
                                                  else core.REGENERATE_SHEET_TIP)
        self.regenerate_from_button.disabled = not state["choices"] or bool(busy)
        self.regenerate_from_button.tooltip = core.regenerate_from_tooltip(state)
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
    ``current``: the picture ticked when it opens (the one in use)."""

    def __init__(self, ctx: Any, paths: Sequence[str], *, title: str, labels: Optional[Sequence[str]] = None,
                 multiple: bool = True, key: str = "ix-pick", current: Optional[str] = None) -> None:
        self.ctx = ctx
        self.paths = [str(p) for p in paths or ()]
        self.labels = [str(label) for label in labels] if labels else [os.path.basename(p) for p in self.paths]
        self.multiple = multiple
        self.key = key
        self.picked: list = [p for p in self.paths if current and os.path.normcase(os.path.abspath(p))
                             == os.path.normcase(os.path.abspath(str(current)))][:1]
        self.thumbs: dict = {}
        self._answer: Any = None
        self._page: Any = None
        self.title = ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                             expand=True, key=f"{key}-title")
        self.hint = ft.Text("Tap a picture to pick it" + (" (several are fine)" if multiple else ""),
                            theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                            key=f"{key}-hint")
        self.grid = ft.GridView(max_extent=170, child_aspect_ratio=0.78, spacing=8, run_spacing=8, expand=True,
                                key=f"{key}-grid")
        self.use_button = ft.FilledButton(content="Use", key=f"{key}-use", disabled=not self.picked,
                                          on_click=lambda e: self._finish(list(self.picked)))
        self.cancel_button = ft.TextButton(content="Cancel", key=f"{key}-cancel", on_click=lambda e: self._finish([]))
        self.sheet: Any = None

    def _read(self) -> dict:
        ipc = _ipc()
        return {path: ipc.gallery_thumbnail(path, THUMB_SIZE) for path in self.paths if os.path.isfile(path)}

    def _tile(self, index: int) -> ft.Control:
        path, picked = self.paths[index], self.paths[index] in self.picked
        data = self.thumbs.get(path)
        picture: ft.Control = (ft.Image(src=data, fit=ft.BoxFit.COVER, expand=True, border_radius=tokens.RADII["card"])
                               if data else ft.Container(content=ft.Icon(ft.Icons.IMAGE), expand=True,
                                                         alignment=ft.Alignment.CENTER,
                                                         bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH))
        mark = ft.Container(content=ft.Icon(ft.Icons.CHECK_CIRCLE if picked else ft.Icons.RADIO_BUTTON_UNCHECKED,
                                            size=22, color=ft.Colors.PRIMARY if picked else ft.Colors.ON_SURFACE_VARIANT),
                            alignment=ft.Alignment.TOP_RIGHT, padding=4)
        return ft.Container(
            content=ft.Column([ft.Stack([picture, mark], expand=True),
                               ft.Text(self.labels[index], size=11, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS,
                                       tooltip=self.labels[index])], spacing=2),
            key=f"{self.key}-tile-{index}", padding=4, border_radius=tokens.RADII["card"],
            bgcolor=ft.Colors.SECONDARY_CONTAINER if picked else ft.Colors.SURFACE_CONTAINER_LOW,
            border=ft.Border.all(2, ft.Colors.PRIMARY) if picked else None,
            on_click=lambda e, i=index: self.toggle(i), ink=True)

    def render(self) -> None:
        self.grid.controls = [self._tile(i) for i in range(len(self.paths))]
        self.use_button.disabled = not self.picked
        self.use_button.content = f"Use ({len(self.picked)})" if self.multiple and self.picked else "Use"
        push = getattr(self.ctx, "push", None)
        if callable(push) and self.sheet is not None:
            try:
                push(self.grid, self.use_button)
            except Exception:
                log.debug("the picker could not be redrawn", exc_info=True)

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
        import asyncio

        self._page = getattr(self.ctx, "page", None)
        self.thumbs = await self.ctx.io(self._read)
        self._answer = asyncio.get_running_loop().create_future()
        self.sheet = ft.BottomSheet(content=self.build(), scrollable=True, show_drag_handle=True,
                                    bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
                                    on_dismiss=lambda e: self._finish([]) if self.sheet is not None else None)
        self.render()
        if self._page is not None:
            self._page.show_dialog(self.sheet)
        else:
            self._finish([])
        return await self._answer if self._answer is not None else []
