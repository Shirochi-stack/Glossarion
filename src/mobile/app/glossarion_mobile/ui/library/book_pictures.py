"""The characters' pictures of one book (desktop ``interactive_images_gui.BookPictures``): what a picture offers and
its changes, each one art undo step (``interactive_images_core.art_change``) saved at once.

Tools › Interactive Images › Characters (the cards' picture strips and their ⋯ menus), the picture viewer
(``images_gallery.ImageViewer``) and the gallery's "Reference sheets" share one per book. The Characters screen
hands over its own ``refs`` and save (its cards then show the change); the Book page's gallery reads and writes
``references.json`` itself. Every rule and text is ``interactive_images_core``'s:

* the menu: 🔍 Open · 🔄 Regenerate sheet · Regenerate sheet from… (a choice of the character's other drawn sheets,
  never one that would make a loop, never for the first sheet) · 📋 Create reference sheet… (your own pictures: the
  question, an optional crop, then a job whose sheet takes the picture's place) · ✏ Rename sheet… / Rename image… · ◀ Move left ·
  Move right ▶ · 💾 Save image… · 🗑 Delete sheet… (one question; ◀ Previous brings it back);
* the art versions per character: ◀ Previous / Next ▶ (``core.undo_art`` / ``core.redo_art``) and
  ✔ Use this version (``core.switch_art_version``).
"""

from __future__ import annotations

import copy
import logging
import os
from typing import Any, Awaitable, Callable, Optional, Sequence, Union

import flet as ft

from glossarion_mobile.ui.library import thumbs
from glossarion_mobile.ui.library.media_export import SAVE_IMAGE_LABEL, save_image

__all__ = ["BookPictures", "PICTURE_ACTIONS", "interactive_job_running", "menu_label", "picture_menu_items"]

log = logging.getLogger("glossarion.library.pictures")

#: the menu's actions (``BookPictures.run_action``'s ``what``)
PICTURE_ACTIONS = ("open", "regenerate", "regenerate_from", "create_sheet", "rename", "left", "right", "save", "delete")
KIND = "interactive_images"
#: Material's look of something that cannot be used
DISABLED_OPACITY = 0.38


def _core() -> Any:
    import interactive_images_core

    return interactive_images_core


def _ipc() -> Any:
    import interactive_images_progress_core

    return interactive_images_progress_core


def interactive_job_running(ctx: Any, folder: str) -> bool:
    """Whether an Interactive Images job (a run, or the Characters page's drawing) is queued or running on ``folder``
    (the desktop ``characters_job`` / ``current_run``): the pictures cannot change meanwhile."""
    jobs = getattr(ctx, "jobs", None)
    view_of = getattr(jobs, "view", None) if jobs is not None else None
    if not folder or not callable(view_of):
        return False
    try:
        view = view_of()
    except Exception:
        log.debug("reading the job queue failed", exc_info=True)
        return False
    wanted = os.path.normcase(os.path.abspath(folder))
    for snap in (getattr(view, "active", None), *tuple(getattr(view, "running", ()) or ()),
                 *tuple(getattr(view, "queue", ()) or ())):
        if snap is not None and not getattr(snap, "is_terminal", True) and is_book_job(snap, wanted):
            return True
    return False


def is_book_job(snap: Any, folder: str) -> bool:
    """Whether ``snap`` is an Interactive Images job on ``folder`` (relative, absolute or another spelling of it)."""
    if getattr(snap, "kind", "") != KIND:
        return False
    wanted = os.path.normcase(os.path.abspath(folder))
    inputs = getattr(getattr(snap, "spec", None), "inputs", None) or ()
    return any(os.path.normcase(os.path.abspath(str(path))) == wanted for path in inputs if path)


class BookPictures:
    """The pictures of the book in ``folder`` (a path, or a callable giving the current one).

    ``refs()``: the references to change (the Characters screen's own; None = this object reads ``references.json``
    and keeps it). ``save(refs)`` (async) writes them (default: ``core.save_references``); ``changed()`` (sync or
    async) runs after every saved change (the gallery reads its tiles again). ``busy()`` says why nothing can change
    now ('' = it can; default: an Interactive Images job on the book). ``regenerate(name, rel, parent_rel)`` (async)
    starts the card's job for one sheet; ``create_sheets(name, pictures)`` (async) the one that draws a reference sheet
    from each of your own ``pictures`` (``[[picture, crop box or None]]``); ``begin()`` runs before a change (the screen marks a pending save)."""

    def __init__(self, ctx: Any, folder: Union[str, Callable[[], str]], *,
                 refs: Optional[Callable[[], dict]] = None,
                 save: Optional[Callable[[dict], Awaitable[Any]]] = None,
                 changed: Optional[Callable[[], Any]] = None,
                 busy: Optional[Callable[[], str]] = None,
                 regenerate: Optional[Callable[[str, str, Optional[str]], Awaitable[Any]]] = None,
                 create_sheets: Optional[Callable[[str, list], Awaitable[Any]]] = None,
                 begin: Optional[Callable[[], Any]] = None) -> None:
        self.ctx = ctx
        self._folder = folder
        self._refs = refs
        self._save = save
        self._changed = changed
        self._busy = busy
        self._regenerate = regenerate
        self._create_sheets = create_sheets
        self.crop_sheet: Any = None   # Create reference sheet's crop step
        self._begin = begin
        self._own: Optional[dict] = None

    # ---- reading --------------------------------------------------------------------------------------

    @property
    def folder(self) -> str:
        folder = self._folder() if callable(self._folder) else self._folder
        return str(folder or "")

    def refs(self) -> dict:
        if self._refs is not None:
            return self._refs()
        if self._own is None:
            self._own = _core().load_references(self.folder) if self.folder else _core().empty_references()
        return self._own

    def reload(self) -> None:
        """Read ``references.json`` again at the next use (only when this object keeps its own copy)."""
        self._own = None

    @property
    def can_regenerate(self) -> bool:
        return self._regenerate is not None

    def busy(self) -> str:
        if self._busy is not None:
            return str(self._busy() or "")
        return _core().PICTURE_BUSY_NOTE if interactive_job_running(self.ctx, self.folder) else ""

    def items(self, name: Optional[str] = None) -> list:
        """The pictures as gallery items (``ipc.gallery_reference_sheets``), of ``name`` only when given."""
        if not self.folder:
            return []
        items = _ipc().gallery_reference_sheets(self.folder, self.refs())
        if name is None:
            return items
        wanted = " ".join(str(name).split()).casefold()
        return [item for item in items if item.character.casefold() == wanted]

    def state(self, name: str, rel: str) -> dict:
        """``core.picture_state`` of ``rel`` (what its menu and the viewer offer)."""
        return _core().picture_state(self.refs(), name, rel, self.busy())

    # ---- changes (each one art undo step) ---------------------------------------------------------------

    async def _write(self, refs: dict) -> None:
        if self._save is not None:
            await self._save(refs)
        else:
            await self.ctx.io(_core().save_references, self.folder, copy.deepcopy(refs))
        await self._after()

    async def _after(self) -> None:
        if self._changed is None:
            return
        try:
            result = self._changed()
            if hasattr(result, "__await__"):
                await result
        except Exception:
            log.debug("refreshing after a picture change failed", exc_info=True)

    async def change(self, name: str, label: str, change: Callable[[dict], Any]) -> Any:
        """Make ``change(refs)`` as one art undo step of ``name`` (``core.art_change``) and save. Returns what
        ``change`` returned (None when the pictures cannot change now)."""
        if not self.folder or self.busy():
            return None
        if self._begin is not None:
            self._begin()
        refs = self.refs()
        result = await self.ctx.io(thumbs.moving_files, _core().art_change, self.folder, refs, name, label, lambda: change(refs))
        await self._write(refs)
        return result

    async def rename(self, name: str, rel: str, text: Optional[str] = None) -> Optional[str]:
        """**Rename sheet…** (``text`` None = ask; an empty name brings the generated label back). Returns the label
        now shown, or None."""
        if self.busy():
            return None
        core = _core()
        if text is None:
            from glossarion_mobile.ui.glossary.common import prompt_text

            refs = self.refs()
            title, label = core.rename_prompt(refs, name, rel)
            text = await prompt_text(self.ctx, title=title, label=label, value=core.picture_label(refs, rel),
                                     ok="Rename", allow_empty=True)
            if text is None:
                return None
        return await self.change(name, core.ART_STEP_RENAME, lambda refs: core.rename_picture(refs, rel, text))

    async def move(self, name: str, rel: str, delta: int) -> bool:
        """Move left (-1) / Move right (+1). True when it moved."""
        core = _core()
        return bool(await self.change(name, core.ART_STEP_REORDER,
                                      lambda refs: core.move_picture(refs, name, rel, delta)))

    async def set_order(self, name: str, rels: Sequence[str]) -> bool:
        """The order a card's picture strip was dragged to."""
        core = _core()
        return bool(await self.change(name, core.ART_STEP_REORDER,
                                      lambda refs: core.set_picture_order(refs, name, list(rels))))

    async def delete(self, pictures: Sequence[tuple], ask: bool = True) -> int:
        """**Delete sheet…** of ``pictures`` (``[(character, picture)]``) after one question; one art undo step per
        character. Returns how many were deleted."""
        pictures = [(name, rel) for name, rel in pictures or () if name and rel]
        if not pictures or self.busy():
            return 0
        core = _core()
        if ask:
            from glossarion_mobile.ui.glossary.common import ask as confirm

            refs = self.refs()
            question = core.picture_delete_confirmation(
                [(name, core.picture_display_label(refs, rel)) for name, rel in pictures])
            if not await confirm(self.ctx, title="Delete Images" if len(pictures) > 1 else "Delete sheet",
                                 body=question, confirm="Delete", cancel="Cancel", destructive=True):
                return 0
        by_name: dict = {}
        for name, rel in pictures:
            by_name.setdefault(name, []).append(rel)
        deleted = 0
        folder = self.folder
        for name, rels in by_name.items():
            deleted += await self.change(name, core.ART_STEP_DELETE, lambda refs, n=name, r=tuple(rels): sum(
                1 for rel in r if core.retire_picture(folder, refs, rel, n))) or 0
        return deleted

    async def undo(self, name: str) -> Optional[str]:
        """**◀ Previous**: the label of the change it steps over, or None."""
        return await self._step(name, _core().undo_art)

    async def redo(self, name: str) -> Optional[str]:
        """**Next ▶**."""
        return await self._step(name, _core().redo_art)

    async def use_version(self, name: str, index: int) -> Optional[bool]:
        """**✔ Use this version** (View versions): version ``index`` becomes ``name``'s art. True, or None."""
        core = _core()
        return await self._step(name, lambda folder, refs, who: core.switch_art_version(folder, refs, who, index)
                                or None)

    async def _step(self, name: str, step: Callable[..., Optional[str]]) -> Optional[str]:
        if not self.folder or self.busy():
            return None
        if self._begin is not None:
            self._begin()
        refs = self.refs()
        label = await self.ctx.io(thumbs.moving_files, step, self.folder, refs, name)
        if label is None:
            return None
        await self._write(refs)
        return label

    async def regenerate(self, name: str, rel: str, parent_rel: Optional[str] = None) -> Any:
        """**Regenerate sheet** / **Regenerate sheet from…** (``parent_rel``): the card's job path."""
        if self._regenerate is None or self.busy():
            return None
        return await self._regenerate(name, rel, parent_rel)

    async def create_sheets(self, name: str, rels: Sequence[str]) -> Any:
        """**📋 Create reference sheet…** of your own pictures ``rels`` (a picture's menu, and after Replace art): one
        question, the crop dialog of each picture (for this request only; Cancel sends nothing), then the card's job."""
        rels = list(rels)
        if self._create_sheets is None or not rels:
            return None
        if self.busy():
            self.ctx.say(self.busy())
            return None
        from glossarion_mobile.ui.glossary.common import ask
        from glossarion_mobile.ui.library.crop_sheet import CropSheet

        core, folder = _core(), self.folder
        if not await ask(self.ctx, title=core.PICTURE_SHEET_TITLE, body=core.picture_sheet_question(name, len(rels)),
                         centered=True):
            return None
        pictures = []
        for number, rel in enumerate(rels, 1):
            title = "Crop the picture" + (f" ({number} of {len(rels)})" if len(rels) > 1 else "")
            self.crop_sheet = CropSheet(self.ctx, os.path.join(core.interactive_dir(folder), rel), title=title,
                                        hint=core.PICTURE_SHEET_CROP_HINT, save="OK", key="ix-sheet-crop")
            answer = await self.crop_sheet.choose(self.ctx.page)
            if answer is None:
                return None
            pictures.append([rel, list(answer[0]) if answer[0] else None])
        if folder != self.folder:   # another book was chosen meanwhile
            return None
        if self.busy():
            self.ctx.say(self.busy())
            return None
        return await self._create_sheets(name, pictures)

    async def choose_parent(self, name: str, rel: str) -> Optional[str]:
        """**Regenerate sheet from…**: the character's other drawn sheets to pick from (None = cancelled)."""
        from glossarion_mobile.ui.tools.common import ask

        state = self.state(name, rel)
        if not state["choices"]:
            self.ctx.say(_core().regenerate_from_tooltip(state))
            return None
        options = [(other, label, "text") for other, label in state["choices"]] + [("", "Cancel", "text")]
        answer = await ask(self.ctx, _core().REGENERATE_SHEET_FROM_LABEL,
                           f"Draw {name}'s \"{state['label']}\" from which sheet? It is kept as the sheet it is drawn "
                           "from.", options, key="ix-sheet-from")
        return answer or None

    async def run_action(self, name: str, rel: str, what: str, argument: Any = None,
                         opener: Optional[Callable[[str, str], Any]] = None) -> Any:
        """Do the picture menu's (or the viewer's) ``what`` (:data:`PICTURE_ACTIONS`) on ``rel`` of ``name``."""
        if what == "open":
            return opener(name, rel) if opener is not None else None
        if what == "regenerate":
            return await self.regenerate(name, rel, None)
        if what == "regenerate_from":
            parent = argument or await self.choose_parent(name, rel)
            return await self.regenerate(name, rel, parent) if parent else None
        if what == "create_sheet":
            return await self.create_sheets(name, [rel])
        if what == "rename":
            return await self.rename(name, rel, argument)
        if what in ("left", "right"):
            return await self.move(name, rel, -1 if what == "left" else 1)
        if what == "save":
            return await save_image(self.ctx, os.path.join(_core().interactive_dir(self.folder), rel))
        if what == "delete":
            return await self.delete([(name, rel)])
        return None


def menu_label(text: str, enabled: bool = True, tip: Optional[str] = None) -> ft.Text:
    """The text of a picture / card menu entry; one that cannot be used is greyed with its icon."""
    return ft.Text(text, tooltip=tip, color=None if enabled else ft.Colors.ON_SURFACE,
                   opacity=1.0 if enabled else DISABLED_OPACITY)


def picture_menu_items(state: dict, act: Callable[[str], Any], *, key: str, open_item: bool = True,
                       regenerate: bool = True) -> list:
    """The ⋯ menu of one character picture (its card strip, a gallery tile; the viewer has the same actions as
    buttons): ``act(what)`` runs one of :data:`PICTURE_ACTIONS`. ``regenerate`` False leaves the items that draw out (no
    job path where the menu is)."""
    core = _core()
    busy = state["busy"]
    noun = core.picture_noun(state)
    items: list = []

    def item(text: str, what: str, *, enabled: bool = True, tip: Optional[str] = None) -> ft.PopupMenuItem:
        return ft.PopupMenuItem(content=menu_label(text, enabled, tip), disabled=not enabled,
                                key=f"{key}-{what}", on_click=lambda e, w=what: act(w))

    if open_item:
        items.append(item("🔍 Open", "open"))
        items.append(ft.PopupMenuItem())
    if state["drawn"] and regenerate:
        items.append(item(f"🔄 {core.REGENERATE_SHEET_LABEL}", "regenerate", enabled=not busy,
                          tip=busy or (core.REGENERATE_FIRST_SHEET_TIP if state["first"] else core.REGENERATE_SHEET_TIP)))
        items.append(item(core.REGENERATE_SHEET_FROM_LABEL, "regenerate_from",
                          enabled=bool(state["choices"]) and not busy, tip=core.regenerate_from_tooltip(state)))
    if not state["drawn"] and regenerate:
        items.append(item(core.PICTURE_SHEET_LABEL, "create_sheet", enabled=not busy,
                          tip=core.picture_sheet_tooltip(state)))
    items.append(item(f"✏ Rename {noun}…", "rename", enabled=not busy, tip=busy or core.RENAME_PICTURE_TIP))
    items.append(item(f"◀ {core.MOVE_LEFT_LABEL}", "left", enabled=state["can_left"] and not busy))
    items.append(item(f"{core.MOVE_RIGHT_LABEL} ▶", "right", enabled=state["can_right"] and not busy))
    items.append(ft.PopupMenuItem())
    items.append(item(SAVE_IMAGE_LABEL, "save"))
    items.append(item(f"🗑 Delete {noun}…", "delete", enabled=not busy, tip=busy or core.DELETE_PICTURE_TIP))
    return items
