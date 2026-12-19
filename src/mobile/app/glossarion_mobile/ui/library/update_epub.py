"""🔄 Update EPUB… for a Library book (Library card ⋯ and the Book page ⋯).

The flow of the desktop main window / Progress Manager button, over the shared
``source_update`` module (the same refusals, summary and copy texts; nothing is
decided here): refuse when the book cannot be updated, pick the new EPUB, show the
summary (Update / Cancel), then rename the current source to ``.bak``, copy the new
file in under the current name and run the Progress Manager refresh. The book keeps
its output folder, progress, glossary, Interactive Images and history.

The picker copies the picked file into the Inbox (a phone hands the app a cache copy);
when the picked file itself is still readable (desktop windows) it is the one compared
and copied, so "the picked file is this book's current source" is caught there. The
Inbox copy is removed afterwards.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Awaitable, Callable, Mapping, Optional

from glossarion_mobile.ui.library import progress_model as pm

__all__ = ["LABEL", "TOOLTIP", "UNAVAILABLE_REASON", "NOT_EPUB_REASON", "update_epub_flow",
           "update_epub_reason"]

log = logging.getLogger("glossarion.library.ui")

#: ``source_update.BUTTON_LABEL`` / ``TOOLTIP`` (kept equal by a host test; the menus are built on the UI loop,
#: where the backend module is not imported).
LABEL = "🔄️ Update Existing EPUB"
TOOLTIP = ("Replace this book's source EPUB with a newer one (any file name). "
           "Translated chapters keep their progress; the old file is kept as .bak.")
UNAVAILABLE_REASON = "Update EPUB is not available in this build"
NOT_EPUB_REASON = "Needs a raw EPUB"


def update_epub_reason(book: Mapping[str, Any]) -> Optional[str]:
    """Why the menu item is unavailable for this book (None: it can be offered). The full refusals
    (source missing, a job running) are the shared ``check_refusal`` when the item is tapped."""
    raw = str(book.get("raw_source_path") or "")
    if raw and not book.get("missing_raw_file") and raw.lower().endswith(".epub"):
        return None
    return NOT_EPUB_REASON


async def _tell(ctx: Any, title: str, message: str, key: str) -> None:
    from glossarion_mobile.ui.tools.common import ask

    await ask(ctx, title, message, [("ok", "OK", "filled")], key=key)


def _remove_inbox_copy(imported: Any) -> None:
    path = str(getattr(imported, "path", "") or "")
    source = str(getattr(imported, "source", "") or "")
    if not path or getattr(imported, "reused", False):
        return
    if source and os.path.normcase(os.path.abspath(source)) == os.path.normcase(os.path.abspath(path)):
        return
    try:
        os.remove(path)
    except OSError:
        log.debug("could not remove the Inbox copy %s", path, exc_info=True)


async def update_epub_flow(ctx: Any, book: Mapping[str, Any], *, output_dir: Optional[str] = None,
                           on_updated: Optional[Callable[[Any], Awaitable[Any]]] = None) -> Any:
    """Run Update EPUB for ``book``; returns the ``source_update.UpdateResult``, or None (refused / cancelled).

    ``output_dir``: the book's workspace (the Book page's), else ``LibraryService.workspace_for``.
    ``on_updated(result)``: the caller's refresh (the Book page rebuilds its views); without it the
    Library is rescanned."""
    service = ctx.service
    su = service.core.module("source_update")
    if su is None:
        ctx.say(UNAVAILABLE_REASON)
        return None
    title = su.TITLE
    book = dict(book)

    def prepare() -> tuple:
        return service.raw_source(book), pm.make_owner(service)

    try:
        source, owner = await ctx.io(prepare)
    except Exception as exc:
        await _tell(ctx, title, su.FAILED.format(error=exc), "update-epub-refused")
        return None
    folder = output_dir or pm.book_workspace(service, book) or None

    refusal = await ctx.io(lambda: su.check_refusal(source, owner=owner))
    if refusal:
        await _tell(ctx, title, refusal, "update-epub-refused")
        return None

    files = ctx.files
    if files is None:
        ctx.say("Picking files is not available in this session")
        return None
    try:
        picked = await files.pick_files(target="inbox", allowed_extensions=["epub"], allow_multiple=False,
                                        dialog_title=su.PICK_TITLE,
                                        initial_directory=os.path.dirname(str(source)) or None)
    except Exception as exc:
        ctx.say(f"Could not open the file: {exc}")
        return None
    if not picked:
        return None
    imported = picked[0]
    original = str(getattr(imported, "source", "") or "")
    new_path = original if original and os.path.isfile(original) else str(imported.path)
    try:
        try:
            plan = await ctx.io(lambda: su.plan_update(source, new_path, owner=owner, output_dir=folder))
        except su.UpdateRefused as exc:
            await _tell(ctx, title, str(exc), "update-epub-refused")
            return None
        except Exception as exc:
            await _tell(ctx, title, su.FAILED.format(error=exc), "update-epub-refused")
            return None
        from glossarion_mobile.ui.tools.common import ask

        answer = await ask(ctx, title, plan.text, [("cancel", su.CANCEL_BUTTON, "text"),
                                                    ("update", su.CONFIRM_BUTTON, "filled")], key="update-epub")
        if answer != "update":
            return None
        try:
            result = await ctx.io(lambda: su.apply_update(plan, owner=owner))
        except su.UpdateRefused as exc:
            await _tell(ctx, title, str(exc), "update-epub-refused")
            return None
        except Exception as exc:
            await _tell(ctx, title, su.FAILED.format(error=exc), "update-epub-refused")
            return None
    finally:
        await ctx.io(_remove_inbox_copy, imported)
    log.info("Update EPUB: %s", result.message.replace("\n", " "))
    service.mark_dirty()
    try:
        if on_updated is not None:
            await on_updated(result)
        else:
            await service.refresh(reason="update epub")
    except Exception:
        log.exception("refreshing after Update EPUB failed")
    ctx.haptic("medium_impact")
    await _tell(ctx, title, result.message, "update-epub-done")
    return result
