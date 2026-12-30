"""Export of Interactive Images clips (GIF mode: the kept video files and the GIFs) and Save image….

One path: the app's own export helpers (``services.files.FileBridge``): one file opens the export options
(Share… · Save to… · Save to Downloads · Show in Files, the same ActionSheet the Output tab uses), several go to the
system share sheet together. Used by the Images tab (row / bulk "Export videos" and "Export GIFs") and the gallery
(per clip). Which files exist is the shared ``interactive_images_progress_core`` (``videos_for_rows``).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional, Sequence

from glossarion_mobile.ui.components.action_sheet import ActionItem, ActionSheet

__all__ = ["SAVE_IMAGE_LABEL", "export_files", "export_sheet", "save_image"]

log = logging.getLogger("glossarion.library.ui")

NO_FILES = "Nothing to export yet"
SAVE_IMAGE_LABEL = "💾 Save image…"


async def _export(ctx: Any, option_id: str, path: str, **options: Any) -> Any:
    files = ctx.files
    result = await files.export(option_id, path, **options)
    if getattr(result, "needs_confirm", False):
        result = await files.export(option_id, path, confirmed=True, **options)
    if option_id == "downloads" and not result:
        ctx.say("Could not save to Downloads")
    return result


def export_sheet(ctx: Any, path: str) -> Optional[ActionSheet]:
    """The export options of one file as an ActionSheet (None without a file bridge)."""
    files = getattr(ctx, "files", None)
    if files is None:
        return None
    items = [ActionItem(option.label, (lambda o=option.id: ctx.spawn(_export(ctx, o, path))), icon=option.icon,
                        disabled_reason=option.disabled_reason, key=f"ix-export-{option.id}")
             for option in files.export_options(path)]
    sheet = ActionSheet(items, title=os.path.basename(path), tablet=getattr(ctx, "tablet", False))
    ctx.show(sheet)
    return sheet


async def save_image(ctx: Any, path: str, say: Optional[Callable[[str], Any]] = None, name: str = "") -> bool:
    """**💾 Save image…**: the picture file's own bytes under the name chosen in the system's save dialog (``name``, else
    its own, until changed). ``say`` tells how it went (default: the app's note); a cancelled dialog says nothing."""
    say = say or ctx.say
    if getattr(ctx, "files", None) is None:
        say("Saving files is not available in this session")
        return False
    try:
        result = await _export(ctx, "save", path, **({"name": name} if name else {}))
    except Exception as exc:
        log.warning("saving a picture failed", exc_info=True)
        say(f"The image could not be saved: {exc}")
        return False
    if result.ok:
        say("Image saved")
    elif result.error:
        say(f"The image could not be saved: {result.error}")
    return bool(result.ok)


async def export_files(ctx: Any, paths: Sequence[str]) -> Any:
    """Export ``paths``: one file = its export options, several = one share sheet. Returns the sheet / the share
    result (None when there is nothing to export)."""
    existing = [p for p in paths if p and os.path.isfile(p)]
    if not existing or getattr(ctx, "files", None) is None:
        ctx.say(NO_FILES)
        return None
    if len(existing) == 1:
        return export_sheet(ctx, existing[0])
    shared = await ctx.files.share(existing, title="Interactive Images clips")
    if not shared:
        ctx.say("Could not share the files")
    return shared
