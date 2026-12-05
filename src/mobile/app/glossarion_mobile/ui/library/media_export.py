"""Export of Interactive Images clips (GIF mode): the kept video files and the GIFs.

One path: the app's own export helpers (``services.files.FileBridge``): one file opens the export options
(Share… · Save to… · Save to Downloads · Show in Files, the same ActionSheet the Output tab uses), several go to the
system share sheet together. Used by the Images tab (row / bulk "Export videos" and "Export GIFs") and the gallery
(per clip). Which files exist is the shared ``interactive_images_progress_core`` (``videos_for_rows``).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional, Sequence

from glossarion_mobile.ui.components.action_sheet import ActionItem, ActionSheet

__all__ = ["export_files", "export_sheet"]

log = logging.getLogger("glossarion.library.ui")

NO_FILES = "Nothing to export yet"


async def _export(ctx: Any, option_id: str, path: str) -> Any:
    files = ctx.files
    result = await files.export(option_id, path)
    if getattr(result, "needs_confirm", False):
        result = await files.export(option_id, path, confirmed=True)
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
