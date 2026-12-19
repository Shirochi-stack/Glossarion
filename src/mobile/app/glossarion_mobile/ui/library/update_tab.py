"""Book page › "+ Update EPUB": the desktop Progress Manager's Update EPUB tab (EPUB books only).

Two panels, the HTML/XHTML files of the book's current source EPUB ("Current") and of the picked new EPUB
("After update"), in spine order (``source_update.current_files`` / ``compare_update``; nothing is decided here).
Green rows are new files, orange rows overwrite a current file with different content (with the chapter's
translation status), red rows are deleted; unchanged rows keep the default colour. Above them the counts line and,
when a file is overwritten, the orange warning line.

Pick new EPUB… and Update reuse ``update_epub``'s pieces (refusals, the picker, the one confirmation, apply, the
Book page refresh). Reading the EPUBs runs on the io pool; the Halgakos loading bar shows until it is ready. The
panels stack on phones and sit side by side from the tablet size class up.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.empty_state import HALGAKOS_ASSET
from glossarion_mobile.ui.components.windowed_list import WindowedList
from glossarion_mobile.ui.library.common import tinted
from glossarion_mobile.ui.library.update_epub import (
    AFTER_PANEL,
    CURRENT_PANEL,
    LOADING,
    PICK_BUTTON,
    UPDATE_BUTTON,
    _tell,
    apply_planned_update,
    pick_new_epub,
    prepare_update,
    remove_inbox_copy,
    update_epub_reason,
)

__all__ = ["LOADER_ART", "UpdateEpubTab", "panels_side_by_side"]

log = logging.getLogger("glossarion.library.ui")

#: The Halgakos beside the loading bar (dp).
LOADER_ART = 40


def panels_side_by_side(size_class: Any) -> bool:
    """The two panels sit side by side from the tablet size class up; phones stack them."""
    value = str(getattr(size_class, "value", size_class) or "")
    return value in ("tablet", "wide", "extra_wide")


class UpdateEpubTab:
    def __init__(self, page: Any) -> None:
        self.page = page
        self.ctx = page.ctx
        self.comparison: Any = None
        self.su: Any = None
        self.owner: Any = None
        self.imported: Any = None  # the picker's Inbox copy of the picked EPUB (removed after use)
        self.error = ""
        self.loaded = False
        self.busy = 0
        self.side_by_side = False
        self.root: Optional[ft.Control] = None
        self._listed: Any = None
        self.loads = 0

    @property
    def offered(self) -> bool:
        """The tab exists for EPUB books only."""
        return update_epub_reason(self.page.book) is None

    @property
    def colours(self) -> dict:
        return dict(getattr(self.su, "STATUS_COLOURS", {}) or {})

    # ---- build -----------------------------------------------------------------------------------

    def build(self) -> ft.Control:
        self.pick_button = ft.FilledTonalButton(content=PICK_BUTTON, icon=ft.Icons.FILE_OPEN,
                                                on_click=lambda e: self.ctx.spawn(self.pick()), key="upd-pick")
        self.update_button = ft.FilledButton(content=UPDATE_BUTTON, icon=ft.Icons.SYSTEM_UPDATE_ALT, disabled=True,
                                             on_click=lambda e: self.ctx.spawn(self.apply()), key="upd-apply")
        self.counts_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_MEDIUM, visible=False, key="upd-counts")
        self.warning_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_MEDIUM, weight=ft.FontWeight.W_600,
                                    visible=False, key="upd-warning")
        self.notice = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ERROR, visible=False,
                              key="upd-notice")
        self.loader = ft.Container(
            content=ft.Column([
                ft.Row([ft.Image(src=HALGAKOS_ASSET, width=LOADER_ART, height=LOADER_ART, fit=ft.BoxFit.CONTAIN,
                                 semantics_label="Halgakos", gapless_playback=True),
                        ft.Text(LOADING, theme_style=ft.TextThemeStyle.BODY_MEDIUM)],
                       spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                ft.ProgressBar(value=None, bar_height=4),
            ], spacing=6, tight=True),
            padding=ft.Padding.symmetric(horizontal=12, vertical=8), visible=True, key="upd-loading")
        self.current_list = WindowedList(build_row=lambda row, _i: self._row_control(row, "current"),
                                         key_of=lambda row: f"current:{row.position}:{row.name}", key="upd-current",
                                         show_more=True, quiet_scroll=True, spacing=2,
                                         padding=ft.Padding.only(left=4, right=4, bottom=24))
        self.after_list = WindowedList(build_row=lambda row, _i: self._row_control(row, "after"),
                                       key_of=lambda row: f"after:{row.position}:{row.name}", key="upd-after",
                                       show_more=True, quiet_scroll=True, spacing=2,
                                       padding=ft.Padding.only(left=4, right=4, bottom=24))
        self.current_title = ft.Text(CURRENT_PANEL, theme_style=ft.TextThemeStyle.TITLE_SMALL, key="upd-current-title")
        self.after_title = ft.Text(AFTER_PANEL, theme_style=ft.TextThemeStyle.TITLE_SMALL, key="upd-after-title")
        self.current_panel = self._panel(self.current_title, self.current_list, "upd-current-panel")
        self.after_panel = self._panel(self.after_title, self.after_list, "upd-after-panel")
        self.panels = ft.Container(expand=True, padding=ft.Padding.only(left=8, right=8, bottom=8), key="upd-panels")
        from glossarion_mobile.ui.components import surface

        self._arrange(panels_side_by_side(surface.size_class(self.ctx.page)))
        self.root = ft.Column([
            ft.Container(content=ft.Column([
                ft.Row([self.pick_button, self.update_button], wrap=True, spacing=8, run_spacing=4, key="upd-tools"),
                self.counts_text,
                self.warning_text,
                self.notice,
            ], spacing=4, tight=True), padding=ft.Padding.only(left=12, right=12, top=8)),
            self.loader,
            self.panels,
        ], spacing=4, expand=True, key="update-epub")
        self.render()
        return self.root

    @staticmethod
    def _panel(title: ft.Control, rows: WindowedList, key: str) -> ft.Control:
        return ft.Container(
            content=ft.Column([ft.Container(content=title, padding=ft.Padding.only(left=8, top=6, bottom=2)),
                               rows.control], spacing=0, expand=True),
            border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT), border_radius=tokens.RADII["card"],
            expand=True, key=key)

    def _arrange(self, side_by_side: bool) -> None:
        self.side_by_side = bool(side_by_side)
        panels = [self.current_panel, self.after_panel]
        if self.side_by_side:
            self.panels.content = ft.Row(panels, spacing=8, expand=True,
                                         vertical_alignment=ft.CrossAxisAlignment.STRETCH)
        else:
            self.panels.content = ft.Column(panels, spacing=8, expand=True)

    def apply_layout(self, size_class: Any) -> bool:
        """Re-arrange the panels for a size class; True when it changed."""
        wanted = panels_side_by_side(size_class)
        if self.root is None or wanted == self.side_by_side:
            return False
        self._arrange(wanted)
        self.ctx.push(self.panels)
        return True

    def _row_control(self, row: Any, side: str) -> ft.Control:
        colour = self.colours.get(row.status)
        tags = [part for part in (row.status, row.translation) if part]
        parts: list = [ft.Text(row.name, color=colour, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, expand=True,
                               theme_style=ft.TextThemeStyle.BODY_SMALL,
                               weight=ft.FontWeight.W_600 if colour else None)]
        if tags:
            parts.append(ft.Text(" · ".join(tags), color=colour, theme_style=ft.TextThemeStyle.LABEL_SMALL))
        return ft.Container(
            content=ft.Row(parts, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            bgcolor=tinted(colour, 0.12) if colour else None, border_radius=tokens.RADII["badge"],
            padding=ft.Padding.symmetric(horizontal=8, vertical=4),
            tooltip=row.counterpart or None, key=f"upd-{side}-{row.position}")

    # ---- state ------------------------------------------------------------------------------------

    def _set_busy(self, delta: int) -> None:
        self.busy = max(0, self.busy + delta)
        self.render()

    def render(self) -> None:
        if self.root is None:
            return
        comparison = self.comparison
        self.loader.visible = self.busy > 0 or not self.loaded
        self.pick_button.disabled = self.busy > 0
        self.update_button.disabled = self.busy > 0 or comparison is None or comparison.plan is None
        counts = comparison.counts_text if comparison is not None else ""
        warning = comparison.warning_text if comparison is not None else ""
        self.counts_text.value, self.counts_text.visible = counts, bool(counts)
        self.warning_text.value, self.warning_text.visible = warning, bool(warning)
        self.warning_text.color = self.colours.get("overwritten")
        self.notice.value, self.notice.visible = self.error, bool(self.error)
        if self._listed is not comparison:  # rows are rebuilt only when the comparison changed
            self._listed = comparison
            self.current_list.set_items(list(comparison.current) if comparison is not None else [])
            self.after_list.set_items(list(comparison.after) if comparison is not None else [])
        self.ctx.push(self.root)

    # ---- actions ---------------------------------------------------------------------------------

    def enter(self) -> None:
        """The tab was opened: read the Current panel the first time."""
        if not self.loaded and not self.busy:
            self.ctx.spawn(self.load())

    async def load(self, *, force: bool = False) -> Any:
        """The Current panel (``source_update.current_files``) on the io pool; the loader shows meanwhile."""
        if (self.loaded and not force) or self.busy:
            return self.comparison
        self.loads += 1
        self._set_busy(1)
        try:
            prepared = await prepare_update(self.ctx, self.page.book)
            if prepared is None:
                self.error = ""
                return None
            su, source, owner = prepared
            self.su, self.owner = su, owner
            folder = self.page.workspace or None
            try:
                self.comparison = await self.ctx.io(lambda: su.current_files(source, owner=owner, output_dir=folder))
                self.error = ""
            except su.UpdateRefused as exc:
                self.comparison, self.error = None, str(exc)
            except Exception as exc:
                log.info("Update EPUB: reading the current EPUB failed: %s", exc)
                self.comparison, self.error = None, su.FAILED.format(error=exc)
            return self.comparison
        finally:
            self.loaded = True
            self._set_busy(-1)

    def refresh(self) -> None:
        """The Book page reloaded: read the Current panel again unless a new EPUB is picked."""
        if self.loaded and not self.busy and (self.comparison is None or self.comparison.plan is None):
            self.ctx.spawn(self.load(force=True))

    async def pick(self) -> Any:
        """Pick new EPUB…: refusals as ``update_epub_flow``; then both panels (``compare_update``)."""
        if self.busy:
            return None
        prepared = await prepare_update(self.ctx, self.page.book)
        if prepared is None:
            return None
        su, source, owner = prepared
        picked = await pick_new_epub(self.ctx, su, source, owner)
        if picked is None:
            return None
        imported, new_path = picked
        previous, self.imported = self.imported, imported
        if previous is not None and str(getattr(previous, "path", "")) != str(getattr(imported, "path", "")):
            await remove_inbox_copy(self.ctx, previous)
        self.su, self.owner = su, owner
        folder = self.page.workspace or None
        self._set_busy(1)
        try:
            comparison = await self.ctx.io(lambda: su.compare_update(source, new_path, owner=owner,
                                                                     output_dir=folder))
        except Exception as exc:
            text = str(exc) if isinstance(exc, su.UpdateRefused) else su.FAILED.format(error=exc)
            await self._drop_pick()
            stale = self.comparison is not None and self.comparison.plan is not None
            self._set_busy(-1)
            await _tell(self.ctx, su.TITLE, text, "update-epub-refused")
            if stale:  # an earlier pick's panels: its Inbox copy is gone, so back to the Current panel
                self.comparison = None
                await self.load(force=True)
            return None
        self.comparison, self.error = comparison, ""
        self._set_busy(-1)
        return comparison

    async def _drop_pick(self) -> None:
        imported, self.imported = self.imported, None
        await remove_inbox_copy(self.ctx, imported)

    async def apply(self) -> Any:
        """Update: the one confirmation (counts, warning, plan), ``apply_update``, the Book page rebuild; then
        the Current panel is read again from the new file."""
        comparison = self.comparison
        if self.busy or comparison is None or comparison.plan is None or self.su is None:
            return None
        result = await apply_planned_update(self.ctx, self.su, comparison.plan, self.owner, comparison.confirm_text,
                                            on_updated=self.page.source_updated)
        if result is None:
            return None
        await self._drop_pick()
        self.comparison = None
        await self.load(force=True)
        return result

    def dispose(self) -> None:
        imported, self.imported = self.imported, None
        if imported is not None:
            from glossarion_mobile.ui.library.update_epub import _remove_inbox_copy

            _remove_inbox_copy(imported)
