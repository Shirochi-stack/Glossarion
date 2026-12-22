"""Book page › Chapters of a video or audio file: its stages from ``video_job.json`` (the source subtitles, the audio
parts or the subtitle pictures, one row per language, the output) and what can be done again, like the desktop Progress Manager's video page.

A tapped language opens its own subtitle progress (its batches) as a page of its own; Run translation there and here
runs the video. The rows and the actions are ``video_subtitle_job``'s.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.empty_state import EmptyState
from glossarion_mobile.ui.library import progress_model as pm
from glossarion_mobile.ui.library.chapters_tab import (EMPTY_BODY, HEADER_BUTTON_PADDING, RUN_TRANSLATION_LABEL,
                                                       ChaptersTab, _one_line, row_palette_status)
from glossarion_mobile.ui.library.common import status_avatar
from glossarion_mobile.ui.theme import HIT_TARGET, status_color

__all__ = ["VideoTab"]

log = logging.getLogger("glossarion.library.ui")

TRANSCRIBE_AGAIN = "Transcribe again"
TRANSCRIBE_AGAIN_TIP = "The next run sends the ticked audio parts again and translates the batches they cover."
READ_AGAIN = "Read the pictures again"
READ_AGAIN_TIP = ("The next run reads the subtitle pictures again, with the OCR settings of now, and translates the lines "
                  "that changed.")
RETRANSLATE = "Retranslate language"
RETRANSLATE_TIP = "The next run translates the ticked languages again from the first line."
MAKE_OUTPUT = "Make the output again"
MAKE_OUTPUT_TIP = "Adds the finished languages to a new copy of the video now, without translating."


class VideoTab(ChaptersTab):
    def build(self) -> ft.Control:
        self.run_button = ft.FilledTonalButton(
            content=_one_line(RUN_TRANSLATION_LABEL), icon=ft.Icons.PLAY_ARROW, key="ch-run",
            style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=HEADER_BUTTON_PADDING)), expand=True,
            on_click=lambda e: self.ctx.spawn(self.run_translation()))

        def button(label: str, icon: Any, tip: str, work: Callable[[], Any], key: str) -> ft.Control:
            return ft.OutlinedButton(content=label, icon=icon, tooltip=tip, key=key, disabled=True,
                                     on_click=lambda e: self.ctx.spawn(work()))

        self.parts_button = button(TRANSCRIBE_AGAIN, ft.Icons.MIC, TRANSCRIBE_AGAIN_TIP, self.transcribe_again,
                                   "video-parts")
        self.pictures_button = button(READ_AGAIN, ft.Icons.DOCUMENT_SCANNER, READ_AGAIN_TIP, self.read_pictures_again,
                                      "video-pictures")
        self.languages_button = button(RETRANSLATE, ft.Icons.REFRESH, RETRANSLATE_TIP, self.retranslate_languages,
                                       "video-languages")
        self.output_button = button(MAKE_OUTPUT, ft.Icons.MOVIE, MAKE_OUTPUT_TIP, self.make_output, "video-output")
        self.total_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_SMALL, key="ch-total")
        self.loading = ft.ProgressBar(visible=True, key="ch-loading")
        self.stage_list = ft.ListView(spacing=4, padding=ft.Padding.only(left=8, right=8, bottom=24), expand=True,
                                      key="video-stages")
        self.list_holder = ft.Container(content=self.stage_list, expand=True, key="ch-list-holder")
        self.root = ft.Column([
            ft.Container(padding=ft.Padding.only(left=12, right=12, top=8), content=ft.Column([
                ft.Row([self.run_button]),
                ft.Row([self.parts_button, self.pictures_button, self.languages_button, self.output_button], wrap=True,
                       spacing=6, run_spacing=6, key="video-actions"),
                self.total_text], spacing=6, tight=True)),
            self.loading, self.list_holder], spacing=4, expand=True, key="chapters")
        self.sync_run_buttons()
        if self.page.progress is not None:
            self.apply(self.page.progress)
        return self.root

    def apply(self, view: pm.ProgressView) -> None:
        self.view = view
        if getattr(self, "root", None) is None:
            return
        self.rows = self.visible = list(view.rows)
        self.selected &= {row.key for row in self.rows}
        self.loading.visible = self.busy.active
        self.total_text.value = view.total_text
        self.stage_list.controls = [self._stage(row) for row in self.rows]
        self.list_holder.content = self.stage_list if self.rows else EmptyState(
            icon="MOVIE", title=view.error or "Not translated yet", body=EMPTY_BODY, key="ch-empty")
        self.sync_run_buttons()
        self.ctx.push(self.root)

    # what the chapter list does and the stages do not have
    def set_titles(self, chapters_info: Any) -> None:
        pass

    def set_filter(self, group: Optional[str]) -> None:
        pass

    def select_range(self, start: int, end: int) -> int:
        return 0

    def _stage(self, row: pm.RowVM) -> ft.Control:
        dark, status = self.ctx.dark, row_palette_status(row.status)
        lines = [ft.Text(row.title, theme_style=ft.TextThemeStyle.BODY_MEDIUM, key="line1")]
        if row.subtitle:
            lines.append(ft.Text(row.subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL, max_lines=4, key="line2",
                                 overflow=ft.TextOverflow.ELLIPSIS, color=ft.Colors.ERROR if row.status == "failed"
                                 else ft.Colors.ON_SURFACE_VARIANT))
        lines.append(ft.Text(f"{row.icon} {row.label}", size=11, weight=ft.FontWeight.W_600, key="status",
                             color=status_color(status, dark)))
        lead = ft.Checkbox(value=row.key in self.selected, key="tick",
                           on_change=lambda e, k=row.key: self.toggle_select(k, bool(e.control.value))) \
            if row.kind in ("part", "language") else status_avatar(status, emoji=row.icon, label=row.title, dark=dark)
        trailing: list = []
        if row.output_file:
            trailing.append(ft.IconButton(
                icon=ft.Icons.IOS_SHARE, tooltip="Share / Save…", size_constraints=HIT_TARGET, key="row-share",
                on_click=lambda e, p=row.output_file: self.ctx.spawn(self.page.output._share([p]))))
        opens = row.kind == "language" and bool(row.raw)
        if opens:
            trailing.append(ft.Icon(ft.Icons.CHEVRON_RIGHT, color=ft.Colors.ON_SURFACE_VARIANT))
        return ft.Container(
            content=ft.Row([ft.Container(lead, width=40, alignment=ft.Alignment.CENTER),
                            ft.Column(lines, spacing=1, expand=True, tight=True), *trailing], spacing=8,
                           vertical_alignment=ft.CrossAxisAlignment.CENTER),
            key=ft.ScrollKey(row.key), border_radius=tokens.RADII["card"], bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            padding=ft.Padding.only(left=24 if row.kind == "part" else 8, right=8, top=6, bottom=6), ink=opens,
            on_click=(lambda e, r=row: self.open_language(r)) if opens else None)

    def toggle_select(self, key: str, force: Optional[bool] = None) -> None:
        on = key not in self.selected if force is None else force
        (self.selected.add if on else self.selected.discard)(key)
        self.sync_run_buttons()

    def _picked(self, kind: str) -> list:
        return [row for row in self.rows if row.kind == kind and row.key in self.selected]

    def sync_run_buttons(self, view: Any = None) -> tuple:
        if getattr(self, "output_button", None) is None:
            return None, None
        reason, idle = self.run_wait_reason(view), not self._jobs_busy()
        self.run_button.disabled, self.run_button.tooltip = reason is not None, reason
        pictures = any(row.kind == "pictures" for row in self.rows)
        self.parts_button.visible, self.pictures_button.visible = not pictures, pictures
        self.parts_button.disabled = not (idle and self._picked("part"))
        self.pictures_button.disabled = not idle
        self.languages_button.disabled = not (idle and self._picked("language"))
        self.output_button.disabled = not (idle and any(r.kind == "language" and r.status == "completed"
                                                        for r in self.rows))
        self.ctx.push(self.run_button, self.parts_button, self.pictures_button, self.languages_button,
                      self.output_button)
        return reason, None

    def open_language(self, row: pm.RowVM) -> str:
        """The language's batches: its work folder as a page of the Progress manager."""
        name, source, work = row.raw
        progress = os.path.join(work, "translation_progress.json")
        bid = self.page.service.bid_for({
            "name": f"{self.page.book.get('name') or ''} · {name}", "folder_name": os.path.basename(work), "path": work,
            "output_folder": work, "type": "in_progress", "is_in_progress": True, "in_library": False,
            "raw_source_path": source, "progress_file": progress if os.path.isfile(progress) else ""})
        self.ctx.go("tools.progress", None, {"out": bid})
        return bid

    async def _do(self, work: Callable[[], Any]) -> bool:
        """Run a change of the progress on the io pool, then show it."""
        refusal = pm.write_refusal(self.page.service)
        if refusal is not None:
            self.show_message(str(refusal[1]), str(refusal[2]))
            return False
        done = True
        async with self.busy.run():
            try:
                await self.ctx.io(work)
            except Exception as exc:
                log.info("the video action failed: %s", exc)
                self.show_message("Error", str(exc))
                done = False
            self.selected = set()
            await self._reload_after_action()
        return done

    async def transcribe_again(self) -> bool:
        import video_subtitle_job

        numbers, service = [int(row.progress_key) for row in self._picked("part")], self.page.service
        return await self._do(lambda: video_subtitle_job.retranscribe_parts(
            self._workspace(), numbers, service.config_snapshot(), pm.make_owner(service)))

    async def read_pictures_again(self) -> bool:
        import video_subtitle_job

        return await self._do(lambda: video_subtitle_job.reread_pictures(self._workspace()))

    async def retranslate_languages(self) -> bool:
        import video_subtitle_job

        tags, service = [str(row.progress_key) for row in self._picked("language")], self.page.service

        def work() -> None:
            for tag in tags:
                video_subtitle_job.retranslate_language(self._workspace(), tag, service.config_snapshot(),
                                                        pm.make_owner(service))
        return await self._do(work)

    async def make_output(self) -> bool:
        import video_subtitle_job

        service = self.page.service
        return await self._do(lambda: video_subtitle_job.write_output(
            self._workspace(), log=log.info, config=service.config_snapshot()))