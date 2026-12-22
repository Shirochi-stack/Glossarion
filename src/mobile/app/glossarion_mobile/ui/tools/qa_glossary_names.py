"""Check glossary names (QA Scanner, experimental; desktop QA Scanner settings › "Check glossary names
in existing output…").

Started from Tools, the QA Scanner, the Book menu or a chapter's Resolve QA action. The job scans the chosen folders
(``glossary_name_check.review_folder``: the folder's glossary with the Emergency Glossary Compliance
entry types / minimum length, chapters matched to their sources through translation_progress.json +
chapters_full.json). The completed job lists every name that differs from the glossary as ☐ "Found → Glossary
name ×n" under its chapter file (and translated_headers.txt / TOC.txt / metadata.json for the
chapter titles, TOC and book metadata). Rows are pre-checked when one close spelling of a character name
was found (the automatic-fix case). **Apply checked** asks first, then replaces the checked names in
text (never inside tags), backing each file up to ``glossary_name_check_backup``
(``glossary_name_check.fix_files``).
"""

from __future__ import annotations

import html
import inspect
import json
import logging
import os
from typing import Any, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.components.sheet import bottom_sheet, fitted_column, scroll_sheet, sheet_frame
from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.theme import HIT_TARGET
from glossarion_mobile.ui.tools.common import ask, hint_text, section_header

__all__ = ["GlossaryNameFixSheet", "chapters_at_once", "name_check_scope", "ner_status", "offer_ner_install"]

log = logging.getLogger("glossarion.tools.qa")

SCOPE_KEYS = ("emergency_glossary_compliance_mode", "emergency_glossary_compliance_custom_types",
              "glossary_name_check_min_chars", "glossary_name_check_autofix_level",
              "glossary_name_check_match_numbers", "glossary_name_check_plural_exclusion",
              "glossary_name_check_tense_exclusion", "glossary_name_check_inflection_skip_types",
              "output_language")
TITLE = "Check Glossary Names"
INTRO = ("Checked rows are replaced with the glossary name. Rows are pre-checked when one close spelling of a "
         "character name was found; review the others before checking them. Each changed file is backed up to "
         "glossary_name_check_backup first.")


def name_check_scope(ctx: Any) -> dict:
    """Emergency Glossary Compliance's entry types and the name check's minimum length (saved config)."""
    import glossary_name_check as name_check

    config = {}
    for key in SCOPE_KEYS:
        value = ctx.cfg(key, None)
        if value is not None:
            config[key] = value
    return name_check.settings_from_config(config)


def chapters_at_once(ctx: Any) -> int:
    """Settings › "Chapters checked at once" (glossary_name_check_workers; 0 = Auto)."""
    import glossary_name_check as name_check

    return name_check.workers_from_config({"glossary_name_check_workers": ctx.cfg("glossary_name_check_workers", 0)})


def glossary_layer_settings(ctx: Any) -> dict:
    """Settings › Glossary's Add Additional Glossary / Enable Unified Glossary (and the unified file's
    language keys): the name check uses only the glossaries a translation request would."""
    import glossary_name_check as name_check

    keys = ("add_additional_glossary", "enable_unified_glossary", "unified_glossary_source_language",
            "unified_glossary_combine_all_languages", "output_language")
    return name_check.layer_settings_from_config({key: ctx.cfg(key) for key in keys if ctx.cfg(key) is not None})


def ner_status() -> str:
    """Blocking: ``glossary_name_check.ner_status()`` (ready / no_model / no_runtime / unsupported); the status
    line beside the name check switches shows ``NER_STATUS_TEXTS`` of it (the PySide6 and Rust words)."""
    try:
        import glossary_name_check as name_check
    except ImportError:
        return "unsupported"
    return name_check.ner_status()


def ner_needs_download() -> bool:
    """Blocking: ONNX Runtime is here (always on phones), the NER model is not."""
    return ner_status() == "no_model"


async def offer_ner_install(ctx: Any, manager: Any = None) -> bool:
    """A name check switch was turned on (or the check started) without NER: install what it needs. The model
    (phones: ONNX Runtime is built in) through the manga model question (``ensure_models``: Download now with
    progress and Cancel in the Models sheet, Download in the run = the job downloads it with its progress and
    Stop, or Cancel). A computer build without ONNX Runtime: Install NER? (what it downloads; never PyTorch),
    then the Packages system installs it with progress and Cancel in Settings › Updates. True when NER is
    ready or will download with the scan."""
    import glossary_name_check as name_check

    state = await ctx.io(ner_status)
    if state == name_check.NER_READY:
        return True
    if state == name_check.NER_NO_MODEL:
        import manga_models

        from glossarion_mobile.services import manga as svc
        from glossarion_mobile.ui.tools.manga.models import ensure_models

        return await ensure_models(ctx, manager or svc.ModelManager(), {},
                                   model_ids=(manga_models.NER_MODEL_KEY,), action="Check glossary names")
    if state != name_check.NER_NO_RUNTIME:
        return False
    title, text = await ctx.io(name_check.ner_install_question, state)
    answer = await ask(ctx, title, text, [("later", name_check.NER_INSTALL_LATER, "text"),
                                          ("install", name_check.NER_INSTALL_BUTTON, "filled")], key="gn-ner-install")
    if answer != "install":
        return False
    from glossarion_mobile.services.packages import shared_service

    service = shared_service()
    ctx.spawn(service.install([name_check.NER_RUNTIME_PACKAGE]))  # progress + Cancel: Settings › Updates
    ctx.go("settings.updates")
    return False


def _workspace_title(folder: str) -> str:
    try:
        with open(os.path.join(folder, "metadata.json"), encoding="utf-8-sig") as handle:
            metadata = json.load(handle)
    except (OSError, ValueError):
        return ""
    if not isinstance(metadata, dict):
        return ""
    return next((title.strip() for key in ("translated_title", "title")
                 if isinstance((title := metadata.get(key)), str) and title.strip()), "")


async def start_name_check(ctx: Any, folders: Sequence[str], *, output_file: str = "",
                           progress_path: Optional[str] = None, title: str = "", bid: str = "") -> Optional[str]:
    from glossarion_mobile.services.jobs import JobSpec

    folders = tuple(dict.fromkeys(str(f) for f in folders if f))
    if not folders:
        ctx.say("Choose an output folder first")
        return None
    jobs = ctx.jobs
    if jobs is None or not jobs.has_kind("glossary_names"):
        ctx.say("Glossary name checks are unavailable in this session")
        return None
    # NER only (owner 2026-12-21): without it no names are checked, so it is installed first
    import glossary_name_check as name_check

    state = await ctx.io(ner_status)
    if state != name_check.NER_READY and not await offer_ner_install(ctx):
        if state == name_check.NER_UNSUPPORTED:
            ctx.say(name_check.NO_NER.format(status=name_check.NER_STATUS_TEXTS[state]))
        return None
    if len(folders) == 1:
        label = await ctx.io(_workspace_title, folders[0]) or title or os.path.basename(folders[0].rstrip("/\\"))
        origin = {"type": "library", "bid": bid} if bid else {}
    else:
        label, origin = f"{len(folders)} folders", {}
    params = {"scope": name_check_scope(ctx), "layers": glossary_layer_settings(ctx),
              "workers": chapters_at_once(ctx), "output_file": output_file, "progress_path": progress_path}
    result = jobs.submit(JobSpec(kind="glossary_names", title=label, inputs=folders, params=params, origin=origin))
    job_id = await result if inspect.isawaitable(result) else result
    if job_id:
        ctx.go("jobs.detail", {"jid": job_id})
    return job_id


def _preview_snippets(folder: str, output_file: str, finding: Any, progress_path: Optional[str]) -> tuple:
    import glossary_name_check as name_check

    with open(os.path.join(folder, output_file), encoding="utf-8", errors="ignore") as handle:
        markup = handle.read()
    if output_file in name_check.TITLE_FILES:
        return name_check.finding_snippets(html.escape(markup), finding), None
    source = name_check.source_chapters_for_folder(folder, progress_path).get(output_file, "")
    return name_check.finding_snippets(markup, finding), name_check.source_snippets(source, finding)


class GlossaryNamesScreen(Screen):
    title = "Glossary name mismatches"

    def __init__(self, match: Any, ctx: Any) -> None:
        super().__init__(match)
        self.ctx = ctx
        self.target = None
        self._visible = False
        self._selection_version = 0
        self._label = hint_text("Choose an output folder")
        self._run = ft.FilledButton("Check glossary names", icon=ft.Icons.SPELLCHECK,
                                    disabled=True, on_click=self._scan)

    def build_body(self) -> ft.Control:
        return ft.ListView([
            hint_text("Compare the translation with its glossary and preview name mismatches before fixing them."),
            self._label,
            ft.Row([ft.OutlinedButton("Choose output", icon=ft.Icons.FOLDER_OPEN, on_click=self._pick),
                    self._run], wrap=True),
        ], padding=12, spacing=12, expand=True)

    @staticmethod
    def _ineligible(target: Any) -> Optional[str]:
        from glossarion_mobile.ui.tools.targets import folder_has_html

        if target.direct_text or not target.folder or not folder_has_html(target.folder):
            return "Needs an output folder with translated HTML"
        return None

    def did_show(self) -> None:
        self._visible = True
        if self.target is None:
            self.ctx.spawn(self._select_recent())

    def dispose(self) -> None:
        self._visible = False

    async def _select_recent(self) -> None:
        from glossarion_mobile.ui.tools import targets as tg

        service = self.ctx.service
        version = self._selection_version
        snapshot = getattr(service, "snapshot", None)
        try:
            if snapshot is not None and not getattr(snapshot, "scanned_at", None):
                await service.refresh(quiet=True, reason="glossary names default output")

            def latest() -> Any:
                chat = tg.chat_workspace_targets(self.ctx.chats_root, service=service) if self.ctx.chats_root else []
                return next((t for t in tg.recent_output_targets(service, chat_rows=chat)
                             if self._ineligible(t) is None), None)

            target = await self.ctx.io(latest)
        except Exception:
            log.debug("finding the glossary name check workspace failed", exc_info=True)
            return
        if target is not None and self._visible and version == self._selection_version:
            self._select([target])

    def _select(self, targets: Sequence[Any]) -> None:
        if not targets:
            return
        self._selection_version += 1
        self.target = targets[0]
        self._label.value = self.target.title or os.path.basename(self.target.folder)
        self._run.disabled = False
        self.ctx.push(self._label, self._run)

    def _pick(self, _event: Any) -> None:
        from glossarion_mobile.ui.tools.source_picker import SourcePicker

        picker = SourcePicker(self.ctx, title="Choose output to check", multi=False,
                              eligible=self._ineligible, on_done=self._select, find_folder=True)
        if self.ctx.page is not None:
            picker.show(self.ctx.page)

    def _scan(self, _event: Any) -> None:
        if self.target is not None:
            self.ctx.spawn(start_name_check(self.ctx, [self.target.folder],
                                            title=self.target.title, bid=self.target.bid))


class GlossaryNameFixSheet:
    def __init__(self, ctx: Any, reviews: Sequence[Any], *, output_file: str = "",
                 progress_path: Optional[str] = None) -> None:
        self.ctx = ctx
        self.output_file = output_file
        self.progress_path = progress_path
        self.reviews = list(reviews)
        self.rows: list = []  # (checkbox, folder, output file, finding)
        self.applied: Optional[dict] = None
        self.status = ft.Text("", key="gn-status")
        self.results = ft.Column(spacing=2, key="gn-results")
        self.check_all = ft.TextButton(content="Check all", disabled=True, key="gn-check-all",
                                       on_click=lambda e: self.set_all(True))
        self.uncheck_all = ft.TextButton(content="Uncheck all", disabled=True, key="gn-uncheck-all",
                                         on_click=lambda e: self.set_all(False))
        self.apply_button = ft.FilledButton(content="Apply checked", icon=ft.Icons.SPELLCHECK, disabled=True,
                                            on_click=self._on_apply, key="gn-apply")
        self.footer = ft.Row([self.check_all, self.uncheck_all, self.apply_button], alignment=ft.MainAxisAlignment.END,
                             wrap=True, spacing=8)
        self.intro = ft.Text(INTRO, theme_style=ft.TextThemeStyle.BODY_SMALL, visible=False, key="gn-intro")
        body = fitted_column([
            ft.Text("Resolve QA issue · Glossary names" if output_file else TITLE,
                    theme_style=ft.TextThemeStyle.TITLE_LARGE, weight=ft.FontWeight.W_600),
            self.intro,
            self.status,
            self.results,
            self.footer,
        ], spacing=tokens.SPACING["sm"], estimate=240)
        self.sheet = bottom_sheet(sheet_frame(body), key="gn-sheet")
        self._page: Any = None

    # ---- lifecycle ---------------------------------------------------------------------------------

    def show(self, page: Any) -> "GlossaryNameFixSheet":
        self._page = page
        self.render()
        page.show_dialog(self.sheet)
        return self

    def close(self) -> None:
        close_dialog(self._page, self.sheet)

    def render(self) -> None:
        import glossary_name_check as name_check

        controls: list[ft.Control] = []
        self.rows = []
        total = chapters = 0
        for review in self.reviews:
            if len(self.reviews) > 1 or review.problem:
                controls.append(section_header(os.path.basename(review.folder.rstrip("/\\")) or review.folder))
            if review.stopped:
                controls.append(ft.Text(name_check.STOPPED_EARLY, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                        weight=ft.FontWeight.W_600, color=ft.Colors.TERTIARY,
                                        key=f"gn-stopped-{len(controls)}"))
            if review.problem:
                controls.append(hint_text(review.problem, key=f"gn-problem-{len(controls)}"))
                continue
            if not review.chapters:
                controls.append(hint_text(review.nothing_text))
                continue
            for chapter in review.chapters:
                chapters += 1
                controls.append(ft.Text(chapter.output_file, theme_style=ft.TextThemeStyle.LABEL_LARGE,
                                        color=ft.Colors.ON_SURFACE_VARIANT, selectable=True))
                for finding in chapter.reportable:
                    total += 1
                    box = ft.Checkbox(
                        label=f"{' / '.join(finding.variants)} → {finding.expected}  ×{finding.occurrences}",
                        value=finding.fixable and not self.output_file, key=f"gn-row-{len(self.rows)}")
                    self.rows.append((box, review.folder, chapter.output_file, finding))
                    controls.append(ft.Row([ft.Container(content=box, expand=True), ft.IconButton(
                        icon=ft.Icons.VISIBILITY, tooltip="Preview translation and raw source", size_constraints=HIT_TARGET,
                        on_click=lambda e, folder=review.folder, name=chapter.output_file, found=finding:
                        self.ctx.spawn(self.preview(folder, name, found)), key=f"gn-preview-{len(self.rows) - 1}")]))
        self.results.controls = controls
        if total:
            glossaries = {os.path.basename(r.glossary_path) for r in self.reviews if r.glossary_path}
            self.status.value = (f"{total} name(s) in {chapters} file(s) differ from "
                                 f"{', '.join(sorted(glossaries))}.")
        else:
            self.status.value = "Nothing to fix."
        self.footer.visible = self.intro.visible = bool(self.rows)
        for button in (self.check_all, self.uncheck_all, self.apply_button):
            button.disabled = not self.rows

    async def preview(self, folder: str, output_file: str, finding: Any) -> Any:
        try:
            translated, source = await self.ctx.io(_preview_snippets, folder, output_file, finding,
                                                   self.progress_path)
        except OSError as exc:
            self.ctx.say(f"Could not open the preview: {exc}")
            return None
        if self._page is not None and not self.sheet.open:
            return None
        controls = [ft.Text(f"{' / '.join(finding.variants)} → {finding.expected}", selectable=True),
                    hint_text(f"{finding.raw} · {finding.entry_type} · {finding.origin or 'Book glossary'}")]
        for label, snippets in (("In the translation", translated), ("In the raw source chapter", source)):
            if snippets is None:
                continue
            controls.append(section_header(label))
            if not snippets:
                controls.append(hint_text("No matching text found."))
            for before, match, after in snippets:
                controls.append(ft.Text(spans=[ft.TextSpan(before), ft.TextSpan(
                    match, style=ft.TextStyle(weight=ft.FontWeight.BOLD, color=ft.Colors.PRIMARY)),
                    ft.TextSpan(after)], selectable=True))
        preview = scroll_sheet(f"Preview — {output_file}", controls, key="gn-preview")
        if self.ctx.page is not None:
            self.ctx.page.show_dialog(preview)
        return preview

    def set_all(self, value: bool) -> None:
        for row in self.rows:
            row[0].value = value
        self.ctx.push(*(row[0] for row in self.rows))

    # ---- apply -------------------------------------------------------------------------------------

    def plan(self) -> dict:
        """``{folder: {output file: [Finding]}}`` of the checked rows."""
        out: dict = {}
        for box, folder, output_file, finding in self.rows:
            if box.value:
                out.setdefault(folder, {}).setdefault(output_file, []).append(finding)
        return out

    async def apply(self) -> Optional[dict]:
        import glossary_name_check as name_check

        plan = self.plan()
        if not plan:
            self.ctx.say("No rows are checked.")
            return None
        files = sum(len(chapters) for chapters in plan.values())
        answer = await ask(self.ctx, TITLE,
                           f"Replace the checked names in {files} file(s)?\n"
                           "The original files are backed up to glossary_name_check_backup.",
                           [("no", "Cancel", "text"), ("yes", "Replace", "filled")], key="gn-confirm")
        if answer != "yes":
            return None

        def run() -> dict:
            return {folder: name_check.fix_files(folder, chapters) for folder, chapters in plan.items()}

        changed = await self.ctx.io(run)
        self.applied = changed
        replaced = sum(sum(per_file.values()) for per_file in changed.values())
        changed_files = sum(len(per_file) for per_file in changed.values())
        self.close()  # first: the snackbar must outlive the sheet
        self.ctx.say(f"Replaced {replaced} name(s) in {changed_files} file(s). "
                     "Run a QA scan again to clear these chapters' QA issues.")
        return changed

    async def _on_apply(self, e: Any = None) -> Optional[dict]:
        return await self.apply()
