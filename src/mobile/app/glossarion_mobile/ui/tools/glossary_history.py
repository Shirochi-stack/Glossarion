"""Glossary diff history (``/tools/glossary-history?out=<fid>``): every saved version of a glossary and what
changed between two of them, like a GitHub diff.

The Flet face of the desktop Glossary Editor's "🕓 Diff History" window (``glossary_history_dialog``) over the
shared, Qt-free core ``glossary_history`` (versions in ``<glossary folder>/Backups/History/<file name>/``):

* **Tracking**: the "Track every change" switch (``glossary_diff_tracking``, saved at once in the config store
  the Glossary Manager uses, so the editor's saves record versions) and "Versions to keep" with 💾 Save.
* **Versions**: When · What · +/−/~ · entries, newest first; the operation filter, "Hide versions without entry
  changes" and "Versions that changed a name or value" (Enter). A tap shows what that version changed; a long
  press adds a second version and compares the two.
* **Compare with**: the version before it, the glossary now, an empty glossary or any version.
* **Filters**: change-kind chips with their counts, entry type, changed field and a text search.
* **Views**: Entries (coloured +/−/~ rows; a modified entry lists each field's old → new) and File diff
  (GitHub-style lines with old / new line numbers and @@ hunk rows; 3, 10 or all unchanged lines around).
* **Actions**: ⏪ Restore this version (asks first; an open Glossary editor re-reads the file), 📋 Copy diff,
  📂 History folder and 🗑 Clear history (asks first).

Opened from the Tools hub without a glossary it loads the last one, like the SDLXLIFF reviewer
(:func:`last_glossary`): the glossary shown or edited last (the Glossary editor remembers what it opens through
:func:`remember_glossary`), a glossary edited since then, or the newest book's glossary. Files are read and the
diffs computed on the io pool. One module for every size class: a ``ResponsiveRow`` puts the versions beside
the diff from the medium breakpoint on and stacks them on a phone.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.section_card import SectionCard
from glossarion_mobile.ui.components.switch_row import switch_row
from glossarion_mobile.ui.router import RouteMatch
from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.theme import HIT_TARGET, number_keyboard, toggle
from glossarion_mobile.ui.tools.common import ask, hint_text, recall_workspace, remember_workspace

__all__ = ["LAST_PREF", "ROUTE", "GlossaryHistoryScreen", "last_glossary", "open_history", "remember_glossary"]

log = logging.getLogger("glossarion.tools.glossary_history")

ROUTE = "tools.glossary-history"
#: Prefs: the glossary the history showed (or the Glossary editor opened) last, ``{"folder": path, "path", "at"}``
LAST_PREF = "glossary_history_last"
ADDED, REMOVED, MODIFIED = "#3fb950", "#f85149", "#d29922"
KIND_COLOURS = {"added": ADDED, "removed": REMOVED, "modified": MODIFIED}
KIND_MARKS = {"added": "+", "removed": "−", "modified": "~"}
KIND_NAMES = {"added": "Added", "removed": "Removed", "modified": "Modified"}
#: File diff rows (the desktop window's GitHub colours): background, text
LINE_STYLES = {"added": ("#12361f", "#aff5b4", "+"), "removed": ("#4a1d1f", "#ffdcd7", "-"),
               "context": ("#0d1117", "#c9d1d9", " ")}
HUNK_BG, HUNK_FG, LINE_NO, FILE_BG, MATCH_BG = "#1c2b41", "#79c0ff", "#6e7681", "#0d1117", "#6e5a00"
#: "Unchanged lines around each change"
CONTEXT_CHOICES = (("3", "3", 3), ("10", "10", 10), ("all", "All", 10 ** 6))
BASES = (("before", "The version before it"), ("current", "The glossary as it is now"), ("empty", "An empty glossary"))
#: Rows built at once (the counts line says when more are filtered in)
MAX_VERSION_ROWS = 200
MAX_ENTRY_ROWS = 300
MAX_LINE_ROWS = 2000
NO_GLOSSARY = "Choose a glossary, or open one in the Glossary editor first"


def _gh() -> Any:
    import glossary_history

    return glossary_history


def _is_file(path: Any) -> bool:
    return bool(path) and os.path.isfile(str(path))


def _same(a: Any, b: Any) -> bool:
    return bool(a) and bool(b) and os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def remember_glossary(prefs: Any, path: str) -> bool:
    """Keep ``path`` as the glossary the history opens on next time (the Glossary editor calls it on every file it
    opens, so "last input" follows what was edited last)."""
    return remember_workspace(prefs, LAST_PREF, path, path=str(path)) if _is_file(path) else False


def last_glossary(prefs: Any, glossaries: Any = None, library: Any = None) -> Optional[str]:
    """The glossary the Tools hub's history opens on (blocking: run it on the io pool), like the SDLXLIFF
    reviewer's ``last_workspace``:

    1. the glossary shown or edited last (``LAST_PREF``) while it still exists, unless another listed glossary
       was written after that (a translation's auto-glossary, an extraction): then that one;
    2. nothing remembered: the glossary of the most recently translated book (``targets.recent_output_targets``
       through ``GlossaryService.glossaries_for_book``), else the newest listed glossary."""
    saved = recall_workspace(prefs, LAST_PREF, _is_file)
    newest = None
    if glossaries is not None:
        try:
            rows = [r for r in glossaries.list_glossaries() if r.kind != "unified" and _is_file(r.path)]
            newest = max(rows, key=lambda r: float(r.mtime or 0), default=None)
        except Exception:
            log.debug("listing the glossaries failed", exc_info=True)
    if saved is not None:
        path = str(saved["folder"])
        if newest is not None and not _same(newest.path, path) and float(newest.mtime or 0) > float(saved.get("at") or 0):
            return str(newest.path)
        return path
    if glossaries is not None and library is not None:
        try:
            from glossarion_mobile.ui.tools import targets as tg

            for target in tg.recent_output_targets(library)[:10]:
                book = target.extra.get("book") if isinstance(target.extra, dict) else None
                if not book:
                    continue
                files = [g for g in glossaries.glossaries_for_book(book) if _is_file(g.path)]
                if files:
                    return str(max(files, key=lambda g: float(g.mtime or 0)).path)
        except Exception:
            log.debug("finding the newest book's glossary failed", exc_info=True)
    return str(newest.path) if newest is not None else None


def open_history(ctx: Any, path: str) -> Optional[str]:
    """Tools › Glossary diff history on ``path`` (``?out=<fid>``)."""
    prefs = getattr(ctx, "prefs", None)
    if prefs is None or not path:
        return None
    fid = prefs.file_ref(path)
    ctx.go(ROUTE, None, {"out": fid})
    return fid


def _versions_mentioning(path: str, rows: list, needle: str) -> set:
    """Blocking: the ids of the versions whose changes mention ``needle`` (a name or a value)."""
    gh = _gh()
    return {row["id"] for row in rows if gh.filter_changes(gh.compare(path, row["id"])["changes"], query=needle)}


class GlossaryHistoryScreen(Screen):
    title = "Glossary diff history"

    def __init__(self, match: Optional[RouteMatch], ctx: Any, *, glossaries: Any = None) -> None:
        super().__init__(match)
        self.ctx = ctx
        self.glossaries = glossaries  # GlossaryService (the Glossaries list, the shared config store)
        query = match.query if match is not None else {}
        prefs = getattr(ctx, "prefs", None)
        fid = query.get("out") if query else None
        self.path = (prefs.resolve_file_ref(fid) if prefs is not None and fid else None) or ""
        self.rows: list = []  # versions, newest first
        self.shown_ids: list = []  # the versions the filters keep, newest first
        self.selected: list = []  # one id, or two to compare
        self.result: dict = {"changes": [], "lines": []}
        self.what = ""
        self.kinds = set(KIND_NAMES)
        self.view = "entries"
        self.version_matches: Optional[set] = None  # ids found by the version search (None: no search)
        self._visible = False
        self._gen = 0  # a newer selection drops the result of an older one

    # ---- config (the store the Glossary Manager reads: its documents' saves see the setting) ---------------

    def _config(self) -> dict:
        service = self.glossaries
        if service is not None and hasattr(service, "config_snapshot"):
            return service.config_snapshot()
        return self.ctx.config_snapshot()

    def _set_cfg(self, key: str, value: Any) -> None:
        service = self.glossaries
        if service is not None and hasattr(service, "set_cfg"):
            service.set_cfg(key, value)
        else:
            self.ctx.set_cfg(key, value)

    # ---- layout ---------------------------------------------------------------------------------------------

    def actions(self) -> list:
        return [ft.IconButton(icon=ft.Icons.FOLDER_OPEN, tooltip="Another glossary…", key="gh-pick",
                              on_click=lambda e: self.ctx.spawn(self.open_picker()), size_constraints=HIT_TARGET),
                ft.IconButton(icon=ft.Icons.REFRESH, tooltip="Refresh", key="gh-refresh",
                              on_click=lambda e: self.ctx.spawn(self.refresh()), size_constraints=HIT_TARGET)]

    def _dropdown(self, label: str, options: list, value: str, on_select: Any, key: str, **kwargs: Any) -> ft.Dropdown:
        return ft.Dropdown(label=label, options=[ft.DropdownOption(key=k, text=t) for k, t in options], value=value,
                           dense=True, on_select=on_select, key=key, **kwargs)

    def build_body(self) -> ft.Control:
        gh = _gh()
        config = self._config()
        self.file_name = ft.Text(os.path.basename(self.path) if self.path else "", theme_style=ft.TextThemeStyle.TITLE_SMALL,
                                 weight=ft.FontWeight.W_600, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, key="gh-file")
        self.file_path = hint_text("", key="gh-where")
        self.file_path.max_lines, self.file_path.overflow, self.file_path.selectable = 2, ft.TextOverflow.ELLIPSIS, True
        # tracking + versions to keep
        self.tracking = toggle(value=gh.enabled(config), on_change=self._on_tracking, key="gh-tracking")
        self.keep_field = ft.TextField(value=str(gh.max_versions(config)), label="Versions to keep", dense=True, width=150,
                                       keyboard_type=number_keyboard(), key="gh-keep")
        self.save_button = ft.FilledTonalButton(content="💾 Save", on_click=lambda e: self.save_keep(), key="gh-save")
        settings = SectionCard(title="Tracking", icon="HISTORY", children=[
            switch_row(self.tracking, "Track every change to the glossary (diff history)", key="gh-tracking-row"),
            ft.Row([self.keep_field, self.save_button], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                   wrap=True),
            hint_text("0 = unlimited; the oldest versions go first"),
        ], key="gh-settings")
        # versions
        self.operation = self._dropdown("Show", [(k, k) for k in gh.OPERATION_FILTERS], next(iter(gh.OPERATION_FILTERS)),
                                        lambda e: self.ctx.spawn(self.fill_versions()), "gh-operation", expand=True)
        self.hide_empty = toggle(value=False, on_change=lambda e: self.ctx.spawn(self.fill_versions()), key="gh-hide-empty")
        self.version_search = ft.TextField(hint_text="Versions that changed a name or value…", dense=True,
                                           prefix_icon=ft.Icons.MANAGE_SEARCH, key="gh-version-search", expand=True,
                                           on_submit=lambda e: self.ctx.spawn(self.search_versions()),
                                           on_change=self._on_version_search_change)
        # the What filter: live as you type, together with the kind dropdown and the name / value search
        self.what_filter = ft.TextField(hint_text="Filter What…", dense=True, prefix_icon=ft.Icons.FILTER_LIST,
                                        key="gh-what-filter", expand=True,
                                        on_change=lambda e: self.ctx.spawn(self.fill_versions()))
        self.version_list = ft.Column(spacing=2, key="gh-versions")
        self.version_count = hint_text("", key="gh-version-count")
        versions = SectionCard(title="Versions", icon="LIST", children=[
            self.operation, switch_row(self.hide_empty, "Hide versions without entry changes", key="gh-hide-row"),
            ft.Row([self.what_filter]), ft.Row([self.version_search]), self.version_list, self.version_count,
            hint_text("Tap a version to see what it changed; long-press a second one to compare the two."),
        ], key="gh-versions-card")
        # diff
        self.base = self._dropdown("Compare with", list(BASES), "before", lambda e: self.ctx.spawn(self.show_selected()),
                                   "gh-base")
        self.compare_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_MEDIUM, key="gh-compare")
        self.kind_chips = {kind: ft.Chip(label=ft.Text(KIND_NAMES[kind]), selected=True, show_checkmark=False,
                                         leading=ft.Container(width=10, height=10, border_radius=5,
                                                              bgcolor=KIND_COLOURS[kind]),
                                         selected_color=ft.Colors.with_opacity(0.28, KIND_COLOURS[kind]),
                                         on_select=lambda e, k=kind: self.toggle_kind(k), key=f"gh-kind-{kind}")
                           for kind in gh.CHANGE_KINDS}
        self.type_filter = self._dropdown("Type", [("", "All types")], "", lambda e: self.apply_filters(), "gh-type",
                                          expand=True)
        self.field_filter = self._dropdown("Field", [("", "Any field")], "", lambda e: self.apply_filters(), "gh-field",
                                           expand=True)
        self.search = ft.TextField(hint_text="Search names and values…", dense=True, prefix_icon=ft.Icons.SEARCH,
                                   on_change=lambda e: self.apply_filters(), key="gh-search", expand=True)
        self.view_switch = ft.SegmentedButton(
            segments=[ft.Segment(value="entries", label=ft.Text("Entries")),
                      ft.Segment(value="file", label=ft.Text("File diff"))],
            selected=["entries"], show_selected_icon=False, on_change=self._on_view, key="gh-view")
        self.context = self._dropdown("Unchanged lines", [(k, t) for k, t, _n in CONTEXT_CHOICES], "3",
                                      lambda e: self.ctx.spawn(self.show_selected()), "gh-context", width=170,
                                      visible=False)
        self.diff_body = ft.Column(spacing=4, key="gh-diff-body")
        self.shown_label = hint_text("", key="gh-shown")
        diff = SectionCard(title="Changes", icon="DIFFERENCE", children=[
            self.base, self.compare_text,
            ft.Row(list(self.kind_chips.values()), spacing=6, wrap=True, run_spacing=6, key="gh-kinds"),
            ft.Row([self.type_filter, self.field_filter], spacing=8),
            ft.Row([self.search]),
            ft.Row([self.view_switch, self.context], spacing=8, wrap=True, run_spacing=6,
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.diff_body, self.shown_label,
        ], key="gh-diff-card")
        # actions
        self.restore_button = ft.FilledButton(content="⏪ Restore this version", disabled=True, key="gh-restore",
                                              on_click=lambda e: self.ctx.spawn(self.restore()))
        actions = ft.Row([
            self.restore_button,
            ft.FilledTonalButton(content="📋 Copy diff", on_click=lambda e: self.copy_diff(), key="gh-copy"),
            ft.FilledTonalButton(content="📂 History folder", on_click=lambda e: self.ctx.spawn(self.open_folder()),
                                 key="gh-folder"),
            ft.FilledTonalButton(content="🗑 Clear history", on_click=lambda e: self.ctx.spawn(self.clear()),
                                 style=ft.ButtonStyle(color=ft.Colors.ERROR), key="gh-clear"),
        ], spacing=8, run_spacing=8, wrap=True, key="gh-actions")
        self.status = hint_text(NO_GLOSSARY if not self.path else "Loading…", key="gh-status")
        self.choose_button = ft.FilledTonalButton(content="Choose a glossary…", icon=ft.Icons.FOLDER_OPEN,
                                                  visible=not self.path, key="gh-choose",
                                                  on_click=lambda e: self.ctx.spawn(self.open_picker()))
        # one layout for every size class: versions beside the diff from the medium breakpoint, stacked on a phone
        self.panes = ft.ResponsiveRow([
            ft.Container(content=versions, col={"xs": 12, "md": 5, "xl": 4}),
            ft.Container(content=diff, col={"xs": 12, "md": 7, "xl": 8}),
        ], spacing=tokens.SPACING["sm"], run_spacing=tokens.SPACING["sm"], key="gh-panes")
        self.content = ft.Column([self.file_name, self.file_path, self.status, self.choose_button, settings, self.panes,
                                  actions], spacing=tokens.SPACING["sm"], key="gh-content")
        self._set_loaded(bool(self.path))
        return ft.Container(content=ft.Column([self.content], scroll=ft.ScrollMode.AUTO, expand=True, key="gh-scroll"),
                            expand=True, padding=ft.Padding.symmetric(horizontal=12, vertical=8), key="gh-root")

    def _set_loaded(self, loaded: bool) -> None:
        self.panes.visible = loaded
        self.choose_button.visible = not loaded
        if self.path:
            self.file_name.value = os.path.basename(self.path)
            self.file_path.value = f"{self.path}\nHistory: {_gh().history_dir(self.path)}"

    def _push(self, *controls: Any) -> None:
        push = getattr(self.ctx, "push", None)
        if callable(push):
            push(*controls)

    # ---- lifecycle ------------------------------------------------------------------------------------------

    def did_show(self) -> None:
        self._visible = True
        if self.path:
            self.ctx.spawn(self.open())
        else:
            self.ctx.spawn(self.open_last())

    def dispose(self) -> None:
        self._visible = False

    async def open_last(self) -> Optional[str]:
        """The Tools hub tile (no glossary in the route): :func:`last_glossary`; the picker button otherwise."""
        library = getattr(self.ctx, "service", None)
        try:
            found = await self.ctx.io(last_glossary, getattr(self.ctx, "prefs", None), self.glossaries, library)
        except Exception:
            log.debug("finding the last glossary failed", exc_info=True)
            found = None
        if not found or self.path or not self._visible:
            if not self.path:
                self.status.value = NO_GLOSSARY
                self._push(self.status)
            return None
        self.path = found
        await self.open()
        return found

    async def open(self) -> list:
        """Show ``self.path``: remembered for next time, the file recorded when it changed since its newest
        version (``catch_up(..., "opened")``, as the desktop window does), then its versions."""
        path = self.path
        if not _is_file(path):
            self.status.value = f"{os.path.basename(path) or 'The glossary'} is no longer there. {NO_GLOSSARY}."
            self._set_loaded(False)
            self._push(self.content)
            return []
        remember_glossary(getattr(self.ctx, "prefs", None), path)
        remember = getattr(self.ctx, "remember_source", None)
        if callable(remember):
            remember(ROUTE, os.path.basename(path))
        try:
            await self.ctx.io(_gh().catch_up, path, self._config(), "opened")
        except Exception:
            log.debug("recording %s on open failed", path, exc_info=True)
        self._set_loaded(True)
        return await self.refresh()

    async def refresh(self) -> list:
        if not self.path:
            return []
        try:
            self.rows = list(await self.ctx.io(_gh().versions, self.path))
        except Exception as exc:
            log.exception("reading the glossary history failed")
            self.rows = []
            self.ctx.say(f"Could not read the history: {exc}")
        self.version_matches = None
        needle = (self.version_search.value or "").strip()
        if needle:
            return await self.search_versions()
        return await self.fill_versions()

    async def switch_to(self, path: str) -> list:
        self.path = path
        self.selected = []
        self.version_matches = None
        return await self.open()

    # ---- versions -------------------------------------------------------------------------------------------

    def _version_kept(self, row: dict) -> bool:
        gh = _gh()
        if not gh.in_filter(row, self.operation.value or ""):
            return False
        if not gh.what_matches(row, self.what_filter.value or ""):
            return False
        if self.hide_empty.value and not (row.get("added") or row.get("removed") or row.get("modified")):
            return False
        return self.version_matches is None or row["id"] in self.version_matches

    def _on_version_search_change(self, e: Any = None) -> None:
        if not (self.version_search.value or "").strip() and self.version_matches is not None:
            self.version_matches = None
            self.ctx.spawn(self.fill_versions())

    async def search_versions(self) -> list:
        """"Versions that changed a name or value" (Enter): every version's changes are compared on the io pool."""
        needle = (self.version_search.value or "").strip()
        if not needle:
            self.version_matches = None
        else:
            try:
                self.version_matches = await self.ctx.io(_versions_mentioning, self.path, list(self.rows), needle)
            except Exception:
                log.exception("searching the versions failed")
                self.version_matches = set()
        return await self.fill_versions()

    async def fill_versions(self) -> list:
        gh = _gh()
        shown = [row for row in self.rows if self._version_kept(row)]
        self.shown_ids = [row["id"] for row in shown]
        self.selected = [i for i in self.selected if i in self.shown_ids]
        if not self.selected and self.shown_ids:
            self.selected = [self.shown_ids[0]]
        self.version_list.controls = [self._version_row(row) for row in shown[:MAX_VERSION_ROWS]]
        if not shown:
            self.version_list.controls = [hint_text("No versions yet. Turn on tracking: the next change is recorded."
                                                    if not self.rows else "No version matches the filters.",
                                                    key="gh-versions-empty")]
        state = "on" if gh.enabled(self._config()) else "off (turn it on to record new changes)"
        more = f" (the newest {MAX_VERSION_ROWS} listed)" if len(shown) > MAX_VERSION_ROWS else ""
        self.version_count.value = f"{len(shown)} of {len(self.rows)} versions{more} · tracking {state}"
        self.status.value = ""
        self.base.options = [ft.DropdownOption(key=k, text=t) for k, t in BASES] + [
            ft.DropdownOption(key=row["id"], text=f"{gh.format_time(row['time'])} · {row['label']}") for row in self.rows]
        if self.base.value not in {o.key for o in self.base.options}:
            self.base.value = "before"
        self._push(self.version_list, self.version_count, self.status, self.base, self.file_name, self.file_path,
                   self.panes, self.choose_button)
        return await self.show_selected()

    def _version_row(self, row: dict) -> ft.Control:
        gh = _gh()
        selected = row["id"] in self.selected
        counts = [ft.TextSpan(f"{KIND_MARKS[kind]}{row.get(kind, 0)}  ", style=ft.TextStyle(
            color=KIND_COLOURS[kind] if row.get(kind) else ft.Colors.ON_SURFACE_VARIANT, weight=ft.FontWeight.W_600))
            for kind in gh.CHANGE_KINDS]
        # one line, every fact once ("Dedup · Extraction batch 3/12 (4 files, parallel)"); the comparison
        # header has the full context
        what = row["label"] + (f" (from {row['note']})" if row.get("note") else "")
        return ft.Container(
            content=ft.Column([
                ft.Row([ft.Text(gh.format_time(row["time"]), weight=ft.FontWeight.W_600, expand=True, max_lines=1),
                        ft.Text(spans=counts, theme_style=ft.TextThemeStyle.BODY_SMALL)], spacing=6,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                ft.Text(f"{what} · {row.get('entries', 0)} entries", theme_style=ft.TextThemeStyle.BODY_SMALL,
                        color=ft.Colors.ON_SURFACE_VARIANT, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS),
            ], spacing=2, tight=True),
            padding=ft.Padding.symmetric(horizontal=10, vertical=6), border_radius=tokens.RADII["chip"],
            bgcolor=ft.Colors.SECONDARY_CONTAINER if selected else None,
            border=ft.Border.all(1, ft.Colors.PRIMARY) if selected and len(self.selected) > 1 else None,
            ink=True, on_click=lambda e, i=row["id"]: self.select(i),
            on_long_press=lambda e, i=row["id"]: self.select(i, add=True), key=f"gh-v-{row['id']}")

    def select(self, version_id: str, *, add: bool = False) -> Any:
        """A tap shows one version; a long press adds it as the second of a two-version comparison."""
        if add and self.selected and version_id not in self.selected:
            self.selected = [self.selected[-1], version_id]
        else:
            self.selected = [version_id]
        self.version_list.controls = [self._version_row(row) for row in self.rows
                                      if row["id"] in self.shown_ids][:MAX_VERSION_ROWS]
        self._push(self.version_list)
        return self.ctx.spawn(self.show_selected())

    def _labels(self) -> dict:
        gh = _gh()
        return {row["id"]: f"{gh.format_time(row['time'])} ({row['full_label']})" for row in self.rows}

    async def show_selected(self) -> dict:
        """Compare the selection (on the io pool), then fill the filters and the view."""
        gh = _gh()
        self._gen += 1
        gen = self._gen
        order = [row["id"] for row in self.rows]
        ids = sorted((i for i in self.selected if i in order), key=order.index)
        by_id = {row["id"]: row for row in self.rows}
        # a deduplication pass or a stop is not a saved file: nothing to restore
        self.restore_button.disabled = len(ids) != 1 or gh.is_pass(by_id.get(ids[0]))
        self.base.disabled = len(ids) != 1
        context = next((n for k, _t, n in CONTEXT_CHOICES if k == self.context.value), 3)
        labels = self._labels()
        if not ids:
            result, what = {"changes": [], "lines": []}, ("No version selected." if self.rows else "")
        else:
            newer = ids[0]
            base = self.base.value or "before"
            if len(ids) >= 2:
                args, what = (newer, ids[-1]), f"Comparing {labels[ids[-1]]} → {labels[newer]}"
            elif base == "current":
                args, what = ("current", newer), f"{labels[newer]} → the glossary now"
            elif base == "empty":
                args, what = (newer, ""), f"Everything in {labels[newer]}"
            else:
                args, what = (newer, None if base == "before" else base), ""
            try:
                result = await self.ctx.io(gh.compare, self.path, *args, context)
            except Exception as exc:
                log.exception("comparing the versions failed")
                result, what = {"changes": [], "lines": []}, f"Could not compare: {exc}"
            if not what:
                what = gh.comparison_title(result, labels, newer)
        if gen != self._gen:
            return self.result
        self.result, self.what = result, what
        counts = gh.change_counts(result["changes"])
        self.compare_text.spans = [ft.TextSpan(what + "   ")] + [
            ft.TextSpan(f"{KIND_MARKS[k]}{counts[k]} ", style=ft.TextStyle(color=KIND_COLOURS[k], weight=ft.FontWeight.BOLD))
            for k in gh.CHANGE_KINDS] if ids else [ft.TextSpan(what)]
        self.compare_text.value = None
        self._fill_filters()
        self._push(self.restore_button, self.base, self.compare_text)
        self.apply_filters()
        return result

    # ---- filters and views ----------------------------------------------------------------------------------

    def _fill_filters(self) -> None:
        gh = _gh()
        changes = self.result["changes"]
        counts = gh.change_counts(changes)
        for kind, chip in self.kind_chips.items():
            chip.label = ft.Text(f"{KIND_MARKS[kind]} {KIND_NAMES[kind]} ({counts[kind]})")
            chip.selected = kind in self.kinds
        for dropdown, first, values in ((self.type_filter, "All types", gh.entry_types(changes)),
                                        (self.field_filter, "Any field", gh.changed_fields(changes))):
            keep = dropdown.value or ""
            dropdown.options = [ft.DropdownOption(key="", text=first)] + [ft.DropdownOption(key=v, text=v) for v in values]
            dropdown.value = keep if keep in values else ""
        self._push(*self.kind_chips.values(), self.type_filter, self.field_filter)

    def toggle_kind(self, kind: str) -> None:
        self.kinds.symmetric_difference_update({kind})
        self.kind_chips[kind].selected = kind in self.kinds
        self._push(self.kind_chips[kind])
        self.apply_filters()

    def _on_view(self, e: Any = None) -> None:
        selected = list(self.view_switch.selected or ["entries"])
        self.set_view(selected[0] if selected else "entries")

    def set_view(self, view: str) -> None:
        self.view = "file" if view == "file" else "entries"
        self.view_switch.selected = [self.view]
        self.context.visible = self.view == "file"
        self._push(self.view_switch, self.context)
        self.apply_filters()

    def filtered(self) -> list:
        types_ = [self.type_filter.value] if self.type_filter.value else None
        return _gh().filter_changes(self.result["changes"], [k for k in KIND_NAMES if k in self.kinds], types_,
                                    self.search.value or "", self.field_filter.value or "")

    def apply_filters(self) -> list:
        changes = self.filtered()
        if self.view == "file":
            self.diff_body.controls = self._line_rows()
        else:
            self.diff_body.controls = [self._entry_row(c, i) for i, c in enumerate(changes[:MAX_ENTRY_ROWS])] or [
                hint_text("No entry changes for this selection.", key="gh-no-entries")]
        total = len(self.result["changes"])
        more = f" (the first {MAX_ENTRY_ROWS} listed)" if self.view == "entries" and len(changes) > MAX_ENTRY_ROWS else ""
        self.shown_label.value = f"Showing {len(changes)} of {total} changed entries{more}"
        self._push(self.diff_body, self.shown_label)
        return changes

    def _entry_row(self, change: dict, index: int) -> ft.Control:
        kind = change["kind"]
        colour = KIND_COLOURS[kind]
        translation = change["translated"] or change["old_translated"]
        if kind == "modified" and change["old_translated"] != change["translated"]:
            translation = f"{change['old_translated']}  →  {change['translated']}"
        head = ft.Row([
            ft.Text(KIND_MARKS[kind], color=colour, weight=ft.FontWeight.BOLD, width=14),
            ft.Text(change["raw"], color=colour, weight=ft.FontWeight.W_600, expand=True, selectable=True),
            *([ft.Text(change["type"], theme_style=ft.TextThemeStyle.LABEL_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)]
              if change["type"] else []),
        ], spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER)
        lines: list = [head]
        if translation:  # not selectable: a selectable Text reserves all of its max_lines
            lines.append(ft.Text(translation, max_lines=3, overflow=ft.TextOverflow.ELLIPSIS))
        if kind == "modified":
            for name, old, new in change["fields"]:
                if name == "translated_name":
                    continue
                lines.append(ft.Text(spans=[
                    ft.TextSpan(f"{name}: ", style=ft.TextStyle(color=ft.Colors.ON_SURFACE_VARIANT)),
                    ft.TextSpan(f"{old or '(empty)'}  →  {new or '(empty)'}", style=ft.TextStyle(color=colour)),
                ], theme_style=ft.TextThemeStyle.BODY_SMALL, selectable=True))
        else:
            other = [f"{name}: {old if kind == 'removed' else new}" for name, old, new in change["fields"]
                     if name not in ("raw_name", "translated_name", "type") and (old if kind == "removed" else new)]
            if other:
                lines.append(hint_text(" · ".join(other)))
                lines[-1].max_lines, lines[-1].overflow = 2, ft.TextOverflow.ELLIPSIS
        return ft.Container(content=ft.Column(lines, spacing=2, tight=True),
                            border=ft.Border(left=ft.BorderSide(3, colour)),
                            bgcolor=ft.Colors.with_opacity(0.07, colour),
                            padding=ft.Padding.symmetric(horizontal=10, vertical=6), key=f"gh-e-{index}")

    def _line_rows(self) -> list:
        needle = (self.search.value or "").strip().lower()
        show_added = bool({"added", "modified"} & self.kinds)
        show_removed = bool({"removed", "modified"} & self.kinds)
        mono = getattr(self.ctx, "mono", None)
        rows: list = []
        for row in self.result.get("lines", []):
            kind = row["kind"]
            if (kind == "added" and not show_added) or (kind == "removed" and not show_removed):
                continue
            if len(rows) >= MAX_LINE_ROWS:
                rows.append(hint_text(f"… the first {MAX_LINE_ROWS} lines are shown (Copy diff has them all)",
                                      key="gh-lines-more"))
                break
            if kind == "hunk":
                rows.append(ft.Container(content=ft.Text(row["text"], color=HUNK_FG, font_family=mono, size=13),
                                         bgcolor=HUNK_BG, padding=ft.Padding.symmetric(horizontal=6, vertical=2)))
                continue
            bg, fg, mark = LINE_STYLES[kind]
            text_style = ft.TextStyle(bgcolor=MATCH_BG) if needle and needle in row["text"].lower() else None
            rows.append(ft.Container(content=ft.Row([
                ft.Text(str(row["old"] or ""), color=LINE_NO, width=34, text_align=ft.TextAlign.RIGHT, font_family=mono,
                        size=12),
                ft.Text(str(row["new"] or ""), color=LINE_NO, width=34, text_align=ft.TextAlign.RIGHT, font_family=mono,
                        size=12),
                ft.Text(spans=[ft.TextSpan(f"{mark} "), ft.TextSpan(row["text"], style=text_style)], color=fg,
                        font_family=mono, size=13, expand=True, selectable=True),
            ], spacing=6, vertical_alignment=ft.CrossAxisAlignment.START), bgcolor=bg,
                padding=ft.Padding.symmetric(horizontal=4, vertical=1)))
        if not rows:
            return [hint_text("No line changes for this selection.", key="gh-no-lines")]
        return [ft.Container(content=ft.Column(rows, spacing=0, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                             bgcolor=FILE_BG, border_radius=tokens.RADII["chip"],
                             clip_behavior=ft.ClipBehavior.ANTI_ALIAS, key="gh-lines")]

    # ---- actions --------------------------------------------------------------------------------------------

    async def _on_tracking_async(self, on: bool) -> Any:
        gh = _gh()
        self._set_cfg(gh.SETTING, bool(on))
        config = self._config()
        path = self.path if _is_file(self.path) else ""
        try:
            first = await self.ctx.io(gh.set_enabled, config, bool(on), path)
        except Exception:
            log.exception("turning the diff tracking %s failed", "on" if on else "off")
            first = None
        if on:
            self.ctx.say("Glossary diff tracking on: every change is kept in Backups/History"
                         + (f" (baseline: {os.path.basename(path)})" if first else ""))
        else:
            self.ctx.say("Glossary diff tracking off: the history already recorded is kept")
        await self.refresh()
        return first

    def _on_tracking(self, e: Any = None) -> Any:
        return self.ctx.spawn(self._on_tracking_async(bool(self.tracking.value)))

    def save_keep(self) -> Optional[int]:
        try:
            value = max(0, int(str(self.keep_field.value or "").strip()))
        except ValueError:
            self.ctx.say("Versions to keep must be a whole number (0 = unlimited)")
            return None
        self._set_cfg(_gh().MAX_SETTING, value)
        self.keep_field.value = str(value)
        self._push(self.keep_field)
        self.ctx.say("Saved")
        return value

    def diff_text(self) -> str:
        gh = _gh()
        return f"{self.what}\n\n{gh.changes_as_text(self.filtered())}\n\n{gh.lines_as_text(self.result.get('lines', []))}"

    def copy_diff(self) -> str:
        text = self.diff_text()
        copy = getattr(self.ctx, "copy_text", None)
        if callable(copy):
            copy(text)
        self.ctx.say("Glossary diff copied")
        return text

    async def open_folder(self) -> Optional[str]:
        """📂 History folder: in Files when it lies under one of its roots, the iOS Files app, else its path is copied."""
        if not self.path:
            return None
        folder = _gh().history_dir(self.path)
        if not os.path.isdir(folder):
            self.ctx.say("Nothing recorded yet")
            return None
        jobs = getattr(self.ctx, "jobs", None)
        roots_fn = getattr(jobs, "file_roots", None)
        try:
            roots = dict(roots_fn() or {}) if callable(roots_fn) else {}
        except Exception:
            roots = {}
        from glossarion_mobile.ui.screens.files import root_for

        root = root_for(folder, roots, ("output", "chats", "library", "inbox"))
        prefs = getattr(self.ctx, "prefs", None)
        if root is not None and prefs is not None:
            self.ctx.go("tools.files.folder", {"root": root, "fid": prefs.file_ref(folder)})
            return "files"
        files = getattr(self.ctx, "files", None)
        show = getattr(files, "show_in_files", None)
        if callable(show) and await show(folder):
            return "shown"
        copy = getattr(self.ctx, "copy_text", None)
        if callable(copy):
            copy(folder)
        self.ctx.say(f"History folder copied: {folder}")
        return "copied"

    async def restore(self) -> Optional[dict]:
        gh = _gh()
        if len(self.selected) != 1:
            return None
        row = next((r for r in self.rows if r["id"] == self.selected[0]), None)
        if row is None or gh.is_pass(row):  # a deduplication pass or a stop is not a saved file
            return None
        when = gh.format_time(row["time"])
        answer = await ask(self.ctx, "Restore this version?",
                           f"Replace {os.path.basename(self.path)} with the version from {when} ({row['label']})?\n\n"
                           "The glossary as it is now stays in the history.",
                           (("restore", "Restore", "filled"), ("cancel", "Cancel", "text")), key="gh-restore-ask")
        if answer != "restore":
            return None
        try:
            result = await self.ctx.io(gh.restore, self.path, row["id"], self._config())
        except Exception as exc:
            self.ctx.say(f"Restore failed: {exc}")
            return None
        self.ctx.say(f"Glossary restored to the version from {when}")
        await self._reload_open_editors()
        self.selected = []
        await self.refresh()
        return result

    async def _reload_open_editors(self) -> int:
        """A Glossary editor open on this file re-reads it (its own auto-reload check: a clean document is
        replaced, one with unsaved edits shows "changed on disk" instead of saving over the restored file)."""
        shell = getattr(self.ctx, "shell", None)
        count = 0
        for entry in list(getattr(shell, "stack", None) or ()):
            editor = getattr(getattr(entry, "screen", None), "editor", None)
            if editor is None or not _same(getattr(editor, "path", None), self.path):
                continue
            try:
                await editor.check_disk()
                count += 1
            except Exception:
                log.debug("re-reading the glossary in the editor failed", exc_info=True)
        return count

    async def clear(self) -> bool:
        gh = _gh()
        if not self.path:
            return False
        answer = await ask(self.ctx, "Clear history?",
                           f"Delete every recorded version of {os.path.basename(self.path)}?\n\n"
                           "The glossary itself and its backups are not touched. This cannot be undone.",
                           (("clear", "Clear history", "destructive"), ("cancel", "Cancel", "text")), key="gh-clear-ask")
        if answer != "clear":
            return False
        path, config = self.path, self._config()

        def run() -> None:
            gh.clear(path)
            gh.catch_up(path, config)

        await self.ctx.io(run)
        self.ctx.say("Glossary diff history cleared")
        self.selected = []
        await self.refresh()
        return True

    async def open_picker(self) -> Any:
        """Another glossary: the Glossaries list (``GlossaryService.list_glossaries``) in an ActionSheet, like the
        editor's file picker, plus "Choose a file…" (the FileBridge picker the Load Glossary rows use)."""
        from glossarion_mobile.ui.components.action_sheet import ActionItem, ActionSheet

        rows: list = []
        if self.glossaries is not None:
            try:
                rows = list(await self.ctx.io(self.glossaries.list_glossaries))
            except Exception:
                log.debug("listing the glossaries failed", exc_info=True)
        items = [ActionItem(str(r.name), lambda p=r.path: self.ctx.spawn(self.switch_to(p)),
                            icon="CHECK" if _same(r.path, self.path) else "DESCRIPTION", key=f"gh-pick-{i}")
                 for i, r in enumerate(rows[:200])]
        if getattr(self.ctx, "files", None) is not None:
            items.append(ActionItem("Choose a file…", lambda: self.ctx.spawn(self.pick_file()), icon="FOLDER_OPEN",
                                    key="gh-pick-file"))
        if not items:
            self.ctx.say("No glossaries found")
            return None
        sheet = ActionSheet(items, title="Glossary", tablet=bool(getattr(self.ctx, "tablet", False)))
        self.ctx.extras["gh_picker"] = sheet
        self.ctx.show(sheet)
        return sheet

    async def pick_file(self) -> Optional[str]:
        files = getattr(self.ctx, "files", None)
        if files is None:
            return None
        picked = await files.pick_files(target="inbox", allowed_extensions=["csv", "json", "txt", "md"],
                                        allow_multiple=False, dialog_title="Glossary")
        if not picked:
            return None
        path = str(picked[0].path)
        await self.switch_to(path)
        return path
