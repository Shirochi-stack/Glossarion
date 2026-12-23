"""Book page (``/library/book/<bid>``; UI_SPEC §3.5, §3.12).

Layout: the shell's app bar (title = book name, ⋯ menu), a sticky summary strip
(title · ``ProgressBar`` completed/total excluding skipped · "Mode: Text" · while a
job for this book runs "⏳ Translating · 12/48" with Stop) and ``Tabs``
**Overview · Chapters · Glossary · Images · + Update EPUB · Output** (``?tab=`` deep links; ``?filter=`` a
Chapters status group). "+ Update EPUB" (``update_tab``, the desktop Progress Manager's Update EPUB tab) is there
for EPUB books only.

Data (all on the io pool): book details from ``library_core.load_book_details``
(phase ``preview`` first, then ``full``), Chapters from ``progress_core``, Glossary
from ``glossary_progress_core`` (``ui/library/progress_model.py``).

Workspace: every workspace action (Compile, Edit metadata.json, Files, the Output tab, job matching)
uses ``LibraryService.workspace_for`` (``BookPageScreen.workspace``), like the desktop
``BookDetailsDialog`` resolving ``_resolve_book_output_folder`` at each use: a Completed book filed in
Library/Translated keeps its workspace actions, and the card's row (so its id) is never changed. A
book with no workspace at all lists its EPUB's own chapters (Chapters tab, At a glance "N chapters").
Completed and In progress cards both open this page; ⋯ › ↗ Share sends the file to another app.

Refresh: every 2 s while the page is on top and the app is in the foreground,
``progress_core.snapshot_signature`` (+ the glossary progress file's stat) is
compared on a worker thread; only a change reloads the rows (read-only), which
the tabs apply in place by row key. Pull-to-refresh / ⟳ Refresh is a full
reconcile (``read_only=False``).

Wide screens (>= 1200 dp, UI_SPEC §1.1) lay the page out master-detail: the Overview stays
in a left pane and the tab bar holds Chapters · Glossary · Output; ``set_tab("overview")``
is then a no-op. The tab objects build their controls once; a size-class change
(``apply_size_class``) only re-arranges them.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Mapping, Optional

import flet as ft

from glossarion_mobile.ui.responsive import is_wide

from glossarion_mobile.services.library import CoreMissing, Poller, book_identity
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components import surface
from glossarion_mobile.ui.components.action_sheet import ActionItem, ActionSheet
from glossarion_mobile.ui.components.empty_state import EmptyState
from glossarion_mobile.ui.components.master_detail import MASTER_WIDTH
from glossarion_mobile.ui.library import progress_model as pm
from glossarion_mobile.ui.library.common import LibraryContext, icon_button, mode_badge
from glossarion_mobile.ui.library.update_epub import TAB_TITLE as UPDATE_TAB_TITLE, update_epub_flow
from glossarion_mobile.ui.screens.base import Screen

__all__ = ["BOOK_TABS", "BookPageScreen", "GLOSSARY_RUN_KINDS", "TRANSLATION_RUN_KINDS", "job_for_book",
           "job_kind_of", "jobs_for_book", "run_wait_reason"]

log = logging.getLogger("glossarion.library.ui")

#: "images" (Interactive Images) is appended, so the earlier indices and ``?tab=`` links keep working
#: tabs are addressed by name (route ``tab=``, ``tab_index``), so the order is free: Images before Output (owner,
#: 2026-12-05), the steps in the order they run
#: "update" (+ Update EPUB, EPUB books only) follows Images: the 4th of the Progress Manager's tabs, as on the desktop
BOOK_TABS = ("overview", "chapters", "glossary", "images", "update", "output")
#: Tabs beside the Overview pane on wide screens (master-detail).
WIDE_TABS = BOOK_TABS[1:]
_TAB_LABELS = {"overview": "Overview", "chapters": "Chapters", "glossary": "Glossary", "output": "Output",
               "images": "Images", "update": UPDATE_TAB_TITLE}
#: the Halgakos beside "+ Update EPUB" (the desktop tab's halgakos.ico)
UPDATE_TAB_ICON = 18

#: Hotfix 1 issue 7: the translation runs and the glossary runs (job kinds) that Chapters › Run translation and
#: Run QA scan wait for - while one of them runs (any book: jobs run one at a time) or is queued for this book.
TRANSLATION_RUN_KINDS = frozenset({"translate", "single_chapter", "direct_text", "resolve_qa", "metadata",
                                   "translate_headers", "async_batch", "translate_image", "manga", "rpgmaker"})
GLOSSARY_RUN_KINDS = frozenset({"extract_glossary", "glossary_refine", "unified_glossary", "parallel_pair"})
RUN_WAIT_TRANSLATION = "Wait for the running translation to finish"
RUN_WAIT_GLOSSARY = "Wait for the running glossary run to finish"
RUN_WAIT_QUEUED_TRANSLATION = "This book's translation is already queued"
RUN_WAIT_QUEUED_GLOSSARY = "This book's glossary run is already queued"


def _norm(path: Any) -> str:
    try:
        return os.path.normcase(os.path.normpath(os.path.abspath(str(path))))
    except Exception:
        return str(path or "")


def job_kind_of(snap: Any) -> str:
    """A job snapshot's kind (``JobSnapshot.kind``, else its spec's)."""
    kind = getattr(snap, "kind", None) or getattr(getattr(snap, "spec", None), "kind", None)
    return str(getattr(kind, "value", kind) or "")


def jobs_for_book(view: Any, bid: str, book: Mapping[str, Any], *, include_queued: bool = True,
                  folder: Optional[str] = None) -> list:
    """Every running (and, with ``include_queued``, queued) job of this book, the running one first: origin
    ``bid``, or the same output folder (``folder``: the resolved workspace, else the row's) / raw input."""
    if view is None:
        return []
    folder = folder or book.get("output_folder")
    folder = _norm(folder) if folder else None
    raw = _norm(book.get("raw_source_path")) if book.get("raw_source_path") else None
    from glossarion_mobile.ui.screens.jobs import running_jobs

    # every instance's running job (a book of a multi-instance translation may run in instance 2)
    candidates = list(running_jobs(view)) + (list(getattr(view, "queue", ()) or ()) if include_queued else [])
    out = []
    for snap in candidates:
        spec = getattr(snap, "spec", None)
        origin = getattr(spec, "origin", {}) or {}
        dirs = [getattr(snap, "output_dir", None)] + list((getattr(snap, "output_dirs", {}) or {}).values())
        if (origin.get("bid") == bid or (folder and any(d and _norm(d) == folder for d in dirs))
                or (raw and any(_norm(p) == raw for p in getattr(spec, "inputs", ()) or ()))):
            out.append(snap)
    return out


def job_for_book(view: Any, bid: str, book: Mapping[str, Any], *, include_queued: bool = True,
                 folder: Optional[str] = None) -> Optional[Any]:
    """The running (or, with ``include_queued``, queued) job of this book: origin ``bid``, or the
    same output folder (``folder``: the resolved workspace, else the row's) / raw input."""
    matches = jobs_for_book(view, bid, book, include_queued=include_queued, folder=folder)
    return matches[0] if matches else None


def run_wait_reason(view: Any, bid: str, book: Mapping[str, Any], *, folder: Optional[str] = None) -> Optional[str]:
    """Why Chapters › Run translation / Run QA scan wait (None: they can start), hotfix 1 issue 7: a translation
    or glossary run is going (instance 1's job, which a new run would queue behind, also while it waits at its
    glossary gate) or one is queued for this book."""
    instance_job = getattr(view, "instance_job", None) if view is not None else None
    active = instance_job(1) if callable(instance_job) else (getattr(view, "active", None) if view is not None else None)
    if active is not None and not getattr(active, "is_terminal", False):
        kind = job_kind_of(active)
        if kind in GLOSSARY_RUN_KINDS:
            return RUN_WAIT_GLOSSARY
        if kind in TRANSLATION_RUN_KINDS:
            return RUN_WAIT_TRANSLATION
    for snap in jobs_for_book(view, bid, book, folder=folder):
        kind = job_kind_of(snap)
        if kind in GLOSSARY_RUN_KINDS:
            return RUN_WAIT_QUEUED_GLOSSARY
        if kind in TRANSLATION_RUN_KINDS:
            return RUN_WAIT_QUEUED_TRANSLATION
    return None


class BookPageScreen(Screen):
    content_width = "full"  # master-detail on desktop windows (Overview | tabs)
    def __init__(self, match: Any, ctx: LibraryContext) -> None:
        super().__init__(match)
        self.ctx = ctx
        self.service = ctx.service
        self.bid = str(match.params.get("bid") or "") if match is not None else ""
        self.book: dict = self.service.book_for_bid(self.bid) or {}
        self.title = str(self.book.get("name") or "Book")
        tab = match.get("tab") if match is not None else None
        self.initial_tab = tab if tab in BOOK_TABS else "overview"
        self.initial_filter = match.get("filter") if match is not None else None
        self.details: Optional[dict] = None
        self.details_phase = ""
        self.progress: Optional[pm.ProgressView] = None
        self.glossary: Optional[pm.GlossaryView] = None
        self.images: Optional[pm.ImagesView] = None  # Interactive Images (loaded when its tab opens)
        self.job: Any = None
        self.job_view: Any = None
        self._signature: Any = None
        self._gp_signature: Any = None
        self._ix_signature: Any = None
        self._loading_images = False
        self._images_lock = None  # asyncio.Lock, created on the loop
        self._unsubs: list = []
        self._loading_progress = False
        self._loading_glossary = False
        self._full_refreshing = False
        self._progress_lock = None  # asyncio.Lock, created on the loop
        self._glossary_lock = None  # asyncio.Lock, created on the loop (forced Glossary reloads wait on it)
        self.tabs_built: dict = {}
        self.wide = False  # master-detail: the Overview in its own pane (``_arrange``)
        self.tab_names: tuple = BOOK_TABS
        self.layout_builds = 0
        self.review_sheet: Any = None  # U9: the open glossary-review sheet (Library review gate)
        self._review_question: Optional[str] = None
        self.menu: Any = None
        self._menu_workspace: Optional[str] = None  # the workspace the ⋯ menu was built for
        self.poller = Poller(self._tick, interval=2.0, visible=lambda: self.ctx.is_top(self),
                             foreground=self.ctx.foreground, spawn=self.ctx.spawn, name="book")
        from glossarion_mobile.ui.library.chapters_tab import ChaptersTab, take_range_request
        from glossarion_mobile.ui.library.glossary_tab import GlossaryTab
        from glossarion_mobile.ui.library.images_tab import ImagesTab
        from glossarion_mobile.ui.library.output_tab import OutputTab
        from glossarion_mobile.ui.library.overview_tab import OverviewTab
        from glossarion_mobile.ui.library.update_tab import UpdateEpubTab

        self.overview = OverviewTab(self)
        from glossarion_mobile.services.workspace_sync import is_video_folder

        if is_video_folder(pm.book_workspace(self.service, self.book)):
            from glossarion_mobile.ui.library.video_tab import VideoTab as ChaptersTab  # a video's stages
        self.chapters = ChaptersTab(self, initial_filter=self.initial_filter,
                                    initial_range=take_range_request(self.bid))  # U9 /retranslate <range>
        self.glossary_tab = GlossaryTab(self)
        self.output = OutputTab(self)
        self.images_tab = ImagesTab(self)
        self.update_tab = UpdateEpubTab(self)

    # ---- app bar ---------------------------------------------------------------------------------

    def actions(self) -> list:
        self.menu = ft.PopupMenuButton(icon=ft.Icons.MORE_VERT, tooltip="Book actions", key="book-menu",
                                       items=self._menu_items())
        return [self.menu]

    @property
    def workspace(self) -> str:
        """The book's output workspace (``LibraryService.workspace_for``: an organized book's resolved
        folder, never created); "" when it has none."""
        return pm.book_workspace(self.service, self.book)

    def _menu_items(self) -> list:
        def item(label: str, handler: Any, icon: Any = None, disabled: bool = False) -> ft.PopupMenuItem:
            return ft.PopupMenuItem(content=label, icon=icon, on_click=lambda e: handler(), disabled=disabled)

        workspace = self.workspace
        self._menu_workspace = workspace
        has_workspace = bool(workspace)
        return [
            item("Translate…", lambda: self.ctx.spawn(self.open_translate()), ft.Icons.TRANSLATE),
            item("Compile EPUB", lambda: self.ctx.spawn(self.compile("compile_epub")), ft.Icons.MENU_BOOK,
                 not has_workspace),
            item("Compile PDF", lambda: self.ctx.spawn(self.compile("compile_pdf")), ft.Icons.PICTURE_AS_PDF,
                 not has_workspace),
            item("Translate Metadata", lambda: self.ctx.spawn(self.translate_metadata()), ft.Icons.LABEL,
                 self.metadata_reason() is not None),
            item("QA scan", lambda: self.ctx.go("tools.qa", None, {"out": self.bid}), ft.Icons.FACT_CHECK),
            item("Check glossary names in existing output…", lambda: self.ctx.spawn(self.open_glossary_name_check()),
                 ft.Icons.FIND_IN_PAGE, not has_workspace),
            item("Edit metadata.json", lambda: self.ctx.go("library.book.metadata", {"bid": self.bid}),
                 ft.Icons.DATA_OBJECT, not has_workspace),
            item("Files", self.open_files, ft.Icons.FOLDER_OPEN, not has_workspace),
            # the Library card ⋯ › ↗ Share (a card tap opens this page, it no longer shares)
            item("↗ Share", lambda: self.ctx.spawn(self.share()), ft.Icons.IOS_SHARE),
            item("🖥 Migrate Job to PC", lambda: self.ctx.spawn(self.output.migrate_job()),
                 ft.Icons.DESKTOP_WINDOWS, not has_workspace),
            # U9 (UI_SPEC §3.12): reload every tab from disk (the Chapters ⋯ and the Glossary tab have it too)
            item("⟳ Refresh", lambda: self.ctx.spawn(self.full_refresh()), ft.Icons.REFRESH),
            item("Clear saved raw link", lambda: self.ctx.spawn(self.clear_raw_link()), ft.Icons.LINK_OFF),
            item("Add to Series", self.add_to_series, ft.Icons.COLLECTIONS_BOOKMARK, self._series() is None),
            item("Delete", lambda: self.ctx.spawn(self.delete()), ft.Icons.DELETE_OUTLINE),
        ]

    # ---- U9 Series --------------------------------------------------------------------------------

    @staticmethod
    def _series() -> Any:
        """The SeriesFeature (UI_SPEC §2.15), when installed."""
        try:
            from glossarion_mobile.ui.chat.series_feature import current

            return current()
        except Exception:
            return None

    def add_to_series(self) -> Any:
        """⋯ › Add to Series: link this book to a series (or a new one)."""
        feature = self._series()
        if feature is None:
            self.ctx.say("Series are not available in this session")
            return None
        return feature.add_books_sheet([self.bid], self.title)

    # ---- body ---------------------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        if not self.book:
            return EmptyState(icon="LOCAL_LIBRARY", title="Book not found",
                              body="This book is no longer in the Library.", key="book-missing")
        self.strip_title = ft.Text(self.title, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, expand=True,
                                   theme_style=ft.TextThemeStyle.TITLE_SMALL, key="strip-title")
        self.strip_bar = ft.ProgressBar(value=None, visible=False, bar_height=4, key="strip-bar")
        self.strip_mode = mode_badge(pm.mode_label("text"), key="strip-mode")
        self.strip_job_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_MEDIUM, key="strip-job")
        self.strip_stop = icon_button("STOP_CIRCLE", "Stop", self._stop_job, key="strip-stop")
        # U9: the review gate's question can be reopened from the strip after the sheet was dismissed
        self.strip_review = ft.TextButton(content="Review glossary", icon=ft.Icons.RATE_REVIEW, visible=False,
                                          on_click=lambda e: self.reopen_review(), key="strip-review")
        self.strip_job = ft.Row([ft.Icon(ft.Icons.HOURGLASS_TOP, size=16), self.strip_job_text, self.strip_stop,
                                 self.strip_review], visible=False, spacing=4, tight=True, wrap=True,
                                key="strip-job-row")
        self.strip = ft.Container(
            content=ft.Column([
                ft.Row([self.strip_title, self.strip_mode], spacing=8,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                self.strip_bar,
                self.strip_job,
            ], spacing=2, tight=True),
            bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            padding=ft.Padding.symmetric(horizontal=12, vertical=6),
            key="book-strip",
        )
        self.overview.columns = self._overview_columns(surface.size_class(self.ctx.page))
        self.tab_bodies = {"overview": self.overview.build(), "chapters": self.chapters.build(),
                           "glossary": self.glossary_tab.build(), "output": self.output.build(),
                           "images": self.images_tab.build()}
        if self.update_tab.offered:
            self.tab_bodies["update"] = self.update_tab.build()
        self.layout_slot = ft.Container(expand=True, key="book-layout")
        self._arrange(surface.is_wide(self.ctx.page), self.initial_tab)
        return ft.Column([self.strip, self.layout_slot], spacing=0, expand=True)

    def _arrange(self, wide: bool, tab: str) -> None:
        """Tabs over the whole width (phone, tablet) or the Overview pane + the other tabs (wide)."""
        self.wide = bool(wide)
        self.layout_builds += 1
        self.tab_names = tuple(name for name in (WIDE_TABS if self.wide else BOOK_TABS) if name in self.tab_bodies)
        if tab not in self.tab_names:
            tab = self.tab_names[0]
        # The first build keeps the U5 keys; a re-arrangement gets fresh ones (Flet freezes a subtree
        # re-rendered under the key of the one it replaces).
        suffix = "" if self.layout_builds == 1 else f"-{self.layout_builds}"
        self.tab_index = {name: i for i, name in enumerate(self.tab_names)}
        self.tabs = ft.Tabs(
            length=len(self.tab_names),
            selected_index=self.tab_index[tab],
            on_change=self._on_tab,
            expand=True,
            content=ft.Column([
                ft.TabBar(tabs=[self._tab(name) for name in self.tab_names],
                          scrollable=self.ctx.text_scale >= tokens.COMPACT_TEXT_SCALE, key=f"book-tabbar{suffix}"),
                ft.TabBarView(controls=[self.tab_bodies[name] for name in self.tab_names], expand=True,
                              key=f"book-tabview{suffix}"),
            ], expand=True, spacing=0),
            key=f"book-tabs{suffix}",
        )
        if self.wide:
            overview = ft.Container(content=self.tab_bodies["overview"], width=MASTER_WIDTH + 40,
                                    bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, key=f"book-overview-pane{suffix}")
            self.layout_slot.content = ft.Row([overview, self.tabs], spacing=0, expand=True,
                                              vertical_alignment=ft.CrossAxisAlignment.STRETCH)
        else:
            self.layout_slot.content = self.tabs

    @staticmethod
    def _tab(name: str) -> ft.Tab:
        if name == "update":
            from glossarion_mobile.ui.components.empty_state import HALGAKOS_AVATAR

            # the Halgakos beside the title (an ``icon`` would stack above it and make the bar taller)
            return ft.Tab(key="book-tab-update", label=ft.Row([
                ft.Image(src=HALGAKOS_AVATAR, width=UPDATE_TAB_ICON, height=UPDATE_TAB_ICON, semantics_label="Halgakos",
                         gapless_playback=True),
                ft.Text(_TAB_LABELS[name]),
            ], spacing=6, tight=True, vertical_alignment=ft.CrossAxisAlignment.CENTER))
        return ft.Tab(label=_TAB_LABELS[name])

    def _overview_columns(self, size_class: Any) -> bool:
        from glossarion_mobile.ui.library.overview_tab import two_columns

        page = self.ctx.page
        return two_columns(size_class, getattr(page, "width", None), getattr(page, "height", None))

    def apply_size_class(self, size_class: Any) -> None:
        """Master-detail at >= 1200 dp; the tab on screen stays selected (the Overview tab when
        leaving the wide layout from it). The Overview uses two columns on a large phone in landscape."""
        if getattr(self, "layout_slot", None) is not None:
            self.overview.apply_layout(size_class)
            self.update_tab.apply_layout(size_class)
        wide = is_wide(size_class)
        if getattr(self, "layout_slot", None) is None or wide == self.wide:
            return
        self._arrange(wide, self.current_tab)
        self.ctx.push(self.layout_slot)

    @property
    def current_tab(self) -> str:
        tabs = getattr(self, "tabs", None)
        names = self.tab_names
        index = getattr(tabs, "selected_index", 0) if tabs is not None else 0
        return names[index] if 0 <= index < len(names) else names[0]

    def set_tab(self, name: str, *, status_filter: Optional[str] = None) -> None:
        if name not in BOOK_TABS or getattr(self, "tabs", None) is None:
            return
        if name not in self.tab_index:  # the Overview has its own pane on wide screens
            return
        self.tabs.selected_index = self.tab_index[name]
        if name == "chapters" and status_filter is not None:
            self.chapters.set_filter(status_filter)
        elif name == "glossary" and status_filter is not None:
            self.glossary_tab.set_filter(status_filter)
        self.ctx.push(self.tabs)
        self._on_tab()

    def _on_tab(self, e: Any = None) -> None:
        tab = self.current_tab
        if tab == "glossary" and self.glossary is None:
            self.ctx.spawn(self.reload_glossary())
        if tab == "output":
            self.ctx.spawn(self.output.reload())
        if tab == "images" and self.images is None:
            self.ctx.spawn(self.reload_images())
        if tab == "update":
            self.update_tab.enter()

    # ---- lifecycle ---------------------------------------------------------------------------------------

    def did_show(self) -> None:
        if not self.book:
            return
        if not self._unsubs:
            self._unsubs.append(self.service.subscribe(self._on_library))
            observe = getattr(getattr(self.service, "config", None), "observe", None)
            if callable(observe):
                self._unsubs.append(observe("output_mode", self._on_output_mode_changed))
                for key in pm.GLOSSARY_SPECIAL_FILE_KEYS:
                    self._unsubs.append(observe(key, self._on_special_files_changed))
            jobs = self.ctx.jobs
            subscribe = getattr(jobs, "subscribe", None) if jobs is not None else None
            if callable(subscribe):
                try:
                    self._unsubs.append(subscribe(self._on_jobs))
                    view = jobs.view() if hasattr(jobs, "view") else None
                    if view is not None:
                        self._on_jobs(view)
                except Exception:
                    log.debug("subscribing to jobs failed", exc_info=True)
        self.poller.start()
        self.ctx.spawn(self.load())
        if self.review_sheet is None:
            self._maybe_review(self.job)  # a review left open for ✏️ Edit, or asked while away

    def handle_back(self) -> bool:
        """Android back leaves the Chapters / Glossary selection mode first (UI_SPEC §1.6 rule 2)."""
        for tab in (self.chapters, self.glossary_tab, getattr(self, "images_tab", None)):
            if getattr(tab, "selecting", False):
                tab.exit_selection()
                return True
        return False

    def dispose(self) -> None:
        self.poller.stop()
        for unsub in self._unsubs:
            try:
                unsub()
            except Exception:
                pass
        self._unsubs = []
        self.chapters.dispose()
        if getattr(self, "update_tab", None) is not None:
            self.update_tab.dispose()

    async def load(self) -> None:
        await self.reload_details("preview")
        await self.reload_progress()
        await self.reload_details("full")
        self._sync_workspace()
        if self.initial_tab == "glossary":
            await self.reload_glossary()
        if self.initial_tab == "output":
            await self.output.reload()
        if self.initial_tab == "images":
            await self.reload_images()
        if self.initial_tab == "update" and "update" in self.tab_index:
            await self.update_tab.load()

    async def _tick(self) -> None:
        """2 s poll: a changed workspace signature refreshes the rows (read-only); the details (EPUB
        parse) reload only when the refreshed view really changed."""
        signature = await self.ctx.io(pm.progress_signature, self.service, self.book, self.progress)
        if signature != self._signature:
            first = self._signature is None
            self._signature = signature
            before = self.progress.signature if self.progress is not None else None
            view = await self.reload_progress()
            if not first and view is not None and view.signature != before:
                await self.reload_details("full")
        if self.glossary is not None:
            gp_signature = await self.ctx.io(pm.glossary_signature, self.glossary, self.service, self.book,
                                             self.progress)
            if gp_signature != self._gp_signature:
                await self.reload_glossary()
        if getattr(self, "images", None) is not None:
            ix_signature = await self.ctx.io(pm.images_signature, self.service, self.book)
            if ix_signature != self._ix_signature:
                await self.reload_images()

    def _on_output_mode_changed(self, _key: str, _value: Any) -> None:
        def refresh():
            if self._unsubs:
                self.ctx.spawn(self.reload_progress(wait=True))

        dispatcher = self.ctx.dispatcher
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            dispatcher.post(refresh)
        else:
            refresh()

    def _on_special_files_changed(self, _key: str, _value: Any) -> None:
        """Settings › Translate special files, the keyword / exact lists or the in-between rule changed: the
        Glossary list re-reads them (``pm.load_glossary_view``), so it shows what the next extraction sends."""
        def refresh():
            if self._unsubs and self.glossary is not None:
                self.ctx.spawn(self.reload_glossary(force=True))

        dispatcher = self.ctx.dispatcher
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            dispatcher.post(refresh)
        else:
            refresh()

    async def full_refresh(self) -> None:
        """⟳ Refresh / pull-to-refresh: full reconcile (``read_only=False``) + a Library rescan.

        One at a time: a pull fires several overscroll notifications, and each refresh queues a
        read-write reconcile, an EPUB parse and a glossary reload; the extra ones are dropped."""
        if self._full_refreshing:
            return
        self._full_refreshing = True
        try:
            await self.reload_progress(full=True)
            await self.reload_details("full")
            if self.glossary is not None:
                await self.reload_glossary()
            if getattr(self, "images", None) is not None:
                await self.reload_images(force=True)
            if getattr(self, "update_tab", None) is not None:
                self.update_tab.refresh()
            await self.service.refresh(reason="book page")
        finally:
            self._full_refreshing = False

    # ---- loaders ------------------------------------------------------------------------------------

    async def reload_details(self, phase: str = "full") -> Optional[dict]:
        try:
            details = await self.ctx.io(self.service.load_details_blocking, self.book, phase)
        except CoreMissing as exc:
            details = {"error": str(exc)}
        except Exception as exc:
            log.info("book details failed: %s", exc)
            details = {"error": f"{exc.__class__.__name__}: {exc}"}
        if self.details is None or not details.get("error") or phase == "preview":
            self.details = details
            self.details_phase = phase
        if details.get("chapters_info") is not None:
            self.chapters.set_titles(details.get("chapters_info"))
        self.overview.render()
        return self.details

    async def reload_progress(self, *, full: bool = False, force: bool = False,
                              wait: bool = False) -> Optional[pm.ProgressView]:
        """Open the book's Progress Manager view, or refresh it (``full`` = read-write reconcile).

        Loads are serialised (one ``BookProgress`` is refreshed in place by the shared code): a
        poll tick that finds a load running is skipped; a forced reload waits for it.
        """
        if self._loading_progress and not (full or force or wait):
            return self.progress
        if self._progress_lock is None:
            self._progress_lock = asyncio.Lock()
        async with self._progress_lock:
            self._loading_progress = True
            try:
                show_special = bool(self.chapters.show_special)
                show_model = bool(self.chapters.show_model)
                previous = self.progress if self.progress is not None and self.progress.state is not None else None
                view = await self.ctx.io(lambda: pm.load_progress_view(
                    self.service, self.book, show_special=show_special, show_model_info=show_model,
                    full=full or force, previous=previous))
            finally:
                self._loading_progress = False
        self.progress = view
        self._render_strip()
        self.chapters.apply(view)
        self.overview.render()
        return view

    async def reload_glossary(self, *, force: bool = False) -> Optional[pm.GlossaryView]:
        """Reload the Glossary Progress view. A poll tick that finds a load running is skipped; ``force`` (after a
        Glossary tab action wrote the file) waits for it and reads again, so the action's rows always show."""
        if self._loading_glossary and not force:
            return self.glossary
        if getattr(self, "_glossary_lock", None) is None:
            self._glossary_lock = asyncio.Lock()
        async with self._glossary_lock:
            self._loading_glossary = True
            try:
                previous = self.glossary if self.glossary is not None and self.glossary.state is not None else None
                progress = self.progress
                view = await self.ctx.io(lambda: pm.load_glossary_view(self.service, self.book, previous=previous,
                                                                       progress=progress))
            finally:
                self._loading_glossary = False
        self.glossary = view
        self._gp_signature = view.signature
        self.glossary_tab.apply(view)
        self.overview.render()
        return view

    async def reload_images(self, *, force: bool = False) -> Optional[pm.ImagesView]:
        """Reload the Interactive Images view (the Glossary tab's rule: a poll tick that finds a load running
        is skipped; ``force`` waits for it and reads again)."""
        if self._loading_images and not force:
            return self.images
        if self._images_lock is None:
            self._images_lock = asyncio.Lock()
        async with self._images_lock:
            self._loading_images = True
            try:
                previous = self.images
                view = await self.ctx.io(lambda: pm.load_images_view(self.service, self.book, previous=previous))
            finally:
                self._loading_images = False
        self.images = view
        self._ix_signature = view.signature
        self.images_tab.apply(view)
        return view

    def details_model(self) -> Any:
        """``library_core.BookDetailsModel`` over the loaded details (cached per payload)."""
        key = (id(self.details), bool(self.chapters.show_special), id(self.book))
        if getattr(self, "_details_model_key", None) != key:
            self._details_model_key = key
            self._details_model = (self.service.details_model(self.book, self.details or {},
                                                              show_special_files=bool(self.chapters.show_special))
                                   if self.details is not None and not self.details.get("error") else None)
        return self._details_model

    # ---- summary strip ------------------------------------------------------------------------------

    def _render_strip(self) -> None:
        if getattr(self, "strip", None) is None:
            return
        view = self.progress
        if view is not None and view.total:
            self.strip_bar.value = max(0.0, min(1.0, view.completed / float(view.total)))
            self.strip_bar.visible = True
        else:
            self.strip_bar.visible = False
        self.strip_mode.content.value = pm.mode_label(view.mode if view is not None else "text")
        job = self.job
        if job is not None:
            from glossarion_mobile.services.jobs import position_line

            line = position_line(job)  # "Translating • [17/182] Ch. 13 (1/2)"
            if getattr(job, "state", None) is not None and str(getattr(job.state, "value", "")) == "QUEUED":
                line += " · queued"
            from glossarion_mobile.ui.chat.cards import glossary_question

            waiting = glossary_question(job) is not None
            if waiting:
                line += " · glossary ready: review needed"
            self.strip_review.visible = waiting
            self.strip_job_text.value = f"⏳ {line}"
            self.strip_job.visible = True
        else:
            self.strip_job.visible = False
        self.ctx.push(self.strip)

    def _on_jobs(self, view: Any) -> None:
        self.job_view = view
        job = job_for_book(view, self.bid, self.book, folder=self.workspace)
        finished = self.job is not None and job is None
        self.job = job
        self._render_strip()
        self.chapters.sync_run_buttons(view)  # issue 7: Run translation / Run QA scan follow every job event
        self.glossary_tab.sync_extract_button(view)
        images_tab = getattr(self, "images_tab", None)
        if images_tab is not None:
            images_tab.sync_build_button(view)
        self._maybe_review(job)
        if finished:
            self.ctx.spawn(self.reload_progress())
            if self.glossary is not None:  # a glossary extraction may have written its progress
                self.ctx.spawn(self.reload_glossary())
            if getattr(self, "images", None) is not None:  # an Interactive Images run, or a retranslation (stale rows)
                self.ctx.spawn(self.reload_images())

    # ---- U9: the Library glossary review gate (UI_SPEC §3.10, Appendix C) -------------------------------

    def _maybe_review(self, job: Any) -> Optional[str]:
        """The book's job waits for a glossary review: the approval sheet over the Book page, once per
        question (the jobs.action notification and Jobs › job answer the same question)."""
        from glossarion_mobile.ui.chat.cards import glossary_question

        question = glossary_question(job)
        if question is None:
            self._review_question = None
            sheet, self.review_sheet = self.review_sheet, None
            if sheet is not None and sheet.answered is None:
                sheet.close()  # answered elsewhere (Jobs, notification) or the job stopped
            return None
        question_id = str(question.get("id") or "")
        if question_id == self._review_question:
            return None
        self._review_question = question_id
        self.ctx.spawn(self.open_glossary_review(job, question))
        return question_id

    def reopen_review(self) -> Optional[str]:
        """Strip › Review glossary: the pending question's sheet again."""
        sheet, self.review_sheet = self.review_sheet, None
        if sheet is not None and sheet.answered is None:
            sheet.close()
        self._review_question = None
        return self._maybe_review(self.job)

    async def open_glossary_review(self, job: Any, question: Mapping[str, Any]) -> Any:
        from glossarion_mobile.ui.chat.cards import GlossaryReviewSheet, glossary_preview

        path = str((question.get("data") or {}).get("path") or "")
        info = await self.ctx.io(glossary_preview, path)
        jobs = self.ctx.jobs
        question_id = str(question.get("id") or "")

        def answer(accepted: bool) -> None:
            self.review_sheet = None
            if jobs is not None:  # a refusal stops the run: the strip shows it end (no pop-up, owner 2026-11-18)
                jobs.answer(question_id, bool(accepted))

        def edit(file_path: str) -> None:
            # ✏️ Edit: the Glossary editor on the generated file; the job keeps waiting and the sheet
            # opens again when this page shows
            sheet, self.review_sheet = self.review_sheet, None
            if sheet is not None:
                sheet.close()
            self._review_question = None
            hooks = getattr(self.service, "glossary_hooks", None)
            if hooks is not None and hasattr(hooks, "open_editor_for_path"):
                hooks.open_editor_for_path(file_path)
            else:
                from glossarion_mobile.ui.tools import text_editor

                text_editor.open_text_editor(self.ctx, file_path)

        sheet = GlossaryReviewSheet(path=path, info=info, on_answer=answer, on_edit=edit,
                                    title=f"{getattr(job, 'title', '') or self.title} · glossary ready")
        self.review_sheet = sheet
        if self.ctx.page is not None and self.ctx.is_top(self):
            sheet.show(self.ctx.page)
        else:
            self._review_question = None  # shown when this page is on top again
        return sheet

    def _stop_job(self, e: Any = None) -> None:
        jobs = self.ctx.jobs
        job = self.job
        if jobs is None or job is None:
            return
        try:
            jobs.request_stop(job.id)
        except TypeError:
            jobs.request_stop()

    def _on_library(self, snap: Any) -> None:
        """Keep the book row current (state, counts, compiled output) from the Library scans; the scan
        also resolves an organized book's workspace (``_sync_workspace``)."""
        identity = _norm(book_identity(self.book))
        for row in snap.all_books():
            if _norm(book_identity(row)) == identity:
                if row != self.book:
                    self.book = dict(row)
                    self.overview.render()
                    self.output.mark_stale()
                self._sync_workspace()
                return

    def _sync_workspace(self) -> str:
        """The workspace can resolve after the page was built (a Library scan fills
        ``LibraryService.workspace_for``): rebuild the ⋯ menu so Compile EPUB / PDF, Edit metadata.json
        and Files follow it, and open the Chapters once a workspace appears where none was loaded."""
        workspace = self.workspace
        if workspace == self._menu_workspace:
            return workspace
        if self.menu is not None:
            self.menu.items = self._menu_items()
            self.ctx.push(self.menu)
        else:
            self._menu_workspace = workspace
        self.overview.render()
        self.output.mark_stale()
        view = self.progress
        if workspace and view is not None and view.no_workspace:
            self.ctx.spawn(self.reload_progress(force=True))
        return workspace

    # ---- actions shared by the tabs ---------------------------------------------------------------------

    async def open_translate(self) -> Any:
        game = getattr(self.service, "game_folder", None)
        if callable(game) and game(self.book):
            return await self.translate_game()
        from glossarion_mobile.ui.library.translate_sheet import open_translate_sheet

        return await open_translate_sheet(self.ctx, [await self.ctx.io(pm.run_row, self.service, self.book)])

    async def translate_game(self) -> Optional[str]:
        """An RPG Maker game's page: the ``rpgmaker`` job continues with what is missing, failed or reset."""
        if self.service.jobs is None or not self.service.has_job_kind("rpgmaker"):
            self.ctx.say("RPG Maker jobs are not available in this build")
            return None
        job_id = await self.service.submit(self.service.translate_game_spec(self.book))
        if job_id:
            self.ctx.haptic("medium_impact")
        return job_id

    async def compile(self, kind: str) -> Optional[str]:
        service = self.service
        if service.jobs is None or not service.has_job_kind(kind):
            self.ctx.say("The job service is not running")
            return None
        try:
            job_id = await service.submit(service.compile_spec(self.book, kind, folder=self.workspace or None))
        except Exception as exc:
            self.ctx.say(f"Could not start: {exc}")
            return None
        self.ctx.haptic("medium_impact")
        return job_id

    def compile_menu(self) -> ActionSheet:
        sheet = ActionSheet([
            ActionItem("\U0001f4d8 Compile EPUB", lambda: self.ctx.spawn(self.compile("compile_epub")),
                       icon="MENU_BOOK"),
            ActionItem("\U0001f4c4 Compile PDF", lambda: self.ctx.spawn(self.compile("compile_pdf")),
                       icon="PICTURE_AS_PDF"),
        ], title="Compile", tablet=self.ctx.tablet)
        self.ctx.show(sheet)
        return sheet

    async def translate_metadata(self) -> Optional[str]:
        """Book ⋯ / Overview: ``LibraryContext.translate_metadata`` ("Metadata Already Exists" first)."""
        return await self.ctx.translate_metadata([self.book])

    def metadata_reason(self) -> Optional[str]:
        """Why Translate Metadata cannot run for this book (the desktop offers it only when a raw EPUB
        resolves), else None."""
        raw = str(self.book.get("raw_source_path") or "")
        if not (raw and not self.book.get("missing_raw_file") and raw.lower().endswith(".epub")):
            return "Needs a raw EPUB"
        if not self.service.has_job_kind("metadata"):
            return "Metadata translation is not available in this session"
        return None

    async def source_updated(self, _result: Any = None) -> None:
        """After Update EPUB: this page's views are rebuilt from the new file (a fresh Progress Manager view, not a
        refresh of the old one's spine) and the Library rescans."""
        self.progress = None
        await self.full_refresh()

    async def update_epub(self) -> Any:
        """Update EPUB in one go (``update_epub_flow``: picker, summary, apply), then ``source_updated``. The
        "+ Update EPUB" tab is the page's entry point; this is the same flow without the panels."""
        return await update_epub_flow(self.ctx, self.book, output_dir=self.workspace or None,
                                      on_updated=self.source_updated)

    async def share(self) -> bool:
        """⋯ › ↗ Share: the book's file to another app (``LibraryContext.share_books``, as the card ⋯)."""
        return bool(await self.ctx.share_books([self.book]))

    async def open_glossary_name_check(self) -> Optional[str]:
        from glossarion_mobile.ui.tools.qa_glossary_names import start_name_check

        folder = self.workspace
        return await start_name_check(self.ctx, [folder], title=self.book.get("name") or "",
                                      bid=self.bid) if folder else None

    def open_files(self) -> None:
        folder = self.workspace
        prefs = self.ctx.prefs
        if not folder or prefs is None:
            self.ctx.go("tools.files", {"root": "output"})
            return
        self.ctx.go("tools.files.folder", {"root": "output", "fid": prefs.file_ref(folder)})

    def open_reader(self, *, chapter: Optional[int] = None, chapter_filename: Optional[str] = None,
                    mode: Optional[str] = None, raw_only: bool = False, resume: bool = False) -> Optional[str]:
        """The Reader on this book (at a chapter: spine position + file name; ``resume``: at the
        saved reading position)."""
        return self.ctx.open_reader(self.book, bid=self.bid, chapter=chapter, chapter_filename=chapter_filename,
                                    mode=mode, raw_only=raw_only, resume=resume)

    async def clear_raw_link(self) -> Any:
        from glossarion_mobile.ui.library.organize import clear_raw_link_flow

        return await clear_raw_link_flow(self.ctx, [self.book])

    async def delete(self) -> Any:
        """Delete this book with the Library's two-level confirmation, then return to the Library."""
        from glossarion_mobile.ui.library.delete_confirm import DeleteFlow

        self.delete_flow = DeleteFlow(self.ctx, on_done=lambda report: self.ctx.go("library"))
        return await self.delete_flow.start([self.book])
