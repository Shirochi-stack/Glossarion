"""Settings sections shown together as tabs on one page (Settings › Reader & Library).

The home lists the merged sections as one row ("Reader & Library", the settings of all of them and how many are
changed: ``SettingsHome._merged_tile``); the page has one tab per section, each the shared ``SectionPage`` (the
same tiles, reset, discard and changed logic). Every section keeps its own id, so ``settings.section`` routes,
search hits and deep links (``…/library.reader#epub_reader_theme``) open the page on that section's tab with the
setting in view (``section_screen_for``).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.settings.section_page import SectionPage, section_actions
from glossarion_mobile.ui.settings.settings_home import changed_count

__all__ = ["MERGED_SECTIONS", "MergedSectionsScreen", "READER_LIBRARY_TABS", "READER_LIBRARY_TITLE", "merged_tabs"]

READER_LIBRARY_TITLE = "Reader & Library"
#: (tab label, section id), in tab order
READER_LIBRARY_TABS = (("Library", "library.library"), ("Reader", "library.reader"),
                       ("Progress Manager", "progress.manager"))
#: (title, tabs) of every merged page
MERGED_SECTIONS = ((READER_LIBRARY_TITLE, READER_LIBRARY_TABS),)


def merged_tabs(section_id: str) -> Optional[tuple]:
    """``(title, tabs)`` of the merged page ``section_id`` is a tab of, else None."""
    for title, tabs in MERGED_SECTIONS:
        if any(sid == section_id for _label, sid in tabs):
            return title, tabs
    return None


class _TabPage(SectionPage):
    """A tab's SectionPage: a search hit in another tab of the same page switches tabs instead of opening a new
    screen."""

    def __init__(self, match: Any, ctx: Any, *, section_id: str, owner: "MergedSectionsScreen") -> None:
        super().__init__(match, ctx, section_id=section_id)
        self.owner = owner

    def _open_hit(self, hit: Any) -> None:
        if hit.section_id != self.section_id and self.owner.has_section(hit.section_id):
            if self.search_sheet is not None and getattr(self.search_sheet, "open", False):
                self.ctx.pop_dialog(self.search_sheet)
            self.owner.select_section(hit.section_id, focus=hit.key)
            return
        super()._open_hit(hit)


class MergedSectionsScreen(Screen):
    def __init__(self, match: Any, ctx: Any, *, title: str = READER_LIBRARY_TITLE,
                 tabs: Sequence[tuple] = READER_LIBRARY_TABS) -> None:
        super().__init__(match)
        self.ctx = ctx
        self.title = title
        self.tab_specs = [(str(label), str(sid)) for label, sid in tabs]
        self.section_ids = [sid for _label, sid in self.tab_specs]
        section = str((getattr(match, "params", None) or {}).get("section") or "")
        self.index = self.section_ids.index(section) if section in self.section_ids else 0
        # "Discard changes since opening" on any tab goes back to the values when this page opened
        self.opened_snapshot = ctx.store.snapshot()
        self.pages: dict = {}  # section id -> _TabPage, built when its tab is first shown
        self.shown: set = set()  # section ids whose page had did_show
        self.visible_screen = False
        self.tab_bar: Optional[ft.TabBar] = None
        self.tabs: Optional[ft.Tabs] = None
        self.body_slot: Optional[ft.Container] = None
        self._unsubs: list = []

    # ---- tabs ------------------------------------------------------------------------------------------

    @property
    def section_id(self) -> str:
        return self.section_ids[self.index]

    @property
    def current(self) -> SectionPage:
        return self.page_for(self.section_id)

    def has_section(self, section_id: str) -> bool:
        return section_id in self.section_ids

    def page_for(self, section_id: str) -> SectionPage:
        page = self.pages.get(section_id)
        if page is None:
            # the route's own match (its #key focus) for the tab it names; the other tabs open at the top
            match = self.match if section_id == self.section_ids[self.index] and not self.pages else None
            page = _TabPage(match, self.ctx, section_id=section_id, owner=self)
            page.opened_snapshot = self.opened_snapshot
            self.pages[section_id] = page
        return page

    def build_body(self) -> ft.Control:
        self.tab_bar = ft.TabBar(tabs=[ft.Tab(label=self.tab_label(i)) for i in range(len(self.tab_specs))],
                                 scrollable=True,
                                 on_click=self._on_tab, key="merged-settings-tab-bar")
        self.body_slot = ft.Container(content=self.current.get_body(), expand=True, key="merged-settings-body")
        self.tabs = ft.Tabs(length=len(self.tab_specs), selected_index=self.index, expand=True,
                            content=ft.Column([self.tab_bar, self.body_slot], spacing=0, expand=True),
                            key="merged-settings-tabs")
        return self.tabs

    def tab_label(self, index: int) -> str:
        """A tab's label, with how many of its settings are changed ("Reader · 2")."""
        label, section_id = self.tab_specs[index]
        section = self.ctx.schema.section(section_id) if getattr(self.ctx.schema, "available", False) else None
        changed = changed_count(self.ctx, list(section.keys)) if section is not None else 0
        return f"{label} · {changed}" if changed else label

    def refresh_tab_labels(self) -> None:
        if self.tab_bar is None:
            return
        labels = [self.tab_label(i) for i in range(len(self.tab_specs))]
        if [t.label for t in self.tab_bar.tabs] == labels:
            return
        for tab, label in zip(self.tab_bar.tabs, labels):
            tab.label = label
        self.ctx.push(self.tab_bar)

    def _on_tab(self, e: Any) -> None:
        index = getattr(e, "data", None)
        if isinstance(index, str) and index.isdigit():
            index = int(index)
        if isinstance(index, int):
            self.select(index)

    def select(self, index: int) -> None:
        if not 0 <= index < len(self.section_ids) or index == self.index and self.section_id in self.pages:
            return
        self.index = index
        page = self.current
        if self.tabs is not None:
            self.tabs.selected_index = index
        if self.body_slot is not None:
            self.body_slot.content = page.get_body()
        if self.visible_screen:
            self._show(page)
        self.ctx.push(*(c for c in (self.tabs,) if c is not None))

    def select_section(self, section_id: str, *, focus: Optional[str] = None) -> None:
        if section_id not in self.section_ids:
            return
        self.select(self.section_ids.index(section_id))
        if focus:
            self.ctx.spawn(self.current.focus_key(focus))

    def _show(self, page: SectionPage) -> None:
        if page.section_id not in self.shown:
            self.shown.add(page.section_id)
            page.did_show()

    # ---- the app bar: search and ⋯ act on the tab shown -----------------------------------------------------

    def actions(self) -> list[ft.Control]:
        self.search_button, self.menu = section_actions(lambda: self.current, reset_label="Reset this tab to defaults",
                                                        key="merged-settings")
        return [self.search_button, self.menu]

    # ---- lifecycle ---------------------------------------------------------------------------------------

    def did_show(self) -> None:
        self.visible_screen = True
        if not self._unsubs:
            observe = getattr(self.ctx.store, "observe_all", None)
            if callable(observe):
                self._unsubs.append(observe(lambda key, value: self.ctx.on_ui(self.refresh_tab_labels)))
        self._show(self.current)

    def dispose(self) -> None:
        self.visible_screen = False
        for unsub in self._unsubs:
            unsub()
        self._unsubs = []
        for page in self.pages.values():
            page.dispose()
        self.shown = set()
