"""SectionPage (``/settings/s/<section>[#<key>]``, UI_SPEC §4.15, §5.7).

Built from ``settings_schema.sections()``/``spec()``: one schema-bound tile per
key, in schema order, inside ``ListView(build_controls_on_demand=False)`` so
every rendered tile is a valid ``scroll_to(scroll_key=)`` target. Sections
larger than ``WINDOW_SIZE`` tiles render a sliding window ("Show earlier /
Show more"); a jump (search result, ``#key`` deep link) first re-centres the
window on the target, then scrolls to it and highlights it for 1.5 s - the
procedure Flet 1.0.3 requires because ``scroll_to`` only reaches built items.

App bar: search (sheet with the shared ``SettingsSearch``) and ⋯ Save now ·
Discard changes since opening · Reset this section to defaults. A banner
says "Changes apply to the next run" while a job runs. Edits auto-save
through ``MobileConfigStore`` (600 ms debounce).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.state.setting_writes import (RELATIONS_FRESH_DEFAULT_KEYS, relations_follows_model,
                                                    reset_relations_toggle)
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.section_card import SectionCard, section_heading
from glossarion_mobile.ui.responsive import current_density
from glossarion_mobile.ui.components.dialogs import ConfirmDialog
from glossarion_mobile.ui.components.empty_state import EmptyState
from glossarion_mobile.ui.router import RouteMatch
from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.settings.banners import JobBanner
from glossarion_mobile.ui.settings.manga_layout import MANGA_SECTION, manga_settings_layout
from glossarion_mobile.ui.settings.model import (ANTI_DUPLICATE_BIAS_SECTION, ANTI_DUPLICATE_MASTER,
                                                 ANTI_DUPLICATE_SECTION, HIDDEN_WHEN_OFF, WINDOW_SIZE, grouped_specs,
                                                 lead_keys_first, window_bounds)
from glossarion_mobile.ui.settings.schema_access import SearchHit
from glossarion_mobile.ui.settings.search import SettingsSearch, search_sheet
from glossarion_mobile.ui.settings.tiles import (MOBILE_READONLY_REASONS, EffectiveConfig, SettingTile, listed_setting,
                                                 make_tile)
from glossarion_mobile.ui.theme import HIT_TARGET, toggle

__all__ = ["HIGHLIGHT_SECONDS", "SECTION_POOL_KEYS", "STATIC_LINKS", "STATIC_ROWS", "SectionPage",
           "pool_toggle_key", "static_row"]

log = logging.getLogger("glossarion.settings")

HIGHLIGHT_SECONDS = 1.5

#: Desktop controls without a config key that mobile cannot offer: section id -> ((title, reason,
#: detail), ...). Not shown (owner 2026-10-13: informational rows only bloated the pages); kept as the
#: record of what is missing on purpose.
STATIC_ROWS: dict = {
    "other.processing.extraction": (
        ("Async chapter extraction (subprocess)", "No subprocesses on mobile",
         "The desktop can extract chapters in a helper process (USE_ASYNC_CHAPTER_EXTRACTION). Mobile apps "
         "cannot start processes, so extraction always runs in-process (run_env sets it off)."),
    ),
}


#: Actions the desktop shows next to a section's settings that live in a mobile tool or another
#: settings page: section id -> ((label, icon, route name[, params[, fragment]]), ...) shown as links at
#: the end of the section. A route ``action:<name>`` runs the feature action registered in
#: ``SettingsContext.extras['actions']`` (a full-screen view without a route, e.g. the Multi-Key
#: Manager's Refusal patterns); the link is hidden while no feature registered it.
STATIC_LINKS: dict = {
    "qa.settings": (("AI Hunter settings", "MANAGE_SEARCH", "settings.section", {"section": "qa.ai_hunter"}),),
    # Output MD / Output TXT (Sidecars): the desktop "Generate MD" / "Generate TXT" retroactive buttons;
    # Validate EPUB Structure / Rename Files (retain source extension) / Load Font: Tools › Converter
    "epub_output": (("Generate MD / TXT for existing outputs…", "DESCRIPTION", "tools.convert"),
                    ("Validate EPUB · Rename files · Load font…", "BUILD_OUTLINED", "tools.convert"),
                    # the desktop "🖼 Interactive Images…" / "🎨 Styles & Preview…" buttons
                    ("Interactive Images: profiles, references, styles & preview…", "IMAGE",
                     "tools.interactive-images")),
    # Convert <br> tags to <p>: the desktop "Apply to Existing Outputs" button
    "other.processing.extraction": (("Apply <br> → <p> to existing outputs…", "FORMAT_PARAGRAPH", "tools.convert"),),
    # Meta Data: Translate Headers Now / Delete Header Files / Delete TOC Files (Tools › Headers & metadata)
    "other.meta_data": (("Translate headers now / Delete header & TOC files…", "TITLE", "tools.headers"),),
    # Response handling › Duplicates: "Configure AI Hunter" (duplicate_detection_mode 'ai-hunter')
    # Response handling › Safety checks: "Manage refusal patterns" (FEATURE_MAP other-settings #80,
    # multikey-misc #20; the same RefusalPatternsScreen as the Multi-Key Manager footer)
    "other.response": (("Configure AI Hunter…", "MANAGE_SEARCH", "settings.section", {"section": "qa.ai_hunter"}),
                       ("Manage refusal patterns…", "BLOCK", "action:refusal_patterns"),
                       # the desktop's brown button below it
                       ("Auto Redaction management", "BORDER_COLOR", "action:auto_redaction")),
    # Image & vision: the global output mode lives with the run defaults (UI_SPEC §4.15); the image
    # compression master switch (shared with the Vision compression dialog) sits in EPUB output
    "other.image": (("Default output mode → Translation defaults", "TUNE", "settings.section",
                     {"section": "translation_defaults"}, "output_mode"),
                    ("Enable image compression → EPUB output", "PHOTO_SIZE_SELECT_LARGE", "settings.section",
                     {"section": "epub_output"}, "enable_image_compression")),
    # Direct Text: Chat settings › All chats edits these with their real types (the tiles here are read-only)
    "direct_text.settings": (("Edit in Chat settings › All chats…", "TUNE", "action:chat_settings_global"),),
    # PDF › Quality: the image compression switch and quality are shared with the EPUB output
    "pdf": (("Image compression & quality → EPUB output", "PHOTO_SIZE_SELECT_LARGE", "settings.section",
             {"section": "epub_output"}, "enable_image_compression"),),
    # Profile & System Prompt: profiles are edited on their own page (the JSON tile would bypass the desktop
    # save_profiles semantics)
    "main.prompt": (("Profiles & prompts…", "DESCRIPTION_OUTLINED", "settings.profiles"),
                    ("Assistant prefill…", "SHORT_TEXT", "settings.prefill")),
}

#: KeyPoolTiles (UI_SPEC §4.12 "KeyPoolTiles inside settings sections open /settings/keys/<pool>
#: directly"; they replace the desktop one-pool preview buttons RS Keys / Truncation Keys / Metadata
#: Keys / Fallback Keys and the Translation Keys status): section id -> pool config keys. Each renders
#: the pool's enable switch (``use_<pool>``) and its schema tile (count, tap -> the pool page).
SECTION_POOL_KEYS: dict = {
    "context_memory": ("rolling_summary_keys",),
    # Image & vision: the desktop "Vision Keys" (QA-scan pool) and "Image Keys" (inpainter pool) buttons next
    # to Configure Vision OCR Prompt / Output Resolution (the chat Mode options have them too)
    "other.image": ("qa_scan_keys", "inpainter_keys"),
    "other.response": ("multi_api_keys", "truncation_retry_keys"),
    "other.meta_data": ("metadata_keys",),
    "provider_options": ("fallback_keys",),
    "qa.settings": ("ai_truncation_detection_keys",),
    "glossary.refinement": ("glossary_refinement_keys",),  # the Glossary Refinement tab
    # the desktop "🔑 Transcription Keys" and "🔑 Vision Keys" buttons
    "other.subtitles": ("transcription_keys", "qa_scan_keys"),
}


#: STATIC_LINKS route prefix of a feature action (``SettingsContext.extras['actions'][name]``).
ACTION_PREFIX = "action:"

#: Actions with a coloured button, as on the desktop: action name -> background colour
ACTION_COLORS: dict = {"auto_redaction": "#6b4226"}


def pool_toggle_key(pool_key: str) -> str:
    """The enable switch of a pool stored under ``pool_key`` (``key_pool_service`` toggle_key)."""
    return {"multi_api_keys": "use_multi_api_keys"}.get(pool_key, "use_" + pool_key)


def static_row(title: str, reason: str, detail: str = "") -> ft.Control:
    """A disabled settings row with a ReasonChip (a desktop control that cannot exist on mobile)."""
    from glossarion_mobile.ui.components.reason_chip import ReasonChip

    return ft.Container(
        content=ft.ListTile(
            title=ft.Text(title, color=ft.Colors.ON_SURFACE_VARIANT),
            subtitle=ft.Row([ReasonChip(reason=reason, detail=detail or None)], wrap=True),
            trailing=toggle(value=False, disabled=True),
            # not disabled=True: Flet would disable the ReasonChip too and its reason could not be opened
            min_height=tokens.SIZES["hit_target"],
        ),
        border_radius=tokens.RADII["tile"],
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        key=f"static-{title}",
    )


def section_actions(target: Callable[[], "SectionPage"], *, reset_label: str = "Reset this section to defaults",
                    key: Optional[str] = None) -> tuple:
    """``(search button, ⋯ menu)`` of a settings page's app bar: search, and Save now · Discard changes since opening
    · Reset to defaults, each acting on ``target()`` (the page, or the tab a merged page shows). ``key``: the
    controls' key prefix."""
    search_button = ft.IconButton(icon=ft.Icons.SEARCH, tooltip="Search settings",
                                  on_click=lambda e: target().open_search(e), size_constraints=HIT_TARGET,
                                  key=f"{key}-search" if key else None)
    menu = ft.PopupMenuButton(
        icon=ft.Icons.MORE_VERT,
        tooltip="More",
        items=[
            ft.PopupMenuItem(content="Save now", icon=ft.Icons.SAVE_OUTLINED,
                             on_click=lambda e: target().ctx.spawn(target()._on_save_now(e))),
            ft.PopupMenuItem(content="Discard changes since opening", icon=ft.Icons.UNDO,
                             on_click=lambda e: target()._on_discard(e)),
            ft.PopupMenuItem(content=reset_label, icon=ft.Icons.RESTART_ALT,
                             on_click=lambda e: target()._on_reset_section(e)),
        ],
        key=f"{key}-menu" if key else None,
    )
    return search_button, menu


class SectionPage(Screen):
    def __init__(self, match: Optional[RouteMatch], ctx: Any, *, section_id: Optional[str] = None,
                 window_size: int = WINDOW_SIZE) -> None:
        super().__init__(match)
        self.ctx = ctx
        self.section_id = section_id or (match.params.get("section", "") if match is not None else "")
        self.open_bias_tab = self.section_id == ANTI_DUPLICATE_BIAS_SECTION
        self.focus_target = match.fragment if match is not None else None
        display_key = getattr(ctx.schema, "display_key", None)
        if self.focus_target and callable(display_key):  # a key folded into a virtual control (Streaming)
            self.focus_target = display_key(self.focus_target)
        self.window_size = max(4, int(window_size))
        self.section = ctx.schema.section(self.section_id) if ctx.schema.available else None
        if self.section is not None and self.section.id != self.section_id and (section_id is None or self.open_bias_tab):
            self.section_id = self.section.id  # a desktop id the curated map emptied (main.run)
        self.title = self.section.title if self.section is not None else "Settings"
        self.opened_snapshot = ctx.store.snapshot()
        self.config_view = EffectiveConfig(ctx.store)
        self.specs: list[Any] = []
        self.keys: list[str] = []
        self.headings: dict[str, str] = {}  # key -> sub-heading (desktop group box / nested path)
        self.tiles: dict[str, SettingTile] = {}
        # controls a page owner shows directly under a tile (Glossary › General: the Relations Tracker's
        # prompt notice and diagram link under its toggle)
        self.after_tiles: dict[str, ft.Control] = {}
        self.pool_tiles: list[SettingTile] = []  # SECTION_POOL_KEYS (outside the window)
        self.window: tuple[int, int] = (0, 0)
        self.list_view: Optional[ft.ListView] = None
        self.tab_ranges: list[tuple[str, int, int]] = []
        self.tabs: Optional[ft.Tabs] = None
        self.master_key: Optional[str] = None
        self.master_note: Optional[ft.Text] = None
        self.banner = JobBanner(ctx)
        self.search_sheet: Optional[ft.BottomSheet] = None
        self.search: Optional[SettingsSearch] = None
        self.jumps: list[str] = []
        self._unsubs: list[Callable[[], None]] = []
        self._focus_task: Any = None

    # ---- body ------------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        if not self.ctx.schema.available:
            return ft.Column(
                [self.banner.control, EmptyState(
                    icon="SETTINGS", title="Settings schema unavailable",
                    body="This build has no settings schema "
                         f"({self.ctx.schema.error or 'settings_schema not importable'}). config.json is kept untouched.",
                    key="settings-no-schema")],
                expand=True,
            )
        if self.section is None:
            return EmptyState(icon="SETTINGS", title="Unknown settings section",
                              body=f"There is no section “{self.section_id}” in this build.", key="settings-unknown")
        # Sub-headings (U9): the desktop group boxes (QA Scanner › Foreign Character Detection,
        # Word Count Analysis, ...) or the nested path (AI Hunter › Thresholds / Weights).
        # U12 item 1: settings that cannot work on mobile (Tor, desktop-only, PyTorch) are not listed at all,
        # nor informational read-only ones (owner 2026-10-13)
        specs = [spec for spec in self.ctx.schema.specs_for(self.section) if listed_setting(self.ctx, spec)]
        curated = dict(getattr(self.section, "headings", ()) or ())
        if self.section_id == "qa.settings":
            from glossarion_mobile.ui.settings.qa_layout import qa_settings_layout

            self.specs, self.headings, self.tab_ranges = qa_settings_layout(specs)
            # under the name check switch, like the desktop QA Scanner settings: the on-demand check
            # (Tools › Check Glossary Names; it lists, nothing changes before Apply checked)
            import glossary_name_check as name_check

            self.after_tiles.setdefault("qa_scanner_settings.check_glossary_names", ft.Container(
                content=ft.OutlinedButton(content=name_check.FIX_BUTTON_LABEL, icon=ft.Icons.SPELLCHECK,
                                          key="qa-settings-glossary-names",
                                          on_click=lambda e: self.ctx.go("tools.glossary-names")),
                padding=ft.Padding.only(left=tokens.SPACING["md"], bottom=tokens.SPACING["sm"])))
        elif self.section_id == MANGA_SECTION:  # the desktop manga dialog's tabs (then Rendering · General)
            self.specs, self.headings, self.tab_ranges = manga_settings_layout(specs)
        elif curated:  # UI_SPEC §4.15 curated section: its own sub-headings, in its order
            self.specs = list(specs)
            self.headings = {str(getattr(spec, "key", "")): curated.get(str(getattr(spec, "key", "")), "")
                             for spec in specs}
        else:
            self.specs, self.headings = grouped_specs(specs)
        # Processing: Include subfolders first; Model & API: the model above its API key
        self.specs, self.headings = lead_keys_first(self.section_id, self.specs, self.headings)
        if self.section_id == ANTI_DUPLICATE_SECTION:
            self.specs.sort(key=lambda spec: spec.section == ANTI_DUPLICATE_BIAS_SECTION)
        self.keys = [str(getattr(spec, "key", "")) for spec in self.specs]
        controls: list[ft.Control] = [self.banner.control]
        start = 0
        if self.section_id == ANTI_DUPLICATE_SECTION:
            core_start = 0
            if self.keys and self.keys[0] == ANTI_DUPLICATE_MASTER:
                self.master_key = ANTI_DUPLICATE_MASTER
                core_start = 1
                self.master_note = ft.Text("Turn on Anti-Duplicate Parameters to edit these settings.",
                                           theme_style=ft.TextThemeStyle.BODY_SMALL,
                                           color=ft.Colors.ON_SURFACE_VARIANT,
                                           visible=not self.config_view.get(self.master_key))
                controls.append(ft.Container(
                    content=ft.Column([self.tile(self.master_key).control, self.master_note], spacing=4),
                    padding=ft.Padding.symmetric(horizontal=tokens.SPACING["md"]),
                ))
            bias_start = next((i for i, spec in enumerate(self.specs)
                               if spec.section == ANTI_DUPLICATE_BIAS_SECTION), len(self.specs))
            self.tab_ranges = [(title, first, end) for title, first, end in (
                ("Core Parameters", core_start, bias_start), ("Logit Bias", bias_start, len(self.specs))
            ) if first < end]
            start = bias_start if self.open_bias_tab else core_start
        self.earlier_button = ft.TextButton(content="", icon=ft.Icons.EXPAND_LESS, on_click=self._on_earlier,
                                            key="settings-window-earlier")
        self.later_button = ft.TextButton(content="", icon=ft.Icons.EXPAND_MORE, on_click=self._on_later,
                                          key="settings-window-later")
        self.list_view = ft.ListView(
            expand=True,
            spacing=current_density().card_gap,
            padding=ft.Padding.symmetric(horizontal=tokens.SPACING["md"], vertical=tokens.SPACING["sm"]),
            build_controls_on_demand=False,
            auto_scroll=False,
        )
        if self.focus_target in self.keys:
            index = self.keys.index(self.focus_target)
            start = index if self.tab_ranges else window_bounds(index, len(self.keys), self.window_size)[0]
        if self.tab_ranges:
            tab_key = {"qa.settings": "qa-settings", MANGA_SECTION: "manga-settings"}.get(
                self.section_id, "anti-duplicate-settings")
            self.tabs = ft.Tabs(length=len(self.tab_ranges), expand=True,
                                content=ft.Column([
                                    ft.TabBar(tabs=[ft.Tab(label=title) for title, _, _ in self.tab_ranges],
                                              scrollable=True, key=f"{tab_key}-tab-bar", on_click=self._on_tab),
                                    self.list_view,
                                ], spacing=0, expand=True), key=f"{tab_key}-tabs")
        self.render_window(start, push=False)
        if not self.specs and not STATIC_LINKS.get(self.section_id) and not SECTION_POOL_KEYS.get(self.section_id):
            controls.append(EmptyState(icon="SETTINGS", title=self.title, body="This section has no settings yet.",
                                       key="settings-empty-section"))
        controls.append(self.tabs or self.list_view)
        return ft.Column(controls, spacing=tokens.SPACING["sm"], expand=True)

    def actions(self) -> list[ft.Control]:
        self.search_button, self.menu = section_actions(lambda: self)
        return [self.search_button, self.menu]

    # ---- window ------------------------------------------------------------------------------

    def tile(self, key: str) -> SettingTile:
        tile = self.tiles.get(key)
        if tile is None:
            spec = self.specs[self.keys.index(key)]
            tile = make_tile(spec, self.ctx, config=self.config_view)
            self.tiles[key] = tile
        return tile

    @property
    def visible_keys(self) -> list[str]:
        start, end = self.window
        return ([self.master_key] if self.master_key else []) + self.keys[start:end]

    def render_window(self, start: int, push: bool = True) -> None:
        if self.list_view is None:
            return
        total = len(self.keys)
        tab = None
        if self.tab_ranges:
            tab = next((i for i, (_, first, last) in enumerate(self.tab_ranges) if first <= start < last), 0)
            if self.tabs is not None:
                self.tabs.selected_index = tab
            _, start, end = self.tab_ranges[tab]
        else:
            start = max(0, min(start, max(0, total - self.window_size)))
            end = min(total, start + self.window_size)
        self.window = (start, end)
        controls: list[ft.Control] = []
        if tab is None and start > 0:
            self.earlier_button.content = f"Show earlier settings ({start})"
            controls.append(self.earlier_button)
        # the compact look: each sub-heading's settings are one bordered card (thin dividers between the rows)
        groups: list[tuple[Optional[str], list[ft.Control]]] = []
        heading = None
        switch = HIDDEN_WHEN_OFF.get(self.section_id)
        switched_off = bool(switch) and not self.config_view.get(switch)
        for key in self.keys[start:end]:
            if switched_off and key != switch:
                continue   # HIDDEN_WHEN_OFF: only the switch shows while it is off
            current = self.headings.get(key) or None
            if not groups or (current and current != heading):
                groups.append((current, []))
            heading = current if current else heading
            tile = self.tile(key)
            tile.refresh(push=False)
            groups[-1][1].append(tile.control)
            if key in self.after_tiles:
                groups[-1][1].append(self.after_tiles[key])
        controls.extend(self._group_card(title, rows, index) for index, (title, rows) in enumerate(groups))
        if tab is None and end < total:
            self.later_button.content = f"Show more settings ({total - end})"
            controls.append(self.later_button)
        if (tab is None and end == total) or (tab is not None and self.tab_ranges[tab][0] == "More checks"):
            pools = self.pool_controls()
            if pools:
                controls.append(self._heading("API key pools"))
                controls.extend(pools)
        if end == total:
            for link in STATIC_LINKS.get(self.section_id, ()):
                label, icon, route = link[:3]
                params = link[3] if len(link) > 3 else None
                fragment = link[4] if len(link) > 4 else None
                if str(route).startswith(ACTION_PREFIX):
                    name = str(route)[len(ACTION_PREFIX):]
                    if not self.ctx_action(name):
                        continue
                    color = ACTION_COLORS.get(name)
                    make = ft.TextButton if color is None else ft.FilledButton
                    controls.append(make(
                        content=label, icon=getattr(ft.Icons, icon, None), key=f"link-action-{name}",
                        style=None if color is None else ft.ButtonStyle(bgcolor=color, color="#ffffff",
                                                                        icon_color="#ffffff"),
                        on_click=lambda e, n=name: self.run_action(n)))
                    continue
                slug = "-".join(str(v) for v in (route, *(params or {}).values()))
                controls.append(ft.TextButton(
                    content=label, icon=getattr(ft.Icons, icon, None), key=f"link-{slug}",
                    on_click=lambda e, r=route, p=params, f=fragment: self.ctx.go(r, p, fragment=f)))
        self.list_view.controls = controls
        if push:
            self.ctx.push(self.tabs or self.list_view)

    async def _on_tab(self, event: Any) -> None:
        tab = event.data
        if not isinstance(tab, int) or not 0 <= tab < len(self.tab_ranges):
            return
        _, start, end = self.tab_ranges[tab]
        if self.window == (start, end):
            return  # A search jump has already mounted this tab and set its scroll target.
        self.render_window(start)
        try:
            await self.list_view.scroll_to(offset=0, duration=0)
        except Exception:  # a view that closed before Flutter reported the tab change
            pass

    def ctx_action(self, name: str) -> Optional[Callable[[], Any]]:
        """The feature action a STATIC_LINKS ``action:<name>`` link runs (None: not registered)."""
        actions = (getattr(self.ctx, "extras", None) or {}).get("actions") or {}
        action = actions.get(name)
        return action if callable(action) else None

    def run_action(self, name: str) -> Any:
        action = self.ctx_action(name)
        if action is None:
            self.ctx.say("This page is not available in this session")
            return None
        result = action()
        if asyncio.iscoroutine(result):
            self.ctx.spawn(result)
        return result

    def pool_controls(self) -> list[ft.Control]:
        """The section's KeyPoolTiles: per pool its enable switch and its key-list tile (``make_tile`` of
        the schema spec: count, tap -> ``settings.keys.pool``); built once, refreshed on every render."""
        if not self.pool_tiles:
            for pool_key in SECTION_POOL_KEYS.get(self.section_id, ()):
                for key in (pool_toggle_key(pool_key), pool_key):
                    spec = self.ctx.schema.spec(key)
                    if spec is None or key in self.keys:
                        continue
                    try:
                        self.pool_tiles.append(make_tile(spec, self.ctx, config=self.config_view))
                    except Exception:
                        log.debug("pool tile %s failed", key, exc_info=True)
        for tile in self.pool_tiles:
            tile.refresh(push=False)
        return [tile.control for tile in self.pool_tiles]

    def shown_tile_controls(self) -> list[ft.Control]:
        """The rows the window shows, in order, out of their cards (tile controls, after-tile controls)."""
        out: list[ft.Control] = []
        for control in (self.list_view.controls if self.list_view is not None else []):
            if isinstance(control, SectionCard):
                out.extend(control.children)
            else:
                out.append(control)
        return out

    def _group_card(self, title: Optional[str], rows: list[ft.Control], index: int) -> ft.Control:
        """One sub-heading's rows as a bordered card (``SectionCard(divided=True)``); its key follows the window
        and the heading, so a re-render never reuses a frozen card for other rows."""
        start = self.window[0]
        return SectionCard(title=title or "", children=rows, divided=True,
                           key=f"settings-card-{self.section_id}-{start}-{index}-{title or ''}")

    @staticmethod
    def _heading(text: str) -> ft.Control:
        return section_heading(text, padding=ft.Padding.only(left=12, top=tokens.SPACING["md"], bottom=2))

    def _on_earlier(self, e: Any = None) -> None:
        self.render_window(self.window[0] - self.window_size // 2)

    def _on_later(self, e: Any = None) -> None:
        self.render_window(self.window[0] + self.window_size // 2)

    async def focus_key(self, key: str, *, highlight: bool = True, settle: float = 0.05) -> bool:
        """Re-centre the window on ``key``, ``scroll_to`` its tile and highlight it."""
        display_key = getattr(self.ctx.schema, "display_key", None)
        key = display_key(key) if callable(display_key) else key
        if self.list_view is None or key not in self.keys:
            return False
        index = self.keys.index(key)
        start, end = self.window
        if key != self.master_key and not start <= index < end:
            self.render_window(index if self.tab_ranges else window_bounds(index, len(self.keys), self.window_size)[0])
            await asyncio.sleep(settle)  # the client builds the new window first
        self.jumps.append(key)
        if key != self.master_key:
            try:
                await self.list_view.scroll_to(scroll_key=ft.ScrollKey(key), duration=300)
            except Exception as exc:  # not mounted (yet) / client gone
                log.debug("scroll_to(%s) failed: %s", key, exc)
        tile = self.tiles.get(key)
        if tile is not None and highlight:
            tile.set_highlight(True)
            try:
                await asyncio.sleep(HIGHLIGHT_SECONDS)
            finally:
                tile.set_highlight(False)
        return True

    # ---- lifecycle -----------------------------------------------------------------------------

    def did_show(self) -> None:
        if not self._unsubs:
            self._unsubs.append(self.ctx.store.observe_all(lambda key, value: self.ctx.on_ui(self._on_config_change, key)))
            self.banner.attach()
            self._unsubs.append(self.banner.detach)
        if self.focus_target and self._focus_task is None and self.focus_target in self.keys:
            self._focus_task = self.ctx.spawn(self.focus_key(self.focus_target))

    def dispose(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs = []
        if self._focus_task is not None and not self._focus_task.done():
            self._focus_task.cancel()

    def _on_config_change(self, key: str) -> None:
        if key and key == HIDDEN_WHEN_OFF.get(self.section_id):
            self.render_window(self.window[0])   # the switch shows or hides the rest of the section
            return
        # Rules may depend on any key: refresh every rendered tile, then one diffed update.
        for visible in self.visible_keys:
            tile = self.tiles.get(visible)
            if tile is not None:
                tile.refresh(push=False)
        for tile in self.pool_tiles:
            tile.refresh(push=False)
        if self.master_key and self.master_note is not None:
            self.master_note.visible = not self.config_view.get(self.master_key)
            self.ctx.push(self.list_view, self.tiles[self.master_key].control, self.master_note)
        else:
            self.ctx.push(self.list_view)

    def refresh_all(self) -> None:
        """Re-render values (e.g. after the lazy schema defaults were resolved)."""
        self._on_config_change("")

    # ---- actions ---------------------------------------------------------------------------------

    async def _on_save_now(self, e: Any = None) -> bool:
        wrote = await self.ctx.run_io(self.ctx.store.flush)
        if self.ctx.store.save_error:
            self.ctx.say(self.ctx.store.save_error)
        elif not wrote:
            self.ctx.say("No unsaved changes")
        return bool(wrote)

    def discard_changes(self) -> list[str]:
        changed = self.ctx.store.revert_to(self.opened_snapshot)
        self._on_config_change("")
        return changed

    def _on_discard(self, e: Any = None) -> None:
        changed = self.discard_changes()
        if not changed:
            self.ctx.say("Nothing changed since this page opened")

    def reset_section(self) -> list[str]:
        removed = []
        for key in self.keys:
            spec = self.specs[self.keys.index(key)]
            if getattr(spec, "virtual", ""):  # Context mode / Streaming: the tile resets the keys it stands for
                if self.tile(key).reset():
                    removed.append(key)
                continue
            if not self.ctx.store.has(self.ctx.schema.path_of(key)):
                continue
            ok, _reason = self.ctx.schema.availability(key)
            if getattr(spec, "readonly", ""):  # a mirror another control writes (Follows Output mode, ...)
                continue
            if key in MOBILE_READONLY_REASONS:  # edited on its own page (Prompt profiles: Profiles & prompts)
                continue
            if ok and self.ctx.schema.lock_reason(spec, self.config_view, include_dependencies=False) is None:
                if relations_follows_model(self.ctx.store, key):
                    pass  # holds the mobile default that follows the model: nothing to reset
                elif key in RELATIONS_FRESH_DEFAULT_KEYS:
                    # its default follows the selected model (on, off for on-device): the tile's own reset
                    if reset_relations_toggle(self.ctx.store, key):
                        removed.append(key)
                elif self.ctx.store.unset(self.ctx.schema.path_of(key)):
                    removed.append(key)
        self._on_config_change("")
        return removed

    def _on_reset_section(self, e: Any = None) -> ConfirmDialog:
        is_stored = getattr(self.ctx.schema, "is_stored", None)
        stored = [k for k in self.keys if (is_stored(self.ctx.store, k) if callable(is_stored)
                                           else self.ctx.store.has(self.ctx.schema.path_of(k)))]
        dialog = ConfirmDialog(
            title=f"Reset “{self.title}”?",
            body=(f"{len(stored)} stored value{'s' if len(stored) != 1 else ''} in this section go back to their "
                  "defaults (the keys are removed from config.json). Settings that are locked or unavailable on "
                  "mobile are kept. Use ⋯ Discard changes since opening to undo."),
            confirm_label="Reset",
            destructive=True,
            on_confirm=self.reset_section,
        )
        dialog.show(self.ctx.page)
        return dialog

    # ---- search sheet ------------------------------------------------------------------------------

    def open_search(self, e: Any = None) -> ft.BottomSheet:
        self.search = SettingsSearch(self.ctx, on_open=self._open_hit, autofocus=True)
        self.search_sheet = search_sheet(self.search)
        self.ctx.show_dialog(self.search_sheet)
        return self.search_sheet

    def _open_hit(self, hit: SearchHit) -> None:
        if self.search_sheet is not None and getattr(self.search_sheet, "open", False):
            self.ctx.pop_dialog(self.search_sheet)
        if hit.section_id == self.section_id:
            self.ctx.spawn(self.focus_key(hit.key))
        else:
            self.ctx.open_setting(hit.section_id, hit.key)
