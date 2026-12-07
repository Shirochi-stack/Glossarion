"""Settings home (``/settings``, UI_SPEC §4.15).

Top to bottom: search field ("Search settings") with the filter chips
Modified · Locked · Unavailable on mobile; quick-action chips Save now ·
Backup · Move Profiles; notices (job running → "Changes apply to
the next run", API keys that could not be decrypted, config.json problems,
missing schema); then the grouped section list. Groups follow the spec order
(General, Translation, Models & keys, Glossary, QA, Manga, Reader & Library,
Data, About): schema sections (``settings_schema.sections()``, with the
number of settings and how many differ from their defaults) plus the static
Settings pages from the route table (Logs & diagnostics, Env preview, ...;
pages of later milestones carry a ReasonChip). A section with one setting
(``model.INLINE_SECTIONS``: Debug Controls) shows that setting's tile in its group
instead of a row opening a one-row page. While a search or filter is active the
results replace the list.

It extends ``HubScreen`` (the U1 Settings hub), reusing its child-route list.

Wide screens (>= 1200 dp, UI_SPEC §1.1) show it master-detail: this list on the left and the
chosen schema section (``SectionPage``, also a search hit with its key) on the right; the
other Settings pages still open as screens. ``apply_size_class`` swaps between one and two
panes.

Desktop windows follow the owner's compact reference (2026-12-04): the list becomes a categories sidebar
(the group cards turn flat, ``SectionCard.set_flat``; the shown section is highlighted), the search field
shows its Ctrl+F shortcut, the section page's cards stay centred at ``SIZES["settings_page_max"]`` and a
footer bar under it shows the save state ("Auto-saved") with Backups and Reset section on the right.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.responsive import current_size_class, is_wide, master_width

from glossarion_mobile.state.setting_writes import relations_follows_model
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components import surface
from glossarion_mobile.ui.components.empty_state import EmptyState
from glossarion_mobile.ui.components.info_sheet import InfoSheet
from glossarion_mobile.ui.components.content_width import FluidCap, MaxWidthBox
from glossarion_mobile.ui.components.master_detail import MasterDetail
from glossarion_mobile.ui.components.reason_chip import ReasonChip, reason_subtitle
from glossarion_mobile.ui.components.section_card import SEPARATOR, SectionCard, divided
from glossarion_mobile.ui.router import ROUTES_BY_NAME, RouteError, RouteMatch, RouteSpec, build_route, parse_route
from glossarion_mobile.ui.screens.base import HubScreen, unavailable_reason
from glossarion_mobile.ui.settings.banners import notice
from glossarion_mobile.ui.settings.model import ANTI_DUPLICATE_SECTION, INLINE_SECTIONS, ordered_groups
from glossarion_mobile.ui.settings.schema_access import SearchHit, SectionInfo
from glossarion_mobile.ui.settings.search import SettingsSearch
from glossarion_mobile.ui.settings.tiles import EffectiveConfig, SettingTile, listed_setting, make_tile
from glossarion_mobile.ui.theme import icon_data

def _focus(ctx: Any, field: Any) -> None:
    """Focus a text field (``TextField.focus`` is a coroutine in Flet 1.0)."""
    try:
        result = field.focus()
    except Exception:
        return
    if asyncio.iscoroutine(result):
        ctx.spawn(result)


__all__ = ["PROFILES_REASON", "ROUTE_GROUPS", "ROUTE_SECTIONS", "SettingsHome", "section_screen_for"]

#: the share of the detail pane a section page's cards take once that is more than ``settings_page_max``
SETTINGS_PAGE_SHARE = 0.85

#: U9: Settings pages that show a schema section on a dedicated screen (the home lists the section once, as
#: the section; it opens the screen through ``section_screen_for``): route slug -> section id.
ROUTE_SECTIONS = {"endpoints": "other.endpoints"}


def section_screen_for(ctx: Any, match: Any) -> Any:
    """A feature's own screen for a ``settings.section`` route, else None (a plain SectionPage).

    ``ctx.extras['section_screens']`` maps a section id to the screen factory of the feature that owns its
    page (Glossary › General / Balanced / Minimal / Refinement / Unified: GlossaryFeature; Custom API
    Endpoints: the Endpoints screen of ModelsKeysFeature); ``ctx.extras['section_screen']`` is the single
    hook of earlier builds. A section merged with others (``merged_tabs.MERGED_SECTIONS``: Reader & Library)
    opens the tabbed page on its tab."""
    extras = getattr(ctx, "extras", None) or {}
    section = str((getattr(match, "params", None) or {}).get("section") or "")
    registry = extras.get("section_screens")
    hooks = [registry.get(section)] if isinstance(registry, dict) else []
    hooks.append(extras.get("section_screen"))
    for hook in hooks:
        if not callable(hook):
            continue
        try:
            screen = hook(match)
        except Exception:
            import logging

            logging.getLogger("glossarion.settings").exception("section screen hook failed")
            continue
        if screen is not None:
            return screen
    from glossarion_mobile.ui.settings.merged_tabs import MergedSectionsScreen, merged_tabs

    merged = merged_tabs(section)
    if merged is not None:
        return MergedSectionsScreen(match, ctx, title=merged[0], tabs=merged[1])
    return None


def _tile_section(section_id: str) -> str:
    """The section whose home row stands for ``section_id``: the first tab of a merged page, else itself."""
    from glossarion_mobile.ui.settings.merged_tabs import merged_tabs

    merged = merged_tabs(section_id)
    return merged[1][0][1] if merged is not None else section_id

# Static Settings pages (route table) and the home group each belongs to.
ROUTE_GROUPS = {
    "settings.appearance": "General",
    "settings.notifications": "General",
    "settings.profiles": "Translation",
    "settings.prefill": "Translation",
    "settings.models": "Models & keys",
    "settings.keys": "Models & keys",
    "settings.accounts": "Models & keys",
    "settings.endpoints": "Models & keys",
    "settings.storage": "Data",
    "settings.cloud": "Data",
    "settings.backup": "Data",
    "settings.import": "Data",
    "settings.logs": "Data",
    "settings.env_preview": "Data",
    "settings.updates": "About",
    "settings.about": "About",
    "settings.danger": "About",
}
_ROUTE_ICONS = {
    "settings.appearance": "PALETTE_OUTLINED",
    "settings.notifications": "NOTIFICATIONS_OUTLINED",
    "settings.profiles": "DESCRIPTION_OUTLINED",
    "settings.prefill": "SHORT_TEXT",
    "settings.models": "SMART_TOY_OUTLINED",
    "settings.keys": "KEY",
    "settings.accounts": "ACCOUNT_CIRCLE_OUTLINED",
    "settings.endpoints": "LAN_OUTLINED",
    "settings.storage": "STORAGE",
    "settings.cloud": "CLOUD_OUTLINED",
    "settings.backup": "SETTINGS_BACKUP_RESTORE",
    "settings.import": "DOWNLOAD",
    "settings.logs": "TERMINAL",
    "settings.env_preview": "DATA_OBJECT",
    "settings.updates": "SYSTEM_UPDATE",
    "settings.about": "INFO_OUTLINE",
    "settings.danger": "WARNING_AMBER",
}
TRANSLATION_TABS = {
    "Run": ("translation_defaults", "context_memory", "direct_text.settings", "main.prompt",
            "settings.profiles", "settings.prefill"),
    "Quality": ("other.response", ANTI_DUPLICATE_SECTION),
    "Files": ("other.processing", "other.processing.extraction", "other.meta_data",
              "epub_output", "pdf", "other.image"),
    "Tools": ("tools.review", "tools.async"),
}
PROFILES_REASON = "Unavailable in this session"
# Shown only when Profiles & prompts (AccountsProfilesFeature, U4) did not install; once it does,
# the chip opens Settings › Profiles & prompts instead.
_PROFILES_DETAIL = ("Importing and exporting prompt profiles happens in Settings › Profiles & prompts, which "
                    "could not start in this session. Your profiles in config.json are kept untouched.")


def changed_count(ctx: Any, keys: Sequence[str]) -> int:
    """How many of ``keys`` hold a changed value (the "· N changed" of a Settings row or a Reader & Library tab).
    A Relations Tracker toggle that follows the model holds the mobile default, not a change."""
    store = ctx.store
    return sum(1 for key in keys
               if store.is_modified(ctx.schema.path_of(key)) and not relations_follows_model(store, key))


class SettingsHome(HubScreen):
    title = "Settings"
    content_width = "full"  # master-detail: the categories sidebar and the centred section page

    def __init__(self, match: RouteMatch, ctx: Any, *, implemented_routes: Sequence[str] = ()) -> None:
        super().__init__(match, navigate=lambda name: ctx.go(name))
        self.ctx = ctx
        self.implemented = frozenset(implemented_routes)
        self.section_tiles: dict[str, ft.ListTile] = {}
        self.route_tiles: dict[str, ft.ListTile] = {}
        # INLINE_SECTIONS: their one setting's tile, shown in its group instead of a section row (key -> tile)
        self.inline_tiles: dict[str, SettingTile] = {}
        self.group_titles: list[str] = []
        self.translation_tab = "Run"
        self._group_cards: Optional[list[ft.Control]] = None
        self._unsubs: list[Callable[[], None]] = []
        self.search = SettingsSearch(ctx, on_open=self.open_hit, on_change=self._search_changed)
        self.md: Optional[MasterDetail] = None  # wide screens: sections | section page
        self.detail_page: Any = None
        self.selected_section: Optional[str] = None
        self.detail_box: Optional[MaxWidthBox] = None  # wide: the section page's centring box

    # ---- routes --------------------------------------------------------------------------

    def children(self) -> list[RouteSpec]:
        out = list(super().children())
        extra = ROUTES_BY_NAME.get("settings.env_preview")
        if extra is not None and extra not in out:
            out.append(extra)
        return out

    def route_group(self, spec: RouteSpec) -> str:
        return ROUTE_GROUPS.get(spec.name, "Data")

    # ---- body ------------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        chip = lambda label, icon, handler, key: ft.Chip(  # noqa: E731
            label=ft.Text(label), leading=ft.Icon(icon_data(icon), size=18), on_click=handler, key=key
        )
        self.save_chip = chip("Save", "SAVE_OUTLINED", self._on_save_now, "settings-quick-save")
        self.backup_chip = chip("Backup", "SETTINGS_BACKUP_RESTORE", self._on_backup, "settings-quick-backup")
        self.profiles_chip = chip("Move", "SWAP_VERT", self._on_profiles, "settings-quick-profiles")
        self.quick_row = self.search.filter_row
        self.quick_row.controls.extend([self.save_chip, self.backup_chip, self.profiles_chip])
        self.quick_row.key = "settings-actions"
        for control in self.quick_row.controls:
            control.label.size = 12
        self.notices = ft.Column(self._notice_controls(), spacing=6, tight=True)
        self.notices.visible = bool(self.notices.controls)
        # every card built (a short list): an inline setting a search opens is a scroll_to target
        self.content = ft.ListView(expand=True, spacing=tokens.SPACING["md"], build_controls_on_demand=False,
                                   padding=ft.Padding.only(left=12, right=12, bottom=16, top=4))
        self.refresh(push=False)
        gutter = ft.Padding.symmetric(horizontal=12)
        master = ft.Column(
            [
                ft.Container(padding=ft.Padding.only(left=12, right=12, top=8), content=self.search.field),
                ft.Container(padding=gutter, content=self.quick_row),
                self.notices,
                self.content,
            ],
            spacing=tokens.SPACING["sm"],
            expand=True,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,  # full-width search field
        )
        two_pane = surface.is_wide(self.ctx.page)
        self.md = MasterDetail(
            master,
            placeholder=EmptyState(icon="TUNE", title="Settings",
                                   body="Choose a section on the left to edit it here.", key="settings-detail-empty"),
            two_pane=two_pane,
            # the categories pane grows with the window too, so the section page does not take every extra dp
            master_width=master_width(surface.size_class(self.ctx.page), surface.main_width(self.ctx.page)),
            key="settings-md",
            fluid=True,
            collapse_empty=True,  # until a section opens, the categories take the whole width (no empty pane)
        )
        self._shortcut_hint()
        self._nav_style(two_pane)
        return self.md.control

    def _shortcut_hint(self) -> None:
        """Desktop windows: the search field names its shortcut (Ctrl+F; ⌘F on macOS)."""
        from glossarion_mobile import desktop_window

        platform = desktop_window.desktop_platform(self.ctx.page)
        field = getattr(self.search, "field", None)
        if not platform or field is None:
            return
        field.suffix = ft.Text("⌘F" if platform == "macos" else "Ctrl+F", size=11, color=ft.Colors.ON_SURFACE_VARIANT)

    def _nav_style(self, two_pane: bool) -> None:
        """Two panes: the group cards are the categories sidebar (flat lists, the shown section highlighted)."""
        for card in self._group_cards or []:
            if isinstance(card, SectionCard):
                card.set_flat(two_pane)

    def keyboard_search(self) -> bool:
        """Ctrl+F (``ui.keyboard``): focus the search field."""
        field = getattr(self.search, "field", None)
        if field is None:
            return False
        _focus(self.ctx, field)
        return True

    def _notice_controls(self) -> list[ft.Control]:
        store = self.ctx.store
        out: list[ft.Control] = []
        if not self.ctx.schema.available:
            out.append(notice(
                f"The settings schema is not available in this build ({self.ctx.schema.error or 'not importable'}). "
                "config.json is kept untouched.", role="warning", icon="WARNING_AMBER", key="settings-notice-schema"))
        undecryptable = store.undecryptable_keys() if store.loaded else []
        if undecryptable:
            out.append(notice(
                "Some API keys could not be decrypted (they were saved with another device's key): "
                + ", ".join(undecryptable) + ". Re-enter them; the encrypted values are kept until you do.",
                role="warning", icon="KEY_OFF", key="settings-notice-keys"))
        if store.load_error:
            text = store.load_error
            if store.corrupt_backup:
                text += f" (copy saved as {os.path.basename(store.corrupt_backup)})"
            out.append(notice(text, role="error", icon="ERROR_OUTLINE", key="settings-notice-load"))
        if store.save_error:
            out.append(notice(store.save_error, role="error", icon="ERROR_OUTLINE", key="settings-notice-save"))
        return out

    def refresh(self, push: bool = True) -> None:
        if self.search.active:
            self.content.controls = self.search.result_controls()
        else:
            self.content.controls = self.group_cards()
        self.notices.controls = self._notice_controls()
        self.notices.visible = bool(self.notices.controls)
        if push:
            self.ctx.push(self.content, self.notices)

    def _search_changed(self) -> None:
        # SettingsSearch refreshed its own results list; mirror them into the home list.
        if hasattr(self, "content"):
            self.content.controls = self.search.results.controls if self.search.active else self.group_cards()
            self.ctx.push(self.content)

    def _count_subtitle(self, sections: Sequence[SectionInfo]) -> str:
        """"N settings · M changed" over ``sections`` (the settings their pages list)."""
        modified = changed_count(self.ctx, [key for section in sections for key in section.keys])
        count = sum(len(self._listed_keys(section)) for section in sections)
        subtitle = f"{count} setting{'s' if count != 1 else ''}"
        if modified:
            subtitle += f" · {modified} changed"
        return subtitle

    def _merged_tile(self, title: str, tabs: Sequence[tuple]) -> Optional[ft.ListTile]:
        """One row for sections shown as tabs of one page (Reader & Library: Library · Reader · Progress
        Manager): the settings of all of them; it opens the page on its first tab."""
        sections = [s for s in (self.ctx.schema.section(sid) for _label, sid in tabs) if s is not None]
        if not sections:
            return None
        first = tabs[0][1]
        subtitle = self._count_subtitle(sections)
        selected = self.selected_section is not None and _tile_section(self.selected_section) == first
        tile = self.section_tiles.get(first)
        if tile is not None:
            if isinstance(tile.subtitle, ft.Text):
                tile.subtitle.value = subtitle
            tile.selected = selected
            return tile
        tile = ft.ListTile(
            title=ft.Text(title, theme_style=ft.TextThemeStyle.BODY_MEDIUM, color=ft.Colors.ON_SURFACE),
            subtitle=ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
            trailing=ft.Icon(ft.Icons.CHEVRON_RIGHT),
            selected=selected,
            min_height=tokens.SIZES["hit_target"],
            dense=True,
            on_click=lambda e, sid=first: self.open_section(sid),
            key=f"settings-section-{first}",  # the first section's own key: drivers that tapped it still open it
        )
        self.section_tiles[first] = tile
        return tile

    def _section_tile(self, section: SectionInfo) -> ft.ListTile:
        from glossarion_mobile.ui.settings.merged_tabs import merged_tabs

        merged = merged_tabs(section.id)
        if merged is not None:
            tile = self._merged_tile(*merged)
            if tile is not None:
                return tile
        subtitle = self._count_subtitle([section])
        tile = self.section_tiles.get(section.id)
        if tile is not None:
            if isinstance(tile.subtitle, ft.Text):
                tile.subtitle.value = subtitle
            tile.selected = section.id == self.selected_section
            return tile
        try:
            build_route("settings.section", {"section": section.id})
            routable = True
        except RouteError:
            routable = False
        tile = ft.ListTile(
            selected_tile_color=ft.Colors.SECONDARY_CONTAINER,
            shape=ft.RoundedRectangleBorder(radius=tokens.RADII["chip"]),
            title=ft.Text(section.title, theme_style=ft.TextThemeStyle.BODY_MEDIUM, color=ft.Colors.ON_SURFACE),
            subtitle=(ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
                      if routable else reason_subtitle(ReasonChip(reason="Unsupported section id"), subtitle)),
            trailing=ft.Icon(ft.Icons.CHEVRON_RIGHT) if routable else None,
            disabled=not routable,
            selected=section.id == self.selected_section,
            min_height=tokens.SIZES["hit_target"],
            dense=True,
            on_click=lambda e, sid=section.id: self.open_section(sid),
            key=f"settings-section-{section.id}",
        )
        self.section_tiles[section.id] = tile
        return tile

    def _route_tile(self, spec: RouteSpec) -> ft.ListTile:
        shipped = spec.name in self.implemented
        tile = ft.ListTile(
            title=ft.Text(spec.title, theme_style=ft.TextThemeStyle.BODY_MEDIUM, color=ft.Colors.ON_SURFACE),
            leading=ft.Icon(icon_data(_ROUTE_ICONS.get(spec.name, "CHEVRON_RIGHT")), size=20),
            subtitle=None if shipped else reason_subtitle(ReasonChip(reason=unavailable_reason(spec))),
            trailing=ft.Icon(ft.Icons.CHEVRON_RIGHT) if shipped else None,
            min_height=tokens.SIZES["hit_target"],
            dense=True,
            on_click=lambda e, name=spec.name: self.navigate(name),
            key=f"hub-{spec.name}",
        )
        self.tiles[spec.name] = tile  # HubScreen API
        self.route_tiles[spec.name] = tile
        return tile

    def _listed_keys(self, section: SectionInfo) -> list:
        """The settings the section's page lists (available on mobile and not read-only)."""
        return [key for key in section.keys
                if key != "auto_update_check" and (spec := self.ctx.schema.spec(key)) is not None
                and listed_setting(self.ctx, spec)]

    def _inline_tile(self, key: str) -> Optional[SettingTile]:
        """The shared settings tile of an ``INLINE_SECTIONS`` setting (label, state, ⓘ as on a section page)."""
        spec = self.ctx.schema.spec(key)
        if spec is None:
            return None
        try:
            tile = make_tile(spec, self.ctx, config=EffectiveConfig(self.ctx.store))
        except Exception:
            import logging

            logging.getLogger("glossarion.settings").exception("building the %s tile failed", key)
            return None
        self.inline_tiles[key] = tile
        return tile

    @staticmethod
    def _has_pools(section: SectionInfo) -> bool:
        from glossarion_mobile.ui.settings.section_page import SECTION_POOL_KEYS

        return bool(SECTION_POOL_KEYS.get(section.id))

    def group_cards(self) -> list[ft.Control]:
        # Keep the mounted imperative controls alive across config/save refreshes.
        # Replacing keyed cards makes Flet reconcile their children as frozen;
        # the new tab handler then crashes when it mutates its captured Tabs.
        if self._group_cards is not None:
            for _, sections in self.ctx.schema.groups():
                for section in sections:
                    if section.id in self.section_tiles:
                        self._section_tile(section)
            for tile in self.inline_tiles.values():
                tile.refresh(push=False)
            return self._group_cards
        self.section_tiles = {}
        self.route_tiles = {}
        self.inline_tiles = {}
        groups: dict[str, list[ft.Control]] = {}
        inline: dict[str, list[ft.Control]] = {}  # shown after the group's pages
        translation: dict[str, ft.Control] = {}
        names: list[str] = []
        section_ids = set()
        from glossarion_mobile.ui.settings.merged_tabs import merged_tabs

        merged_seen: set = set()  # merged pages already listed (by their first tab)
        for group, sections in self.ctx.schema.groups():
            for section in sections:
                section_ids.add(section.id)
                if section.id == "keys.pools" and "settings.keys" in self.implemented:
                    continue  # the dedicated API keys screen owns these controls
                listed = self._listed_keys(section)
                if not listed and not self._has_pools(section):
                    continue  # nothing to change here (Direct Text: edited in Chat settings): not listed
                if section.id in INLINE_SECTIONS and len(listed) == 1 and not self._has_pools(section):
                    tile = self._inline_tile(listed[0])
                    if tile is not None:  # the switch itself, no one-row page (Debug Controls)
                        inline.setdefault(group, []).append(tile.control)
                        names.append(group)
                        continue
                if merged_tabs(section.id) is not None:
                    # a tab of a merged page: the page's one row (``_merged_tile``), listed once
                    first = _tile_section(section.id)
                    if first in merged_seen:
                        continue
                    merged_seen.add(first)
                tile = self._section_tile(section)
                if group == "Translation":
                    translation[section.id] = tile
                else:
                    groups.setdefault(group, []).append(tile)
                names.append(group)
        for spec in self.children():
            slug = spec.pattern.rsplit("/", 1)[-1]
            if slug in section_ids or ROUTE_SECTIONS.get(slug) in section_ids:  # a schema section covers it
                continue
            group = self.route_group(spec)
            tile = self._route_tile(spec)
            if group == "Translation":
                translation[spec.name] = tile
            else:
                groups.setdefault(group, []).append(tile)
            names.append(group)
        if translation:
            groups["Translation"] = [self._translation_tabs(translation)]
        for group, controls in inline.items():
            groups.setdefault(group, []).extend(controls)
        self.group_titles = ordered_groups(names)
        self._group_cards = [
            SectionCard(title=group, children=groups[group], key=f"settings-group-{group}", divided=True)
            for group in self.group_titles
        ]
        for group, card in zip(self.group_titles, self._group_cards):
            if group == "General":
                for tile in card.children:
                    if isinstance(tile, ft.ListTile):
                        tile.min_vertical_padding = 0
        md = self.md
        if md is not None and md.two_pane:
            self._nav_style(True)
        return self._group_cards

    def _translation_tabs(self, tiles: dict[str, ft.Control]) -> ft.Tabs:
        panels = {title: [tiles.pop(key) for key in keys if key in tiles]
                  for title, keys in TRANSLATION_TABS.items()}
        panels["Run"].extend(tiles.values())
        titles = [title for title, rows in panels.items() if rows]
        if self.translation_tab not in titles:
            self.translation_tab = titles[0]
        # the same inset separators as the other group cards' rows (owner 2026-12-07: the tabs had no borders)
        body = ft.Column(divided(panels[self.translation_tab]), spacing=0, tight=True)

        def select(event: Any) -> None:
            # The tap carries its index even before Flutter syncs the Tabs selection.
            index = event.data
            if not isinstance(index, int) or not 0 <= index < len(titles):
                return
            if titles[index] == self.translation_tab:
                return
            self.translation_tab = titles[index]
            tabs.selected_index = index
            body.controls = divided(panels[self.translation_tab])
            self.ctx.push(tabs)

        bar = ft.TabBar(tabs=[ft.Tab(label=title) for title in titles], scrollable=True, on_click=select,
                        divider_color=SEPARATOR, tab_alignment=ft.TabAlignment.START)
        tabs = ft.Tabs(length=len(titles), selected_index=titles.index(self.translation_tab),
                       content=ft.Column([bar, body], spacing=0, tight=True), key="settings-translation-tabs")
        return tabs

    # ---- lifecycle ---------------------------------------------------------------------------

    def did_show(self) -> None:
        if self._unsubs:
            return
        self._unsubs = [
            self.ctx.store.observe_all(lambda key, value: self.ctx.on_ui(self._on_config_change)),
            self.ctx.store.observe_saves(lambda ok, error: self.ctx.on_ui(self._on_saved)),
        ]

    def dispose(self) -> None:
        for unsub in self._unsubs:
            unsub()
        self._unsubs = []
        if self.md is not None:
            self.md.dispose()  # the section page in the detail pane

    def apply_size_class(self, size_class: Any) -> None:
        """Two panes at >= 1200 dp; narrower, the list alone (a shown section is closed)."""
        if self.md is None:
            return
        wide = is_wide(size_class)
        if not wide:
            self.md.clear_detail()
            self.md.set_footer(None)
            self._select(None)
        self._nav_style(wide)
        if wide:
            self.md.set_master_width(master_width(size_class, surface.main_width(self.ctx.page)))
        self.md.set_two_pane(wide)
        self.ctx.push(*(self._group_cards or []))

    def _on_config_change(self) -> None:
        if hasattr(self, "content") and not self.search.active:  # posted to a screen whose body was never built
            self.refresh()

    def refresh_all(self) -> None:
        if hasattr(self, "content"):
            if self.search.active:
                self.search.refresh()
            else:
                self.refresh()

    def _on_saved(self) -> None:
        if not hasattr(self, "notices"):  # posted to a screen whose body was never built
            return
        self.notices.controls = self._notice_controls()
        self.notices.visible = bool(self.notices.controls)
        self.ctx.push(self.notices)
        self._refresh_footer()

    # ---- desktop footer (the compact reference) ------------------------------------------------

    def _footer(self, page: Any) -> ft.Control:
        """The bar under a section page: the save state left, Backups and Reset section right."""
        self.footer_status = ft.Text("", size=12, color=ft.Colors.ON_SURFACE_VARIANT, expand=True,
                                     key="settings-footer-status")
        buttons: list[ft.Control] = []
        if "settings.backup" in self.implemented:
            buttons.append(ft.OutlinedButton(content="Backups", icon=ft.Icons.SETTINGS_BACKUP_RESTORE,
                                             on_click=lambda e: self.navigate("settings.backup"),
                                             key="settings-footer-backups"))
        reset = getattr(page, "_on_reset_section", None)
        if callable(reset):
            buttons.append(ft.OutlinedButton(content="Reset section", icon=ft.Icons.RESTART_ALT,
                                             on_click=lambda e: reset(e), key="settings-footer-reset"))
        self._refresh_footer(push=False)
        return ft.Row([self.footer_status, *buttons], spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER)

    def _refresh_footer(self, push: bool = True) -> None:
        status = getattr(self, "footer_status", None)
        if status is None:
            return
        error = self.ctx.store.save_error
        status.value = error or "Auto-saved"
        status.color = ft.Colors.ERROR if error else ft.Colors.ON_SURFACE_VARIANT
        if push:
            self.ctx.push(status)

    # ---- navigation / actions ---------------------------------------------------------------

    def open_section(self, section_id: str) -> Optional[str]:
        if self._show_section(section_id):
            return build_route("settings.section", {"section": section_id})
        return self.ctx.go("settings.section", {"section": section_id})

    def open_hit(self, hit: SearchHit) -> Optional[str]:
        if hit.key == "auto_update_check":
            return self.ctx.go("settings.updates")
        if hit.section_id in INLINE_SECTIONS:  # the switch is on this list: leave the search, show it
            self.search.clear()
            if hit.key in self.inline_tiles:
                self.ctx.spawn(self.focus_inline(hit.key))
            return build_route("settings")
        if self._show_section(hit.section_id, hit.key):
            return build_route("settings.section", {"section": hit.section_id}, fragment=hit.key)
        return self.ctx.open_setting(hit.section_id, hit.key)

    async def focus_inline(self, key: str, *, settle: float = 0.05) -> bool:
        """Scroll the home list to the inline setting ``key`` and highlight it (as a section page does)."""
        from glossarion_mobile.ui.settings.section_page import HIGHLIGHT_SECONDS

        tile = self.inline_tiles.get(key)
        if tile is None:
            return False
        await asyncio.sleep(settle)  # the client builds the group cards first
        try:
            await self.content.scroll_to(scroll_key=ft.ScrollKey(key), duration=300)
        except Exception:  # not mounted (yet) / client gone
            pass
        tile.set_highlight(True)
        try:
            await asyncio.sleep(HIGHLIGHT_SECONDS)
        finally:
            tile.set_highlight(False)
        return True

    def _show_section(self, section_id: str, key: Optional[str] = None) -> bool:
        """Wide screens: the section page in the detail pane (False: navigate instead)."""
        md = self.md
        if md is None or not md.two_pane:
            return False
        try:
            match = parse_route(build_route("settings.section", {"section": section_id}, fragment=key))
        except RouteError:
            return False
        if match is None:
            return False
        page = self._section_screen(match)
        if page is None:
            from glossarion_mobile.ui.settings.section_page import SectionPage

            page = SectionPage(match, self.ctx)
        body = page.get_body()
        if getattr(page, "content_width", "capped") != "full":  # the section's cards stay centred, never edge to edge
            # the offset follows the categories pane, which grows with the window (MasterDetail fluid); the cards
            # grow a little with a wide detail pane too, never edge to edge
            cap = FluidCap(tokens.SIZES["settings_page_max"], SETTINGS_PAGE_SHARE, tokens.SIZES["settings_page_max_wide"])
            self.detail_box = MaxWidthBox(body, cap, room="main",
                                          offset=lambda md=md: md.master_width,
                                          available=surface.main_width(self.ctx.page))
            body = self.detail_box.control
        if not md.show_detail(page.title, body, actions=page.actions(), owner=page, on_close=page.dispose):
            return False
        md.set_footer(self._footer(page))
        self.detail_page = page
        self._select(section_id)
        page.did_show()
        return True

    def _section_screen(self, match: RouteMatch) -> Any:
        """A feature's own screen for this section (``section_screen_for``: the Glossary Manager tabs with
        their mode row / profile bars / links, the Endpoints page), else None (a plain SectionPage)."""
        return section_screen_for(self.ctx, match)

    def _select(self, section_id: Optional[str]) -> None:
        """Highlight the section shown in the detail pane."""
        self.selected_section = section_id
        changed = []
        wanted = _tile_section(section_id) if section_id is not None else None
        for sid, tile in self.section_tiles.items():
            selected = sid == wanted
            if bool(tile.selected) != selected:
                tile.selected = selected
                changed.append(tile)
        if changed:
            self.ctx.push(*changed)

    async def _on_save_now(self, e: Any = None) -> bool:
        wrote = await self.ctx.run_io(self.ctx.store.flush)
        error = self.ctx.store.save_error
        if error or not wrote:
            self.ctx.say(error or "No unsaved changes")
        self._on_saved()
        return bool(wrote)

    async def _on_backup(self, e: Any = None) -> Optional[str]:
        try:
            path = await self.ctx.run_io(self.ctx.store.backup_now)
        except Exception as exc:
            self.ctx.say(f"Backup failed: {exc}")
            return None
        if not path:
            self.ctx.say("Nothing to back up yet: config.json has not been written")
        return path

    def _on_profiles(self, e: Any = None) -> Any:
        if "settings.profiles" in self.implemented:
            return self.ctx.go("settings.profiles")
        sheet = InfoSheet(title="Move Profiles", body=_PROFILES_DETAIL)
        if self.ctx.page is not None:
            sheet.show(self.ctx.page)
        return sheet
