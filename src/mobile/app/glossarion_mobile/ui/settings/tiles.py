"""Schema-bound setting tiles (UI_SPEC §5.7).

One tile per ``SettingSpec``; ``make_tile`` picks the class from
``model.tile_kind``: SwitchTile · NumberTile · SliderTile · SegmentedTile ·
DropdownTile · TextTile · PromptTile (opens ``PromptEditor``) · SecretTile ·
PathTile · ListSettingTile · JsonTile; ``active_profile`` is a ProfileTile (the desktop
profile combo over the shared profile listing).

Common anatomy: label + "modified" dot, one help line, the effective value
(the stored value, else the schema default marked "· default"; defaults are
display-only and never written), badges (locked purple 🔒 reason, a
``ReasonChip`` when ``is_available`` says no, "not used" when a
``visible_if`` rule is off), ⓘ opening an ``InfoSheet`` with the full help,
key, env names, default and recorded desktop discrepancies; long-press resets
to default (removes the key, with Undo). A zero-size marker at the top of the
tile carries ``key=ft.ScrollKey(<config key>)`` so search can ``scroll_to`` it
(``components.scroll_anchor``: never the tile itself, whose field would lose focus).

Edits go through ``SchemaAccess.coerce`` and ``MobileConfigStore.set``; a
validation error is shown under the tile and nothing is stored.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Iterator, Optional

import flet as ft

from glossarion_mobile.state.config_store import MISSING, MobileConfigStore
from glossarion_mobile.state.setting_writes import (
    CONTEXT_MODE_KEY,
    CONTEXT_MODE_WRITES,
    EXTRACTION_KEY,
    MOBILE_STREAMING_DEFAULT,
    PROFILE_KEY,
    RELATIONS_FRESH_DEFAULT_KEYS,
    RELATIONS_MOBILE_DEFAULT_TEXT,
    RELATIONS_TRACKER_KEY,
    RULE_KEYS,
    STREAMING_KEY,
    STREAMING_KEYS,
    STREAMING_WRITES,
    context_mode_of,
    effective_streaming_values,
    relations_follows_model,
    reset_relations_toggle,
    reset_streaming,
    restore_relations_toggle,
    streaming_states,
    streaming_summary,
    with_mobile_streaming_defaults,
    write_setting,
)
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.context_menu import context_menu
from glossarion_mobile.ui.components.field_commit import commit_on_blur
from glossarion_mobile.ui.components.info_sheet import InfoSheet
from glossarion_mobile.ui.components.reason_chip import ReasonChip
from glossarion_mobile.ui.components.scroll_anchor import anchored_column
from glossarion_mobile.ui.responsive import current_density
from glossarion_mobile.ui.settings.editors import (
    EntryTypePickerEditor,
    EntryTypesEditor,
    JsonEditor,
    ListEditor,
    MultiplierEditor,
    PathEditor,
    SECRET_STORAGE_NOTE,
    PromptEditor,
    PromptPairEditor,
)
from glossarion_mobile.ui.settings.model import (
    ANTI_DUPLICATE_OFF,
    choice_options,
    config_path,
    env_names,
    help_line,
    label_for,
    plain_text,
    slider_params,
    spec_attr,
    spec_type,
    summarize,
    tile_kind,
)
from glossarion_mobile.ui.theme import HIT_TARGET, number_keyboard, semantic, toggle

__all__ = [
    "CountRangeTile",
    "DelayRangeTile",
    "DropdownTile",
    "EffectiveConfig",
    "GlossaryNamesTile",
    "IMPLIED_WRITES",
    "JsonTile",
    "ListSettingTile",
    "MIRRORS",
    "MOBILE_DEFAULT_TEXTS",
    "MOBILE_MINIMUMS",
    "MOBILE_READONLY_REASONS",
    "MODEL_KEY",
    "listed_setting",
    "ModelTile",
    "MultiplierGridTile",
    "NumberTile",
    "PathTile",
    "ProfileTile",
    "PromptTile",
    "SecretTile",
    "SegmentedTile",
    "SettingTile",
    "SliderTile",
    "StreamingTile",
    "SwitchTile",
    "TILE_CLASSES",
    "TextTile",
    "make_tile",
]

log = logging.getLogger("glossarion.settings")

HIGHLIGHT = ft.Colors.with_opacity(0.14, ft.Colors.PRIMARY)



#: The global model (Model & API): a searchable ModelPicker, written through ``setting_writes`` like the model menu.
MODEL_KEY = "model"

#: The −/+ step of token budgets (owner 2026-10-20: steps of 1 were useless for output limits); other
#: whole numbers step by 1, decimals by 0.1.
TOKEN_STEP = 256
TOKEN_STEP_KEYS = frozenset({
    "max_output_tokens", "token_limit", "max_retry_tokens", "gpt_reasoning_tokens", "rolling_summary_max_tokens",
    "target_image_tokens", "qa_scanner_settings.ai_truncation_max_tokens",
    "manga_settings.manual_edit.manga_output_token_limit", "manga_settings.manual_edit.translate_this_text_tokens",
})

class EffectiveConfig(Mapping):
    """Read-only mapping of effective values (stored, else display default) for rule evaluation."""

    def __init__(self, store: MobileConfigStore) -> None:
        self.store = store

    def __getitem__(self, key: str) -> Any:
        if self.store.has(key):
            return self.store.get(key)
        value = self.store.default_for(key)
        if value is None:
            raise KeyError(key)
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(self.store.keys())

    def __len__(self) -> int:
        return len(self.store)


def _parse_number(raw: Any, kind: str) -> Any:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return int(raw) if kind == "int" and float(raw).is_integer() else raw
    text = str(raw or "").strip().replace(",", "")
    if not text:
        raise ValueError("Enter a number")
    try:
        if kind == "int":
            number = float(text)
            if not number.is_integer():
                raise ValueError
            return int(number)
        return float(text)
    except ValueError:
        raise ValueError("Enter a whole number" if kind == "int" else "Enter a number") from None


_POOL_SLUGS: dict = {}

#: Number settings whose schema has no minimum (the desktop control is a free text field) but whose mobile
#: tiles never go below one (owner: a batch of 0 requests is no batch): the stepper, a typed value, apply.
#: Max previous descriptions: the desktop spin box's own minimum (-1 = all).
MOBILE_MINIMUMS: dict = {"batch_size": 1, "glossary_description_tracker_max": -1}

#: Keys the desktop writes together with another one (other_settings ``_on_use_toc_ncx_toggle``:
#: translate_toc_ncx always mirrors use_toc_ncx; ``_on_skip_title_tag_toggle`` keeps the inverse
#: legacy ``use_title``). key -> ((mirror key, transform), ...); the mirrors are read-only tiles.
MIRRORS: dict = {
    "use_toc_ncx": (("translate_toc_ncx", bool),),
    "skip_title_tag_translation": (("use_title", lambda value: not bool(value)),),
}


def _tts_endpoint_follows(value: Any) -> dict:
    """other_settings ``_on_openai_url_changed``: an Override API Endpoint ending in ``/audio/speech`` is
    also the TTS endpoint (OPENAI_TTS_ENDPOINT, which run_env prefers for TTS)."""
    text = str(value or "")
    return {"openai_tts_endpoint": text} if text.rstrip("/").endswith("/audio/speech") else {}


#: Keys whose desktop control conditionally writes another key with the value: key -> fn(value) ->
#: ``{other key: value}`` (written in the same store write; ``SettingTile.implied_writes``).
IMPLIED_WRITES: dict = {
    "openai_base_url": _tts_endpoint_follows,
}

#: The Video output mode's two settings, shared with Interactive Images' GIF mode: a pick in the Video mode tiles
#: counts as chosen for GIFs too (desktop Other Settings calls ``mark_video_chosen`` the same way).
VIDEO_CHOSEN_KEY = "interactive_images_video_chosen"
VIDEO_SHARED_KEYS = ("nanogpt_video_duration", "nanogpt_video_resolution")


def _video_chosen_follows(key: str, store: Any) -> dict:
    try:
        chosen = store.get((VIDEO_CHOSEN_KEY,), [])
    except Exception:
        chosen = []
    chosen = [chosen] if isinstance(chosen, str) else list(chosen or ())
    return {} if key in chosen else {VIDEO_CHOSEN_KEY: chosen + [key]}


def pool_slug_for(key: str) -> Optional[str]:
    """Route slug of the API-key pool stored under config ``key`` (``key_pool_service`` POOL_SPECS:
    multi_api_keys, fallback_keys, glossary_keys, ...), else None. Those lists hold keys: their
    tiles never show or edit them as raw JSON / plain strings (the Multi-Key Manager masks and
    validates them)."""
    mapping = _POOL_SLUGS.get("map")
    if mapping is None:
        mapping = {}
        try:
            from glossarion_mobile.ui.screens.keys import KeyBackend

            for spec in KeyBackend().pool_specs():
                config_key = str(getattr(spec, "config_key", "") or "")
                if config_key:
                    mapping[config_key] = spec.slug
        except Exception:
            log.debug("key pool lookup failed", exc_info=True)
        if mapping:  # cached once the shared pool list is known (retried otherwise)
            _POOL_SLUGS["map"] = mapping
    return mapping.get(str(key or ""))


#: Keys another mobile page edits with the desktop semantics, shown read-only here (mobile display only; the
#: desktop-shared list is ``settings_schema.READONLY_REASONS``): the raw JSON would bypass the desktop
#: ``save_profiles`` and could drop built-ins the desktop start-up does not re-add (Manga_*, Original, ...).
MOBILE_READONLY_REASONS = {"prompt_profiles": "Edited in Settings › Profiles & prompts"}

#: Settings whose mobile default differs from the desktop's and depends on the selected model: key -> (the
#: desktop tooltip's default sentence, left out of the info sheet; the info sheet's "Default:" text). The
#: Relations Tracker toggles: on, off while an on-device model is selected (``relations_default_for_model``).
MOBILE_DEFAULT_TEXTS = {key: ("Default OFF.", RELATIONS_MOBILE_DEFAULT_TEXT) for key in RELATIONS_FRESH_DEFAULT_KEYS}


def listed_setting(ctx: Any, spec: Any) -> bool:
    """A setting the Settings pages and search list: available on mobile and something the user can
    change here. Informational read-only tiles ("Follows Output mode", "Edited in Chat settings",
    the desktop's own disabled flags) are not listed (owner 2026-10-13: they only bloated the pages);
    an API-key pool tile stays (it opens its pool page)."""
    key = str(spec_attr(spec, "key", ""))
    if not ctx.schema.availability(key)[0]:
        return False
    if pool_slug_for(key):
        return True
    return not (spec_attr(spec, "readonly", "") or (len(config_path(spec)) == 1 and key in MOBILE_READONLY_REASONS))


class SettingTile:
    kind = "text"
    #: desktop windows (the desktop density): the editor sits right-aligned on the title's row (a compact
    #: number field, a dropdown), as in the owner's compact reference, instead of on its own row below
    inline_capable = False

    def __init__(self, spec: Any, ctx: Any, *, config: Optional[Mapping] = None,
                 include_dependencies: bool = True) -> None:
        self.spec = spec
        self.ctx = ctx
        self.key = str(spec_attr(spec, "key", ""))
        self.path = config_path(spec)  # nested settings live inside their parent object
        self.label = label_for(spec)
        self.help = help_line(spec)
        if "this computer" in self.help:  # "this device" on a phone
            import transcription_core

            self.help = transcription_core.here(self.help)
        self.config = config if config is not None else EffectiveConfig(ctx.store)
        self.include_dependencies = include_dependencies
        self.available, self.unavailable_reason = ctx.schema.availability(self.key)
        partial = getattr(ctx.schema, "partial_reason", None)
        self.partial_reason: Optional[str] = partial(self.key) if callable(partial) else None
        self.readonly_reason: Optional[str] = self.readonly()
        self.lock_reason: Optional[str] = None
        self.hidden_reason: Optional[str] = None
        self.error: Optional[str] = None
        self.highlighted = False
        self.editor: Any = None
        self._build()
        self.refresh(push=False)

    def readonly(self) -> Optional[str]:
        """Reason this tile only displays its value: the schema's ``readonly`` (a store another
        surface edits, a mirror the backend derives), an API-key pool (Settings › API keys), or a
        stored value whose type this tile cannot write back (a dict under a text tile)."""
        reason = str(spec_attr(self.spec, "readonly", "") or "")
        if reason:
            return reason
        if pool_slug_for(self.key):
            return "Edited in API keys"
        if len(self.path) == 1 and self.key in MOBILE_READONLY_REASONS:
            return MOBILE_READONLY_REASONS[self.key]
        return None

    # ---- value -------------------------------------------------------------------------

    @property
    def store(self) -> MobileConfigStore:
        return self.ctx.store

    def value(self) -> Any:
        return self.store.effective(self.path)

    def default(self) -> Any:
        return self.store.default_for(self.path)

    @property
    def stored(self) -> bool:
        return self.store.has(self.path)

    @property
    def editable(self) -> bool:
        return self.available and self.lock_reason is None and self.readonly_reason is None

    def follows_mobile_default(self) -> bool:
        """A Relations Tracker toggle the user never set, or Custom Fields as that toggle left them: the stored
        value is the mobile default of the selected model (``setting_writes.relations_follows_model``), shown as
        "· default", nothing to reset."""
        return relations_follows_model(self.store, self.path)

    def default_note(self) -> Optional[str]:
        note = getattr(self.ctx.schema, "default_note", None)
        return note(self.key) if note is not None else None

    def summary(self) -> str:
        value = self.value()
        if value is None and not self.stored:
            note = self.default_note()
            if note:
                return note[:1].upper() + note[1:]
        return summarize(value, self.kind, self.spec)

    # ---- building ------------------------------------------------------------------------

    def build_control(self) -> Optional[ft.Control]:
        """Trailing inline control (e.g. a Switch)."""
        return None

    def build_editor_row(self) -> Optional[ft.Control]:
        """Inline editor below the title (numbers, sliders, choices, text)."""
        return None

    def _build(self) -> None:
        dens = current_density()
        self.inline_editor = bool(self.inline_capable and dens.name == "desktop")
        self.inline_hint = ""  # an editor's min / max hint, shown after the help line when the editor is inline
        self.title_text = ft.Text(self.label, theme_style=ft.TextThemeStyle.BODY_MEDIUM, weight=ft.FontWeight.W_500)
        self.modified_dot = ft.Container(width=8, height=8, border_radius=4, bgcolor=ft.Colors.PRIMARY, visible=False,
                                         tooltip="Modified")
        self.help_text = ft.Text(self.help, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                 max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, visible=bool(self.help))
        self.value_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, max_lines=2,
                                  overflow=ft.TextOverflow.ELLIPSIS)
        self.badges = ft.Row([], spacing=6, wrap=True, run_spacing=4)
        self.error_text = ft.Text("", color=ft.Colors.ERROR, theme_style=ft.TextThemeStyle.BODY_SMALL, visible=False)
        self.info_button = ft.IconButton(icon=ft.Icons.INFO_OUTLINE, tooltip="About this setting",
                                         on_click=self.open_help, size_constraints=HIT_TARGET, icon_size=18)
        self.inline = self.build_control()
        self.editor_row = self.build_editor_row()
        if self.inline_hint:
            self.help_text.value = " · ".join(p for p in (self.help, self.inline_hint) if p)
            self.help_text.visible = True
        inline_editor = self.editor_row if self.inline_editor else None
        trailing = [c for c in (self.inline, inline_editor, self.info_button) if c is not None]
        self.list_tile = ft.ListTile(
            title=context_menu(ft.Row([ft.Container(content=self.title_text, expand=True), self.modified_dot],
                                      spacing=6, vertical_alignment=ft.CrossAxisAlignment.CENTER), self._on_long_press),
            subtitle=ft.Column([self.help_text, self.value_text, self.badges], spacing=2, tight=True),
            trailing=ft.Row(trailing, spacing=0, tight=True, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            on_click=self._on_tap,
            on_long_press=self._on_long_press,
            min_height=max(tokens.SIZES["hit_target"], dens.row_min),
            content_padding=ft.Padding.only(left=dens.row_h, right=4),
        )
        body: list[ft.Control] = [self.list_tile]
        if self.editor_row is not None and not self.inline_editor:
            body.append(ft.Container(content=self.editor_row,
                                     padding=ft.Padding.only(left=dens.row_h, right=dens.row_h, bottom=8)))
        body.append(ft.Container(content=self.error_text, padding=ft.Padding.only(left=dens.row_h, right=dens.row_h)))
        # the ScrollKey (search's scroll_to target) sits on a marker, not on the tile: Flet 1.0.3 re-keys a
        # ScrollKey'd widget on every build, which remounted the tile and closed the keyboard of its field
        # the tile has no surface of its own: it is a row of a bordered SectionCard (thin dividers between rows)
        self.control = ft.Container(
            content=anchored_column(self.key, body, horizontal_alignment=ft.CrossAxisAlignment.START),
            border_radius=tokens.RADII["tile"],
        )

    # ---- state ---------------------------------------------------------------------------

    def _evaluate_rules(self) -> None:
        try:
            self.lock_reason = self.ctx.schema.lock_reason(
                self.spec, self.config, include_dependencies=self.include_dependencies
            )
            self.hidden_reason = self.ctx.schema.hidden_reason(self.spec, self.config)
            if not self.lock_reason and self.key.startswith("qa_scanner_settings.sdlxliff_"):
                from glossarion_mobile.state.config_store import QA_SDLXLIFF_CHECK
                from glossarion_mobile.ui.settings.qa_layout import SDLXLIFF_TAG_FIELDS

                if self.key in SDLXLIFF_TAG_FIELDS and not self.store.effective(QA_SDLXLIFF_CHECK):
                    self.lock_reason = "Turn on SDLXLIFF tag checks first"
        except Exception:
            log.debug("rule evaluation failed for %s", self.key, exc_info=True)
            self.lock_reason = self.hidden_reason = None

    def _badge_controls(self) -> list[ft.Control]:
        out: list[ft.Control] = []
        if not self.available:
            out.append(ReasonChip(reason=self.unavailable_reason or "Not available on mobile",
                                  detail=f"{self.label}: {self.unavailable_reason or 'not available on mobile'}. "
                                         "Its config.json value is kept untouched."))
        if self.lock_reason and self.lock_reason != ANTI_DUPLICATE_OFF:
            color = semantic("locked", False)
            out.append(
                ft.Container(
                    content=ft.Row([ft.Icon(ft.Icons.LOCK, size=12, color=color),
                                    ft.Text(self.lock_reason, theme_style=ft.TextThemeStyle.LABEL_SMALL, color=color)],
                                   spacing=4, tight=True),
                    padding=ft.Padding.symmetric(horizontal=6, vertical=2),
                    border=ft.Border.all(1, color),
                    border_radius=tokens.RADII["chip"],
                    tooltip=self.lock_reason,
                )
            )
        if self.readonly_reason and self.available:
            out.append(ReasonChip(reason=self.readonly_reason))
        if self.partial_reason and self.available:
            out.append(ReasonChip(reason=self.partial_reason,
                                  detail=f"{self.label}: {self.partial_reason}. The desktop value is kept untouched."))
        if self.hidden_reason and self.available:
            out.append(ReasonChip(reason=self.hidden_reason))
        return out

    def refresh_value(self) -> None:
        """Kind-specific: copy the effective value into the inline control."""

    def edited(self) -> bool:
        """The tile's text field holds something the user typed and has not submitted yet: its text is not
        what ``refresh_value`` last showed. A field nobody touched is never written back, so a value it
        showed before the setting changed elsewhere (Settings, another card) cannot undo that change
        (owner 2026-10-20: Resume put the old temperature back)."""
        field = getattr(self, "field", None)
        return field is not None and (field.value or "") != getattr(self, "shown_text", None)

    def refresh(self, push: bool = True) -> None:
        self._evaluate_rules()
        editable = self.editable
        text = self.summary()
        following = self.follows_mobile_default()
        stored = self.stored and not following  # a value that follows the model is the default, not a choice
        noted = not stored and self.value() is None and bool(self.default_note())
        self.value_text.value = text if (stored or noted) else f"{text} · default"
        self.value_text.color = ft.Colors.PRIMARY if stored and editable else ft.Colors.ON_SURFACE_VARIANT
        self.modified_dot.visible = not following and self.store.is_modified(self.path)
        self.title_text.color = ft.Colors.ON_SURFACE if editable else ft.Colors.ON_SURFACE_VARIANT
        self.badges.controls = self._badge_controls()
        self.badges.visible = bool(self.badges.controls)
        for control in (self.inline, self.editor_row):
            if control is not None:
                control.disabled = not editable
        self.refresh_value()
        if push:
            self.ctx.push(self.control)

    def set_error(self, message: Optional[str]) -> None:
        self.error = message or None
        self.error_text.value = message or ""
        self.error_text.visible = bool(message)
        self.ctx.push(self.error_text)

    def set_highlight(self, on: bool) -> None:
        self.highlighted = on
        self.control.bgcolor = HIGHLIGHT if on else None
        self.ctx.push(self.control)

    # ---- editing ---------------------------------------------------------------------------

    def parse(self, raw: Any) -> Any:
        return raw

    def apply(self, raw: Any) -> bool:
        """Coerce and store ``raw``; returns False (and shows the error) when invalid or not editable."""
        if not self.editable:
            return False
        try:
            value = self.ctx.schema.coerce(self.key, self.parse(raw))
        except ValueError as exc:
            self.set_error(str(exc) or "Invalid value")
            self.refresh_value()
            self.ctx.push(self.control)
            return False
        if self.error:
            self.set_error(None)
        try:
            extra = self.implied_writes(value)
            if extra:  # keys the desktop control writes together with this one, in one store write
                self.store.set_many({self.path: value, **extra})
            elif len(self.path) == 1 and (self.key in RULE_KEYS or self.key in (
                    PROFILE_KEY, EXTRACTION_KEY, MODEL_KEY, *RELATIONS_FRESH_DEFAULT_KEYS)):
                # the desktop control's side effects (output-mode flags, glossary-mode toggles,
                # thoughts lock, target-language fan-out, profile extraction method, the On-device
                # translation profile of the extraction method, the Relations Tracker's custom field;
                # a Relations Tracker toggle set by hand stops following the model; the global model's
                # On-device profiles and batch size, as the model menu sets it)
                write_setting(self.store, self.key, value)
            else:
                self.store.set(self.path, value)
        except ValueError as exc:  # e.g. the parent of a nested setting is not an object
            self.set_error(str(exc))
            return False
        for mirror, transform in MIRRORS.get(self.key, ()):
            try:
                self.store.set((mirror,), transform(value))
            except Exception:
                log.debug("mirroring %s -> %s failed", self.key, mirror, exc_info=True)
        self.refresh()
        return True

    def implied_writes(self, value: Any) -> dict:
        """Other config keys this tile's control writes with ``value`` (``IMPLIED_WRITES``; none by default)."""
        rule = IMPLIED_WRITES.get(self.key) if len(self.path) == 1 else None
        extra = dict(rule(value) or {}) if rule is not None else {}
        if len(self.path) == 1 and self.key in VIDEO_SHARED_KEYS:
            extra.update(_video_chosen_follows(self.key, self.store))
        return extra

    def save_from_editor(self, value: Any) -> Optional[str]:
        return None if self.apply(value) else (self.error or "Invalid value")

    def reset(self) -> bool:
        if not self.editable or not self.stored:
            return False
        if len(self.path) == 1 and self.key in RELATIONS_FRESH_DEFAULT_KEYS:
            # the mobile default follows the selected model (setting_writes.relations_default_for_model)
            before = reset_relations_toggle(self.store, self.key)
            self.refresh()
            if before:
                self.ctx.say(f"{self.label} reset to default", "Undo",
                             lambda: (restore_relations_toggle(self.store, before), self.refresh()))
            return True
        old = self.store.get(self.path, MISSING)
        self.store.unset(self.path)
        self.refresh()
        if old is not MISSING:
            self.ctx.say(f"{self.label} reset to default", "Undo", lambda: (self.store.set(self.path, old), self.refresh()))
        return True

    def activate(self) -> Any:
        """Tap on an editable tile (kind-specific)."""
        return None

    def _on_tap(self, e: Any = None) -> Any:
        if not self.editable:
            return self.open_help()
        return self.activate()

    def _on_long_press(self, e: Any = None) -> None:
        if self.stored and self.editable:
            self.reset()
        else:
            self.open_help()

    def help_body(self) -> str:
        lines: list[str] = []
        tooltip = plain_text(spec_attr(self.spec, "tooltip", ""))
        mobile_default = MOBILE_DEFAULT_TEXTS.get(self.key) if len(self.path) == 1 else None
        if mobile_default:  # the desktop tooltip's own "Default OFF." is the desktop's default, not this one
            tooltip = tooltip.replace(mobile_default[0], "").rstrip()
        if tooltip:
            lines.append(tooltip)
        lines.append("Config key: " + (" › ".join(self.path) if len(self.path) > 1 else self.key))
        names = env_names(self.spec)
        if names:
            lines.append("Environment: " + ", ".join(names))
        default = self.default()
        if mobile_default:
            lines.append("Default: " + mobile_default[1])
        elif self.kind != "secret" and default is not None:
            lines.append("Default: " + summarize(default, self.kind, self.spec))
        elif default is None and self.default_note():
            lines.append(f"Default: {self.default_note()}.")
        if not self.stored:
            lines.append("Not stored in config.json yet: the default applies, exactly like a fresh desktop install.")
        if not self.available:
            lines.append(f"Unavailable: {self.unavailable_reason or 'not available on mobile'}.")
        if self.readonly_reason:
            lines.append(f"{self.readonly_reason}.")
        if self.lock_reason:
            lines.append(f"Locked: {self.lock_reason}.")
        for note in spec_attr(self.spec, "discrepancies", ()) or ():
            lines.append(f"Desktop note: {note}")
        return "\n\n".join(lines)

    def open_help(self, e: Any = None) -> InfoSheet:
        actions: list[ft.Control] = []
        if self.stored and self.editable and not self.follows_mobile_default():
            actions.append(ft.TextButton(content="Reset to default", icon=ft.Icons.RESTART_ALT,
                                         on_click=lambda ev: (sheet.close(), self.reset())))
        sheet = InfoSheet(title=self.label, body=self.help_body(), actions=actions)
        if self.ctx.page is not None:
            sheet.show(self.ctx.page)
        return sheet


class SwitchTile(SettingTile):
    kind = "switch"

    def build_control(self) -> Optional[ft.Control]:
        self.switch = toggle(value=False, on_change=self._on_switch)
        return self.switch

    def refresh_value(self) -> None:
        self.switch.value = bool(self.value())

    def _on_switch(self, e: Any = None) -> None:
        value = bool(getattr(getattr(e, "control", None), "value", self.switch.value))
        self.apply(value)

    def activate(self) -> Any:
        return self.apply(not bool(self.value()))


class NumberTile(SettingTile):
    kind = "number"
    inline_capable = True

    @property
    def number_kind(self) -> str:
        return "int" if spec_type(self.spec) == "int" else "float"

    def bounds(self) -> tuple[Optional[float], Optional[float]]:
        def num(v: Any) -> Optional[float]:
            try:
                return None if v is None or isinstance(v, bool) else float(v)
            except (TypeError, ValueError):
                return None

        low = num(spec_attr(self.spec, "minimum", None))
        if low is None:
            low = num(MOBILE_MINIMUMS.get(self.key))
        return low, num(spec_attr(self.spec, "maximum", None))

    def build_editor_row(self) -> Optional[ft.Control]:
        low, high = self.bounds()
        hint = " · ".join(p for p in (f"min {summarize(low, 'number')}" if low is not None else "",
                                      f"max {summarize(high, 'number')}" if high is not None else "") if p)
        self.field = commit_on_blur(ft.TextField(
            color=ft.Colors.ON_SURFACE,
            value="", dense=True, width=110 if self.inline_editor else 150, keyboard_type=number_keyboard(),
            border_radius=tokens.RADII["field"], **({"text_align": ft.TextAlign.RIGHT} if self.inline_editor else {}),
        ), lambda _text: self._on_submit())
        self.minus = ft.IconButton(icon=ft.Icons.REMOVE, tooltip="Decrease", on_click=lambda e: self.step(-1),
                                   size_constraints=HIT_TARGET)
        self.plus = ft.IconButton(icon=ft.Icons.ADD, tooltip="Increase", on_click=lambda e: self.step(1),
                                  size_constraints=HIT_TARGET)
        controls: list[ft.Control] = [self.minus, self.field, self.plus]
        if self.inline_editor:  # on the title's row: the hint goes after the help line
            self.inline_hint = hint
            return ft.Row(controls, spacing=0, tight=True, vertical_alignment=ft.CrossAxisAlignment.CENTER)
        if hint:
            controls.append(ft.Text(hint, theme_style=ft.TextThemeStyle.LABEL_SMALL, color=ft.Colors.ON_SURFACE_VARIANT))
        return ft.Row(controls, spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True)

    def refresh_value(self) -> None:
        value = self.value()
        self.field.value = self.shown_text = "" if value is None else summarize(value, "number")

    def parse(self, raw: Any) -> Any:
        value = _parse_number(raw, self.number_kind)
        low, high = self.bounds()
        if low is not None and value < low:
            raise ValueError(f"Must be at least {summarize(low, 'number')}")
        if high is not None and value > high:
            raise ValueError(f"Must be at most {summarize(high, 'number')}")
        return value

    def step(self, direction: int) -> bool:
        current = self.value()
        try:
            base = _parse_number(current, self.number_kind) if current not in (None, "") else 0
        except ValueError:
            base = 0
        delta = (TOKEN_STEP if self.key in TOKEN_STEP_KEYS else 1) if self.number_kind == "int" else 0.1
        value = base + direction * delta
        if self.number_kind == "float":
            value = round(value, 6)
        low, high = self.bounds()
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        if self.number_kind == "int":
            value = int(value)
        return self.apply(value)

    def _on_submit(self, e: Any = None) -> None:
        text = self.field.value or ""
        if (not self.edited() or text.strip() == summarize(self.value(), "number")) and not self.error:
            return
        self.apply(text)


#: API call delay tiles: the field takes a delay ("5") or a range ("5-7": each call waits a random time
#: between the two), like the desktop field. The min stays the numeric setting; the max is stored under
#: ``<key>_max`` ('' = a fixed delay). Parse / format / storage rules: ``settings_rules`` (shared with the
#: desktop). config key -> the value a blank or negative entry means (None = no inherit: the main delay;
#: -1 = the QA dialog's "use the global delay").
DELAY_KEY = "delay"
DELAY_RANGE_KEYS: dict = {DELAY_KEY: None, "qa_scanner_settings.ai_truncation_api_call_delay": -1.0}


def _delay_rules() -> Any:
    try:
        import settings_rules
    except Exception:
        log.debug("settings_rules unavailable", exc_info=True)
        return None
    return settings_rules


class DelayRangeTile(NumberTile):
    """A delay setting whose field takes '5' or a range '5-7' (no steppers: a range has two ends)."""

    @property
    def inherit(self) -> Optional[float]:
        return DELAY_RANGE_KEYS.get(self.key)

    @property
    def max_path(self) -> tuple:
        return self.path[:-1] + (self.path[-1] + "_max",)

    def _parent_config(self) -> dict:
        """The dict holding the delay and its max (the config, or its qa_scanner_settings object)."""
        if len(self.path) == 1:
            snapshot = getattr(self.store, "snapshot", None)
            config = snapshot() if callable(snapshot) else {}
            return dict(config) if isinstance(config, dict) else {}
        parent = self.store.get(self.path[:-1])
        return dict(parent) if isinstance(parent, dict) else {}

    def build_editor_row(self) -> Optional[ft.Control]:
        hint = self.editor_hint()
        self.field = commit_on_blur(ft.TextField(
            color=ft.Colors.ON_SURFACE,
            value="", dense=True, width=150, keyboard_type=number_keyboard(),
            border_radius=tokens.RADII["field"],
        ), lambda _text: self._on_submit())
        return ft.Row([self.field, ft.Text(hint, theme_style=ft.TextThemeStyle.LABEL_SMALL,
                                           color=ft.Colors.ON_SURFACE_VARIANT)],
                      spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True)

    def field_text(self) -> str:
        rules = _delay_rules()
        leaf = self.path[-1]
        if rules is None:
            value = self.value()
            return "" if value is None else summarize(value, "number")
        config = self._parent_config()
        if len(self.path) == 1 and leaf not in config:
            return rules.delay_range_text(config)  # a new user: the 3-7 default range
        if leaf not in config and self.inherit is not None:
            config[leaf] = self.value()  # the schema default (-1 = the global delay)
        return rules.delay_field_text(config, leaf, inherit=self.inherit)

    def summary(self) -> str:
        text = self.field_text()
        if self.inherit is not None and text == summarize(self.inherit, "number"):
            return f"{text} (the global API call delay)"
        return f"{text} s (random in the range)" if "-" in text[1:] else f"{text} s"

    def refresh_value(self) -> None:
        self.field.value = self.shown_text = self.field_text()

    #: the grey text after the field
    hint = ""

    def editor_hint(self) -> str:
        return self.hint or ("-1 = global · or 5-7" if self.inherit is not None else "or a range like 5-7")

    def parse(self, raw: Any) -> Any:
        rules = _delay_rules()
        if rules is None:
            return super().parse(raw)
        values = rules.delay_field_values(raw, self.path[-1], inherit=self.inherit)
        if values is None:
            raise ValueError("Enter seconds (5) or a range (5-7)")
        return values

    def _on_submit(self, e: Any = None) -> None:
        text = self.field.value or ""
        if (not self.edited() or text.strip() == self.field_text()) and not self.error:
            return
        self.apply(text)

    def apply(self, raw: Any) -> bool:
        """Store the min and its range max ('' = fixed) in one write."""
        if not self.editable:
            return False
        try:
            values = self.parse(raw)
        except ValueError as exc:
            self.set_error(str(exc) or "Invalid value")
            self.refresh_value()
            self.ctx.push(self.control)
            return False
        if not isinstance(values, dict):
            return super().apply(raw)
        if self.error:
            self.set_error(None)
        leaf = self.path[-1]
        try:
            self.store.set_many({self.path: values[leaf], self.max_path: values[leaf + "_max"]})
        except ValueError as exc:
            self.set_error(str(exc))
            return False
        self.refresh()
        return True

    def reset(self) -> bool:
        """Long-press: the delay and its range max back to their defaults, with Undo."""
        if not self.editable or not (self.stored or self.store.has(self.max_path)):
            return False
        old = {path: self.store.get(path, MISSING) for path in (self.path, self.max_path)}
        for path in old:
            self.store.unset(path)
        self.refresh()

        def undo() -> None:
            for path, value in old.items():
                if value is not MISSING:
                    self.store.set(path, value)
            self.refresh()

        self.ctx.say(f"{self.label} reset to default", "Undo", undo)
        return True


#: Range fields of whole numbers that share the delay field (the same input forms, min + ``_max`` storage and
#: normalising: ``settings_rules.parse_delay_range(integers=True)``); blank is a value of its own.
SKIP_RANGE_KEY = "interactive_images_skip_range"
GIF_SKIP_RANGE_KEY = "interactive_images_gif_skip_range"
COUNT_RANGE_KEYS: tuple = (SKIP_RANGE_KEY, GIF_SKIP_RANGE_KEY)


def _images_core() -> Any:
    try:
        import interactive_images_core
    except Exception:
        log.debug("interactive_images_core unavailable", exc_info=True)
        return None
    return interactive_images_core


class CountRangeTile(DelayRangeTile):
    """Interactive Images' skip range: blank (every chapter), '3' (every 3rd chapter) or '3-7' (a random gap);
    the text, the values and the message are ``interactive_images_core``'s (shared with the desktop field)."""

    hint = "blank = every chapter · 3 · or 3-7"

    @property
    def inherit(self) -> Optional[float]:
        return None

    def field_text(self) -> str:
        core = _images_core()
        if core is None:
            value = self.value()
            return "" if value in (None, "") else str(value)
        return core.skip_range_text(self._parent_config(), self.key)

    def summary(self) -> str:
        text = self.field_text()
        if self.key == GIF_SKIP_RANGE_KEY and not text:
            return "Every chapter with GIFs, none with Mixed"
        if not text or text in ("0", "1"):
            return "Every chapter"
        if "-" in text[1:]:
            return f"A random gap of {text} chapters"
        return f"Every {text} chapters"

    def parse(self, raw: Any) -> Any:
        core = _images_core()
        if core is None:
            raise ValueError("Interactive Images is unavailable")
        values = core.skip_range_values(raw, self.key)
        if values is None:
            raise ValueError(core.SKIP_RANGE_INVALID)
        return values


class SliderTile(NumberTile):
    kind = "slider"

    def value(self) -> Any:
        value = super().value()
        if self.key == "logit_bias_strength":
            try:
                return abs(float(value))  # desktop accepts both signs in older profiles
            except (TypeError, ValueError):
                pass
        return value

    def build_editor_row(self) -> Optional[ft.Control]:
        low, high, divisions = slider_params(self.spec) or (0.0, 1.0, 10)
        self.slider = ft.Slider(min=low, max=high, divisions=divisions, value=low, label="{value}",
                                round=0 if self.number_kind == "int" else 2,
                                on_change=self._on_slide, on_change_end=self._on_slide_end, expand=True)
        self.slider_value = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_MEDIUM, width=56,
                                    text_align=ft.TextAlign.END)
        return ft.Row([self.slider, self.slider_value], spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER)

    def refresh_value(self) -> None:
        value = self.value()
        low, high, _divisions = slider_params(self.spec) or (0.0, 1.0, 10)
        try:
            number = float(value) if value is not None and not isinstance(value, bool) else low
        except (TypeError, ValueError):
            number = low
        self.slider.value = min(high, max(low, number))
        self.slider_value.value = summarize(value, "number") if value is not None else ""
        self.slider_value.color = ft.Colors.ON_SURFACE if self.editable else ft.Colors.ON_SURFACE_VARIANT

    def _slider_number(self, raw: Any) -> Any:
        number = float(raw)
        return int(round(number)) if self.number_kind == "int" else round(number, 4)

    def _on_slide(self, e: Any = None) -> None:
        raw = getattr(getattr(e, "control", None), "value", self.slider.value)
        self.slider_value.value = summarize(self._slider_number(raw), "number")
        self.ctx.push(self.slider_value)

    def _on_slide_end(self, e: Any = None) -> None:
        raw = getattr(getattr(e, "control", None), "value", self.slider.value)
        self.apply(self._slider_number(raw))

    def step(self, direction: int) -> bool:  # no steppers on sliders
        return False


class _ChoiceTile(SettingTile):
    def options(self) -> list[tuple[Any, str]]:
        options = choice_options(self.spec)
        value = self.value()
        if value is not None and value != "" and not any(o == value or str(o) == str(value) for o, _l in options):
            options = options + [(value, f"{value} (custom)")]
        return options

    def index_of(self, value: Any) -> Optional[int]:
        for index, (option, _label) in enumerate(self.options()):
            if option == value and type(option) is type(value):
                return index
        for index, (option, _label) in enumerate(self.options()):
            if str(option) == str(value):
                return index
        return None

    def choose(self, index: int) -> bool:
        options = self.options()
        if not 0 <= index < len(options):
            return False
        value = options[index][0]
        checker = getattr(self.ctx.schema, "value_availability", None)
        ok, reason = checker(self.key, value) if callable(checker) else (True, None)
        if not ok:  # e.g. a torch-only manga option on mobile: listed, never stored
            self.set_error(reason or "Not available on this device")
            self.refresh_value()
            self.ctx.push(self.control)
            return False
        return self.apply(value)


class SegmentedTile(_ChoiceTile):
    kind = "segmented"

    def build_editor_row(self) -> Optional[ft.Control]:
        self.segmented = ft.SegmentedButton(
            segments=[ft.Segment(value=str(i), label=ft.Text(label)) for i, (_v, label) in enumerate(self.options())],
            selected=[],
            allow_empty_selection=True,
            allow_multiple_selection=False,
            show_selected_icon=False,
            on_change=self._on_segment,
        )
        return ft.Row([self.segmented], scroll=ft.ScrollMode.AUTO)

    def refresh_value(self) -> None:
        options = self.options()
        if len(self.segmented.segments) != len(options):
            self.segmented.segments = [ft.Segment(value=str(i), label=ft.Text(label)) for i, (_v, label) in enumerate(options)]
        index = self.index_of(self.value())
        self.segmented.selected = [str(index)] if index is not None else []

    def _on_segment(self, e: Any = None) -> None:
        selected = list(getattr(getattr(e, "control", None), "selected", None) or self.segmented.selected or [])
        if selected:
            self.choose(int(selected[0]))


class DropdownTile(_ChoiceTile):
    kind = "dropdown"
    inline_capable = True

    def build_editor_row(self) -> Optional[ft.Control]:
        self.dropdown = ft.Dropdown(
            color=ft.Colors.ON_SURFACE,
            options=[], value=None, dense=True, expand=not self.inline_editor, enable_filter=True, editable=False,
            width=240 if self.inline_editor else None,
            border_radius=tokens.RADII["field"], on_select=self._on_dropdown,
        )
        return ft.Row([self.dropdown], tight=self.inline_editor)

    def refresh_value(self) -> None:
        self.dropdown.options = [ft.DropdownOption(key=str(i), text=label) for i, (_v, label) in enumerate(self.options())]
        index = self.index_of(self.value())
        self.dropdown.value = str(index) if index is not None else None

    def _on_dropdown(self, e: Any = None) -> None:
        value = getattr(getattr(e, "control", None), "value", None) or self.dropdown.value
        if value is not None:
            self.choose(int(value))


class VideoLanguageTile(DropdownTile):
    """Subtitles › Video language: the list of the run's questions."""

    def options(self) -> list[tuple[Any, str]]:
        from subtitle_settings import audio_languages

        return list(audio_languages())

    def summary(self) -> str:
        return dict(self.options()).get(self.value()) or super().summary()


class VideoContainerTile(DropdownTile):
    """Subtitles › Output container: "Same as input" says what an MP4 or WebM does to the style."""

    def _badge_controls(self) -> list[ft.Control]:
        import video_media

        out = super()._badge_controls()
        if self.value() == "same" and self.store.effective(("video_output_mode",)) != "files":
            color = semantic("warning", False)
            out.append(ft.Text("⚠️ " + video_media.STYLE_WARNING, theme_style=ft.TextThemeStyle.BODY_SMALL, color=color,
                               key="container-style-warning"))
        return out


class SubtitleOcrModelTile(DropdownTile):
    """Subtitles › Read with: the models of ``subtitle_ocr``; its last row asks for one from Hugging Face."""

    inline_capable = False
    CUSTOM = "custom"

    def options(self) -> list[tuple[Any, str]]:
        import subtitle_ocr

        return subtitle_ocr.model_choices(self.config) + [(self.CUSTOM, subtitle_ocr.CUSTOM_LABEL)]

    def summary(self) -> str:
        return dict(self.options()).get(self.value() or "auto") or super().summary()

    def build_editor_row(self) -> Optional[ft.Control]:
        import subtitle_ocr

        row = super().build_editor_row()
        self.custom_field = commit_on_blur(
            ft.TextField(color=ft.Colors.ON_SURFACE, value="", dense=True, visible=False, key="video-ocr-custom",
                         hint_text=subtitle_ocr.CUSTOM_HINT, border_radius=tokens.RADII["field"]),
            lambda _text: self.use_custom())
        return ft.Column([row, self.custom_field], spacing=6, tight=True)

    def refresh_value(self) -> None:
        super().refresh_value()
        self.custom_field.visible = False

    def choose(self, index: int) -> bool:
        import subtitle_ocr

        options = self.options()
        if not 0 <= index < len(options) or options[index][0] != self.CUSTOM:
            return super().choose(index)
        value, prefix = str(self.value() or ""), subtitle_ocr.CUSTOM_PREFIX
        self.custom_field.value = value[len(prefix):] if value.startswith(prefix) else ""
        self.custom_field.visible = True
        self.ctx.push(self.control)
        return False

    def use_custom(self) -> bool:
        import subtitle_ocr

        text = str(self.custom_field.value or "").strip()
        if not self.custom_field.visible:
            return False
        if not text:   # nothing typed: the choice of before
            self.refresh()
            return False
        try:
            return self.apply(subtitle_ocr.custom_choice(text))
        except subtitle_ocr.OcrError as exc:
            self.set_error(str(exc))
            self.ctx.push(self.control)
            return False


class VideoLanguagesTile(SettingTile):
    """Subtitles › Translate into: the languages to tick and drag into order, as in the "Video translation" question."""

    kind = "list"

    def summary(self) -> str:
        from subtitle_settings import languages_summary

        return languages_summary(self.config)

    def activate(self) -> Any:
        import subtitle_settings as ss
        from glossarion_mobile.ui.settings.subtitle_style_editor import VideoLanguagesEditor

        self.editor = VideoLanguagesEditor(
            self.ctx, title=self.label, languages=ss.language_choices(ss.load(self.config).languages),
            on_save=lambda ticked: self.save_from_editor(ss.kept_languages(self.config, ticked))).show()
        return self.editor


class SubtitleStyleTile(SettingTile):
    """Subtitles › Style: opens the style editor, which writes the four style settings together."""

    def values(self) -> dict:
        import subtitle_settings as ss

        return ss.style_values(ss.load(self.config))

    def summary(self) -> str:
        from subtitle_settings import style_summary

        return style_summary(self.values())

    @property
    def stored(self) -> bool:
        return any(self.store.has((key,)) for key in self.values())

    def activate(self) -> Any:
        from glossarion_mobile.ui.settings.subtitle_style_editor import SubtitleStyleEditor

        self.editor = SubtitleStyleEditor(
            self.ctx, values=self.values(), output_format=str(self.config.get("video_subtitle_output_format") or "same"),
            on_save=self.save_values).show()
        return self.editor

    def save_values(self, values: dict) -> None:
        self.store.set_many(values)
        self.refresh()

    def reset(self) -> bool:
        if not self.editable or not self.stored:
            return False
        old = {key: value for key, value in self.values().items() if self.store.has((key,))}
        for key in old:
            self.store.unset((key,))
        self.refresh()
        self.ctx.say(f"{self.label} reset to default", "Undo", lambda: self.save_values(old))
        return True


class SubtitleOcrPromptsTile(SubtitleStyleTile):
    """Subtitles › OCR prompts: one editor with the system and the user prompt of a vision model."""

    kind = "prompt"

    def values(self) -> dict:
        import subtitle_ocr

        settings = subtitle_ocr.load(self.config)
        return {"video_ocr_system_prompt": settings.system_prompt, "video_ocr_user_prompt": settings.user_prompt}

    def summary(self) -> str:
        return "Changed" if self.values() != self.defaults() else "Built-in"

    @staticmethod
    def defaults() -> dict:
        import subtitle_ocr

        return {"video_ocr_system_prompt": subtitle_ocr.DEFAULT_SYSTEM_PROMPT,
                "video_ocr_user_prompt": subtitle_ocr.DEFAULT_USER_PROMPT}

    def activate(self) -> PromptPairEditor:
        import subtitle_ocr

        (system, user), (system_default, user_default) = self.values().values(), self.defaults().values()
        self.editor = PromptPairEditor(
            self.ctx, title=self.label, about=subtitle_ocr.PROMPTS_TIP, label=subtitle_ocr.SYSTEM_PROMPT_LABEL.rstrip(":"),
            value=system, default=system_default,
            second=(subtitle_ocr.USER_PROMPT_LABEL.rstrip(":"), user, user_default),
            on_save=lambda texts: self.save_values(dict(zip(self.defaults(), texts)))).show()
        return self.editor


class ContextModeTile(DropdownTile):
    """U9: the desktop Context Mode combo (Off · Contextual History · Rolling Summary (Replace) · Rolling
    Summary (Append)): not a config key - it shows ``settings_rules.context_mode`` of the stored flags and
    writes them through ``setting_writes`` (``apply_context_mode``: the three flags as one choice plus the
    batching constraint). The flags' own tiles are read-only ("Follows Context mode")."""

    kind = "dropdown"

    def readonly(self) -> Optional[str]:
        return None

    def _snapshot(self) -> dict:
        snapshot = getattr(self.store, "snapshot", None)
        try:
            return dict(snapshot() or {}) if callable(snapshot) else {}
        except Exception:
            return {}

    def value(self) -> Any:
        return context_mode_of(self._snapshot())

    def default(self) -> Any:
        return "off"

    @property
    def stored(self) -> bool:
        return any(self.store.has(key) for key in ("contextual", "use_rolling_summary"))

    def apply(self, raw: Any) -> bool:
        if not self.editable:
            return False
        if self.error:
            self.set_error(None)
        write_setting(self.store, CONTEXT_MODE_KEY, raw)
        self.refresh()
        return True

    def reset(self) -> bool:
        """Long-press / Reset: the flags back to their defaults (the combo then shows what they represent)."""
        if not self.editable or not self.stored:
            return False
        for key in CONTEXT_MODE_WRITES[:3]:
            if self.store.has(key):
                self.store.unset(key)
        self.refresh()
        return True


class ProfileTile(DropdownTile):
    """Profile & System Prompt › Profile (``active_profile``): the desktop profile combo - every profile of
    the shared listing (``ProfileService.listing``: desktop order, the built-ins the desktop start-up adds);
    a choice is "Use this profile" (``setting_writes`` -> ``ProfileService.select``, the extraction-method
    switch included). A stored name that is not a profile (or none) shows the profile the desktop start-up
    runs instead; the tile never stores a name that is not a profile."""

    kind = "dropdown"

    def _listing(self) -> Any:
        try:
            from glossarion_mobile.ui.screens.profiles import ProfileService

            return ProfileService(self.store).listing()
        except Exception:
            log.debug("prompt profile listing failed", exc_info=True)
            return None

    def options(self) -> list[tuple[Any, str]]:
        listing = self._listing()
        names = list(listing.names) if listing is not None and listing.names else []
        if not names:
            return super().options()
        return [(name, name) for name in names]

    def value(self) -> Any:
        stored = super().value()
        listing = self._listing()
        if listing is not None and listing.active and stored not in listing.texts:
            return listing.active  # what the desktop start-up runs for a missing / unset name
        return stored


def _settings_rules() -> Any:
    try:
        import settings_rules  # shared, GUI-free (U4)

        return settings_rules
    except Exception:
        log.debug("settings_rules unavailable", exc_info=True)
        return None


#: Enable thoughts, the key the stream-thinking lock drives (``setting_writes.STREAMING_WRITES``).
_THOUGHTS_KEY = STREAMING_WRITES[-1]
#: The toggle whose routes mobile only partly has (the schema's partial-route chip moves onto the switch).
_FORCED_STREAM_KEY = "allow_authgpt_batch_stream_logs"


class StreamingTile(SwitchTile):
    """Glossarion Mobile's one Streaming switch (owner 2026-10-08) for the desktop "Real-time Translation
    (Streaming)" group - Enable streaming responses, Stream thinking/reasoning logs, Allow streaming logs
    during batch mode, Allow forced-stream batch log - and Enable thoughts, which the stream-thinking lock
    drives. Not a config key: it reads the four toggles (absent = ON on mobile) and writes them through
    ``setting_writes`` (``settings_rules.apply_streaming``: only the keys that change, the desktop thoughts
    lock). Toggles that differ (an imported desktop config) show "Custom · N of 4 on" with the switch
    following Enable streaming responses; one tap sets all four. Under it: the desktop's silent-truncation
    warning (``settings_rules``, the text other_settings shows)."""

    kind = "switch"

    def readonly(self) -> Optional[str]:
        return None

    def states(self) -> dict:
        return streaming_states(self.store)

    def value(self) -> Any:
        states = self.states()
        if all(states.values()) or not any(states.values()):
            return all(states.values())
        return bool(states.get("enable_streaming"))  # custom: whether requests stream

    def default(self) -> Any:
        return MOBILE_STREAMING_DEFAULT

    @property
    def stored(self) -> bool:
        """A toggle is stored - or Enable thoughts is stored off (the U8/U9 builds' own tile): the lock keeps
        thoughts on while stream thinking is on, so that value is stale, and Reset removes it
        (``reset_streaming``)."""
        if any(self.store.has(key) for key in STREAMING_KEYS):
            return True
        return bool(MOBILE_STREAMING_DEFAULT and self.store.has(_THOUGHTS_KEY)
                    and not bool(self.store.get(_THOUGHTS_KEY)))

    def run_values(self) -> dict:
        """``STREAMING_WRITES`` as a run uses them: the stored values, the mobile default for absent ones and
        the desktop thoughts lock (``with_mobile_streaming_defaults``, what a job's config gets)."""
        return with_mobile_streaming_defaults(dict(effective_streaming_values(self.store)))

    def summary(self) -> str:
        return streaming_summary(self.store)

    def _label(self, key: str) -> str:
        spec = self.ctx.schema.spec(key)
        return label_for(spec) if spec is not None else key

    def _texts(self) -> tuple:
        """(the desktop dialog's silent-truncation warning,). The desktop's forced-stream note (the list of
        routes that always stream) is not shown on mobile (owner 2026-10-14: noise on a phone)."""
        rules = _settings_rules()
        return (str(getattr(rules, "STREAMING_TRUNCATION_WARNING", "") or ""),)

    def build_editor_row(self) -> Optional[ft.Control]:
        (warning,) = self._texts()
        self.warning_text = ft.Text(warning, theme_style=ft.TextThemeStyle.BODY_SMALL, color=semantic("warning", False),
                                    visible=bool(warning))
        return ft.Column([self.warning_text], spacing=2, tight=True)

    def refresh(self, push: bool = True) -> None:
        super().refresh(push=False)
        self.modified_dot.visible = any(self.store.is_modified(key) for key in STREAMING_WRITES)
        if push:
            self.ctx.push(self.control)

    def _badge_controls(self) -> list[ft.Control]:
        out = super()._badge_controls()
        states = self.states()
        if 0 < sum(1 for on in states.values() if on) < len(states):
            rows = " · ".join(f"{self._label(key)}: {'On' if on else 'Off'}" for key, on in states.items())
            out.append(ReasonChip(
                reason=self.summary(),
                detail=(f"The desktop streaming toggles differ: {rows}. Requests stream while "
                        f"{self._label('enable_streaming')} is on. Tap the switch to set all four.")))
        partial = getattr(self.ctx.schema, "partial_reason", None)
        reason = partial(_FORCED_STREAM_KEY) if callable(partial) else None
        if reason and self.available:
            out.append(ReasonChip(reason=reason, detail=f"{self._label(_FORCED_STREAM_KEY)}: {reason}."))
        return out

    def apply(self, raw: Any) -> bool:
        if not self.editable:
            return False
        if self.error:
            self.set_error(None)
        write_setting(self.store, STREAMING_KEY, bool(raw))
        self.refresh()
        return True

    def reset(self) -> bool:
        """Long-press / Reset: the toggles back to the default (their keys removed: ON), with Undo."""
        if not self.editable or not self.stored:
            return False
        old = reset_streaming(self.store)
        self.refresh()
        if old:
            self.ctx.say(f"{self.label} reset to default", "Undo",
                         lambda: (self.store.set_many(dict(old)), self.refresh()))
        return bool(old)

    def help_body(self) -> str:
        lines: list[str] = []
        tooltip = plain_text(spec_attr(self.spec, "tooltip", ""))
        if tooltip:
            lines.append(tooltip)
        values = self.run_values()
        rows = []
        for key in STREAMING_WRITES:
            spec = self.ctx.schema.spec(key)
            names = env_names(spec) if spec is not None else []
            state = "On" if bool(values[key]) else "Off"
            if not self.store.has(key):
                stored = " (default)"
            elif bool(self.store.get(key)) != bool(values[key]):  # a stale Enable thoughts off, under the lock
                stored = " (locked by stream thinking)"
            else:
                stored = ""
            rows.append(f"• {self._label(key)}{' · ' + ', '.join(names) if names else ''}: {state}{stored}")
        lines.append("Desktop settings it sets:\n" + "\n".join(rows))
        lines.append(f"{self._label(_THOUGHTS_KEY)} stays on while {self._label('stream_thinking_logs')} is on "
                     "(the desktop lock); turning Streaming off turns it off too.")
        lines.extend(text for text in self._texts() if text)
        spec = self.ctx.schema.spec(_FORCED_STREAM_KEY)
        for note in (spec_attr(spec, "discrepancies", ()) or ()) if spec is not None else ():
            lines.append(f"Desktop note: {note}")
        lines.append("Default on Glossarion Mobile: On (the desktop default is off). "
                     + ("" if self.stored else "Not stored in config.json yet: the default applies."))
        return "\n\n".join(line.strip() for line in lines if line.strip())


#: the glossary name check switches: QA Scanner Settings › "Check glossary names with NER" (nested under
#: qa_scanner_settings) and Other Settings' "Glossary Name Check with NER After Translation"
GLOSSARY_NAMES_KEY = "qa_scanner_settings.check_glossary_names"
GLOSSARY_NAME_CHECK_KEY = "glossary_name_check"
GLOSSARY_NAME_SWITCH_KEYS = (GLOSSARY_NAMES_KEY, GLOSSARY_NAME_CHECK_KEY)


class GlossaryNamesTile(SwitchTile):
    """A glossary name check switch (owner 2026-12-21: NER only, no "Use NER" switch): the desktop's label
    (``glossary_name_check.QA_TOGGLE_LABEL`` / ``TRANSLATION_TOGGLE_LABEL``) with the NER status line under it
    ("NER installed" / "NER model not installed" / ...: ``NER_STATUS_TEXTS``, the PySide6 and Rust words);
    switching it on without NER offers the install (``qa_glossary_names.offer_ner_install``: the model with
    progress and Cancel, or ONNX Runtime through Packages on a computer build without it; never PyTorch)."""

    ner_state = ""

    def refresh(self, push: bool = True) -> None:
        try:
            import glossary_name_check as name_check

            self.label = (name_check.QA_TOGGLE_LABEL if self.key == GLOSSARY_NAMES_KEY
                          else name_check.TRANSLATION_TOGGLE_LABEL)
            self.ner_state = name_check.ner_status()
        except Exception:
            log.debug("NER status for the glossary name check failed", exc_info=True)
        self.title_text.value = self.label
        super().refresh(push=push)

    def _badge_controls(self) -> list:
        out = super()._badge_controls()
        try:
            import glossary_name_check as name_check

            text = name_check.NER_STATUS_TEXTS[self.ner_state]
        except Exception:
            return out
        ready = self.ner_state == "ready"
        color = semantic("success" if ready else "warning", False)
        out.insert(0, ft.Row([ft.Icon(ft.Icons.CHECK_CIRCLE if ready else ft.Icons.INFO_OUTLINE, size=14, color=color),
                              ft.Text(text, theme_style=ft.TextThemeStyle.LABEL_SMALL, color=color,
                                      key=f"gn-ner-status-{self.key}")], spacing=4, tight=True))
        return out

    def apply(self, raw: Any) -> bool:
        turned_on = bool(raw) and not bool(self.value())
        applied = super().apply(raw)
        if applied and turned_on and self.ner_state in ("no_model", "no_runtime"):
            from glossarion_mobile.ui.tools.qa_glossary_names import offer_ner_install

            self.ctx.spawn(self._offer_install(offer_ner_install))
        return applied

    async def _offer_install(self, offer: Any) -> None:
        try:
            await offer(self.ctx)
        except Exception:
            log.exception("the NER install question failed")
        self.refresh()


def _foreign_value_reason(tile: "SettingTile") -> Optional[str]:
    """A text / prompt tile over a stored value that is not text (a dict the profile bar wrote, a
    number a spin box stored): writing the field back would replace it with a string."""
    stored = tile.store.get(tile.path, MISSING) if tile.store.has(tile.path) else MISSING
    if stored is MISSING or stored is None or isinstance(stored, str):
        return None
    kind = "a list" if isinstance(stored, (list, tuple)) else "an object" if isinstance(stored, dict) else (
        "a switch value" if isinstance(stored, bool) else "a number")
    return f"Stored as {kind}; edited on its own screen"


class TextTile(SettingTile):
    kind = "text"

    def readonly(self) -> Optional[str]:
        return super().readonly() or _foreign_value_reason(self)

    def build_editor_row(self) -> Optional[ft.Control]:
        self.field = commit_on_blur(ft.TextField(color=ft.Colors.ON_SURFACE, value="", dense=True, expand=True,
                                                 border_radius=tokens.RADII["field"]),
                                    lambda _text: self._on_submit())
        return ft.Row([self.field])

    def refresh_value(self) -> None:
        value = self.value()
        self.field.value = self.shown_text = "" if value is None else str(value)

    def _on_submit(self, e: Any = None) -> None:
        text = self.field.value or ""
        current = self.value()
        if (not self.edited() or text == ("" if current is None else str(current))) and not self.error:
            return
        self.apply(text)


class PromptTile(SettingTile):
    kind = "prompt"

    def readonly(self) -> Optional[str]:
        return super().readonly() or _foreign_value_reason(self)

    def activate(self) -> PromptEditor:
        from glossarion_mobile.services.prompt_placeholders import links_for_setting

        default = self.default()
        self.editor = PromptEditor(
            self.ctx, title=self.label, subtitle=self.key, value=self.value() or "",
            default=None if default is None else str(default), on_save=self.save_from_editor,
            links=links_for_setting(self.key, self.store),  # the placeholders its request replaces, marked
        ).show()
        return self.editor


class SecretTile(SettingTile):
    """A key edited in place (owner 2026-11-18: no pop-up editor): the shared ``KeyField`` under the tile
    (masked, eye, the animated Save button with "Saved" / "Not saved: …" under it, Copy), writing the key
    as it is typed like the model menu's key field; an emptied field removes the key. The main API key's
    Test sends the selected model with it (the model menu's Test)."""

    kind = "secret"

    def build_editor_row(self) -> Optional[ft.Control]:
        from glossarion_mobile.ui.screens.key_editor import KeyField, store_saver

        on_test = None
        if self.key == "api_key":
            from glossarion_mobile.ui.sheets.model_sheet import sheet_env

            test_key = sheet_env().test_key
            if test_key is not None:
                on_test = lambda value: test_key(value, str(self.store.effective("model") or ""))  # noqa: E731
        current = self.store.get(self.path, "")
        self.key_field = KeyField(value="" if current is None else str(current), label=self.label,
                                  on_change=self.save_key, on_save=store_saver(self.save_key, self.store),
                                  on_test=on_test, copy_text=getattr(self.ctx, "copy_text", None))
        self.storage_note = ft.Text(SECRET_STORAGE_NOTE, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                    color=ft.Colors.ON_SURFACE_VARIANT)
        return ft.Column([self.key_field, self.storage_note], spacing=4, tight=True)

    def save_key(self, value: str) -> Optional[str]:
        """Store the typed key (``apply``: the same store write as every setting, encrypted when the
        file is written); an empty field removes it. Returns why it was not stored, else None."""
        value = str(value or "").strip()
        if value:
            if not self.apply(value):
                return str(self.error or "this setting cannot be changed")
        elif self.store.has(self.path):
            if not self.editable:
                return "this setting cannot be changed"
            self.store.unset(self.path)
            self.refresh()
        return None

    def refresh_value(self) -> None:
        """The stored key into the field when it changed elsewhere (reset, Discard, another screen); the
        field the user is typing in already holds it, and a key this device cannot decrypt stays empty."""
        field = getattr(self, "key_field", None)
        if field is None:
            return
        current = self.store.get(self.path, "") if self.store.has(self.path) else ""
        text = "" if current is None else str(current)
        if text.startswith("ENC:") or text == field.value:
            return
        field.set_value(text, notify=False)


class ModelTile(SettingTile):
    """The global model (``model``): the model menu's searchable picker (``ModelPicker``: the ModelSheet in
    field mode, any listed model or a typed id) instead of a bare text field. A pick is stored like the
    model menu's (``setting_writes.write_setting``: the On-device profiles and batch size follow)."""

    kind = "text"

    def build_editor_row(self) -> Optional[ft.Control]:
        from glossarion_mobile.ui.sheets.model_sheet import ModelPicker, sheet_env

        value = self.value()
        self.picker = ModelPicker(value="" if value is None else str(value), label=self.label, env=sheet_env(),
                                  page=getattr(self.ctx, "page", None), on_change=self._on_pick)
        return self.picker

    def refresh_value(self) -> None:
        value = self.value()
        text = "" if value is None else str(value)
        if self.picker.value != text:
            self.picker.value = self.picker.field.value = text
            self.picker.refresh_reason()

    def _on_pick(self, value: Any) -> None:
        text = str(value or "").strip()
        if text and text != str(self.value() or ""):
            self.apply(text)

    def activate(self) -> Any:
        """Tapping the row opens the picker too."""
        return self.picker.open()


def _google_credentials_problem(path: str) -> Optional[str]:
    from glossarion_mobile.ui.screens.key_editor import google_credentials_problem

    return google_credentials_problem(path)


#: Path settings whose file the desktop picker checks before storing it: key -> problem(path) -> message.
PATH_CHECKS = {"google_cloud_credentials": _google_credentials_problem}


class PathTile(SettingTile):
    kind = "path"

    def activate(self) -> PathEditor:
        self.editor = PathEditor(
            self.ctx, title=self.label, subtitle=self.key, value=self.value() or "", on_save=self.save_path,
            import_dir=self.ctx.extras.get("import_dir"),
        ).show()
        return self.editor

    def save_path(self, value: Any) -> Optional[str]:
        """The editor's save: the desktop picker's file check first (U9: Google Cloud credentials must be a
        service-account JSON), then the plain store write."""
        check = PATH_CHECKS.get(self.key)
        path = str(value or "").strip()
        if check is not None and path:
            problem = check(path)
            if problem:
                return problem
        return self.save_from_editor(value)


class ListSettingTile(SettingTile):
    kind = "list"

    def activate(self) -> ListEditor:
        value = self.value()
        self.editor = ListEditor(self.ctx, title=self.label, subtitle=self.key,
                                 value=list(value) if isinstance(value, (list, tuple)) else [],
                                 on_save=self.save_from_editor).show()
        return self.editor


class CustomFieldsTile(ListSettingTile):
    """Glossary › Custom Fields (``custom_glossary_fields``): removing "description" sets
    ``custom_field_description_removed`` and adding it back clears it (the desktop Add / Remove
    buttons, ``glossary_document.description_removed_flag``), in the same store write.

    While the Relations Tracker is on, its column is the editor's locked row (amber, no Remove; renaming
    it writes ``glossary_relations_field_name`` with the list, GlossaryManager_GUI
    ``_on_custom_field_item_changed``)."""

    def relations_field(self) -> Optional[str]:
        """The relations column's name while the tracker is on, else None."""
        from glossarion_mobile.state.setting_writes import RELATIONS_TRACKER_KEY, relations_field_name

        if not self.store.get(RELATIONS_TRACKER_KEY):
            return None
        return relations_field_name(self.store)

    def activate(self) -> ListEditor:
        value = self.value()
        self.editor = ListEditor(self.ctx, title=self.label, subtitle=self.key,
                                 value=list(value) if isinstance(value, (list, tuple)) else [],
                                 on_save=self.save_from_editor, locked=self.relations_field(),
                                 locked_tooltip="Relations Tracker column: it is never saved in the glossary. "
                                                "Rename it here; turn the tracker off to remove it.",
                                 locked_check=self.relations_name_problem).show()
        return self.editor

    @staticmethod
    def relations_name_problem(name: str, others: list) -> str:
        """Why the relations column cannot take ``name`` (``relations_tracking.field_name_problem``)."""
        try:
            import relations_tracking
        except Exception:
            log.debug("relations_tracking unavailable", exc_info=True)
            from glossarion_mobile.state.setting_writes import RELATIONS_RESERVED_FIELDS

            folded = str(name or "").strip().casefold()
            return f"'{name}' is a built-in glossary column." if folded in RELATIONS_RESERVED_FIELDS else ""
        return relations_tracking.field_name_problem(name, others)

    def implied_writes(self, value: Any) -> dict:
        extra: dict = {}
        try:
            import glossary_document

            extra.update(glossary_document.custom_fields_flag_updates(self.value() or [], value or []))
        except Exception:
            log.debug("custom fields flag rule unavailable", exc_info=True)
        renamed = getattr(getattr(self, "editor", None), "locked_value", None)
        if renamed and self.relations_field() is not None and renamed != self.relations_field():
            from glossarion_mobile.state.setting_writes import RELATIONS_FIELD_KEY

            extra[RELATIONS_FIELD_KEY] = renamed
        return extra


def configured_entry_type_names(store: Any) -> list:
    """The configured entry types in the desktop list order (``custom_entry_types``, legacy names
    normalised, built-in first)."""
    value = store.effective("custom_entry_types") if store is not None else None
    types = dict(value) if isinstance(value, Mapping) else {}
    try:
        import glossary_document

        glossary_document.normalize_legacy_entry_types(types)
        return [name for name, _config in glossary_document.sorted_entry_types(types)]
    except Exception:
        return sorted(types)


class EntryTypesTile(SettingTile):
    """``custom_entry_types``: the Entry Type Configuration editor instead of raw JSON."""

    kind = "json"

    def summary(self) -> str:
        value = self.value()
        if not isinstance(value, Mapping) or not value:
            return "No entry types"
        enabled = sum(1 for config in value.values() if not isinstance(config, Mapping) or config.get("enabled", True))
        return f"{len(value)} types · {enabled} enabled"

    def activate(self) -> EntryTypesEditor:
        self.editor = EntryTypesEditor(self.ctx, title=self.label, subtitle=self.key, value=self.value(),
                                       on_save=self.save_from_editor).show()
        return self.editor


class EntryTypePickerTile(ListSettingTile):
    """A list of entry types (Emergency Glossary Compliance / Strict Precise Matching "Configure…",
    Refinement "Selected Entry Types"): a checkbox per configured entry type, not free text."""

    def activate(self) -> EntryTypePickerEditor:
        value = self.value()
        self.editor = EntryTypePickerEditor(
            self.ctx, title=self.label, subtitle=self.key, value=list(value) if isinstance(value, (list, tuple)) else [],
            options=configured_entry_type_names(self.store), on_save=self.save_from_editor,
            prompt="Select the entry types this applies to.").show()
        return self.editor


#: Settings with a dedicated editor (picked by key in ``make_tile``).
ENTRY_TYPES_KEY = "custom_entry_types"
ENTRY_TYPE_PICKER_KEYS = frozenset({"glossary_refinement_selected_types", "emergency_glossary_compliance_custom_types",
                                    "compress_glossary_strict_matching_custom_types",
                                    "interactive_images_reference_custom_types",
                                    "interactive_images_auto_expand_custom_types",
                                    "glossary_description_tracker_custom_types"})
CUSTOM_FIELDS_KEY = "custom_glossary_fields"


class JsonTile(SettingTile):
    kind = "json"

    def readonly(self) -> Optional[str]:
        # Key-pool lists hold API keys: never shown or edited as raw JSON here.
        if spec_type(self.spec) in ("secret", "password"):
            return "Edited in API keys"
        return super().readonly()

    def summary(self) -> str:
        if spec_type(self.spec) in ("secret", "password") or self.pool_slug():
            value = self.value()
            count = len(value) if isinstance(value, (list, dict)) else 0
            return f"{count} key{'s' if count != 1 else ''}" if count else "No keys"
        return super().summary()

    def pool_slug(self) -> Optional[str]:
        """Route slug of the API-key pool stored under this key (``key_pool_service.POOL_SPECS``)."""
        return pool_slug_for(self.key)

    def _on_tap(self, e: Any = None) -> Any:
        slug = self.pool_slug()
        if slug:  # a key pool opens its page in Settings › API keys (KeyPoolTile, UI_SPEC §5.7)
            return self.ctx.go("settings.keys.pool", {"pool": slug})
        return super()._on_tap(e)

    def activate(self) -> Optional[JsonEditor]:
        if self.readonly_reason:
            return None
        value = self.value()
        sample = value if value is not None else self.default()
        expect = dict if isinstance(sample, dict) or spec_type(self.spec) in ("dict", "object", "map", "mapping") else (
            list if isinstance(sample, (list, tuple)) or spec_type(self.spec) in ("list", "tuple", "array") else None
        )
        self.editor = JsonEditor(self.ctx, title=self.label, subtitle=self.key, value=value, expect=expect,
                                 on_save=self.save_from_editor).show()
        return self.editor


#: Settings that are a per-language multiplier grid on the desktop (QA Scanner › Word count).
MULTIPLIER_KEYS = frozenset({"qa_scanner_settings.word_count_multipliers"})


def _factory_multipliers() -> dict:
    try:
        from qa_scan_runtime import CANONICAL_WORD_COUNT_MULTIPLIERS

        return dict(CANONICAL_WORD_COUNT_MULTIPLIERS)
    except Exception:
        log.debug("qa_scan_runtime unavailable for the multiplier grid", exc_info=True)
        return {"english": 1.0}


class MultiplierGridTile(SettingTile):
    """The desktop word-count multiplier grid: one number per language (factory values from the shared
    ``qa_scan_runtime.CANONICAL_WORD_COUNT_MULTIPLIERS``, the stored dict merged over them)."""

    kind = "json"  # a JSON dict setting with its own editor (make_tile picks it by key)

    def summary(self) -> str:
        value = self.value()
        if isinstance(value, dict) and value:
            return f"{len(value)} language{'s' if len(value) != 1 else ''} customised"
        return "Recommended multipliers (factory values)"

    def activate(self) -> MultiplierEditor:
        self.editor = MultiplierEditor(self.ctx, title=self.label, subtitle=self.key, value=self.value(),
                                       defaults=_factory_multipliers(), on_save=self.save_from_editor).show()
        return self.editor


#: The main key's ⏳ Request Queue (``request_schedule.MAIN_QUEUE_CONFIG_KEY``): the ScheduleSheet, not JSON.
REQUEST_QUEUE_KEY = "request_queue_schedule"


class RequestQueueTile(SettingTile):
    """``request_queue_schedule``: the schedule ("⏳ Request Queue · 01:00–04:00 … (UTC), Mon–Fri") and
    the ScheduleSheet the ModelSheet ⋯ "⏳ Request Queue…" opens (desktop model-name right-click)."""

    kind = "json"

    def summary(self) -> str:
        from glossarion_mobile.ui.sheets.schedule_sheet import queue_summary

        return queue_summary(self.value()) or "Off: requests are sent at once"

    def activate(self) -> Any:
        from glossarion_mobile.ui.sheets.schedule_sheet import ScheduleSheet

        value = self.value()
        model = self.store.effective("model") if self.store is not None else ""
        self.editor = ScheduleSheet(value if isinstance(value, dict) and value else None, mode="main_queue",
                                    subject=str(model or ""), page=getattr(self.ctx, "page", None),
                                    on_save=self.save_from_editor).show()
        return self.editor


TILE_CLASSES: dict[str, type] = {
    "switch": SwitchTile,
    "number": NumberTile,
    "slider": SliderTile,
    "segmented": SegmentedTile,
    "dropdown": DropdownTile,
    "text": TextTile,
    "prompt": PromptTile,
    "secret": SecretTile,
    "path": PathTile,
    "list": ListSettingTile,
    "json": JsonTile,
}


#: Subtitles: the settings with a tile of their own
VIDEO_TILES = {"video_subtitle_source_language": VideoLanguageTile, "video_output_container": VideoContainerTile,
               "video_output_languages": VideoLanguagesTile, "video_subtitle_style": SubtitleStyleTile,
               "video_ocr_model": SubtitleOcrModelTile, "video_ocr_system_prompt": SubtitleOcrPromptsTile}


def make_tile(spec: Any, ctx: Any, *, config: Optional[Mapping] = None,
              include_dependencies: bool = True) -> SettingTile:
    key = str(spec_attr(spec, "key", ""))
    if key in MULTIPLIER_KEYS:
        cls: type = MultiplierGridTile
    elif key == ENTRY_TYPES_KEY:
        cls = EntryTypesTile
    elif key in ENTRY_TYPE_PICKER_KEYS:
        cls = EntryTypePickerTile
    elif key == CUSTOM_FIELDS_KEY:
        cls = CustomFieldsTile
    elif key == REQUEST_QUEUE_KEY:
        cls = RequestQueueTile
    elif pool_slug_for(key):  # an API-key pool: count + tap opens Settings › API keys › <pool>
        cls = JsonTile
    elif key == CONTEXT_MODE_KEY and getattr(spec, "virtual", "") == "context_mode":
        cls = ContextModeTile
    elif key == STREAMING_KEY and getattr(spec, "virtual", "") == "streaming":
        cls = StreamingTile
    elif key in GLOSSARY_NAME_SWITCH_KEYS:
        cls = GlossaryNamesTile
    elif key == PROFILE_KEY and len(config_path(spec)) == 1:
        cls = ProfileTile
    elif key in DELAY_RANGE_KEYS:  # '5' or a range '5-7'
        cls = DelayRangeTile
    elif key in COUNT_RANGE_KEYS:  # blank, '3' or a range '3-7' (the delay field's rules, whole numbers)
        cls = CountRangeTile
    elif key == MODEL_KEY and len(config_path(spec)) == 1:
        cls = ModelTile
    elif key in VIDEO_TILES:
        cls = VIDEO_TILES[key]
    else:
        cls = TILE_CLASSES.get(tile_kind(spec, ctx.store.get(config_path(spec))), TextTile)
    return cls(spec, ctx, config=config, include_dependencies=include_dependencies)
