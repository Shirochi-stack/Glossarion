"""Tools › Interactive Images (``/tools/interactive-images``; desktop ``interactive_images_gui``
``InteractiveImagesDialog`` + ``InteractiveStylesDialog``).

Every rule, text and file is the shared modules' (``interactive_images_core``,
``interactive_css_presets``, ``interactive_images_runner``); this screen only lays them out:

* **Book**: the book the references and "Apply to book" are for (SourcePicker; ``?out=<bid>`` from the
  Book page), ▶ Build pending (an ``interactive_images`` job) and the book's Images tab.
* **Profile**: the profile row (the Glossary settings' ``ProfileBar`` over
  ``InteractiveImagesProfiles``: ＋ New · 💾 Save · 🗑 Delete / ↺ Reset for Default, Illustrated and
  Styles only), images per chapter 0..10 (default 1; 0 = styles only) and the profile's prompts as
  prompt cards (planner, image, image system, CSS, character profile, character art, other sheets) with their
  placeholders.
* **Media** (Profile tab; main settings only, never the chat plan card or the progress manager): Images (default) /
  GIFs / Mixed (the last two marked experimental and expensive), the GIF skip range next to the image one, and the GIF
  prompt among the prompt cards. GIFs are clips of a video model (Models tab: video model, 🔑 Video keys, duration and
  resolution, the Video output mode's own two settings) converted to GIFs; the EPUB embeds only the GIFs and the
  Images tab / gallery export the clips.
* **Models**: the text model (empty = the main model) and the image model (``ModelPicker``), the
  reference-image note of the image model (``reference_note``: a warning when it takes none), the
  Image Gen / Edit key pool (its switch and the pool tile that opens Keys › pool, the desktop
  "🔑 Image Keys" preview), max reference images (default 5), resolution, aspect ratio, run options.
* **Characters** (was References): the book's ``Interactive_Images/references.json``. The filter (entry types,
  minimum letters, cap, profile passages, auto switch: the Settings tiles), ✨ Generate references… (Profiles
  only / Art from profiles / Profiles + art; an ``interactive_images`` job with ``params["references"]``, no
  translation needed) and Stop, then a card per character: reference art (every reference sheet in card order, the
  order Sheets sent per character uses: drag to reorder, tap = the picture viewer, ⋯ = Regenerate sheet, Regenerate
  sheet from…, Rename, Move left / right, Delete sheet…; ``ui.library.book_pictures``), the glossary line, the
  Priority slider (0-5), the editable profile (saved as yours a moment after
  the typing stops) and Generate / Regenerate profile, Generate / Regenerate art, Add additional art (the planned sheets
  not drawn yet, shown once there is drawn art), ◀ Previous / Next ▶ (every art change one step), Replace art
  (your image instead of the drawn one, then "Create reference sheet?"), Add own image, 🗑 Delete; above the cards the
  🔍 character search (Ctrl+F, Esc) and + Add character…; below,
  the Art style reference with 📋 Create Reference sheet, ✨ Expand Art style reference and 🖼 Expanded references…
  (``ui.library.expanded_references``), and the book's art-style images.
  Picked images are copied into
  ``Interactive_Images/references/``.
* **Styles**: the 23 built-in CSS presets and the user's own: Duplicate · ✨ New from prompt (an
  ``interactive_images`` job with ``css_request``) · ✏ Edit CSS · 💾 Save · 🗑 Delete · 📌 Apply to book,
  and the PREVIEW: ``preview_document(css)`` (the shared sample chapter) in a flet-webview over the
  in-app ``ReaderServer`` on Android / iOS; where no WebView runs (desktop host runs, a page that never
  loads) a native note with the classes the style defines and its CSS.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import logging
import os
import time
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.services import platform_caps
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components import content_width, surface
from glossarion_mobile.ui.components.content_width import FluidCap
from glossarion_mobile.ui.components.isolated import IsolatedContainer
from glossarion_mobile.ui.components.loader import HalgakosLoader
from glossarion_mobile.ui.components.scroll_anchor import anchored_column
from glossarion_mobile.ui.components.switch_row import switch_row
from glossarion_mobile.ui.glossary.common import quiet
from glossarion_mobile.ui.library import thumbs
from glossarion_mobile.ui.library.book_pictures import DISABLED_OPACITY, menu_label
from glossarion_mobile.ui.library.images_gallery import small_style, text_color
from glossarion_mobile.ui.responsive import SizeClass, is_wide
from glossarion_mobile.ui.router import RouteMatch
from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.theme import HIT_TARGET, toggle
from glossarion_mobile.ui.tools import targets as tg
from glossarion_mobile.ui.tools.common import (JobWatch, ask, card, hint_text, moved_workspace, recall_workspace,
                                               remember_workspace, schema_tiles)
from glossarion_mobile.ui.tools.review import ReviewProfileSource

__all__ = ["FILTER_KEYS", "GENERATE_CHOICES", "InteractiveImagesProfileSource", "InteractiveImagesScreen",
           "PROMPT_FIELDS", "STYLE_PREVIEW_GRACE", "StylePreview", "TABS", "TAB_ALIASES", "generated_style_name",
           "interactive_styles_controls", "picture_sheets_submitter", "redraw_images_submitter", "regenerate_sheet_submitter",
           "request_css_job", "save_css_preset", "submit_references_job", "confirm_existing_images"]

log = logging.getLogger("glossarion.tools.interactive_images")

KIND = "interactive_images"
#: Prefs: the book the screen showed last, ``{"folder", "title", "source", "at"}`` (the SDLXLIFF reviewer's mechanism)
LAST_PREF = "interactive_images_last"
#: job kinds whose book the screen picks on its own when none is chosen (the in-progress input)
TRANSLATION_KINDS = ("translate", "async_batch", "single_chapter")
TABS = ("profile", "models", "characters", "styles")
_TAB_LABELS = {"profile": "Profile", "models": "Models", "characters": "Characters", "styles": "Styles"}
#: the References tab became Characters: links and ``?tab=references`` still open it
TAB_ALIASES = {"references": "characters"}
#: (profile field, heading, placeholder names attribute of interactive_images_core, key)
PROMPT_FIELDS = (
    ("planner", "Planner prompt", "PLANNER_PLACEHOLDERS", "ix-planner-card"),
    ("image", "Image prompt", "IMAGE_PLACEHOLDERS", "ix-image-card"),
    ("image_system", "Image system prompt (optional)", None, "ix-image-system-card"),
    ("css", "CSS prompt (New from prompt)", "CSS_PLACEHOLDERS", "ix-css-card"),
    ("profile", "Character profile prompt", "PROFILE_PLACEHOLDERS", "ix-char-profile-card"),
    ("object_profile", "Object profile prompt", "OBJECT_PROFILE_PLACEHOLDERS", "ix-object-profile-card"),
    ("reference", "Character art prompt", "REFERENCE_PLACEHOLDERS", "ix-char-art-card"),
    ("reference_variant", "Other sheets prompt", "REFERENCE_VARIANT_PLACEHOLDERS", "ix-char-art-variant-card"),
    ("object_reference", "Object art prompt", "OBJECT_REFERENCE_PLACEHOLDERS", "ix-object-art-card"),
    ("gif", "GIF prompt (video model; GIFs / Mixed)", "GIF_PLACEHOLDERS", "ix-gif-card"),
)
#: the Characters tab's filter: the Settings pages' tiles of these schema keys (entry types, custom types, minimum
#: letters, cap, profile passages, the "make missing ones when a run starts" switch)
FILTER_KEYS = ("interactive_images_reference_mode", "interactive_images_reference_custom_types",
               "interactive_images_reference_min_chars", "interactive_images_reference_max_characters",
               "interactive_images_profile_max_passages", "interactive_images_reference_sheets",
               "interactive_images_reference_sheets_sent", "interactive_images_reference_auto",
               "interactive_images_auto_expand", "interactive_images_auto_expand_mode",
               "interactive_images_auto_expand_custom_types",
               "interactive_images_skip_unspecified_art", "interactive_images_skip_without_glossary")
SKIP_KEY = "interactive_images_skip_without_glossary"
#: the entry-type dropdowns and the Custom types control that belongs to each; the Auto Expand switch greys its pair
TYPE_MODE_CUSTOM = (("interactive_images_reference_mode", "interactive_images_reference_custom_types"),
                    ("interactive_images_auto_expand_mode", "interactive_images_auto_expand_custom_types"))
TYPE_TILE_KEYS = frozenset(key for pair in TYPE_MODE_CUSTOM for key in pair) | {"interactive_images_auto_expand"}
#: "Run after each translation" (the chat Plan card's Interactive Images ON / OFF button writes it too)
AUTO_KEY = "interactive_images_auto_after_translation"
#: "Skip range" (blank / 3 / 3-7): the Settings page's own tile (``tiles.CountRangeTile``, the delay field's rules)
SKIP_RANGE_KEY = "interactive_images_skip_range"
GIF_SKIP_RANGE_KEY = "interactive_images_gif_skip_range"
MEDIA_KEY = "interactive_images_media"
VIDEO_MODEL_KEY = "interactive_images_video_model"
#: The video key pool is the main one (the Video output mode has no pool of its own; the desktop 🔑 Video Keys
#: button opens the main key manager): the router's slug of the main pool
VIDEO_KEYS_ROUTE = ("settings.keys.pool", {"pool": "translation"})
TTS_KEY = "interactive_images_tts"
TTS_KEYS_ROUTE = ("settings.keys.pool", {"pool": "tts"})
#: Generate references…: the choice -> the runner's steps
GENERATE_CHOICES = {"profile": ("profile",), "art": ("art",), "both": ("profile", "art")}
CHARACTER_THUMB = 256
THUMB_PX = 72
#: an open card's picture strip: the thumbnail and its ⋯ menu below it
STRIP_HEIGHT = THUMB_PX + 34
#: the character cards made or sent per step of the UI loop (seconds of work), and the first ones made at once
CARD_STEP_S, FIRST_CARDS = 0.012, 6
CARD_THUMB_BATCH = 24
#: a new search puts this many cards in the list at once; the rest follow, a few per step
SEARCH_CARDS, SEARCH_STEP = 12, 6
LOADING_CHARACTERS = "Loading characters…"
#: the character search filters the cards this long after the typing stops
SEARCH_DEBOUNCE = 0.15
DELETE_CHARACTER_TIP = "Remove this character's reference images and profile"
#: a folded character card's picture box (width, height): a 16:9 reference sheet fills it
FOLDED_PICTURE = (114, 64)
#: a card's profile box is saved this long after the typing stops (desktop PROFILE_AUTOSAVE_MS = 800)
PROFILE_AUTOSAVE_S = 0.8
PROFILE_BOX_TOOLTIP = ("Saved as your own a moment after you stop typing (the model will not overwrite it unless you "
                       "regenerate it). Ctrl+Z / Ctrl+Y undo and redo.")
PRIORITY_TOOLTIP = ("Priority 0-5 (this book): the planner lists higher-priority characters first and is asked to "
                    "show those above 0 in more pictures; Auto keeps them first when its limit cuts the mentioned "
                    "characters.")
ART_TIP_NEW = ("Draw the reference sheets from the profile (one per outfit and accessory variant, up to Reference "
               "sheets per character)")
ART_TIP_AGAIN = ("Draw the reference sheets again (one per outfit and accessory variant, up to Reference sheets per "
                 "character); the pictures Glossarion drew before are replaced, yours stay")
PICK_GENDER_TEXTS = ("All genders", "Unknown")   # the Pick characters gender dropdown (desktop PICK_GENDER_TEXTS)
SELECT_TIP = ("Select this character for Regenerate profiles / Regenerate art above the cards (several requests at "
              "once, by your batch settings)")
CARD_OPEN_TIP = "Show the profile, the pictures and the other buttons"
CARD_FOLD_TIP = "Fold this character"
#: the Art style reference thumbnail (width, height): the built-in pictures are wide turnarounds
STYLE_REF_THUMB = (224, 116)
#: the wide Characters layout's left column (the settings and Art style): 40 % of the main area, at least 380 dp
#: (the desktop splitter's default and minimum), at most 640 dp
SETTINGS_COLUMN = FluidCap(380, 0.4, 640)
#: seconds the preview WebView has to report a loaded page before the native view replaces it
STYLE_PREVIEW_GRACE = 8.0
PREVIEW_DEBOUNCE = 0.3
NATIVE_NOTE = ("The live preview needs the in-app web view (Android / iOS). Here: the classes this style "
               "defines and its CSS.")
NATIVE_NOTE_DESKTOP = "The classes this style defines and its CSS."
IMAGE_EXTENSIONS = ["png", "jpg", "jpeg", "webp"]


def profiles_text(profiles: Any) -> dict:
    """The selected profile's staged texts ({} without profiles)."""
    return dict(profiles.texts) if profiles is not None else {}


def _core() -> Any:
    import interactive_images_core

    return interactive_images_core


def _ipc() -> Any:
    import interactive_images_progress_core

    return interactive_images_progress_core


def _presets() -> Any:
    import interactive_css_presets

    return interactive_css_presets


class _Rows:
    """The character cards (``controls``) kept apart from the page's fixed cards; the page is one lazy ListView."""

    def __init__(self) -> None:
        self.controls: list = []


class InteractiveImagesProfileSource(ReviewProfileSource):
    """``ReviewProfileSource`` (tools/review.py; Manga's image edit profiles do the same) over
    ``interactive_images_core.InteractiveImagesProfiles``: a copy of config.json, and the keys an action changed
    written back (the three profile keys and the active profile's runtime keys)."""

    noun = "interactive images prompt profiles"

    def profiles_class(self) -> Any:
        return _core().InteractiveImagesProfiles

    def persisted_keys(self, profiles: Any) -> tuple:
        """Also the one-time prompt migration's mark (``PROMPT_MIGRATIONS_KEY``): opening the profiles migrates the
        saved prompts once (the ``{priority_characters}`` / ``{sheet_outfit}`` lines); without the mark written back
        a line the user removed would come back at the next open. The placeholder texts go too: the same opening
        migrates a stored ``sheet_outfit_bare`` that is the old default."""
        return (*super().persisted_keys(profiles), _core().PROMPT_MIGRATIONS_KEY, _core().PLACEHOLDER_TEXTS_KEY)


def interactive_styles_controls(ctx: Any, *, key: str = "ix-styles-row") -> list:
    """The "Interactive styles" rows the EPUB options show under the CSS override (desktop Other Settings ›
    EPUB › Chapter styles): the switch (``interactive_css_enabled``), the style dropdown, Styles & preview…
    and Clear, which only turns interactive styles off (the CSS override file is never touched)."""
    presets = _presets()
    config = ctx.config_snapshot()
    switch = toggle(value=bool(config.get(presets.ENABLED_KEY, False)), key=f"{key}-enabled",
                    on_change=lambda e: ctx.set_cfg(presets.ENABLED_KEY, bool(e.control.value)))
    dropdown = ft.Dropdown(label="Interactive style", dense=True, expand=True, key=f"{key}-preset",
                           options=[ft.DropdownOption(key=n, text=n) for n in presets.preset_names(config)],
                           value=presets.active_preset_name(config),
                           on_select=lambda e: ctx.set_cfg(presets.PRESET_KEY, e.control.value))

    def clear(_e: Any = None) -> None:
        switch.value = False
        ctx.set_cfg(presets.ENABLED_KEY, False)
        ctx.push(switch)

    def refresh() -> None:
        """Re-read the config (the chat Plan card or the Styles tab may have changed it since these were built)."""
        config = ctx.config_snapshot()
        names = presets.preset_names(config)
        switch.value = bool(config.get(presets.ENABLED_KEY, False))
        dropdown.options = [ft.DropdownOption(key=n, text=n) for n in names]
        dropdown.value = presets.active_preset_name(config)
        ctx.push(switch, dropdown)

    return _StylesRows([
        switch_row(switch, "Interactive styles (glossarion_interactive.css, linked after the CSS override)"),
        ft.Row([dropdown], key=f"{key}-preset-row"),
        ft.Row([
            ft.FilledTonalButton(content="🎨 Styles & Preview…", key=f"{key}-open",
                                 on_click=lambda e: ctx.go("tools.interactive-images", None, {"tab": "styles"})),
            ft.TextButton(content="Clear", key=f"{key}-clear", on_click=clear,
                          tooltip="Turn interactive styles off (the CSS override is not touched)"),
            ft.TextButton(content="🖼 Interactive Images…", key=f"{key}-images",
                          on_click=lambda e: ctx.go("tools.interactive-images")),
        ], wrap=True),
    ], refresh)


class _StylesRows(list):
    """The rows of ``interactive_styles_controls`` (a plain list to place) plus ``refresh()`` to re-read the config."""

    def __init__(self, rows: list, refresh: Callable[[], None]) -> None:
        super().__init__(rows)
        self.refresh = refresh


def save_css_preset(ctx: Any, name: str, css: str) -> Optional[tuple]:
    """A user preset saved (scoped) and selected: ``save_user_preset`` on a copy of the config. ``(name, warnings)``,
    None (said on ``ctx``) when the name / CSS is refused. Shared by the Styles tab and the chat Plan card."""
    presets = _presets()
    config = ctx.config_snapshot()
    try:
        name, warnings = presets.save_user_preset(config, name, css)
    except ValueError as exc:
        ctx.say(str(exc))
        return None
    ctx.set_cfg(presets.USER_PRESETS_KEY, config[presets.USER_PRESETS_KEY])
    ctx.set_cfg(presets.PRESET_KEY, name)
    return name, warnings


def generated_style_name(ctx: Any, result: dict) -> str:
    """The preset name a finished New-from-prompt job's stylesheet is stored under (named from the request)."""
    return _presets().preset_name_for_request(ctx.config_snapshot(), result.get("request") or "")


async def request_css_job(ctx: Any) -> Optional[str]:
    """✨ New from prompt: ask for the style description and submit the ``interactive_images`` job with
    ``css_request`` (its result's ``interactive_css`` is stored by the caller). The job id, None when cancelled."""
    from glossarion_mobile.ui.glossary.common import prompt_text

    if not ctx.has_kind(KIND):
        ctx.say("The job service is not running")
        return None
    request = await prompt_text(ctx, title="New Style from Prompt",
                                label="Describe the style ({user_request} in the CSS prompt)", ok="Write")
    if not request:
        return None
    from glossarion_mobile.services.jobs import JobSpec

    spec = JobSpec(kind=KIND, title="New interactive style", inputs=(), params={"css_request": request},
                   origin={"type": "tool", "label": "Tools · Interactive Images"})
    job_id = await ctx.submit(spec)
    ctx.say("Asking the text model for a stylesheet…")
    return job_id


async def confirm_existing_images(ctx: Any, sources: Sequence[str]) -> bool:
    """Before Interactive Images is turned on / built for ``sources``: when a source EPUB already has pictures
    besides its cover, ask Continue / Cancel (the desktop's question, ``interactive_images_core``). True = go on."""
    from glossarion_mobile.ui.glossary.common import ask

    sources = [str(s) for s in sources or () if s]
    try:
        text = _core().existing_images_warning(sources)
    except Exception:
        text = ""
    if not text:
        return True
    if not await ask(ctx, title=_core().EXISTING_IMAGES_TITLE, body=text, confirm="Continue", cancel="Cancel",
                     centered=True):
        return False
    _core().confirm_existing_images(sources)
    return True


async def ask_yes_no(ctx: Any, title: str, body: str, extras: Optional[Sequence[ft.Control]] = None) -> bool:
    """The Yes / No question before requests are sent: both buttons in the middle, No unless Yes is pressed."""
    from glossarion_mobile.ui.glossary.common import ask

    return await ask(ctx, title=title, body=body, centered=True, extras=extras)


async def ask_count(ctx: Any, title: str, body: str, label: str, most: int) -> int:
    """:func:`ask_yes_no` with a number (1 to ``most``) under the text: − and + or typed. The number, 0 for No."""
    from glossarion_mobile.ui.theme import HIT_TARGET, number_keyboard

    field = ft.TextField(value="1", width=72, dense=True, text_align=ft.TextAlign.CENTER,
                         keyboard_type=number_keyboard(), key="ask-count")

    def number() -> int:
        text = "".join(ch for ch in str(field.value or "") if ch.isdigit())
        return max(1, min(most, int(text or 1)))

    def step(by: int) -> None:
        field.value = str(max(1, min(most, number() + by)))
        ctx.push(field)

    row = ft.Row([ft.Text(label),
                  ft.IconButton(icon=ft.Icons.REMOVE, tooltip="Fewer", size_constraints=HIT_TARGET,
                                on_click=lambda e: step(-1)),
                  field,
                  ft.IconButton(icon=ft.Icons.ADD, tooltip="More", size_constraints=HIT_TARGET,
                                on_click=lambda e: step(1))],
                 alignment=ft.MainAxisAlignment.CENTER, spacing=4, wrap=True)
    return number() if await ask_yes_no(ctx, title, body, extras=[row]) else 0


def missing_characters(config: Any, folder: str) -> int:
    """Blocking: how many characters a run makes a missing profile or picture for before its chapters."""
    import interactive_images_runner as runner

    core = _core()
    return runner.missing_reference_count(config, folder,
                                          core.find_book_glossary(folder, core.glossary_resolver(config)) or "")


async def confirm_build_pending(ctx: Any, sources: Sequence[str], count: Callable[[], tuple]) -> bool:
    """**Build pending**: one question with the number of chapters and of characters whose missing profile or picture is
    made first (``count``: both, blocking). Nothing to make asks nothing, and a book whose existing pictures are asked about gets only that question."""
    core = _core()
    if ctx.extras.get("counting_pending"):
        return False   # a second tap while the chapters are counted: one question is enough
    ctx.extras["counting_pending"] = True
    try:
        warned = await ctx.io(core.existing_images_warning, [str(s) for s in sources or () if s])
        question = "" if warned else core.build_pending_question(*await ctx.io(count))
    except Exception:
        log.exception("the pending chapters could not be counted")
        warned, question = "", ""
    finally:
        ctx.extras["counting_pending"] = False
    if question:
        return await ask_yes_no(ctx, core.BUILD_PENDING_TITLE, question)
    return not warned or await confirm_existing_images(ctx, sources)


class StylePreview:
    """The preset preview: the shared ``preview_document(css)`` in a WebView (served by the in-app
    ``ReaderServer``, like the QA report), else the native view (note + defined classes + CSS)."""

    def __init__(self, ctx: Any, *, key: str = "ix-preview", scale: float = 1.0) -> None:
        self.ctx = ctx
        self.key = key
        #: below 1 the page is drawn smaller (CSS zoom), so a short slot still shows the heading and a line of
        #: text (the chat card's style sheet); the Styles tab keeps 1
        self.scale = float(scale or 1.0)
        self.css = ""
        self.renderer = ""  # "webview" | "native"
        self.server: Any = None
        self.webview: Any = None
        self.page_ready = False
        self.version = 0
        self.disposed = False
        #: the WebView is built when the Styles tab is on screen (a TabBarView builds only the visible page, so a
        #: WebView on a hidden tab never loads and the grace check would give up on it)
        self.active = False
        self.html = ""
        self._debounce: Any = None
        self._check: Any = None
        self.slot = ft.Container(height=520, border_radius=tokens.RADII["card"],
                                 bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST, key=key,
                                 clip_behavior=ft.ClipBehavior.ANTI_ALIAS)

    @property
    def control(self) -> ft.Control:
        return self.slot

    def _webview_ok(self) -> bool:
        try:
            return bool(self.ctx.webview_ok())
        except Exception:
            return False

    def show(self, css: str) -> str:
        """Render ``css`` at once (the first show, a preset switch)."""
        self.css = str(css or "")
        self.html = _presets().preview_document(self.css)
        if self.scale != 1.0:
            self.html = self.html.replace(
                "</head>", f"<style>html {{ zoom: {self.scale:g}; }}</style></head>", 1)
        if not self.active and self.renderer != "webview":
            self.renderer = "pending"
            return self.renderer
        if self.renderer != "native" and self._webview_ok():
            try:
                self._show_webview()
                return self.renderer
            except Exception:
                log.exception("the style preview WebView failed; using the native view")
        self._show_native()
        return self.renderer

    def activate(self) -> str:
        """The Styles tab is on screen: render (the WebView now, so its page can load)."""
        if self.active and self.renderer in ("webview", "native"):
            return self.renderer
        self.active = True
        return self.show(self.css)

    def update_css(self, css: str) -> None:
        """CSS edits: re-rendered after a 300 ms pause in typing."""
        self.css = str(css or "")
        previous = self._debounce
        if previous is not None and not previous.done():
            previous.cancel()
        self._debounce = self.ctx.spawn(self._debounced())

    async def _debounced(self) -> None:
        try:
            await asyncio.sleep(PREVIEW_DEBOUNCE)
        except asyncio.CancelledError:
            return
        if not self.disposed:
            self.show(self.css)

    def _show_webview(self) -> None:
        from glossarion_mobile.services.reader_server import ReaderServer
        from glossarion_mobile.ui.reader.reader_view import make_webview

        if self.server is None:
            self.server = ReaderServer()
            self.server.start()
        self.version += 1
        url = self.server.publish(self.html, name=f"style-preview-{self.version}.html")
        if self.webview is None or self.renderer != "webview":
            self.page_ready = False
            self.webview = make_webview(
                self.ctx.page,
                url=url, expand=True, on_page_ended=self._on_loaded,
                prevent_links=["https:", "intent:", "javascript:", "file:", "content:", "mailto:", "tel:"])
            self.slot.content = self.webview
            self.renderer = "webview"
            self.ctx.push(self.slot)
            self._schedule_check(STYLE_PREVIEW_GRACE)
        else:
            # flet-webview reads ``url`` only when built: the Reader's navigate_webview (load_request) loads it
            self.ctx.spawn(self._navigate(url))

    async def _navigate(self, url: str) -> None:
        from glossarion_mobile.ui.reader.reader_view import navigate_webview

        webview = self.webview
        if webview is None or self.disposed:
            return
        try:
            await navigate_webview(webview, url)
        except Exception:
            log.debug("style preview navigation failed", exc_info=True)

    def _on_loaded(self, e: Any = None) -> None:
        self.page_ready = True

    def _schedule_check(self, grace: float) -> None:
        previous = self._check
        if previous is not None and not previous.done():
            previous.cancel()
        self._check = self.ctx.spawn(self.check_webview(grace))

    async def check_webview(self, grace: float = 0.0) -> bool:
        """After ``grace`` seconds: the native view when the page never loaded (the QA report's rule)."""
        try:
            if grace:
                await asyncio.sleep(grace)
        except asyncio.CancelledError:
            return False
        if self.disposed or self.renderer != "webview" or self.page_ready:
            return False
        log.warning("the style preview page never loaded; using the native view")
        self._stop_server()
        self.webview = None
        self._show_native()
        return True

    def _show_native(self) -> None:
        presets = _presets()
        classes = presets.defined_classes(self.css)
        self.slot.content = ft.Column([
            ft.Text(NATIVE_NOTE_DESKTOP if platform_caps.is_desktop() else NATIVE_NOTE,
                    theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                    key=f"{self.key}-note"),
            ft.Text("Classes: " + (", ".join(classes) if classes else "(none)"),
                    theme_style=ft.TextThemeStyle.BODY_SMALL, key=f"{self.key}-classes"),
            ft.Text(self.css or "(empty)", selectable=True, size=11, font_family=getattr(self.ctx, "mono", None),
                    key=f"{self.key}-css"),
        ], spacing=6, scroll=ft.ScrollMode.AUTO, tight=True)
        self.slot.padding = 10
        self.renderer = "native"
        self.ctx.push(self.slot)

    def _stop_server(self) -> None:
        server, self.server = self.server, None
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass

    def dispose(self) -> None:
        self.disposed = True
        for task in (self._debounce, self._check):
            if task is not None and not task.done():
                task.cancel()
        self._stop_server()


async def submit_references_job(ctx: Any, folder: str, title: str, bid: Any, names: Optional[Sequence[str]],
                                steps: Sequence[str], regenerate: bool = False,
                                sheets: Optional[dict] = None,
                                submit: Optional[Callable[[Any], Any]] = None,
                                versions: int = 1, pictures: Optional[Sequence[Any]] = None) -> Optional[str]:
    """Submit the Characters job (``job_kinds.interactive_images`` with ``params["references"]`` = ``{"names",
    "steps", "regenerate"}``, for **Regenerate sheet** ``"sheets"``: ``{character: {picture: parent picture or
    None}}``, for Regenerate art ▾ ``"versions"``: how many new versions to draw, and for **Create reference sheet**
    ``"pictures"``: ``[[picture, crop box or None]]`` of the one name); the Characters screen and the
    Book page's gallery (its viewer's Regenerate sheet; ``submit``: the Library's job service) use it."""
    from glossarion_mobile.services.jobs import JobSpec

    references: dict = {"names": list(names) if names is not None else None, "steps": list(steps),
                        "regenerate": bool(regenerate)}
    if int(versions or 1) > 1:
        references["versions"] = int(versions)
    if pictures:
        references["pictures"] = [list(picture) for picture in pictures]
    if sheets:
        references["sheets"] = {str(name): {str(rel): (str(parent) if parent else None)
                                            for rel, parent in dict(pictures).items()}
                                for name, pictures in dict(sheets).items()}
    spec = JobSpec(kind=KIND, title=f"Characters · {title}", inputs=(folder,), params={"references": references},
                   origin={"type": "tool", "label": "Tools · Interactive Images", "bid": bid})
    return await (submit or ctx.submit)(spec)


def reordered(items: Sequence[Any], old: int, new: int) -> list:
    """``items`` with the one at ``old`` moved to ``new`` (a ReorderableListView's ``on_reorder``: Flet gives the
    place after the removal)."""
    items = list(items)
    if not 0 <= old < len(items):
        return items
    moved = items.pop(old)
    items.insert(max(0, min(int(new), len(items))), moved)
    return items


def regenerate_image_submitter(ctx: Any, folder: str, title: str, bid: Any,
                               submit: Optional[Callable[[Any], Any]] = None) -> Callable:
    """``regenerate(image)`` for the gallery viewer's **Regenerate image**: the Interactive Images job with
    ``params["regenerate_image"]`` = ``{"file"}`` (the desktop ``start_regenerate_image``). Returns the job id."""
    from glossarion_mobile.services.jobs import JobSpec

    async def regenerate(image: Any) -> Optional[str]:
        file = str(getattr(image, "file", image) or "")
        spec = JobSpec(kind=KIND, title=f"Regenerate image · {file}", inputs=(folder,),
                       params={"regenerate_image": {"file": file}},
                       origin={"type": "tool", "label": "Tools · Interactive Images", "bid": bid})
        try:
            return await (submit or ctx.submit)(spec)
        except Exception as exc:
            ctx.say(f"Could not start: {exc}")
            return None
    return regenerate


def fix_image_submitter(ctx: Any, folder: str, title: str, bid: Any,
                        submit: Optional[Callable[[Any], Any]] = None) -> Callable:
    """``fix(image, prompt)`` for the gallery's **Fix this image…**: the Interactive Images job with
    ``params["fix_image"]`` = ``{"file", "prompt"}`` (the desktop ``start_fix``; the prompt exactly as written).
    Returns the job id."""
    from glossarion_mobile.services.jobs import JobSpec

    async def fix(image: Any, prompt: str) -> Optional[str]:
        file = str(getattr(image, "file", image) or "")
        spec = JobSpec(kind=KIND, title=f"Fix image · {file}", inputs=(folder,),
                       params={"fix_image": {"file": file, "prompt": str(prompt)}},
                       origin={"type": "tool", "label": "Tools · Interactive Images", "bid": bid})
        try:
            return await (submit or ctx.submit)(spec)
        except Exception as exc:
            ctx.say(f"Could not start: {exc}")
            return None
    return fix


def redraw_images_submitter(ctx: Any, folder: str, title: str, bid: Any,
                            submit: Optional[Callable[[Any], Any]] = None) -> Callable:
    """``redraw(images, prompt=None)`` for the gallery's **Fix selected** (``prompt``: the fix text) and **Regenerate
    selected** (None): one Interactive Images job over all of them, ``params["redraw_images"]``. Returns the job id."""
    from glossarion_mobile.services.jobs import JobSpec

    async def redraw(images: Sequence[Any], prompt: Optional[str] = None) -> Optional[str]:
        files = [str(getattr(image, "file", image) or "") for image in images]
        spec = JobSpec(kind=KIND, title=f"{'Regenerate' if prompt is None else 'Fix'} {len(files)} images",
                       inputs=(folder,), params={"redraw_images": {"files": files, "prompt": prompt}},
                       origin={"type": "tool", "label": "Tools · Interactive Images", "bid": bid})
        try:
            return await (submit or ctx.submit)(spec)
        except Exception as exc:
            ctx.say(f"Could not start: {exc}")
            return None
    return redraw


def regenerate_sheet_submitter(ctx: Any, folder: str, title: str, bid: Any,
                               submit: Optional[Callable[[Any], Any]] = None) -> Callable:
    """``regenerate(name, rel, parent_rel)`` for a ``BookPictures`` outside the Characters screen (the Book page's
    gallery): the same job, without the cards' working… state."""
    async def regenerate(name: str, rel: str, parent_rel: Optional[str] = None) -> Optional[str]:
        try:
            return await submit_references_job(ctx, folder, title, bid, [name], (_core().REGENERATE_SHEET_STEP,),
                                               False, {name: {rel: parent_rel}}, submit=submit)
        except Exception as exc:
            ctx.say(f"Could not start: {exc}")
            return None
    return regenerate


def picture_sheets_submitter(ctx: Any, folder: str, title: str, bid: Any,
                             submit: Optional[Callable[[Any], Any]] = None) -> Callable:
    """``create(name, pictures)`` (Create reference sheet) for a ``BookPictures`` outside the Characters screen, like
    :func:`regenerate_sheet_submitter`."""
    async def create(name: str, pictures: Sequence[Any]) -> Optional[str]:
        try:
            return await submit_references_job(ctx, folder, title, bid, [name], (), submit=submit, pictures=pictures)
        except Exception as exc:
            ctx.say(f"Could not start: {exc}")
            return None
    return create


class _CharacterCard:
    """One character of the Characters tab (desktop ``CharacterCard``), folded by default: a row with the chevron,
    the first picture, the name, the glossary gender, the note, the status, the profile state, the Priority slider
    (0-5), the Narrator box, Generate profile / Generate art and the glossary text behind Read more. A tap on the row
    opens it: every picture (each reference sheet), the profile field (saved as yours a moment after the typing stops
    and when the card folds), Replace art, Add own image and 🗑 Delete, built the first time it opens. The screen keeps
    one card per name and refreshes it in place; the card's control is updated on its own (``IsolatedContainer``)."""

    def __init__(self, screen: "InteractiveImagesScreen", name: str) -> None:
        self.screen = screen
        self.name = name
        self.open = False
        self.note_text = ""
        self.busy = False
        self.user: list = []
        self.drawn: list = []
        self.order: list = []   # every picture in card order
        self.face_shown: Any = object()
        self.pictures_shown: Any = object()
        self.details: Optional[ft.Column] = None
        ctx, n = screen.ctx, name
        muted, small = ft.Colors.ON_SURFACE_VARIANT, ft.TextThemeStyle.LABEL_SMALL
        style = small_style()
        self.chevron = ft.Text("▸", tooltip=CARD_OPEN_TIP, key=f"ix-ref-chevron-{n}")
        # the multi-select box (desktop Ctrl / Shift click): ticked cards are generated together
        self.select = ft.Checkbox(value=False, tooltip=SELECT_TIP, key=f"ix-ref-select-{n}",
                                  on_change=lambda e: screen.set_selected(n, bool(e.control.value)))
        self.profile_base = "Generate profile"
        self.art_base = "Generate art"
        self.face = ft.Container(width=FOLDED_PICTURE[0], height=FOLDED_PICTURE[1], alignment=ft.Alignment.CENTER,
                                 border_radius=tokens.RADII["chip"], bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
                                 key=f"ix-ref-face-{n}")
        self.gender = ft.Text("", theme_style=small, color=muted, visible=False, key=f"ix-ref-gender-{n}")
        self.note = ft.Text("", theme_style=small, color=ft.Colors.ORANGE, visible=False, key=f"ix-ref-note-{n}")
        self.status = ft.Text("", theme_style=small, color=muted, visible=False, key=f"ix-ref-status-{n}")
        self.state = ft.Text("", theme_style=small, color=muted, key=f"ix-ref-state-{n}")
        # the profile's type: Character / Object (Other shows as the "Not a visible thing" mark)
        self.kind = ft.Text("", theme_style=small, color=muted, visible=False, key=f"ix-ref-type-{n}")
        # "Not a visible thing": the object profile reply said it cannot be seen; Ask again clears the mark
        core_ = _core()
        self.not_visible = ft.Text(core_.NOT_VISIBLE_LABEL, theme_style=small, color=ft.Colors.ORANGE, visible=False,
                                   tooltip=core_.NOT_VISIBLE_TOOLTIP, key=f"ix-ref-not-visible-{n}")
        # the profile reply's comment about it, small and muted next to the mark
        self.not_visible_comment = ft.Text("", theme_style=small, color=muted, visible=False,
                                           key=f"ix-ref-not-visible-comment-{n}")
        self.ask_again_button = ft.TextButton(
            content=core_.NOT_VISIBLE_CLEAR_LABEL, style=style, visible=False, key=f"ix-ref-ask-again-{n}",
            tooltip=(f"Clear the \"{core_.NOT_VISIBLE_LABEL}\" mark: the next Auto Expand Profiles or Generate "
                     "profile asks the text model about this entry again"),
            on_click=lambda e: ctx.spawn(screen.clear_not_visible(n)))
        self.narrator = ft.Checkbox(
            label='Narrator ("I")', key=f"ix-ref-narrator-{n}", width=140, label_style=ft.TextStyle(size=12),
            tooltip=("This character tells the story in the first person: its profile also reads the paragraphs "
                     "where \"I\" describes their own looks. One narrator per book."),
            on_change=lambda e: ctx.spawn(screen.set_narrator(n, bool(e.control.value))))
        # Priority 0-5 (desktop QSlider): the number follows the drag, the book's references.json is saved when
        # the drag ends
        core = _core()
        self.priority_label = ft.Text("Priority", theme_style=small, color=muted, tooltip=PRIORITY_TOOLTIP,
                                      key=f"ix-ref-priority-label-{n}")
        self.priority = ft.Slider(min=0, max=core.MAX_PRIORITY, divisions=core.MAX_PRIORITY, value=0, width=96,
                                  tooltip=PRIORITY_TOOLTIP, key=f"ix-ref-priority-{n}",
                                  on_change=lambda e: self._on_priority_drag(e.control.value),
                                  on_change_end=lambda e: ctx.spawn(screen.set_priority(n, e.control.value)))
        self.priority_value = ft.Text("0", theme_style=small, color=muted, key=f"ix-ref-priority-value-{n}")
        self.profile_button = ft.FilledTonalButton(
            content="Generate profile", style=style, key=f"ix-ref-profile-{n}",
            on_click=lambda e: ctx.spawn(screen.card_generate(n, "profile")))
        self.art_button = ft.FilledTonalButton(content="Generate art", style=style, key=f"ix-ref-art-{n}",
                                               on_click=lambda e: ctx.spawn(screen.card_generate(n, "art")))
        # Regenerate art ▾: how many versions to draw at once
        self.art_versions_button = ft.FilledTonalButton(
            content="▾", key=f"ix-ref-art-versions-{n}", tooltip=core.REGENERATE_VERSIONS_TIP,
            style=style, width=32, on_click=lambda e: ctx.spawn(screen.card_versions(n)))
        # Add additional art: only on a card with a picture; draws the planned sheets not drawn yet, else one more
        self.more_art_button = ft.FilledTonalButton(
            content=core.ADDITIONAL_ART_LABEL, style=style, key=f"ix-ref-more-art-{n}", visible=False,
            on_click=lambda e: ctx.spawn(screen.card_generate(n, core.ADDITIONAL_ART_STEP)))
        # the art versions: ◀ Previous / "v2 / 5" / Next ▶ / View versions (none is ever dropped)
        self.undo_art_button = ft.TextButton(content=core.PREVIOUS_VERSION_LABEL, style=style, key=f"ix-ref-undo-art-{n}",
                                             disabled=True, on_click=lambda e: ctx.spawn(screen.undo_art(n)))
        self.version_text = ft.Text("", theme_style=small, color=muted, visible=False, key=f"ix-ref-version-{n}")
        self.redo_art_button = ft.TextButton(content=core.NEXT_VERSION_LABEL, style=style, key=f"ix-ref-redo-art-{n}",
                                             disabled=True, on_click=lambda e: ctx.spawn(screen.redo_art(n)))
        self.versions_button = ft.TextButton(content=core.VIEW_VERSIONS_LABEL, style=style, key=f"ix-ref-versions-{n}",
                                             tooltip=core.VIEW_VERSIONS_TIP, visible=False,
                                             on_click=lambda e: screen.view_versions(n))
        self.entry_text, self.entry_more = screen._entry_controls(n, "")
        priority = ft.Row([self.priority_label, self.priority, self.priority_value], spacing=0, tight=True,
                          vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.facts = [ft.Text(n, weight=ft.FontWeight.W_600), self.gender, self.note, self.status, self.state,
                      self.kind, self.not_visible, self.not_visible_comment, self.ask_again_button]
        self.choices = [priority, self.narrator]
        self.top, self.choices_row = (ft.Row([], wrap=True, spacing=tokens.SPACING["sm"], run_spacing=0,
                                             vertical_alignment=ft.CrossAxisAlignment.CENTER) for _row in range(2))
        # the art versions stay together on one line; the whole row has the card's full width
        self.versions_row = ft.Row([self.undo_art_button, self.version_text, self.redo_art_button,
                                    self.versions_button], spacing=0, run_spacing=0, wrap=True, tight=True,
                                   vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.actions = ft.Row([self.profile_button, ft.Row([self.art_button, self.art_versions_button], spacing=2,
                                                           tight=True), self.more_art_button, self.versions_row],
                              wrap=True, spacing=tokens.SPACING["xs"], run_spacing=tokens.SPACING["xxs"],
                              vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.row = ft.Container(
            content=ft.Row([
                self.select, self.chevron, self.face,
                ft.Column([self.top, ft.Row([self.entry_text, self.entry_more], wrap=True, spacing=tokens.SPACING["xs"],
                                       run_spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER)],
                          spacing=tokens.SPACING["xxs"], tight=True, expand=True),
            ], spacing=tokens.SPACING["sm"], vertical_alignment=ft.CrossAxisAlignment.START),
            on_click=lambda e: self.set_open(not self.open), key=f"ix-ref-row-{n}")
        self.column = ft.Column([self.row, self.choices_row, self.actions], spacing=tokens.SPACING["xs"], tight=True)
        self.control = IsolatedContainer(
            content=anchored_column(f"ix-ref-{n}", [self.column]), padding=ft.Padding.symmetric(horizontal=10, vertical=6),
            bgcolor=ft.Colors.SURFACE_CONTAINER, border_radius=tokens.RADII["card"], key=f"ix-ref-{n}")
        self.phone: Optional[bool] = None
        screen.measure(self.control)
        self.arrange(surface.size_class(getattr(ctx, "page", None)) is SizeClass.PHONE)

    def arrange(self, phone: bool) -> bool:
        """Priority and Narrator stand after the name; on a phone, under the picture on a line of their own (beside
        the 16:9 picture there is no room for them). False: nothing moved."""
        if phone == self.phone:
            return False
        self.phone = phone
        self.top.controls = [*self.facts] if phone else [*self.facts, *self.choices]
        self.choices_row.controls = [*self.choices] if phone else []
        self.choices_row.visible = phone
        return True

    # ---- the folded row -----------------------------------------------------------------------------

    def refresh(self, note: str, busy: bool, reason: Optional[str], entry: str, gender: str,
                settings: Any = None) -> None:
        """Show the screen's current references for this name (a value that did not change is not sent again);
        ``settings``: the character settings (Reference sheets per character), read from the config when absent."""
        core = _core()
        screen, n = self.screen, self.name
        pictures = core.character_pictures(screen.refs, n)   # card order: the one you set (drag, Move left / right)
        self.order = [rel for rel, _drawn in pictures]
        self.user = [rel for rel, drawn in pictures if not drawn]
        self.drawn = [rel for rel, drawn in pictures if drawn]
        self.note_text, self.busy = note, busy
        self.gender.value, self.gender.visible = gender, bool(gender)
        self.note.value, self.note.visible = note, bool(note)
        status = "working…" if n in screen.working else ""
        self.status.value, self.status.visible = status, bool(status)
        self.state.value = screen._profile_state(n)
        types = (settings if settings is not None else screen.character_settings()).entry_types or None
        kind = core.profile_type(screen.refs, screen.glossary_entries or [], n, types)
        kind = kind if kind in (core.TYPE_CHARACTER, core.TYPE_OBJECT) else ''
        self.kind.value, self.kind.visible = kind, bool(kind)
        unseen = core.is_not_visible(screen.refs, n)
        self.not_visible.visible = self.ask_again_button.visible = unseen
        comment = core.not_visible_comment(screen.refs, n) if unseen else ''
        self.not_visible_comment.value, self.not_visible_comment.visible = comment, bool(comment)
        self.not_visible.tooltip = core.NOT_VISIBLE_TOOLTIP + ("\n\n" + comment if comment else "")
        self.ask_again_button.disabled = busy or reason is not None
        self.narrator.value = core.is_narrator(screen.refs, n)
        self.narrator.disabled = busy
        self._show_priority_value(core.character_priority(screen.refs, n))
        self.priority.disabled = busy
        has_profile = core.get_profile(screen.refs, n) is not None
        self.profile_base = "Regenerate profile" if has_profile else "Generate profile"
        redraws = core.has_sheets(screen.refs, n)
        self.art_base = "Regenerate art" if redraws else "Generate art"
        self.show_selection(push=False)
        for button in (self.profile_button, self.art_button, self.art_versions_button):
            # the Generate buttons wait for the job service and a free queue
            button.disabled = reason is not None
            button.tooltip = reason
        if reason is None:
            self.art_button.tooltip = ART_TIP_AGAIN if redraws else ART_TIP_NEW
            self.art_versions_button.tooltip = core.REGENERATE_VERSIONS_TIP
        self._refresh_more_art(reason, settings)
        self._refresh_undo(busy)
        screen._set_entry(self.entry_text, self.entry_more, n, entry)
        self.refresh_pictures()
        if self.details is not None:
            self.refresh_details()

    def show_selection(self, *, push: bool = True) -> None:
        """The box follows the screen's selection; a ticked card's buttons name how many are generated at once
        (``core.batch_button_text``: "Generate profile (3)")."""
        core = _core()
        picked = self.screen.selected
        count = self.screen.selected_count if self.name in picked else 0
        self.select.value = self.name in picked
        self.profile_button.content = core.batch_button_text(self.profile_base, count)
        self.art_button.content = core.batch_button_text(self.art_base, count)
        self.control.border = ft.Border.all(2, ft.Colors.PRIMARY) if self.name in picked else None
        if push:
            try:
                self.screen.ctx.push(self.select, self.profile_button, self.art_button, self.control)
            except RuntimeError:   # a card a later render froze: the next render shows it
                log.debug("the selection of %s is frozen", self.name)

    def _refresh_more_art(self, reason: Optional[str], settings: Any) -> None:
        """**Add additional art** (desktop ``CharacterCard``): shown when this character has a picture, on when no
        job runs; it draws the planned sheets (up to Reference sheets per character) not drawn yet, else one more."""
        core = _core()
        screen, n, button = self.screen, self.name, self.more_art_button
        button.visible = bool(core.character_pictures(screen.refs, n))
        if not button.visible:
            button.disabled = True
            return
        if settings is None:
            settings = screen.character_settings()
        count = len(core.planned_additions(screen.refs, n, settings))
        button.disabled = reason is not None
        button.tooltip = reason if reason is not None else core.additional_art_tooltip(count)

    def _refresh_undo(self, busy: bool) -> None:
        """**◀ Previous** / "v2 / 5" / **Next ▶** / **View versions** (desktop ``CharacterCard``):
        shown when the character has pictures or other versions, ◀ / ▶ on when there is a version that way and no job
        runs; the tooltips name the version they show."""
        core = _core()
        refs, n = self.screen.refs, self.name
        index, count = core.art_version_position(refs, n)
        text = core.art_version_text(refs, n)
        self.version_text.value, self.version_text.visible = text, bool(text)
        self.versions_button.visible = bool(text)
        self.versions_button.disabled = busy
        for button, can, delta in ((self.undo_art_button, index > 0, -1), (self.redo_art_button, index < count - 1, 1)):
            button.visible = self.versions_row.visible = bool(text)
            button.disabled = busy or not can
            button.tooltip = core.PICTURE_BUSY_NOTE if busy and can else core.art_version_tooltip(refs, n, delta)

    def _show_priority_value(self, value: Any) -> int:
        """The slider and the number next to it show ``value`` (0-5)."""
        try:
            value = _core().coerce_priority(round(float(value or 0)))
        except (TypeError, ValueError):
            value = 0
        if self.priority.value != value:
            self.priority.value = value
        self.priority_value.value = str(value)
        return value

    def _on_priority_drag(self, value: Any) -> None:
        """The slider moves: the number follows (saved when the drag ends)."""
        self._show_priority_value(value)
        try:
            self.screen.ctx.push(self.priority_value)
        except RuntimeError:   # a card a later render froze: the next render shows it
            log.debug("the priority of %s is frozen", self.name)

    def pictures_in(self, rels: set) -> bool:
        """Whether this card shows one of ``rels`` (its first picture, or any when open)."""
        pictures = self.order
        return bool(rels.intersection(pictures if self.open else pictures[:1]))

    def refresh_pictures(self) -> None:
        """The folded picture (the first in card order) and, when open, the pictures strip."""
        pictures = self.order
        rel = pictures[0] if pictures else None
        kind, data, key = self.screen.thumb_state(rel)
        shown = (kind, key, len(pictures))
        if shown != self.face_shown:
            self.face_shown = shown
            width, height = FOLDED_PICTURE
            small = ft.TextThemeStyle.LABEL_SMALL
            if kind == "ok":
                self.face.content = ft.Image(src=data, width=width, height=height, fit=ft.BoxFit.CONTAIN,
                                             border_radius=tokens.RADII["chip"])
            else:
                self.face.content = ft.Text({"none": "No art", "loading": "…", "missing": "missing"}[kind],
                                            theme_style=small, color=ft.Colors.ON_SURFACE_VARIANT)
            self.face.border = (ft.Border.all(1, ft.Colors.OUTLINE_VARIANT) if kind == "none" else None)
            self.face.tooltip = ("Add your art first, or Generate" if kind == "none"
                                 else f"{len(pictures)} picture(s): unfold the card to see them all")
        if self.details is not None:
            self._fill_pictures()

    # ---- the open part --------------------------------------------------------------------------------

    def set_open(self, value: bool, *, push: bool = True) -> None:
        """Open or fold the card; opening builds the open part the first time and reads its pictures."""
        value = bool(value)
        screen = self.screen
        if value:
            self.ensure_details()
            screen.cards_open.add(self.name)
        else:
            screen.cards_open.discard(self.name)
            if self.open and push:
                screen.flush_profile(self.name)   # folding saves what is being typed now
        self.open = value
        if self.details is not None:
            self.details.visible = value
        self.chevron.value = "▾" if value else "▸"
        self.chevron.tooltip = CARD_FOLD_TIP if value else CARD_OPEN_TIP
        if push:
            screen.ctx.push(self.control)
            if value and screen.folder:
                screen.ctx.spawn(screen.load_thumbs([self.name]))

    def ensure_details(self) -> ft.Column:
        """Build the open part (once): the pictures, the profile field (saved by itself a moment after the typing
        stops), Replace art, Add own image and 🗑 Delete; built during a job it starts disabled."""
        if self.details is not None:
            return self.details
        screen, ctx, n = self.screen, self.screen.ctx, self.name
        # the pictures in card order (the order Sheets sent per character uses): drag one to reorder (a long press on
        # a phone, the handle on a desktop), tap to open the viewer, ⋯ or a right-click for the picture menu
        self.pictures = ft.ReorderableListView(controls=[], horizontal=True, height=STRIP_HEIGHT, spacing=6,
                                               on_reorder=self._on_reorder, key=f"ix-ref-pictures-{n}")
        self.no_pictures = ft.Text("Add your art first, or Generate", theme_style=ft.TextThemeStyle.BODY_SMALL,
                                   color=ft.Colors.ON_SURFACE_VARIANT, key=f"ix-ref-none-{n}")
        # no Save button: the text is saved as your own once the typing pauses (and when the card folds)
        self.profile = ft.TextField(
            value="", multiline=True, min_lines=3, max_lines=8, dense=True, label="Profile", key=f"ix-ref-text-{n}",
            tooltip=PROFILE_BOX_TOOLTIP,
            hint_text="No profile yet: Generate profile writes one from the translated chapters, or type your own",
            on_change=lambda e: screen.profile_changed(n, e.control.value or ""),
            on_blur=lambda e: screen.flush_profile(n))
        # 🖼 Replace art ▾: your own image / the book's images / generated images (a choice with nothing to pick is off)
        core = _core()
        self.replace_items = {
            choice: ft.PopupMenuItem(content=menu_label(label), key=f"ix-ref-replace-{choice}-{n}",
                                     on_click=lambda e, c=choice: ctx.spawn(screen.replace_art(n, c)))
            for choice, label, _tip in core.REPLACE_ART_CHOICES}
        self.replace_button = ft.PopupMenuButton(
            content=ft.Text("🖼 Replace art ▾", color=ft.Colors.PRIMARY), items=list(self.replace_items.values()),
            tooltip="Replace the pictures Glossarion drew for this character", key=f"ix-ref-replace-{n}")
        self.add_button = ft.TextButton(content="Add own image…", key=f"ix-ref-img-{n}",
                                        on_click=lambda e: ctx.spawn(screen.add_images(n)))
        self.delete_button = ft.TextButton(content="🗑 Delete", key=f"ix-ref-delete-{n}", tooltip=DELETE_CHARACTER_TIP,
                                           style=ft.ButtonStyle(color=text_color(ft.Colors.ERROR)),
                                           on_click=lambda e: ctx.spawn(screen.remove_character(n)))
        self.details = ft.Column([
            self.pictures, self.no_pictures, self.profile,
            # no expanding spacer: an expanding control inside a wrapping row is a Flutter layout error (the rest of
            # the card rendered as a grey box)
            ft.Row([self.replace_button, self.add_button, self.delete_button],
                   wrap=True, spacing=6, run_spacing=2, vertical_alignment=ft.CrossAxisAlignment.CENTER),
        ], spacing=tokens.SPACING["xs"], tight=True, visible=self.open, key=f"ix-ref-open-{n}")
        self.column.controls.append(self.details)
        self.refresh_details()
        return self.details

    def refresh_details(self) -> None:
        screen, n = self.screen, self.name
        text = screen.drafts.get(n, _core().profile_text(screen.refs, n))
        # only a different text replaces the box's: a new value resets its cursor and undo history (Ctrl+Z); while a
        # save is pending the box shows the text being typed (the draft), never the stored one
        if (self.profile.value or "").strip() != text.strip():
            self.profile.value = text
        # read-only, not disabled, while the job writes it: Flutter hands a disabled field's keyboard focus back to
        # the field focused before (another card's profile), and a field that gains focus scrolls the list to show
        # its caret (owner 2026-12-18: "why does clicking regenerate art affect my scroll position")
        self.profile.read_only = self.busy and n in screen.working
        for button in (self.replace_button, self.add_button, self.delete_button):
            button.disabled = self.busy
        self.replace_button.content.opacity = DISABLED_OPACITY if self.busy else 1.0
        core = _core()
        empty = screen.replace_empty
        note = core.replace_art_note(empty)
        self.replace_button.tooltip = ("Replace the pictures Glossarion drew for this character"
                                       + (f"\n{note}" if note else ""))
        for choice, item in self.replace_items.items():
            item.disabled = choice in empty
            item.content = menu_label(next(label for c, label, _t in core.REPLACE_ART_CHOICES if c == choice) + (
                f" ({core.REPLACE_ART_EMPTY[choice]})" if choice in empty else ""), choice not in empty)
        self._fill_pictures()

    def _fill_pictures(self) -> None:
        """The open card's pictures in card order: tap opens the viewer, ⋯ or a right-click the picture menu (🔍 Open,
        Regenerate sheet, Regenerate sheet from…, Create reference sheet…, Rename, Move left / right, Delete sheet…),
        drag reorders. A picture's tooltip names it (your name for it, else its sheet's label)."""
        from glossarion_mobile.ui.library.book_pictures import picture_menu_items

        core = _core()
        screen, n = self.screen, self.name
        pictures = list(self.order)
        multiple = len(self.drawn) > 1
        busy = self.busy or bool(screen.picture_busy())
        states = {rel: screen.pictures.state(n, rel) for rel in pictures}
        shown = tuple((rel, screen.thumb_state(rel)[0], screen.thumb_keys.get(rel), states[rel]["label"],
                       states[rel]["can_left"], states[rel]["can_right"], tuple(states[rel]["choices"]),
                       states[rel]["first"]) for rel in pictures) + (busy,)
        if shown == self.pictures_shown:
            return
        self.pictures_shown = shown
        tiles: list = []
        for rel in pictures:
            kind, data, _key = screen.thumb_state(rel)
            state = states[rel]
            base = os.path.basename(rel)
            image = (ft.Image(src=data, width=THUMB_PX, height=THUMB_PX, fit=ft.BoxFit.COVER,
                              border_radius=tokens.RADII["card"]) if kind == "ok"
                     else ft.Container(content=ft.Text("…") if kind == "loading" else ft.Icon(ft.Icons.BROKEN_IMAGE),
                                       width=THUMB_PX, height=THUMB_PX, alignment=ft.Alignment.CENTER,
                                       bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH))
            def act(what: str, r: str = rel) -> Any:
                return screen.ctx.spawn(screen.picture_action(n, r, what))

            menu = ft.PopupMenuButton(
                content=ft.Text("⋯", size=16), tooltip="Picture actions", key=f"ix-ref-thumb-menu-{n}-{base}",
                items=picture_menu_items(state, act, key=f"ix-ref-thumb-{n}-{base}"))
            # the name line: your name for it, else (with more than one drawn sheet) the sheet's label
            name_line = (f"Reference sheet: {state['label']}\n" if state["drawn"] and (multiple or state["name"])
                         else f"{state['name']}\n" if state["name"] else "")
            tiles.append(ft.Container(
                content=ft.Column([
                    ft.ContextMenu(content=image, key=f"ix-ref-thumb-right-{n}-{base}",
                                   secondary_items=picture_menu_items(state, act, key=f"ix-ref-right-{n}-{base}")),
                    # beside the drag handle a desktop draws in the middle of this line
                    ft.Container(content=menu, width=THUMB_PX, height=STRIP_HEIGHT - THUMB_PX - 4,
                                 alignment=ft.Alignment.CENTER_RIGHT),
                ], spacing=2, tight=True),
                # shown by the mouse only: a tooltip that opens on a long press takes the drag away on a phone
                tooltip=ft.Tooltip(message=name_line + ("drawn by Glossarion" if state["drawn"] else "your image")
                                   + " · tap: open · ⋯: actions · drag: reorder",
                                   trigger_mode=ft.TooltipTriggerMode.MANUAL),
                key=f"ix-ref-thumb-{n}-{base}", ink=True,
                on_click=lambda e, r=rel: screen.open_reference_image(r, n)))
        self.pictures.controls = tiles
        self.pictures.visible = bool(pictures)
        self.no_pictures.visible = not pictures

    def _on_reorder(self, e: Any) -> Any:
        """A picture was dragged to another place: that order is saved (one art undo step, ``Reorder pictures``).
        Flet does not move ``controls`` itself (1.0.3); the strip is redrawn from the saved order."""
        old, new = int(getattr(e, "old_index", 0) or 0), int(getattr(e, "new_index", 0) or 0)
        return self.screen.ctx.spawn(self.screen.set_picture_order(self.name, reordered(self.order, old, new)))


class InteractiveImagesScreen(Screen):
    title = "Interactive Images"

    def __init__(self, match: Optional[RouteMatch], ctx: Any) -> None:
        super().__init__(match)
        self.ctx = ctx
        self.state = ctx.tool_state.setdefault("interactive_images", {})
        self.target: Optional[tg.ToolTarget] = self.state.get("target")
        tab = match.get("tab") if match is not None else None
        tab = TAB_ALIASES.get(tab, tab)
        self.initial_tab = tab if tab in TABS else "profile"
        self.refs: dict = _core().empty_references()
        #: bumped by every save of ``refs``: a load that started before a save read the file before it was written,
        #: so it must not put what it read back over the saved references
        self.refs_saves = 0
        #: Replace art ▾'s choices with no picture to pick (``core.REPLACE_ART_BOOK`` / ``REPLACE_ART_GENERATED``)
        self.replace_empty: frozenset = frozenset((_core().REPLACE_ART_BOOK, _core().REPLACE_ART_GENERATED))
        self.watch = JobWatch(ctx, self._on_job_end, self._on_job_change, self._on_job_progress)
        self.picker: Any = None
        self.editor: Any = None
        self.bar: Any = None
        self.preview = StylePreview(ctx)
        self.css_editor_open = False
        self.last_css_job: Optional[str] = None
        self.tab_built: dict = {}
        #: the restore of the last book (``open_running_or_last``) while it runs
        self.restore_task: Any = None
        self._restoring = False
        from glossarion_mobile.ui.library.book_pictures import BookPictures

        #: the cards' pictures (and this screen's gallery and viewers): every change one art undo step, saved with
        #: ``_save_refs`` so the cards show it
        self.pictures = BookPictures(ctx, lambda: self.folder, refs=lambda: self.refs, save=self._save_pictures,
                                     busy=self.picture_busy, regenerate=self.regenerate_sheet,
                                     create_sheets=self.create_picture_sheets,
                                     begin=self._begin_refs_edit)
        self.viewer: Any = None

    # ---- layout -----------------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        self.book_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_MEDIUM, expand=True, key="ix-book")
        self.build_button = ft.FilledButton(content="▶ Build pending", key="ix-tool-build",
                                            on_click=lambda e: self.ctx.spawn(self.build_pending()))
        self.progress_button = ft.TextButton(content="Images tab", icon=ft.Icons.LIST_ALT, key="ix-tool-progress",
                                             on_click=lambda e: self.open_progress())
        self.gallery_button = ft.TextButton(content="🖼 Gallery", key="ix-tool-gallery",
                                            on_click=lambda e: self.open_gallery())
        book = ft.Container(content=ft.Column([
            ft.Row([ft.Icon(ft.Icons.MENU_BOOK, size=18), self.book_text,
                    ft.TextButton(content="Choose…", on_click=lambda e: self.open_picker(), key="ix-choose")],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            ft.Row([self.build_button, self.progress_button, self.gallery_button], wrap=True, spacing=8),
        ], spacing=4, tight=True), padding=ft.Padding.symmetric(horizontal=12, vertical=6),
            bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, key="ix-book-strip")
        bodies = {"profile": self._profile_tab(), "models": self._models_tab(),
                  "characters": self._characters_tab(), "styles": self._styles_tab()}
        self.tabs = ft.Tabs(
            length=len(TABS), selected_index=TABS.index(self.initial_tab), expand=True, on_change=self._on_tab,
            content=ft.Column([
                ft.TabBar(tabs=[ft.Tab(label=_TAB_LABELS[t]) for t in TABS], scrollable=True, key="ix-tabbar"),
                ft.TabBarView(controls=[bodies[t] for t in TABS], expand=True, key="ix-tabview"),
            ], expand=True, spacing=0),
            key="ix-tabs")
        self._render_book()
        return ft.Column([book, self.tabs], spacing=0, expand=True, key="ix-screen")

    @staticmethod
    def _page(controls: Sequence[ft.Control], key: str) -> ft.Control:
        return ft.ListView(controls=list(controls), expand=True, spacing=tokens.SPACING["md"],
                           padding=ft.Padding.symmetric(horizontal=12, vertical=8), key=key)

    @property
    def current_tab(self) -> str:
        index = getattr(getattr(self, "tabs", None), "selected_index", 0) or 0
        return TABS[index] if 0 <= index < len(TABS) else TABS[0]

    def set_tab(self, name: str) -> None:
        if name in TABS and getattr(self, "tabs", None) is not None:
            self.tabs.selected_index = TABS.index(name)
            self.ctx.push(self.tabs)
            self._on_tab()

    def _on_tab(self, e: Any = None) -> None:
        self.sync_from_config()   # a switch changed on another tab (or in Settings) shows here
        if self.current_tab == "characters" and self.folder and not self.refs_loading:
            # a run (here or from the chat) may have written references.json since the cards were drawn; unsaved
            # profile edits are the ``drafts`` the cards are built from, so the reload keeps them
            self.ctx.spawn(self.load_references())
        if self.current_tab == "styles":
            self.preview.activate()

    # ---- book ---------------------------------------------------------------------------------------

    @property
    def folder(self) -> str:
        return str(getattr(self.target, "folder", "") or "")

    @property
    def book_loading(self) -> bool:
        """The chosen book's references and glossary are not read yet: nothing on screen may be saved as its own."""
        return bool(self.folder) and self.refs_folder != self.folder

    def _render_book(self) -> None:
        target = self.target
        if target is None:
            self.book_text.value = "No book chosen (references and Apply to book need one)"
        else:
            self.book_text.value = f"{target.title} · 📁 {os.path.basename(os.path.normpath(target.folder))}" \
                if target.folder else f"{target.title} · not translated yet"
        reason = self.build_reason()
        self.build_button.disabled = reason is not None
        self.build_button.tooltip = reason
        # while the last book is being restored, both stay usable: a tap opens it once it is back
        restoring = target is None and self.restoring()
        self.progress_button.disabled = not (restoring or (target is not None and target.bid))
        self.gallery_button.disabled = not (restoring or self.folder)
        self.ctx.push(self.book_text, self.build_button, self.progress_button, self.gallery_button)
        if getattr(self, "characters_page", None) is not None:
            self._render_refs()   # the card buttons follow the running job and the chosen book

    def build_reason(self) -> Optional[str]:
        if not self.folder:
            return "Choose a translated book first"
        if not self.ctx.has_kind(KIND):
            return "The job service is not running"
        if self.watch.active() is not None:
            return "Interactive Images is running"
        return None

    def did_show(self) -> None:
        for snap in self.watch.adopt((KIND,)):
            params = getattr(getattr(snap, "spec", None), "params", None) or {}
            if isinstance(params.get("references"), dict):
                self.refs_job = snap.id
                self.working = set(params["references"].get("names") or ())
            elif params.get("expand_style_reference") or params.get("create_reference_sheet"):
                self._show_expanding(snap.id, sheet=bool(params.get("create_reference_sheet")),
                                     count=int(params.get("count") or 1))
        out = self.match.get("out") if self.match is not None else None
        if out:
            self.ctx.spawn(self.preselect_book(out))
        elif self.target is not None:
            # the book's folder may have moved since it was chosen (a chat book filed into the Library)
            self.ctx.spawn(self.follow_moved_book(load=True))
        elif not self.restoring():
            self._restoring = True   # (the buttons below already wait for it)
            self.restore_task = self.ctx.spawn(self.open_running_or_last())
            self._restoring = self.restore_task is not None
        if self.bar is not None:
            self.bar.load()
        self._render_book()
        self.sync_from_config()
        if self.preview.renderer == "":
            self.preview.show(self._css_for(self.style_name))
        if getattr(self, "style_ref_thumb", None) is not None:
            self.ctx.spawn(self.load_style_thumb())
        self._on_tab()

    def sync_from_config(self) -> None:
        """The switches and the style dropdown show the config again: the chat Plan card (or Settings) may have
        changed ``interactive_images_auto_after_translation`` / the style since this screen was built. An unsaved
        CSS edit stays while the shown style and the list are unchanged."""
        presets = _presets()
        config = self.ctx.config_snapshot()
        values = _core().settings_values(config)
        for key, switch in getattr(self, "run_switches", {}).items():
            if switch.value != bool(values[key]):
                switch.value = bool(values[key])
                self.ctx.push(switch)
        tile = getattr(self, "filter_tiles", {}).get(SKIP_KEY)
        if tile is not None:
            tile.refresh()
        self._sync_type_tiles()
        for range_key in (SKIP_RANGE_KEY, GIF_SKIP_RANGE_KEY):
            tile = getattr(self, "range_tiles", {}).get(range_key)
            if tile is not None:
                tile.refresh()
        self._sync_media()
        core = _core()
        settings = core.settings_from_config(config)   # the Video output mode's sheet may have changed these two
        for attr, shown in (("video_duration", settings.video_duration), ("video_resolution", settings.video_resolution)):
            dropdown = getattr(self, attr, None)
            if dropdown is not None and dropdown.value != shown:
                dropdown.value = shown
                self.ctx.push(dropdown)
        style_ref = getattr(self, "style_ref_dropdown", None)
        if style_ref is not None and style_ref.value != values[core.STYLE_REFERENCE_KEY]:
            self.ctx.spawn(self.load_style_thumb())
        workers = getattr(self, "image_workers", None)
        if workers is not None and workers.value != values["interactive_images_image_workers"]:
            workers.value = values["interactive_images_image_workers"]
            self.ctx.push(workers)
        enabled = getattr(self, "css_enabled", None)
        if enabled is not None and enabled.value != bool(config.get(presets.ENABLED_KEY, False)):
            enabled.value = bool(config.get(presets.ENABLED_KEY, False))
            self.ctx.push(enabled)
        dropdown = getattr(self, "style_dropdown", None)
        if dropdown is not None:
            names = presets.preset_names(config)
            active = self.style_name
            if [option.key for option in dropdown.options] != names or dropdown.value != active:
                self._fill_styles(active)
                self.preview.show(self._css_for(active))

    def dispose(self) -> None:
        if getattr(self, "drafts", None):
            self.flush_profiles()   # the screen closes: what is being typed is saved now
        self.watch.stop()
        self.preview.dispose()

    async def preselect_book(self, bid: str, *, remember: bool = True) -> Optional[tg.ToolTarget]:
        service = getattr(self.ctx, "service", None)
        book = service.book_for_bid(bid) if service is not None else None
        if not book:
            return None
        target = await self.ctx.io(tg.target_for_book, service, book)
        if target is not None:
            self.set_target(target, remember=remember)
        return target

    def _saved_target(self, saved: dict) -> Optional[tg.ToolTarget]:
        """Blocking: the target of the last book (its Library row when it still has one)."""
        folder = str(saved.get("folder") or "")
        key = os.path.normcase(os.path.abspath(folder))
        service = getattr(self.ctx, "service", None)
        try:
            for target in tg.library_targets(service) if service is not None else ():
                if target.folder and os.path.normcase(os.path.abspath(target.folder)) == key:
                    return target
        except Exception:
            log.debug("listing the Library for the last book failed", exc_info=True)
        source = str(saved.get("source") or "")
        source = source if source and os.path.isfile(source) else ""
        bid = ""
        try:
            bid = str(self.ctx.bid_for_folder(folder) or "")
        except Exception:
            log.debug("no Library id for the last book", exc_info=True)
        return tg.ToolTarget(title=str(saved.get("title") or os.path.basename(os.path.normpath(folder))),
                             folder=folder, source=source, origin="recent", bid=bid,
                             kind=tg.workspace_kind(folder, source))

    def running_translation(self) -> Optional[dict]:
        """The book of the translation running now (any instance): its Library id, output folder and input."""
        jobs = self.ctx.jobs
        view_of = getattr(jobs, "view", None) if jobs is not None else None
        if not callable(view_of):
            return None
        try:
            view = view_of()
        except Exception:
            log.debug("reading the job queue failed", exc_info=True)
            return None
        from glossarion_mobile.ui.library.book_page import job_kind_of
        from glossarion_mobile.ui.screens.jobs import running_jobs

        for snap in running_jobs(view):
            if snap is None or getattr(snap, "is_terminal", True) or job_kind_of(snap) not in TRANSLATION_KINDS:
                continue
            spec = getattr(snap, "spec", None)
            origin = getattr(spec, "origin", None) or {}
            inputs = list(getattr(spec, "inputs", ()) or ())
            folder = str(getattr(snap, "output_dir", "") or "")
            if origin.get("bid") or folder:
                return {"bid": str(origin.get("bid") or ""), "folder": folder,
                        "source": str(inputs[0]) if inputs else ""}
        return None

    def restoring(self) -> bool:
        """The last book is being restored (``open_running_or_last`` runs)."""
        return self._restoring

    async def open_running_or_last(self) -> Optional[tg.ToolTarget]:
        """No book chosen yet this session: the one being translated now, else the one the screen showed last.
        The book it opens is remembered like a chosen one, so the next app start opens it again."""
        self._restoring = True
        try:
            running = self.running_translation()
            target = None
            if running is not None:
                if running["bid"]:
                    target = await self.preselect_book(running["bid"])
                if target is None and running["folder"] and self.target is None:
                    target = await self.ctx.io(self._saved_target, {
                        "folder": running["folder"], "source": running["source"],
                        "title": os.path.splitext(os.path.basename(running["source"]))[0]})
                    if target is not None and self.target is None:
                        self.set_target(target)
            if target is None:
                target = await self.open_last()
            return target
        finally:
            self._restoring = False
            self._render_book()

    def _newest_built(self, service: Any) -> Optional[tuple]:
        """Blocking: ``(target, time)`` of the translated book whose Interactive Images progress changed last (a
        build from the Book page or after a chat translation), None without one."""
        if service is None:
            return None
        try:
            chats_root = str(getattr(self.ctx, "chats_root", "") or "")
            chat = tg.chat_workspace_targets(chats_root, service=service) if chats_root else []
            rows = tg.recent_output_targets(service, chat_rows=chat)
        except Exception:
            log.debug("listing the recent workspaces failed", exc_info=True)
            return None
        best: Optional[tuple] = None
        for target in rows:
            try:
                built = os.path.getmtime(_core().progress_path(target.folder))
            except OSError:
                continue
            if best is None or built > best[1]:
                best = (target, built)
        return best

    def _last_book(self) -> Optional[tg.ToolTarget]:
        """Blocking: the book the screen opens on when none is chosen: the one it showed last (followed to where
        its folder moved), or a book whose images were built after that (elsewhere: Book page, chat)."""
        service = getattr(self.ctx, "service", None)
        saved = recall_workspace(getattr(self.ctx, "prefs", None), LAST_PREF, service=service)
        newest = self._newest_built(service)
        if newest is not None:
            target, built = newest
            same = saved is not None and os.path.normcase(os.path.abspath(str(saved["folder"]))) == \
                os.path.normcase(os.path.abspath(target.folder))
            if saved is None or (not same and built > float(saved.get("at") or 0)):
                return target
        return self._saved_target(saved) if saved is not None else None

    async def open_last(self) -> Optional[tg.ToolTarget]:
        """No book chosen yet this session: the one the screen showed last (as the SDLXLIFF reviewer does)."""
        target = await self.ctx.io(self._last_book)
        if target is None or self.target is not None:
            return None
        self.set_target(target)   # its folder may have moved, and opening it moves its time on
        return target

    def _moved_target(self, target: Optional[tg.ToolTarget]) -> Optional[tg.ToolTarget]:
        """Blocking: the book of ``target`` where its folder is now, when that folder is gone (a chat book filed
        into the Library, a joined workspace): its Library row, else ``LibraryService.moved_workspace``."""
        folder = str(getattr(target, "folder", "") or "")
        if not folder or os.path.isdir(folder):
            return None
        service = getattr(self.ctx, "service", None)
        if service is None:
            return None
        if target.bid and callable(getattr(service, "book_for_bid", None)):
            try:
                book = service.book_for_bid(target.bid)
                moved = tg.target_for_book(service, book) if book else None
            except Exception:
                log.debug("finding the moved book by its id failed", exc_info=True)
                moved = None
            if moved is not None and moved.folder and os.path.isdir(moved.folder):
                return moved
        moved_folder = moved_workspace(service, folder)
        if not moved_folder:
            return None
        return self._saved_target({"folder": moved_folder, "title": target.title, "source": target.source})

    async def follow_moved_book(self, *, load: bool = False) -> Optional[tg.ToolTarget]:
        """The chosen book again where its folder is now, when it moved; else (``load``) its cards reload."""
        target = self.target
        moved = await self.ctx.io(self._moved_target, target) if target is not None else None
        if moved is not None and self.target is target:
            self.set_target(moved)   # (loads the cards)
            return moved
        if load and self.target is not None:
            await self.load_references()
        return None

    def open_picker(self) -> Any:
        from glossarion_mobile.ui.tools.source_picker import SourcePicker

        def chosen(targets: list) -> None:
            if targets:
                self.set_target(targets[0])

        picker = SourcePicker(self.ctx, title="Interactive Images for…", multi=False,
                              eligible=lambda t: None if t.folder else "Not translated yet",
                              on_done=chosen, segment="library", find_folder=True)
        self.picker = picker
        if self.ctx.page is not None:
            picker.show(self.ctx.page)
        return picker

    def set_target(self, target: tg.ToolTarget, *, remember: bool = True) -> None:
        if getattr(self, "drafts", None):
            self.flush_profiles()   # the profile being typed belongs to the book shown until now
        before = self.folder
        self.target = target
        if self.folder != before and getattr(self, "characters_page", None) is not None:
            self._forget_book()
        self.state["target"] = target
        if remember:
            self.ctx.remember_source("tools.interactive-images", target.title)
            remember_workspace(getattr(self.ctx, "prefs", None), LAST_PREF, target.folder,
                               title=target.title, source=target.source)
        self._render_book()
        self.ctx.spawn(self.load_references())

    def _forget_book(self) -> None:
        """Another book: nothing of the one before stays on screen or can be saved into the new one."""
        self.refs, self.glossary_file, self.glossary_entries, self.glossary_names = \
            _core().empty_references(), None, [], ()
        self.refs_folder, self.refs_error = "", ""
        self.refs_saves += 1   # (a load of the book before is dropped by its folder)
        self.cards, self.cards_open, self.entries_open, self.selected = {}, set(), set(), set()
        self.thumb_keys = {}
        self._empty_search_field()
        self.search = ""
        if self._book_style():
            self.style_ref_read = {}   # the other book's picture: not to be shown or cropped here
            self._render_style_reference()
        editor, self.pick_editor = self.pick_editor, None
        if editor is not None and not editor.closed:
            editor.close()

    def _when_ready(self, opener: Callable[[], Any]) -> bool:
        """``opener`` runs once the book is there: after the last book's restore, or after following a chosen
        book whose folder moved. True when it was deferred."""
        if self.target is None and self.restoring():
            self.ctx.spawn(self._open_after(opener, self.restore_task))
            return True
        if self.folder and not os.path.isdir(self.folder):
            self.ctx.spawn(self._open_after(opener, None))
            return True
        return False

    async def _open_after(self, opener: Callable[[], Any], task: Any) -> Any:
        if task is not None and not task.done():
            try:
                await asyncio.shield(task)
            except Exception:
                log.debug("restoring the last book failed", exc_info=True)
        else:
            await self.follow_moved_book()
        if self.target is None:
            self._need_book()
            return None
        if self.folder and not os.path.isdir(self.folder):
            self.ctx.say("The book's folder is gone: choose the book again")
            return None
        return opener()

    def open_progress(self) -> None:
        if self._when_ready(self.open_progress):
            return
        if self.target is not None and self.target.bid:
            self.ctx.go("library.book", {"bid": self.target.bid}, {"tab": "images"})

    def _image_submitter(self) -> Callable:
        """The gallery viewer's Regenerate image on this book (:func:`regenerate_image_submitter`)."""
        return regenerate_image_submitter(self.ctx, self.folder, str(getattr(self.target, "title", "") or "Book"),
                                          getattr(self.target, "bid", ""))

    def _redraw_submitter(self) -> Callable:
        """The gallery's Fix selected / Regenerate selected on this book (:func:`redraw_images_submitter`)."""
        return redraw_images_submitter(self.ctx, self.folder, str(getattr(self.target, "title", "") or "Book"),
                                       getattr(self.target, "bid", ""))

    def _fix_submitter(self) -> Callable:
        """The gallery's Fix this image… on this book (:func:`fix_image_submitter`)."""
        return fix_image_submitter(self.ctx, self.folder, str(getattr(self.target, "title", "") or "Book"),
                                   getattr(self.target, "bid", ""))

    def open_gallery(self) -> Any:
        """🖼 Gallery: the book's images as cards with multi-select delete (``ui.library.images_gallery``)."""
        from glossarion_mobile.ui.library.images_gallery import ImagesGallery

        if self._when_ready(self.open_gallery):
            return None
        if not self._need_book(loaded=False):
            return None
        bid = getattr(self.target, "bid", "")
        gallery = ImagesGallery(
            self.ctx, self.folder,
            open_chapter=(lambda image: self.ctx.go("library.book", {"bid": bid}, {"tab": "images"})) if bid else None,
            pictures=self.pictures, regenerate_image=self._image_submitter(), fix_image=self._fix_submitter(),
            redraw_images=self._redraw_submitter())
        self.gallery = gallery
        gallery.show(self.ctx.page)
        return gallery

    def view_versions(self, name: str) -> Any:
        """**🖼 View versions** (a card): the Gallery on ``name``'s art versions; ✔ Use this version there makes one
        the card's art."""
        from glossarion_mobile.ui.library.images_gallery import ImagesGallery

        if not self._need_book():
            return None
        gallery = ImagesGallery(self.ctx, self.folder, pictures=self.pictures,
                                regenerate_image=self._image_submitter(),
                                fix_image=self._fix_submitter(),
                                redraw_images=self._redraw_submitter()).show_versions(name)
        self.gallery = gallery
        gallery.show(self.ctx.page)
        return gallery

    def open_style_reference(self) -> Any:
        """A tap on the Art style reference thumbnail: the picture viewer (the gallery's ``ImageViewer``) on it, never
        the system's image app."""
        import interactive_images_progress_core as ipc

        from glossarion_mobile.ui.library.images_gallery import ImageViewer

        core = _core()
        value = core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_KEY]
        path = self.style_ref_read.get("file")
        if value == core.STYLE_REFERENCE_NONE or value != self.style_ref_read.get("value") or not path:
            return None
        image = ipc.viewer_picture(path, f"Art style reference: {core.style_reference_label(value)}")
        if path != self.style_ref_read.get("path"):   # the cropped copy has no name of its own
            stem = os.path.splitext(os.path.basename(self.style_ref_read["path"]))[0]
            image = dataclasses.replace(image, file=f"{stem}_crop.png")
        viewer = ImageViewer(self.ctx, image, key="ix-style")
        self.sheet = self.viewer = viewer
        if self.ctx.page is not None:
            viewer.show(self.ctx.page)
        return viewer

    def source(self) -> str:
        """The chosen book's source file ('' when none is known)."""
        return str(getattr(getattr(self, "target", None), "source", "") or "")

    async def build_pending(self) -> Optional[str]:
        reason = self.build_reason()
        if reason is not None:
            self.ctx.say(reason)
            return None
        target = self.target
        if not await confirm_build_pending(self.ctx, [self.source()], self._pending_counts) \
                or self.target is not target or self.build_reason() is not None:
            return None
        from glossarion_mobile.services.jobs import JobSpec

        spec = JobSpec(kind=KIND, title=self.target.title, inputs=(self.folder,), params={},
                       origin={"type": "tool", "label": "Tools · Interactive Images", "bid": self.target.bid})
        job_id = await self.ctx.submit(spec)
        self.watch.watch(job_id)
        self._render_book()
        return job_id

    def _pending_counts(self) -> tuple:
        """Blocking: how many chapters Build pending works on and how many characters it makes first (as the job counts
        them)."""
        import interactive_images_progress_core as ipc

        config = self.ctx.config_snapshot()
        rules = ipc.glossary_skip_rules(config, _core().glossary_resolver(config))
        return len(ipc.pending_keys(ipc.open_progress(self.folder, rules))), missing_characters(config, self.folder)

    def _on_job_end(self, snap: Any) -> None:
        if getattr(snap, "id", None) in (self.refs_job, self.expand_job):
            (self._references_done if snap.id == self.refs_job else self._style_expanded)(snap)
            self._render_book()
            return
        if self.folder:
            self.ctx.spawn(self._load_after_job())   # the run wrote characters, profiles and pictures
        result = dict(getattr(snap, "result", None) or {})
        css = result.get("interactive_css")
        if isinstance(css, dict) and getattr(snap, "id", None) == self.last_css_job:
            self.store_generated(css)
        elif css is None and getattr(snap, "error", None):
            self.ctx.say(str(snap.error))
        self._render_book()

    # ---- Profile ------------------------------------------------------------------------------------

    def _profile_tab(self) -> ft.Control:
        from glossarion_mobile.ui.glossary.settings_tabs import ProfileBar

        core = _core()
        self.prompt_cards = ft.Column(spacing=8, tight=True, key="ix-prompt-cards")
        self.per_chapter = ft.Dropdown(label="Images per chapter", dense=True, width=180, key="ix-per-chapter",
                                       options=[ft.DropdownOption(key=str(v), text=str(label))
                                                for v, label in core.PER_CHAPTER_OPTIONS],
                                       on_select=lambda e: self.set_per_chapter(e.control.value))
        self.auto_limit = ft.Dropdown(label="Auto limit", dense=True, width=140, key="ix-auto-limit",
                                      options=[ft.DropdownOption(key=v, text=v) for v in core.AUTO_LIMIT_CHOICES],
                                      on_select=lambda e: self.set_auto_limit(e.control.value))
        self.art_style = ft.TextField(label="Art style", dense=True, key="ix-art-style", expand=True,
                                      hint_text=core.DEFAULTS["interactive_images_art_style"],
                                      on_blur=lambda e: self.set_art_style(e.control.value),
                                      on_submit=lambda e: self.set_art_style(e.control.value))
        self.bar = ProfileBar(self.ctx, "interactive_images", prompt_keys=core.InteractiveImagesProfiles.RUNTIME_KEYS,
                              source=InteractiveImagesProfileSource(self.ctx), label="Interactive Images profile",
                              fields=core.InteractiveImagesProfiles.FIELDS, noun="interactive images",
                              on_change=lambda: self.render_prompts() if self.bar is not None else None)
        self.render_prompts()
        values = core.settings_values(self.ctx.config_snapshot())
        self.gender_switch = toggle(value=bool(values["interactive_images_include_gender"]),
                                    key="ix-interactive_images_include_gender",
                                    on_change=lambda e: self.set_value("interactive_images_include_gender",
                                                                       bool(e.control.value)))
        self.subjects = ft.Dropdown(label="Image subjects", dense=True, width=200, key="ix-interactive_images_subjects",
                                    options=[ft.DropdownOption(key=s, text=core.SUBJECT_LABELS[s])
                                             for s in core.SUBJECTS],
                                    value=values["interactive_images_subjects"],
                                    on_select=lambda e: self.set_value("interactive_images_subjects", e.control.value))
        self.placeholder_rows = ft.Column(spacing=6, tight=True, key="ix-placeholder-rows")
        self.render_placeholders()
        range_tiles, self.range_tiles = schema_tiles(self.ctx, (SKIP_RANGE_KEY, GIF_SKIP_RANGE_KEY))
        self.media = ft.Dropdown(
            label="Media", dense=True, width=300, key="ix-media",
            value=core.normalize_media(self.ctx.config_snapshot().get(MEDIA_KEY)),
            options=[ft.DropdownOption(key=v, text=label) for v, label in core.media_options()],
            on_select=lambda e: self.set_value(MEDIA_KEY, e.control.value))
        self._sync_media()
        return self._page([
            card("Characters & scenes", [
                switch_row(self.gender_switch, "Include gender with character names"),
                hint_text("A gender is sent only when it is confident: the glossary and the Relations & Gender "
                          "Tracker agree, or one has it and the other has nothing against it. The wording is the "
                          "{character_gender} placeholder text."),
                ft.Row([self.subjects], wrap=True),
                hint_text("Characters: scenes with the book's characters. Backgrounds: scenery and establishing "
                          "moments without characters. Both: the planner may pick either ({image_subjects})."),
            ], icon="FACE", key="ix-subjects-card"),
            card("Profile", [
                self.bar.control,
                ft.Row([self.media], wrap=True),
                hint_text("GIFs and Mixed are experimental and expensive: a video model draws a short clip per scene "
                          "(the reference images still come from the image model) and it is converted to a GIF, "
                          "which is what the book embeds. Mixed: chapters the image skip range picks get an image, "
                          "chapters the GIF skip range picks get a GIF instead (the GIF wins where both pick one); a "
                          "blank GIF range means no GIFs in Mixed and every chapter with GIFs. Every picture of a "
                          "GIF chapter is a paid clip (images per chapter = clips). Chapters already built keep what "
                          "they have: mark them to rebuild after switching."),
                ft.Row([self.per_chapter, self.auto_limit,
                        hint_text("Auto = one per character the chapter mentions, up to the limit. 0 = styles only: "
                                  "classes from the book's interactive stylesheet, no image model")],
                       wrap=True, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                *range_tiles,
                self.art_style,
                hint_text("The look of every picture, sent through {art_style} in the image prompt. An empty text "
                          "removes that line. Stored per profile."),
                hint_text("Each profile holds the planner, image and CSS prompts, the images per chapter and the "
                          "art style. "
                          "The step runs after translation: a chapter whose text would change is rejected."),
            ], icon="TUNE", key="ix-profile-card"),
            card("Prompts", [
                self.prompt_cards,
                # the placeholder texts have their own sheet, like the desktop's Placeholder texts… window
                ft.Row([ft.TextButton(content="Placeholder texts…", icon=ft.Icons.TEXT_FIELDS,
                                      key="ix-placeholders-open", on_click=lambda e: self.open_placeholders())]),
            ], icon="EDIT_NOTE", key="ix-prompts-card"),
        ], "ix-profile")

    def open_placeholders(self) -> Any:
        """The placeholder texts in their own sheet (one row each: text, Edit, Reset when edited)."""
        from glossarion_mobile.ui.glossary.common import SheetHost, sheet

        self.render_placeholders()
        if getattr(self, "placeholder_host", None) is None:
            self.placeholder_host = SheetHost(self.ctx)
        dialog = sheet("Placeholder texts", [
            hint_text("Every word the step puts into a request comes from your prompts or from these texts; an "
                      "empty text expands to nothing. Shared with the desktop."),
            self.placeholder_rows,
        ], actions=[ft.TextButton(content="Done", key="ix-placeholders-done",
                                  on_click=lambda e: self.placeholder_host.close())],
            key="ix-placeholders-sheet")
        return self.placeholder_host.open(dialog)

    def render_placeholders(self) -> None:
        """One row per editable placeholder text: its current text, Edit and (when edited) Reset."""
        core = _core()
        config = self.ctx.config_snapshot()
        rows = []
        for item in core.placeholder_text_defs():
            name = item["name"]
            text = core.placeholder_text(config, name)
            edited = text != item["default"]
            rows.append(ft.Container(content=ft.Column([
                ft.Row([ft.Text("{" + name + "}", weight=ft.FontWeight.W_600, expand=True),
                        ft.TextButton(content="Reset", key=f"ix-ph-reset-{name}", visible=edited,
                                      on_click=lambda e, n=name: self.set_placeholder(n, core.placeholder_default(n))),
                        ft.TextButton(content="Edit", key=f"ix-ph-edit-{name}",
                                      on_click=lambda e, n=name: self.edit_placeholder(n))],
                       spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                ft.Text(text if text else "(empty: expands to nothing)", theme_style=ft.TextThemeStyle.BODY_SMALL,
                        color=ft.Colors.ON_SURFACE_VARIANT, max_lines=2, overflow=ft.TextOverflow.ELLIPSIS,
                        key=f"ix-ph-text-{name}"),
            ], spacing=0, tight=True), padding=ft.Padding.only(left=10, right=4, top=2, bottom=8),
                bgcolor=ft.Colors.SURFACE_CONTAINER, border_radius=tokens.RADII["card"], key=f"ix-ph-{name}"))
        self.placeholder_rows.controls = rows
        self.ctx.push(self.placeholder_rows)

    def set_placeholder(self, name: str, text: str) -> Optional[str]:
        """Store a placeholder text through the shared setter (the desktop's Placeholder Text window does the same)."""
        core = _core()
        config = self.ctx.config_snapshot()
        core.set_placeholder_text(config, name, text)
        key = core.REFERENCE_LINE_KEY if name == "reference_line" else core.PLACEHOLDER_TEXTS_KEY
        self.ctx.set_cfg(key, config.get(key))
        self.render_placeholders()
        return None

    def _links(self, names: Any, field: Optional[str]) -> Any:
        """The placeholders of an editor like links (``services.prompt_placeholders``): the shared
        ``describe_placeholder`` is what a hold shows (tooltip text only, never sent to a model)."""
        from glossarion_mobile.services.prompt_placeholders import PlaceholderLinks

        core = _core()
        return PlaceholderLinks(
            frozenset(str(n).strip("{}") for n in names),
            lambda name, _text: core.describe_placeholder(name, self.ctx.config_snapshot(), None, field))

    def edit_placeholder(self, name: str) -> Any:
        from glossarion_mobile.ui.screens.prompt_editor import PromptEditorSheet

        settings = getattr(self.ctx, "settings", None)
        if settings is None:
            self.ctx.say("The prompt editor needs the Settings context")
            return None
        core = _core()
        names = tuple("{" + n + "}" for n in core.PLACEHOLDER_TEXT_TOKENS.get(name, ()))
        editor = PromptEditorSheet(
            settings, title="{" + name + "}", subtitle="Placeholder text · Interactive Images · shared with the desktop",
            value=core.placeholder_text(self.ctx.config_snapshot(), name), default=core.placeholder_default(name),
            placeholders=names, on_save=lambda text, n=name: self.set_placeholder(n, text),
            links=self._links(core.PLACEHOLDER_TEXT_TOKENS.get(name, ()), None))
        self.editor = editor
        editor.show()
        return editor

    @property
    def profiles(self) -> Any:
        return self.bar.profiles if self.bar is not None else None

    def render_prompts(self) -> None:
        from glossarion_mobile.ui.screens.profiles import ProfileList, profile_prompt_card
        from glossarion_mobile.ui.theme import mono_family

        profiles = self.profiles
        name = self.bar.selected if self.bar is not None else ""
        texts = profiles.texts if profiles is not None else {}
        builtin = profiles.builtin_texts(name) if profiles is not None else None
        per_chapter = _core().normalize_per_chapter(texts.get("per_chapter", "1"))
        self.per_chapter.value = per_chapter
        self.per_chapter.disabled = profiles is None
        self.auto_limit.value = str(_core().parse_auto_limit(texts.get("auto_limit", "3")))
        self.auto_limit.disabled = profiles is None or per_chapter != _core().AUTO_PER_CHAPTER   # only Auto uses it
        self.art_style.value = str(texts.get("art_style", "") or "")
        self.art_style.disabled = profiles is None
        controls = []
        for field_name, heading, _names, key in PROMPT_FIELDS:
            listing = ProfileList(names=[name], texts={name: str(texts.get(field_name, "") or "")},
                                  defaults={name: builtin[field_name]} if builtin else {},
                                  protected=frozenset([name]) if builtin else frozenset())
            controls.append(profile_prompt_card(
                listing, name, heading=heading, missing=profiles is None,
                on_edit=lambda f=field_name: self.edit_prompt(f), on_new=self.bar.new if self.bar else None,
                disabled_reason=self.bar.error if self.bar else None,
                mono=mono_family(getattr(self.ctx, "page", None)), key=key))
        self.prompt_cards.controls = controls
        self.ctx.push(self.prompt_cards, self.per_chapter, self.auto_limit, self.art_style)

    def _stage(self, field_name: str, value: str) -> Optional[str]:
        profiles = self.profiles
        if profiles is None:
            return (self.bar.error if self.bar else None) or "Interactive Images profiles are unavailable"
        texts = dict(profiles.texts)
        texts[field_name] = str(value or "")
        profiles.stage(self.bar.selected, texts)
        if not self.bar._persist():
            return "Could not save the Interactive Images profile. Please try again."
        self.render_prompts()
        return None

    def set_per_chapter(self, value: Any) -> Optional[str]:
        return self._stage("per_chapter", _core().normalize_per_chapter(value))

    def set_auto_limit(self, value: Any) -> Optional[str]:
        return self._stage("auto_limit", str(_core().parse_auto_limit(value)))

    def set_art_style(self, value: Any) -> Optional[str]:
        text = str(value or "").strip()
        if profiles_text(self.profiles).get("art_style", "") == text:
            return None
        return self._stage("art_style", text)

    def edit_prompt(self, field_name: str) -> Any:
        from glossarion_mobile.ui.screens.prompt_editor import PromptEditorSheet

        profiles = self.profiles
        settings = getattr(self.ctx, "settings", None)
        if profiles is None or settings is None:
            self.ctx.say((self.bar.error if self.bar else None) or "The prompt editor needs the Settings context")
            return None
        core = _core()
        row = next(r for r in PROMPT_FIELDS if r[0] == field_name)
        names = tuple("{" + n + "}" for n in getattr(core, row[2], ())) if row[2] else ()
        name = self.bar.selected
        builtin = profiles.builtin_texts(name) or {}
        editor = PromptEditorSheet(
            settings, title=name, subtitle=f"{row[1]} · Interactive Images profile · shared with the desktop",
            value=str(profiles.texts.get(field_name, "") or ""), default=builtin.get(field_name),
            placeholders=names, on_save=lambda text, f=field_name: self._stage(f, text),
            links=self._links(getattr(core, row[2], ()) if row[2] else (), field_name))
        self.editor = editor
        editor.show()
        return editor

    # ---- Models -------------------------------------------------------------------------------------

    def _models_tab(self) -> ft.Control:
        from glossarion_mobile.ui.sheets.model_sheet import ModelPicker, sheet_env

        core = _core()
        values = core.settings_values(self.ctx.config_snapshot())
        env = sheet_env()
        self.text_model = ModelPicker(value=values["interactive_images_text_model"], label="Text model (empty = main)",
                                      env=env, on_change=lambda v: self.set_value("interactive_images_text_model", v),
                                      key="ix-text-model")
        self.image_model = ModelPicker(value=values["interactive_images_image_model"], label="Image model (empty: pool model, else the text model)", env=env,
                                       on_change=self._on_image_model, key="ix-image-model")
        self.ref_note = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, key="ix-ref-note")
        self.pool_note = hint_text("", key="ix-pool-note")

        def dropdown(key: str, label: str, choices: Sequence[str], value: Any, width: int = 150) -> ft.Dropdown:
            return ft.Dropdown(label=label, dense=True, width=width, value=str(value), key=f"ix-{key}",
                               options=[ft.DropdownOption(key=str(c), text=str(c)) for c in choices],
                               on_select=lambda e, k=key: self.set_value(k, e.control.value))

        self.max_refs = dropdown("interactive_images_max_references", "Max reference images",
                                 [str(n) for n in range(0, core.MAX_REFERENCES + 1)],
                                 values["interactive_images_max_references"], 190)
        self.resolution = dropdown("interactive_images_resolution", "Resolution", core.RESOLUTIONS,
                                   values["interactive_images_resolution"])
        self.aspect = dropdown("interactive_images_aspect_ratio", "Aspect ratio", core.ASPECT_RATIOS,
                               values["interactive_images_aspect_ratio"])
        # Auto: the ratios an image may get, ticked as chips (shown while the ratio is Auto)
        self.ratio_row = ft.Row(wrap=True, spacing=6, run_spacing=4, key="ix-ratio-chips")
        self.ratio_hint = hint_text("Auto: each image gets one of the ticked ratios, picked at random (the same "
                                    "ratio for a chapter's image number on every rerun).", key="ix-ratio-hint")
        self._render_ratios()
        switches = []
        self.run_switches: dict = {}
        for key, label in (("interactive_images_auto_after_translation", "Run after each translation"),
                           ("interactive_images_recompile_after",
                            "Recompile the EPUB/PDF afterwards (if it was compiled)"),
                           (SKIP_KEY, "Skip chapters with no glossary")):
            if key == AUTO_KEY:   # turning it on may ask about a book that already has pictures
                on_change = lambda e: self.ctx.spawn(self.set_auto(bool(e.control.value)))
            else:
                on_change = lambda e, k=key: self.set_value(k, bool(e.control.value))
            switch = toggle(value=bool(values[key]), key=f"ix-{key}", on_change=on_change)
            self.run_switches[key] = switch
            switches.append(switch_row(switch, label))
        self.image_workers = ft.Dropdown(
            label="Parallel image requests", dense=True, width=210, key="ix-interactive_images_image_workers",
            value=values["interactive_images_image_workers"],
            options=[ft.DropdownOption(key=v, text=label) for v, label in core.IMAGE_WORKERS_OPTIONS],
            on_select=lambda e: self.set_value("interactive_images_image_workers", e.control.value))
        switches.append(self.image_workers)
        switches.append(hint_text("Auto follows the translation's batch size (0 and -1 also mean Auto). A number is how "
                                  "many image requests run at once, even with Batch Translation off; text requests "
                                  "keep following the batch settings."))
        self._render_model_notes()
        self.video_card = self._video_card(core, env)
        self.tts_card = self._tts_card(core, values)
        return self._page([
            card("Models", [
                self.text_model,
                ft.Row([ft.TextButton(content="Use the main model", icon=ft.Icons.RESTART_ALT, key="ix-text-main",
                                      on_click=lambda e: self.text_model.set_value(""))], wrap=True),
                self.image_model, self.ref_note,
            ], icon="SMART_TOY", key="ix-models-card"),
            # one pool (the Image Gen / Edit keys; its own page has the on/off switch): its state and the way there
            card("Image keys", [
                ft.Row([ft.Container(self.pool_note, expand=True),
                        ft.TextButton(content="Image keys", icon=ft.Icons.KEY, key="ix-image-keys",
                                      on_click=lambda e: self.ctx.go("settings.keys.pool", {"pool": "inpainter"}))],
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
            ], icon="KEY", key="ix-keys-card"),
            self.video_card,
            self.tts_card,
            card("Images", [ft.Row([self.max_refs, self.resolution, self.aspect], wrap=True, spacing=8),
                            self.ratio_hint, self.ratio_row],
                 icon="IMAGE", key="ix-image-card"),
            card("Run", switches, icon="PLAY_CIRCLE", key="ix-run-card"),
        ], "ix-models")

    def _video_card(self, core: Any, env: Any) -> ft.Control:
        """GIF mode's clips: the video model, the main key pool's button and the clip length / resolution, which are the
        Video output mode's own settings (``nanogpt_video_duration`` / ``nanogpt_video_resolution``: one key each, so
        a change here is a change there). A never-set key shows the GIF default (5 s, 480p), as the runner reads it."""
        import interactive_images_media as iim
        from glossarion_mobile.ui.sheets.model_sheet import ModelPicker

        settings = core.settings_from_config(self.ctx.config_snapshot())
        self.video_model = ModelPicker(value=str(self.ctx.config_snapshot().get(VIDEO_MODEL_KEY) or ""),
                                       label="Video model (empty = main model)",
                                       env=env, on_change=lambda v: self.set_value(VIDEO_MODEL_KEY, v),
                                       key="ix-video-model")
        self.video_duration = ft.Dropdown(
            label="Duration (s)", dense=True, width=140, key="ix-video-duration", value=settings.video_duration,
            options=[ft.DropdownOption(key=str(v), text=str(v)) for v in iim.VIDEO_DURATIONS],
            on_select=lambda e: self.set_value(core.VIDEO_DURATION_KEY, e.control.value))
        self.video_resolution = ft.Dropdown(
            label="Resolution", dense=True, width=140, key="ix-video-resolution", value=settings.video_resolution,
            options=[ft.DropdownOption(key=v, text=v) for v in iim.VIDEO_RESOLUTIONS],
            on_select=lambda e: self.set_value(core.VIDEO_RESOLUTION_KEY, e.control.value))
        card_control = card("Video (GIFs)", [
            self.video_model,
            ft.Row([self.video_duration, self.video_resolution,
                    ft.TextButton(content="Video keys", icon=ft.Icons.KEY, key="ix-video-keys",
                                  on_click=lambda e: self.ctx.go(*VIDEO_KEYS_ROUTE))],
                   wrap=True, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            hint_text("Shared with the Video output mode; video requests use the main key pool."),
        ], icon="MOVIE", key="ix-video-card")
        card_control.visible = core.makes_gifs(self.ctx.config_snapshot().get(MEDIA_KEY))
        return card_control

    def _tts_card(self, core: Any, values: dict) -> ft.Control:
        """Enable TTS (default off): each chapter also gets narration audio made through the TTS key pool. The model,
        voice and provider come from the TTS key (owner, 2026-12-05: no voice / model / format fields here; the
        Audio output mode's settings still exist for keys that leave them blank). Not in the chat response card or
        the progress manager settings."""
        self.tts_switch = toggle(value=bool(values[TTS_KEY]), key=f"ix-{TTS_KEY}",
                                 on_change=lambda e: self.set_value(TTS_KEY, bool(e.control.value)))
        # the TTS keys button sits right next to the toggle (as in the PySide6 dialog)
        keys_button = ft.TextButton(content="TTS keys", icon=ft.Icons.KEY, key="ix-tts-keys",
                                    on_click=lambda e: self.ctx.go(*TTS_KEYS_ROUTE))
        return card("Narration", [
            switch_row(self.tts_switch, "Narrate chapters aloud", trailing=[keys_button], expand_label=False,
                       key="ix-tts-row"),
            hint_text("Each chapter gets narration audio in the EPUB, read with the voice of your TTS key."),
        ], icon="RECORD_VOICE_OVER", key="ix-tts-card")

    def _sync_media(self) -> None:
        """Show what the Media mode uses: the image skip range for Images / Mixed, the GIF one for GIFs / Mixed, the
        Video card for GIFs / Mixed."""
        core = _core()
        media = core.normalize_media(self.ctx.config_snapshot().get(MEDIA_KEY))
        shown = {SKIP_RANGE_KEY: core.makes_images(media), GIF_SKIP_RANGE_KEY: core.makes_gifs(media)}
        for key, tile in getattr(self, "range_tiles", {}).items():
            if key in shown and tile.control.visible != shown[key]:
                tile.control.visible = shown[key]
                self.ctx.push(tile.control)
        dropdown = getattr(self, "media", None)
        if dropdown is not None and dropdown.value != media:
            dropdown.value = media
            self.ctx.push(dropdown)
        card_control = getattr(self, "video_card", None)
        if card_control is not None and card_control.visible != core.makes_gifs(media):
            card_control.visible = core.makes_gifs(media)
            self.ctx.push(card_control)

    async def set_auto(self, value: bool) -> bool:
        """"Run after each translation": turning it on for the chosen book when its EPUB already has pictures
        besides the cover asks first; Cancel leaves it off (the switch flips back). The value now stored."""
        was_on = bool(_core().coerce_setting(AUTO_KEY, self.ctx.config_snapshot().get(AUTO_KEY, False)))
        if value and not was_on and not await confirm_existing_images(self.ctx, [self.source()]):
            switch = getattr(self, "run_switches", {}).get(AUTO_KEY)
            if switch is not None and switch.value:
                switch.value = False
                self.ctx.push(switch)
            return False
        return bool(self.set_value(AUTO_KEY, value))

    def set_value(self, key: str, value: Any) -> Any:
        core = _core()
        value = core.coerce_setting(key, value)
        self.ctx.set_cfg(key, value)
        if key in (core.VIDEO_DURATION_KEY, core.VIDEO_RESOLUTION_KEY):   # picked on purpose (shared with Video mode)
            chosen = list(self.ctx.cfg(core.VIDEO_CHOSEN_KEY, []) or [])
            if key not in chosen:
                self.ctx.set_cfg(core.VIDEO_CHOSEN_KEY, chosen + [key])
        if key == MEDIA_KEY:
            self._sync_media()
        if key == "interactive_images_image_model":
            self._render_model_notes()
        elif key in ("interactive_images_aspect_ratio", "interactive_images_aspect_choices"):
            self._render_ratios()
        elif key == SKIP_KEY:
            self.sync_from_config()   # the Characters tab's tile and the Run switch show the same key
        return value

    def _render_ratios(self) -> None:
        """The Auto ratio chips: ticked = a ratio an image may get; hidden unless the aspect ratio is Auto."""
        core = _core()
        config = self.ctx.config_snapshot()
        values = core.settings_values(config)
        ticked = values["interactive_images_aspect_choices"]
        auto = values["interactive_images_aspect_ratio"] == "auto"
        self.ratio_row.controls = [
            ft.Chip(label=ft.Text(ratio), selected=ratio in ticked, key=f"ix-ratio-{ratio}",
                    on_click=lambda e, r=ratio: self.toggle_ratio(r)) for ratio in core.ASPECT_CHOICES]
        self.ratio_row.visible = auto
        self.ratio_hint.visible = auto
        self.ctx.push(self.ratio_row, self.ratio_hint)

    def toggle_ratio(self, ratio: str) -> list:
        """Tick / untick one ratio of the Auto pool (stored as ``interactive_images_aspect_choices``)."""
        core = _core()
        ticked = list(core.settings_values(self.ctx.config_snapshot())["interactive_images_aspect_choices"])
        if ratio in ticked:
            ticked.remove(ratio)
        else:
            ticked.append(ratio)
        return self.set_value("interactive_images_aspect_choices", ticked)

    def _on_image_model(self, value: str) -> None:
        self.set_value("interactive_images_image_model", value)

    def _render_model_notes(self) -> None:
        import interactive_images_runner as runner

        core = _core()
        config = self.ctx.config_snapshot()
        model = str(config.get("interactive_images_image_model") or "") or runner.image_pool_model(config)
        level, text = core.reference_note(model)
        self.ref_note.value = (("⚠ " if level == "warning" else "ℹ ") + text) if text else ""
        self.ref_note.color = ft.Colors.ERROR if level == "warning" else ft.Colors.ON_SURFACE_VARIANT
        self.ref_note.visible = bool(text)
        keys = [k for k in (config.get("inpainter_keys") or ()) if isinstance(k, dict)]
        on = bool(config.get("use_inpainter_keys"))
        pool_model = runner.image_pool_model(config)
        count = f"{len(keys)} key" + ("" if len(keys) == 1 else "s")
        self.pool_note.value = (f"{count} · {'on' if on else 'off'}"
                                + (f" · {pool_model}" if pool_model else ""))
        self.ctx.push(self.ref_note, self.pool_note)

    # ---- Characters ---------------------------------------------------------------------------------

    def _characters_tab(self) -> ft.Control:
        """The book's characters (desktop ``ReferencesEditor``): the filter (the schema tiles of the six
        ``interactive_images_reference_*`` / ``profile_max_passages`` keys: the Settings pages' own entry-type
        picker, number and switch tiles), Generate references / Stop, one card per selected character (art,
        glossary line, editable profile, Generate / Regenerate, Add image, Remove) and the art-style images.
        The page is one lazy ListView: the cards are its direct children."""
        self.refs_list = _Rows()
        self.style_list = ft.Column(spacing=4, tight=True, key="ix-style-refs")
        self._build_search()
        self.refs_note = hint_text("", key="ix-refs-note")
        self.glossary_note = hint_text("", key="ix-refs-glossary")
        self.refs_status = hint_text("", key="ix-refs-status")
        self.glossary_names: tuple = ()
        self.glossary_entries: list = []
        self.glossary_file: Optional[str] = None
        self.drafts: dict = {}   # profile texts typed and not saved yet (saved after a pause: profile_changed)
        self.autosave_gen: dict = {}   # name -> the pause that may save it (a newer edit or a save ends the older)
        self.entries_open: set = set()   # cards whose glossary text is opened with Read more
        #: the pictures read off the UI thread: ``{(rel, file size, change time, box): JPEG bytes or None}`` and
        #: ``{rel: that key}`` as last seen on disk (None: the file is gone); a rel not in ``thumb_keys`` is loading
        self.thumbs: dict = {}
        self.thumb_keys: dict = {}
        self.thumbs_lock = asyncio.Lock()
        #: one card per character name, kept across re-renders (refreshed in place); the open ones by name
        self.cards: dict = {}
        self.cards_open: set = set()
        self.cards_folder = ""
        #: a long list: the rows without a card yet, the cards whose changes are not sent yet, and the task doing both
        self.cards_waiting: list = []
        self.cards_dirty: dict = {}
        self.cards_task: Any = None
        self.cards_loader = HalgakosLoader(text=LOADING_CHARACTERS, column=True, size=56, padding=24,
                                           key="ix-refs-loading")
        self.refs_error = ""
        self.working = set()
        self.card_states: dict = {}
        #: the ticked characters (Regenerate profiles / art); one the filter hides stays ticked but is left out
        self.selected: set = set()
        self.selected_count = 0   # how many of them are listed
        self.card_order: list = []
        self.shown_order: list = []   # the cards the search shows, in card order
        self.placing: Optional[int] = None   # how many of them are in the list so far (None: all)
        #: the heights of the cards' list's controls the client laid out, by key, and the keys since the last jump
        self.heights: dict = {}
        self.laid_out: list = []
        self.refs_job: Optional[str] = None
        self.refs_progress: Any = None   # (job, characters finished) as last shown
        self.refs_behind = self.refs_following = False
        self.refs_loading = False
        self.refs_folder = ""   # the folder the cards were last drawn for
        self.generate_button = ft.FilledButton(content="✨ Generate references…", key="ix-refs-generate",
                                               on_click=lambda e: self.ctx.spawn(self.choose_generate()))
        self.redraw_button = ft.FilledTonalButton(
            content="🎨 Redraw the others to match my art", key="ix-refs-redraw", disabled=True,
            on_click=lambda e: self.ctx.spawn(self.redraw_others()))
        self.stop_button = ft.OutlinedButton(content="Stop", icon=ft.Icons.STOP, key="ix-refs-stop", disabled=True,
                                             on_click=lambda e: self.stop_references())
        filter_tiles, self.filter_tiles = schema_tiles(self.ctx, FILTER_KEYS)
        for tile in self.filter_tiles.values():
            self._follow_tile(tile)
        self._sync_type_tiles(push=False)
        # the glossary characters picked by hand (the book's references.json; desktop ☑ Pick characters…)
        self.pick_editor: Any = None
        self.pick_task: Any = None
        self.pick_button = ft.FilledTonalButton(content="☑ Pick characters…", key="ix-pick",
                                                on_click=lambda e: self.open_pick())
        self.unpick_button = ft.TextButton(content="↺ Use Max characters again", key="ix-unpick", visible=False,
                                           tooltip="Forget the pick: the first Max characters get a profile and a "
                                                   "picture again. Profiles and pictures already made stay.",
                                           on_click=lambda e: self.ctx.spawn(self.clear_pick()))
        self.pick_note = hint_text("", key="ix-pick-note")
        # multi-select: the bar over the cards
        self.selection_text = ft.Text("", theme_style=ft.TextThemeStyle.LABEL_MEDIUM, key="ix-selection-text")
        self.select_all_button = ft.TextButton(content="Select all", key="ix-select-all", style=small_style(),
                                               on_click=lambda e: self.select_all())
        self.clear_selection_button = ft.TextButton(content="Select none", key="ix-select-clear", style=small_style(),
                                                    on_click=lambda e: self.clear_selection())
        self.batch_buttons = {
            steps: ft.FilledTonalButton(content=label, key=f"ix-batch-{key}", style=small_style(),
                                        on_click=lambda e, s=steps: self.ctx.spawn(self.regenerate_selected(s)))
            for steps, label, key in ((("profile",), "Regenerate profiles", "profile"),
                                      (("art",), "Regenerate art", "art"),
                                      (("profile", "art"), "Regenerate both", "both"))}
        self.batch_labels = {steps: button.content for steps, button in self.batch_buttons.items()}
        self.selection_bar = ft.Container(content=anchored_column("ix-selection-bar", [ft.Row(
            [ft.Row([self.selection_text, self.select_all_button, self.clear_selection_button], tight=True, spacing=4),
             ft.Row(list(self.batch_buttons.values()), wrap=True, spacing=6, run_spacing=4)],
            wrap=True, spacing=12, run_spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER)]),
            padding=ft.Padding.symmetric(horizontal=10, vertical=6), border_radius=tokens.RADII["card"],
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH, key="ix-selection-bar")
        self.characters_top = [
            card("Which characters", [
                hint_text("Characters come from the glossary translation uses. Entry types, the minimum letters in "
                          "the name and the cap pick the ones that get a profile and reference art (or tick them "
                          "yourself with Pick characters); a run makes the missing ones first when the last switch "
                          "is on."),
                ft.Row([self.pick_button, self.unpick_button], wrap=True, spacing=8,
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                self.pick_note,
                *filter_tiles,
            ], icon="FILTER_LIST", key="ix-filter-card"),
            card("Characters", [
                hint_text("Each character gets a profile (an appearance paragraph the text model writes from the "
                          "translated chapters) and a reference picture the image model draws from it. Pictures "
                          "are kept in Interactive_Images/references/ of the book."),
                self.glossary_note,
                self.refs_note,
                ft.Row([self.generate_button, self.redraw_button, self.stop_button], wrap=True, spacing=8),
                self.refs_status,
            ], icon="FACE", key="ix-refs-card"),
        ]
        for control in (*self.characters_top, self.selection_bar):
            self.measure(control)
        # the Art style reference (every book; the desktop Characters page's Art style box): the picture attached as
        # the art style to the reference-sheet requests, with its thumbnail; below it the book's own art-style images
        core = _core()
        self.style_ref_dropdown = ft.Dropdown(
            label="Art style reference", dense=True, width=240, key="ix-style-ref",
            value=core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_KEY], options=[],
            on_select=lambda e: self.ctx.spawn(self.set_style_reference(e.control.value)))
        self.style_ref_pick = ft.FilledTonalButton(content="Choose image…", icon=ft.Icons.IMAGE_SEARCH,
                                                   key="ix-style-ref-pick",
                                                   on_click=lambda e: self.ctx.spawn(self.pick_style_reference()))
        self.style_ref_crop = ft.FilledTonalButton(content="✂ Crop…", key="ix-style-ref-crop", visible=False,
                                                   tooltip="Use only a part of this picture as the art style (the "
                                                           "picture file is not changed)",
                                                   on_click=lambda e: self.crop_style_reference())
        self.style_ref_thumb = ft.Container(width=STYLE_REF_THUMB[0], height=STYLE_REF_THUMB[1],
                                            border_radius=tokens.RADII["card"], bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
                                            alignment=ft.Alignment.CENTER, key="ix-style-ref-thumb",
                                            # a tap: the picture at full size in the app's own viewer
                                            on_click=lambda e: self.open_style_reference())
        # the pictures that take turns as Expanded reference: their gallery, and how many there are
        self.expanded_button = ft.FilledTonalButton(content=core.EXPANDED_GALLERY_LABEL, key="ix-style-expanded",
                                                    tooltip=core.EXPANDED_GALLERY_HINT,
                                                    on_click=lambda e: self.open_expanded())
        self.expanded_count = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                      key="ix-style-expanded-count")
        self.expanded_gallery: Any = None
        # 📋 Create Reference sheet and ✨ Expand Art style reference: ⏹ Stop while their own job runs; the note under
        # them says how it goes
        self.expand_job: Optional[str] = None
        self.expand_sheet = False   # that job is Create Reference sheet
        self.sheet_button = ft.FilledTonalButton(content=core.CREATE_SHEET_LABEL, key="ix-style-sheet",
                                                 on_click=lambda e: self.ctx.spawn(self.create_reference_sheet()))
        self.expand_button = ft.FilledTonalButton(content=core.EXPAND_STYLE_LABEL, key="ix-style-expand",
                                                  on_click=lambda e: self.ctx.spawn(self.expand_style_reference()))
        self.expand_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, expand=True, key="ix-style-expand-note")
        self.expand_ring = ft.ProgressRing(width=16, height=16, stroke_width=2)
        self.expand_link = ft.TextButton(content="Open the gallery", key="ix-style-expand-link", style=small_style(),
                                         visible=False, on_click=lambda e: self.open_expanded())
        self.expand_note = ft.Row([self.expand_ring, self.expand_text, self.expand_link], spacing=8, visible=False)
        #: the chosen picture as last read: ``{"value", "path", "box", "file", "data"}`` (``file``: the cropped copy)
        self.style_ref_read: dict = {}
        self.style_ref_lock = asyncio.Lock()
        self._render_style_reference()
        self.characters_bottom = [
            card("Art style", [
                ft.Row([self.style_ref_dropdown, self.style_ref_pick, self.expanded_button, self.expanded_count,
                        self.style_ref_crop], wrap=True, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                self.style_ref_thumb,
                ft.Row([self.sheet_button, self.expand_button], wrap=True, spacing=8),
                self.expand_note,
                hint_text(core.STYLE_REFERENCE_HINT, key="ix-style-ref-hint"),
                ft.Text("This book's art-style images", theme_style=ft.TextThemeStyle.LABEL_MEDIUM),
                self.style_list,
                ft.Row([ft.FilledTonalButton(content="Add art-style image…", icon=ft.Icons.ADD_PHOTO_ALTERNATE,
                                             on_click=lambda e: self.ctx.spawn(self.add_images(None)),
                                             key="ix-style-add")], wrap=True),
            ], icon="PALETTE", key="ix-style-card"),
        ]
        # phones: the search over one list (the settings, the toolbar, the cards, Art style); wide windows (desktop
        # ``ReferencesEditor``): the settings and Art style in a left column, the toolbar and the search over the cards
        # on the right
        self.characters_layout = ft.Container(expand=True, key="ix-characters-layout")
        self.characters_page: Any = None
        self.characters_settings: Any = None
        self.characters_left: Any = None
        self.characters_wide = False
        self.characters_builds = 0
        self._arrange_characters(surface.is_wide(getattr(self.ctx, "page", None)))
        content_width.track(self)   # the left column follows the window (``fit_room``)
        return self.characters_layout

    def _arrange_characters(self, wide: bool) -> None:
        """Lay the Characters tab out for the window: one list (phones, tablets) or two columns (wide). Each
        arrangement gets fresh list keys (Flet freezes a subtree re-rendered under the key of the one it replaces)."""
        self.characters_wide = bool(wide)
        self.characters_builds += 1
        suffix = "" if self.characters_builds == 1 else f"-{self.characters_builds}"
        self.characters_page = self._page([], f"ix-references{suffix}")
        if self.characters_wide:
            filter_card, toolbar = self.characters_top
            self.characters_settings = self._page([filter_card, *self.characters_bottom],
                                                  f"ix-characters-settings{suffix}")
            self.characters_left = ft.Container(content=self.characters_settings, width=self._settings_width(),
                                                key=f"ix-characters-left{suffix}")
            above = ft.Column([toolbar, self.search_bar, self.selection_bar], spacing=tokens.SPACING["sm"], tight=True)
            right = ft.Column([ft.Container(content=above, padding=ft.Padding.only(left=12, right=12, top=8)),
                               self.characters_page], spacing=0, expand=True, key=f"ix-characters-right{suffix}")
            self.characters_layout.content = ft.Row([self.characters_left, right], spacing=0, expand=True,
                                                    vertical_alignment=ft.CrossAxisAlignment.STRETCH)
        else:
            self.characters_settings = self.characters_left = None
            self.characters_layout.content = ft.Column([
                ft.Container(content=self.search_bar, padding=ft.Padding.only(left=12, right=12, top=8)),
                self.characters_page], spacing=0, expand=True, key=f"ix-characters-one{suffix}")
        # in the one list the toolbar sits above the cards: its status keeps one line there, so a status that
        # changes during a job does not move the cards (the whole text is the tooltip)
        self.refs_status.max_lines = None if self.characters_wide else 1
        self.refs_status.overflow = None if self.characters_wide else ft.TextOverflow.ELLIPSIS
        self._render_refs()

    def _settings_width(self) -> int:
        """The wide layout's left column: 40 % of the main area, at least 380 dp (desktop splitter default)."""
        return int(SETTINGS_COLUMN(surface.main_width(getattr(self.ctx, "page", None))))

    def fit_room(self, main: Optional[float]) -> bool:
        """``content_width.refit``: the left column takes its share of the resized main area."""
        left = self.characters_left
        if not self.characters_wide or left is None or not main:
            return False
        width = int(SETTINGS_COLUMN(main))
        if left.width == width:
            return False
        left.width = width
        self.ctx.push(left)
        return True

    def apply_size_class(self, size_class: Any) -> None:
        """Two columns on wide windows, one list below (the cards and what is typed in them are kept)."""
        self._arrange_search(size_class is SizeClass.PHONE)
        self.ctx.push(self.search_bar)
        for card in self.cards.values():
            if card.arrange(size_class is SizeClass.PHONE):
                self.ctx.push(card.control)
        wide = is_wide(size_class)
        if getattr(self, "characters_layout", None) is None or wide == self.characters_wide:
            return
        self._arrange_characters(wide)
        self.ctx.push(self.characters_layout)

    def _show_refs_status(self, text: str) -> None:
        self.refs_status.value = text
        self.refs_status.tooltip = text or None
        self.search_status.value = self.search_status.tooltip = text
        self.ctx.push(self.refs_status, self.search_status)

    # ---- the character search ---------------------------------------------------------------------------

    def _build_search(self) -> None:
        """The search field over the cards and + Add character… (an icon on phones). While it filters, a line says how
        many cards are shown; in the one-list layout, where the toolbar gives way to the cards found, that line has the
        job's status and Stop too."""
        core = _core()
        self.search = ""          # what the cards are filtered by (spaces tidied)
        self.search_wait = 0      # the pause that may filter (a newer edit ends the older)
        self.search_focused = False
        self.search_clear = ft.IconButton(icon=ft.Icons.CLOSE, tooltip=core.CLEAR_SEARCH_LABEL, size_constraints=HIT_TARGET,
                                          visible=False, on_click=quiet(self.clear_search), key="ix-search-clear")
        self.search_field = ft.TextField(
            hint_text=core.CHARACTER_SEARCH_HINT.removeprefix("🔍 "), prefix_icon=ft.Icons.SEARCH, dense=True, expand=True, key="ix-search",
            suffix_icon=self.search_clear, size_constraints=ft.BoxConstraints(min_height=tokens.SIZES["hit_target"]),
            on_change=quiet(self.search_changed), on_focus=quiet(lambda: setattr(self, "search_focused", True)),
            on_blur=quiet(lambda: setattr(self, "search_focused", False)))

        def add(_e: Any = None) -> None:
            self.ctx.spawn(self.add_character())

        self.add_button = ft.FilledTonalButton(content=core.ADD_CHARACTER_LABEL, tooltip=core.ADD_CHARACTER_TIP, on_click=add,
                                               key="ix-ref-add")
        self.add_icon = ft.IconButton(icon=ft.Icons.ADD, tooltip=core.ADD_CHARACTER_TIP, size_constraints=HIT_TARGET,
                                      on_click=add, key="ix-ref-add-icon")
        small = ft.TextThemeStyle.LABEL_MEDIUM
        self.search_count = ft.Text("", theme_style=small, key="ix-search-count")
        self.search_status = ft.Text("", theme_style=small, color=ft.Colors.ON_SURFACE_VARIANT, max_lines=2, expand=True,
                                     overflow=ft.TextOverflow.ELLIPSIS, key="ix-search-status")
        self.search_stop = ft.TextButton(content="⏹ Stop", style=small_style(), key="ix-search-stop",
                                         on_click=lambda e: self.stop_references())
        self.search_info = ft.Row([self.search_count, self.search_status, self.search_stop], spacing=12, visible=False,
                                  vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self.search_bar = ft.Column([ft.Row([self.search_field, self.add_button, self.add_icon], spacing=8,
                                            vertical_alignment=ft.CrossAxisAlignment.CENTER), self.search_info],
                                    spacing=2, tight=True, key="ix-search-bar")
        self._arrange_search(surface.size_class(getattr(self.ctx, "page", None)) is SizeClass.PHONE)

    def _arrange_search(self, phone: bool) -> None:
        self.add_button.visible, self.add_icon.visible = not phone, phone

    def search_changed(self) -> None:
        """Typing in the search field: the cards follow once it pauses."""
        self.search_wait += 1
        if self.search_clear.visible != bool(self.search_field.value):
            self.search_clear.visible = bool(self.search_field.value)
            self.ctx.push(self.search_clear)
        self.ctx.spawn(self._search_after_pause(self.search_wait))

    async def _search_after_pause(self, wait: int) -> None:
        await asyncio.sleep(SEARCH_DEBOUNCE)
        if wait == self.search_wait:
            self.set_search(self.search_field.value or "")

    def clear_search(self) -> None:
        """✕, Esc and Clear search: every card again."""
        self._empty_search_field()
        self.set_search("")

    def _empty_search_field(self) -> None:
        self.search_wait += 1
        self.search_field.value, self.search_clear.visible = "", False
        self.ctx.push(self.search_field)

    def set_search(self, text: str, *, scroll: bool = True) -> None:
        """Show only the characters that match ``text`` ('' = all). The cards themselves are kept as they are, and the
        list starts at the top of what it now shows."""
        text = " ".join(text.split())
        if text == self.search:
            return
        self.search = text
        self._filter_cards()
        self._show_selection_bar()
        self._show_search_info()
        self.placing = SEARCH_CARDS
        self._place_cards()
        self._settle()
        if scroll:
            self.ctx.spawn(self._scroll_to(None if text or self.characters_wide else self.selection_bar))

    def _filter_cards(self) -> None:
        """``shown_order`` for the current search; of the cards not made yet, the shown ones come first."""
        self.shown_order = _core().characters_matching(self.glossary_entries, self.card_order, self.search)
        if self.search:
            shown = set(self.shown_order)
            self.cards_waiting.sort(key=lambda row: row[0] not in shown)

    def _show_search_info(self) -> None:
        self.search_info.visible = bool(self.search and self.folder)
        self.search_count.value = f"{len(self.shown_order)} of {len(self.card_order)}"
        self.search_status.visible = not self.characters_wide
        self.search_stop.visible = not self.characters_wide and self.watch.active() is not None
        self.ctx.push(self.search_info)

    def keyboard_search(self) -> Any:
        """Ctrl+F (``ui.keyboard``): the character search."""
        return self.search_field.focus() if self.current_tab == "characters" else False

    def keyboard_escape(self) -> bool:
        """Esc in the character search clears it."""
        if not (self.search_focused and self.search_field.value):
            return False
        self.clear_search()
        return True

    # ---- scrolling the cards ------------------------------------------------------------------------------

    def measure(self, control: ft.Control) -> None:
        """Note when the client lays ``control`` out, and its height (:meth:`_scroll_to`)."""
        def sized(height: float) -> None:
            self.heights[control.key] = height
            self.laid_out.append(control.key)

        control.on_size_change = lambda e: quiet(lambda: sized(float(e.height)))()

    async def _scroll_to(self, control: Optional[ft.Control]) -> None:
        """Put ``control`` (it holds an anchor of its key) at the top of the cards' list; None: the list's own top. The
        list is lazy and only what it laid out can be scrolled to, so jumps by the usual height come first: what each one
        laid out says where it landed."""
        page = self.characters_page
        try:
            if control is None:
                await page.scroll_to(offset=0, duration=0)
                return
            keys = [c.key for c in page.controls]
            if control.key not in keys:
                return
            wanted = keys.index(control.key)
            known = [self.heights[key] for key in keys if key in self.heights]
            usual = sum(known) / len(known) if known else 120.0
            offset = sum(self.heights.get(key, usual) + page.spacing for key in keys[:wanted])
            for _try in range(8):
                self.laid_out = []
                await page.scroll_to(offset=max(0.0, offset), duration=0)
                for _wait in range(20):   # a long jump takes the client a moment
                    if self.laid_out:
                        break
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.1)
                landed = [keys.index(key) for key in self.laid_out if key in keys]
                if not landed or min(landed) <= wanted <= max(landed):
                    break
                offset += (wanted - (min(landed) + max(landed)) / 2) * (usual + page.spacing)
            await page.scroll_to(scroll_key=ft.ScrollKey(control.key), duration=0)
        except Exception:
            log.debug("the cards could not be scrolled", exc_info=True)   # not shown (another tab, closed)

    async def show_character(self, name: str) -> None:
        """Scroll to ``name``'s card; a search that hides it is cleared."""
        if name not in self.shown_order:
            self._empty_search_field()
            self.set_search("", scroll=False)
        if self.cards_task is not None and not self.cards_task.done():
            await asyncio.shield(self.cards_task)   # a long list: its remaining cards
        if name in self.cards:
            await self._scroll_to(self.cards[name].control)

    def _follow_tile(self, tile: Any) -> None:
        """A filter tile that stored a value redraws the cards (the filter changed)."""
        apply = tile.apply

        def apply_and_render(raw: Any) -> bool:
            stored = apply(raw)
            if stored:
                self._render_refs()
                if getattr(tile, "key", "") == SKIP_KEY:
                    self.sync_from_config()   # the Models tab's Run switch follows
                if getattr(tile, "key", "") in TYPE_TILE_KEYS:
                    self._sync_type_tiles()
            return stored

        tile.apply = apply_and_render

    def _sync_type_tiles(self, *, push: bool = True) -> None:
        """The Auto Expand type dropdown is greyed while Auto Expand Profiles is off (its Settings lock reason); a
        Custom types control shows only while its dropdown says Custom (desktop ``glossary_entry_types_row``)."""
        tiles = getattr(self, "filter_tiles", {})
        values = _core().settings_values(self.ctx.config_snapshot())
        for mode_key, custom_key in TYPE_MODE_CUSTOM:
            mode, custom = tiles.get(mode_key), tiles.get(custom_key)
            if mode is not None:
                mode.refresh(push=push)
            if custom is not None:
                custom.refresh(push=push)
                custom.control.visible = str(values.get(mode_key, "")).lower() == "custom"
                if push:
                    self.ctx.push(custom.control)

    def character_settings(self) -> Any:
        return _core().settings_from_config(self.ctx.config_snapshot())

    def _read_characters(self, folder: str) -> tuple:
        """Blocking: references.json and the glossary translation uses with its entries (the pictures come after
        the cards: :meth:`load_thumbs`)."""
        core = _core()
        refs = core.load_references(folder)
        path = self.glossary_in_use()
        config = self.ctx.config_snapshot()
        entries = core.load_glossary_entries(folder, path, config=config) if path else []
        # profiles saved before the "type" field get theirs (desktop ReferencesEditor._render_cards)
        if core.migrate_profile_types(refs, entries, core.settings_from_config(config).entry_types or None):
            core.save_references(folder, refs)
        return refs, path, entries

    @staticmethod
    def _read_thumbs(folder: str, rels: Sequence[str], known: Any) -> tuple:
        """Blocking: ``({rel: key or None}, {key: JPEG bytes or None})`` of ``rels``, the key being
        ``(rel, file size, change time, box)``; only the keys not in ``known`` are decoded."""
        base = _core().interactive_dir(folder)
        keys: dict = {}
        decoded: dict = {}
        for rel in rels:
            full = os.path.join(base, rel)
            try:
                stat = os.stat(full)
            except OSError:
                keys[rel] = None
                continue
            key = keys[rel] = (rel, stat.st_size, stat.st_mtime, CHARACTER_THUMB)
            if key not in known and key not in decoded:
                decoded[key] = thumbs.read(full, CHARACTER_THUMB)
        return keys, decoded

    def _wanted_pictures(self, names: Optional[Sequence[str]] = None) -> list:
        """The pictures the cards show: the first one of each folded card, every one of an open card."""
        core = _core()
        rels: list = []
        for name in (self.cards if names is None else names):
            card = self.cards.get(name)
            if card is None:
                continue
            pictures = [rel for rel, _drawn in core.character_pictures(self.refs, name)]
            rels.extend(pictures if card.open else pictures[:1])
        return rels

    async def load_thumbs(self, names: Optional[Sequence[str]] = None) -> None:
        """Read the cards' pictures off the UI thread (cached by path, size, change time and box), then refresh
        the cards whose pictures changed."""
        async with self.thumbs_lock:   # one read at a time: a second one then finds the first one's pictures
            await self._load_thumbs(names)

    async def _load_thumbs(self, names: Optional[Sequence[str]]) -> None:
        folder = self.folder
        rels = list(dict.fromkeys(self._wanted_pictures(names)))
        for start in range(0, len(rels), CARD_THUMB_BATCH):   # a few at a time: the first cards show theirs at once
            keys, thumbs = await self.ctx.io(self._read_thumbs, folder, rels[start:start + CARD_THUMB_BATCH],
                                             frozenset(self.thumbs))
            if folder != self.folder:
                return   # another book was chosen meanwhile
            changed = {rel for rel, key in keys.items() if self.thumb_keys.get(rel, ()) != key}
            self.thumbs.update(thumbs)
            self.thumb_keys.update(keys)
            if not changed:
                continue
            for card in self.cards.values():
                if card.pictures_in(changed):
                    card.refresh_pictures()
                    self.ctx.push(card.control)

    async def load_references(self) -> dict:
        folder = self.folder
        core = _core()
        if not folder:
            self.refs, self.glossary_file, self.glossary_entries, self.glossary_names = \
                core.empty_references(), None, [], ()
            self._render_refs()
            if self._book_style():
                await self.load_style_thumb()
            return self.refs
        self.refs_loading = True
        saves = self.refs_saves
        shown = (self.refs, self.glossary_file, self.glossary_entries, self.refs_folder)
        try:
            refs, glossary_file, entries = await self.ctx.io(self._read_characters, folder)
        except Exception as exc:
            log.exception("the characters could not be read")
            if folder == self.folder:
                self.refs_error = f"The characters could not be read: {exc}"
                self._render_refs()
            return self.refs
        finally:
            self.refs_loading = False
        if folder != self.folder:
            return self.refs   # another book was chosen meanwhile (its own load follows)
        self.glossary_file, self.glossary_entries, self.refs_error = glossary_file, entries, ""
        if saves == self.refs_saves:
            self.refs = refs   # (else a save landed meanwhile: this read is older than what the screen holds)
        self.glossary_names = tuple(core.character_names(self.glossary_entries))
        # Replace art ▾'s choices with nothing to pick (shown off): read here, off the UI loop
        empty = await self.ctx.io(self.replace_art_empty, folder, copy.deepcopy(self.refs))
        if folder != self.folder:
            return self.refs
        if empty != self.replace_empty:
            self.replace_empty = empty
            shown = None
        self.refs_folder = folder   # (set once the cards below are drawn from this read: "loaded" means shown)
        if shown != (self.refs, self.glossary_file, self.glossary_entries, folder):
            self._render_refs()
        # (else nothing new on disk: the cards, and a profile box being typed in, stay as they are; a picture
        # replaced under the same name still shows through its new size / change time)
        if self.cards_task is not None and not self.cards_task.done():
            await asyncio.shield(self.cards_task)   # a long list: its remaining cards
        await self.load_thumbs()
        if self._book_style():   # this book's own picture: known only now
            await self.load_style_thumb()
        return self.refs

    def card_rows(self) -> list:
        """``[(name, note)]`` in card order (the desktop's ``_card_rows``): the characters the filter selects (glossary
        order), then the names the book keeps images or a profile for that it does not select."""
        core = _core()
        settings = self.character_settings()
        selected = core.selected_reference_characters(self.glossary_entries, settings, self.refs,
                                                      hand_added=False)   # glossary only
        return core.reference_card_rows(self.glossary_entries, settings, self.refs, selected)

    def _render_pick(self) -> None:
        """The Pick characters row: how many are picked (or that Max characters chooses)."""
        core = _core()
        folder = self.folder
        self.pick_button.disabled = not folder or self.watch.active() is not None
        self.unpick_button.visible = bool(folder) and core.picked_characters(self.refs) is not None
        self.pick_note.value = (core.pick_state_text(self.glossary_entries, self.character_settings(), self.refs)
                                if folder else "")
        self.pick_note.visible = bool(folder)
        self.ctx.push(self.pick_button, self.unpick_button, self.pick_note)

    def open_pick(self) -> Any:
        """☑ Pick characters…: the shared checklist sheet, open at once with the loading Halgakos and filled by
        :meth:`_fill_pick` (the entry-type picker's sheet, with a search box, an entry-type
        dropdown and a gender dropdown) with every glossary entry of any type ("Mira (Female)" when the glossary gives
        a gender), ticked when it gets a profile and art now."""
        if not self._need_book(loaded=False):
            return None
        from glossarion_mobile.ui.settings.editors import ChecklistEditor

        core = _core()
        self.pick_editor = editor = ChecklistEditor(
            self.ctx, title="Pick characters", options=(), loading=LOADING_CHARACTERS,
            select_buttons=True, key_prefix="ix-pick", on_save=self.save_pick,
            search="Search names…", group_texts=PICK_GENDER_TEXTS,
            sorts=core.PICK_SORT_TEXTS, sort_tooltip=core.PICK_SORT_TOOLTIP,
            empty_text="No glossary entries: this book has no glossary in use.",
            note="Characters added with + Character are always included. Unticking a character keeps the profile "
                 "and pictures it already has.")
        shown = editor.show()
        self.pick_task = self.ctx.spawn(self._fill_pick(editor, self.folder))
        return shown

    @staticmethod
    def _read_pick(folder: str, entries: list, settings: Any, refs: dict) -> tuple:
        """Off the UI thread: what the Pick characters list shows."""
        core = _core()
        pool = core.pick_pool(entries)
        names = [name for name, _kind in pool]
        spellings = core.pick_spellings(entries, names)
        return (pool, names, core.selected_reference_characters(entries, settings, refs, hand_added=False),
                core.entry_genders(entries, names), spellings,
                _ipc().remembered_pick_frequencies(folder, spellings) if names else None, core.pick_links(entries))

    async def _fill_pick(self, editor: Any, folder: str) -> None:
        """The open Pick characters sheet gets its list once the book is read; Save is off until then."""
        core = _core()
        try:
            if self.book_loading:
                await self.load_references()
            if editor.closed or folder != self.folder:
                return
            if self.book_loading:
                editor.set_failed(self.refs_error or "The characters could not be read")
                return
            pool, names, current, genders, spellings, remembered, linked = await self.ctx.io(
                self._read_pick, folder, list(self.glossary_entries), self.character_settings(),
                copy.deepcopy(self.refs))
        except Exception as exc:
            log.exception("the glossary entries could not be listed")
            editor.set_failed(f"The characters could not be read: {exc}")
            return
        if editor.closed or folder != self.folder:
            return
        # the other names of a character: blue, under the main one, one tick for all (one reference sheet)
        kinds, links, options = dict(pool), {}, list(names)
        for main, others in linked.items():
            for name, kind in others:
                options.append(name)
                links[name], kinds[name], genders[name] = main, kind, genders.get(main, "")
        editor.set_options(options, current, kinds=kinds, groups=genders, links=links,
                           link_tooltip=core.pick_link_tooltip,
                           prompt=(f"Tick the glossary entries that get a profile and a reference picture in this book "
                                   f"({len(options)} entries of every type)."))
        if names:
            if remembered is not None:
                self._show_pick_counts(editor, names, remembered)
            else:
                editor.set_sort_note(core.PICK_COUNTING_TEXT)
            self.pick_count_task = self.ctx.spawn(self._count_pick_mentions(editor, folder, names, spellings))

    def _show_pick_counts(self, editor: Any, names: Sequence[str], counts: dict) -> None:
        """Each Pick characters name with its mention count ("Mira (Female) · 412"), Most frequent re-sorted."""
        core = _core()
        editor.pick_counts = dict(counts)
        editor.set_sort_note("")
        editor.set_badges({name: core.pick_count_text(counts.get(name, 0)) for name in names})
        editor.set_order(0, core.frequency_order(names, counts))

    async def _count_pick_mentions(self, editor: Any, folder: str, names: Sequence[str], spellings: dict) -> None:
        """Pick characters' Most frequent order: the mentions are counted off the UI thread (desktop
        ``count_pick_mentions``; cached per book); the list keeps glossary order with "counting…" until then. A sheet
        closed meanwhile ignores the result (the count is kept for the next opening)."""
        try:
            found = await self.ctx.io(_ipc().pick_frequencies, folder, spellings)
        except Exception:   # a book that cannot be read: glossary order, no counts
            found = None
        if editor.closed or found is None:
            if not editor.closed:
                editor.set_sort_note("")
            return
        if found[0] != getattr(editor, 'pick_counts', None):
            self._show_pick_counts(editor, names, found[0])

    async def save_pick(self, ticked: Sequence[str]) -> Optional[str]:
        """The sheet's Save: the ticked characters become this book's pick (references.json)."""
        if not self._need_book():
            return "The characters are still loading" if self.folder else "Choose a translated book first"
        if self.watch.active() is not None:
            return "Interactive Images is running"
        core = _core()
        core.set_picked_characters(self.refs, core.updated_pick(self.glossary_entries, self.character_settings(),
                                                                self.refs, ticked))
        await self._save_refs()
        return None

    async def clear_pick(self) -> None:
        """↺ Use Max characters again: forget the pick."""
        if not self._need_idle_book():
            return
        _core().set_picked_characters(self.refs, None)
        await self._save_refs()

    def _render_refs(self) -> None:
        folder = self.folder
        self.refs_note.value = "" if folder else "Choose a translated book first."
        self.refs_note.visible = not folder
        if folder and not self.book_loading:
            core = _core()
            self.glossary_note.value = core.book_glossary_line(
                self.glossary_file, core.glossary_resolver(self.ctx.config_snapshot()))
        self.glossary_note.visible = bool(folder) and not self.book_loading
        busy = self.watch.active() is not None
        reason = self.build_reason()
        loading = self.book_loading
        self.generate_button.disabled = reason is not None or loading
        self._render_expand()
        self.redraw_button.disabled, self.redraw_button.tooltip = self.redraw_state()
        self.stop_button.disabled = self.watch.active() is None
        self._render_pick()
        if not folder:
            self.card_states = {}
        if folder and not loading:
            self._refresh_cards(busy, reason)
        else:
            self.cards_waiting, self.cards_dirty, self.card_order = [], {}, []
        self._filter_cards()
        self._show_selection_bar()
        self._show_search_info()
        styles = [ft.Row([ft.Text(os.path.basename(p), expand=True),
                          ft.IconButton(icon=ft.Icons.DELETE_OUTLINE, tooltip="Remove", size_constraints=HIT_TARGET,
                                        on_click=lambda e, r=p: self.ctx.spawn(self.remove_style(r)),
                                        key=f"ix-style-rm-{os.path.basename(p)}")])
                  for p in (self.refs.get("style") or ())]
        self.style_list.controls = styles or [hint_text("No art-style images.", key="ix-style-empty")]
        self._place_cards()
        self.ctx.push(self.style_list, self.refs_note, self.glossary_note, self.generate_button, self.redraw_button,
                      self.stop_button)
        self._settle()

    def _place_cards(self) -> None:
        """The cards made so far that the search shows in the page's list, in card order; the turning Halgakos while more
        are to come."""
        cards = [self.cards[name].control for name in self.shown_order[:self.placing] if name in self.cards]
        if self.refs_error and self.book_loading:
            cards = [hint_text(self.refs_error, key="ix-refs-error")]
        elif self.book_loading or len(cards) < len(self.shown_order):
            cards.append(self.cards_loader)
        elif self.search and self.card_order and not cards:
            cards = [ft.Row([hint_text(_core().no_character_match_text(self.search), key="ix-search-none"),
                             ft.TextButton(content=_core().CLEAR_SEARCH_LABEL, on_click=quiet(self.clear_search),
                                           key="ix-search-none-clear")], wrap=True, spacing=8,
                            vertical_alignment=ft.CrossAxisAlignment.CENTER)]
        self.refs_list.controls = cards or [hint_text(
            "No characters to show: with a glossary in use, widen the entry types or lower the minimum letters."
            if self.folder else "No characters yet.", key="ix-refs-empty")]
        page = getattr(self, "characters_page", None)
        if page is not None:
            # in the one list a search leaves only the ticks' bar and the cards found
            page.controls = (list(self.refs_list.controls) if self.characters_wide
                             else [self.selection_bar, *self.refs_list.controls] if self.search
                             else [*self.characters_top, self.selection_bar, *self.refs_list.controls,
                                   *self.characters_bottom])
            self.ctx.push(page)

    def _settle(self) -> None:
        if (self.cards_waiting or self.cards_dirty or self.placing) and (self.cards_task is None or self.cards_task.done()):
            self.cards_task = self.ctx.spawn(self._settle_cards())

    async def _settle_cards(self) -> None:
        """The rest of a long list in short steps, so the app keeps answering: the cards not made yet, then the
        changes of the cards already shown. After a search, first the cards it shows that are made already."""
        while self.cards_waiting or self.cards_dirty or self.placing:
            await asyncio.sleep(0.005)
            until = time.perf_counter() + CARD_STEP_S
            if self.placing:
                self.placing += SEARCH_STEP
                if self.placing >= len(self.shown_order):
                    self.placing = None
                self._place_cards()
            elif self.cards_waiting:
                shown = self._card_facts()
                while self.cards_waiting and time.perf_counter() < until:
                    self._show_card(*self.cards_waiting.pop(0), *shown)
                self._place_cards()
            else:
                while self.cards_dirty and time.perf_counter() < until:
                    card = self.cards.get(self.cards_dirty.popitem()[0])
                    if card is not None:
                        self.ctx.push(card.control)

    def _card_facts(self) -> tuple:
        """What every card shows alike: whether a job runs, why Generate is off, the character settings."""
        return self.watch.active() is not None, self.build_reason(), self.character_settings()

    def _show_card(self, name: str, note: str, busy: bool, reason: Optional[str], settings: Any) -> None:
        """``name``'s card (made when it has none) with its current references."""
        core = _core()
        card = self.cards.get(name)
        if card is None:
            card = self.cards[name] = _CharacterCard(self, name)
        card.refresh(note, busy, reason, core.character_entry_text(self.glossary_entries, name, settings),
                     core.entry_gender(self.glossary_entries, name), settings)
        if name in self.cards_open and not card.open:
            card.set_open(True, push=False)
        self.card_states[name] = card.state

    def selected_names(self) -> list:
        """The characters the filter selects (the desktop's ``selected_reference_characters`` of the cards)."""
        return _core().selected_reference_characters(self.glossary_entries, self.character_settings(), self.refs)

    def redraw_targets(self) -> list:
        """The selected characters that have no image of your own: their art is redrawn to match yours."""
        names = self.selected_names()
        have = set(_core().characters_with_own_art(self.refs, names))
        return [name for name in names if name not in have]

    def redraw_state(self) -> tuple:
        """``(disabled, tooltip)`` of 🎨 Redraw the others to match my art: needs the job service, art of your own
        (an art-style image or a character image) and a selected character without any."""
        reason = self.build_reason()
        if reason is not None:
            return True, reason
        if not _core().has_own_art(self.refs):
            return True, ("Add your own art first (an art-style image, or a picture of one character): the others "
                          "are redrawn to match it.")
        targets = self.redraw_targets()
        if not targets:
            return True, "Every selected character already has your art."
        return False, (f"Redraw the art of the {len(targets)} selected character(s) that have none of your own, with "
                       f"your art attached as the style. The pictures Glossarion drew for them are replaced.")

    async def redraw_others(self) -> Optional[str]:
        """🎨 Redraw the others to match my art: the art of every selected character without an image of your own
        (their drawn pictures are replaced; steps art, regenerate)."""
        if self.redraw_state()[0]:
            return None
        return await self.generate_references(self.redraw_targets(), ("art",), True)

    def _profile_state(self, name: str) -> str:
        core = _core()
        if name in self.drafts:
            return "profile: unsaved changes"
        return core.profile_state_text(core.get_profile(self.refs, name))

    def thumb_state(self, rel: Optional[str]) -> tuple:
        """``("none" | "loading" | "missing" | "ok", JPEG bytes or None, cache key)`` of a card's picture."""
        if not rel:
            return "none", None, None
        if rel not in self.thumb_keys:
            return "loading", None, None
        key = self.thumb_keys[rel]
        data = self.thumbs.get(key) if key is not None else None
        return ("ok" if data else "missing"), data, key

    def _refresh_cards(self, busy: bool, reason: Optional[str]) -> None:
        """The cards in ``card_rows`` order (desktop ``ReferencesEditor._render``): the cards of the names that stay
        are kept and refreshed in place, only new names get a card (a pick that drops one name rebuilt all 235 of
        them); more than ``FIRST_CARDS`` new ones follow in short steps (:meth:`_settle_cards`). Which cards are open is kept while the book stays and forgotten when it changes."""
        folder = self.folder
        if folder != self.cards_folder:
            self.cards_folder = folder
            self.cards_open = set()
            self.entries_open = set()
            self.cards = {}
        rows = self.card_rows()
        wanted = {name for name, _note in rows}
        self.card_order = [name for name, _note in rows]
        self.selected_count = len(self.selected_in_order())
        dropped = [name for name in self.cards if name not in wanted]
        if dropped and folder == self.refs_folder:
            self.flush_profiles(dropped)   # a card that leaves keeps what was typed in it
        for name in dropped:
            del self.cards[name]
        settings = self.character_settings()
        self.card_states = {}
        self.cards_waiting, self.cards_dirty, made = [], {}, 0
        for name, note in rows:
            if name not in self.cards:
                made += 1
                if made > FIRST_CARDS:
                    self.cards_waiting.append((name, note))
                    continue
            else:
                self.cards_dirty[name] = True
            self._show_card(name, note, busy, reason, settings)
        for name in list(self.cards_dirty)[:FIRST_CARDS]:
            del self.cards_dirty[name]
            self.ctx.push(self.cards[name].control)

    # ---- multi-select ---------------------------------------------------------------------------------

    def _show_selection_bar(self) -> None:
        count = self.selected_count = len(self.selected_in_order())
        ticked = {name.casefold() for name in self.selected}
        hidden = count - sum(1 for name in self.shown_order if name.casefold() in ticked)
        self.selection_text.value = _core().selection_count_text(count, hidden)
        self.clear_selection_button.disabled = count == 0
        self.select_all_button.disabled = count - hidden == len(self.shown_order)
        reason = self.build_reason() or (None if count else "Tick characters first")
        for steps, button in self.batch_buttons.items():
            label = self.batch_labels[steps]
            button.content = f"{label} ({count})" if count else label
            button.disabled, button.tooltip = reason is not None, reason
        self.ctx.push(self.selection_text, self.select_all_button, self.clear_selection_button,
                      *self.batch_buttons.values())

    def _selection_changed(self) -> None:
        self.selected_count = len(self.selected_in_order())
        for card in self.cards.values():
            before = (card.select.value, card.profile_button.content)
            card.show_selection(push=False)
            if before != (card.select.value, card.profile_button.content):
                self.cards_dirty[card.name] = True
        for name in list(self.cards_dirty)[:FIRST_CARDS]:
            del self.cards_dirty[name]
            self.ctx.push(self.cards[name].control)
        self._settle()
        self._show_selection_bar()

    def set_selected(self, name: str, value: bool) -> None:
        """A card's box: it joins or leaves the selection."""
        if name not in self.cards:
            return
        (self.selected.add if value else self.selected.discard)(name)
        self._selection_changed()

    def select_all(self) -> None:
        """Tick the cards the search shows; what is ticked already stays."""
        self.selected |= set(self.shown_order)
        self._selection_changed()

    def clear_selection(self) -> None:
        self.selected = set()
        self._selection_changed()

    def selected_in_order(self) -> list:
        """The ticked characters that are listed, in card order (``core.selection_in_order``)."""
        return _core().selection_in_order(self.card_order, self.selected)

    async def regenerate_selected(self, steps: Sequence[str], versions: int = 1) -> Optional[str]:
        """**Regenerate profiles / art / both (N)**: one question, then one job over every ticked character (several
        requests at once, by the batch settings); a character without a profile or art yet simply gets one."""
        names, steps = self.selected_in_order(), tuple(steps)
        reason = self.build_reason()
        if reason is not None or not names or not self._need_book():
            if reason is not None:
                self.ctx.say(reason)
            return None
        folder = self.folder
        await self.save_drafts()   # what is being typed is yours before anything is replaced
        core = _core()
        edited = core.edited_profile_names(self.refs, names) if "profile" in steps else ()
        title, body = core.regenerate_selected_question(steps, names, edited, versions)
        if not await ask_yes_no(self.ctx, title, body) or folder != self.folder:
            return None
        if "profile" in steps:
            for name in names:
                self.drafts.pop(name, None)
        return await self.generate_references(names, steps, True, versions=versions if "art" in steps else 1)

    def set_card_open(self, name: str, value: bool) -> Any:
        """Open (unfold) or fold a character's card (a tap on its row); the open part is built the first time."""
        card = self.cards.get(name)
        if card is not None:
            card.set_open(value)
        return card

    def _entry_controls(self, name: str, entry: str) -> list:
        """The card's glossary text cut to a couple of lines, with **Read more** / **Show less** (a merged
        character has a line per other name). :meth:`_set_entry` changes the text later."""
        text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                       key=f"ix-ref-glossary-{name}")
        more = ft.TextButton(content="Read more", key=f"ix-ref-glossary-more-{name}",
                             style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=0, vertical=0)))

        def toggle(_e: Any = None) -> None:
            if name in self.entries_open:
                self.entries_open.discard(name)
            else:
                self.entries_open.add(name)
            self._set_entry(text, more, name, text.data or "")
            self.ctx.push(text, more)

        more.on_click = toggle
        self._set_entry(text, more, name, entry)
        return [text, more]

    def _set_entry(self, text: ft.Text, more: ft.TextButton, name: str, entry: str) -> None:
        """Show ``entry`` in a card's glossary text (hidden when empty or just the name), cut unless opened."""
        short, cut = _core().entry_preview(entry)
        opened = name in self.entries_open
        text.data = entry
        text.value = entry if opened else short
        text.visible = bool(entry) and entry.strip() != name
        more.content = "Show less" if opened else "Read more"
        more.visible = bool(cut) and text.visible

    def open_reference_image(self, rel: str, name: str = "") -> Any:
        """Tap a thumbnail: the picture viewer (the gallery's ``ImageViewer``) on it; its set is the character's
        pictures in card order, ↑ / ↓ go to the other characters with pictures, and it offers the sheet actions."""
        from types import SimpleNamespace

        from glossarion_mobile.ui.library.images_gallery import ImageViewer

        core = _core()
        if not name:
            name = core._picture_owner(self.refs, rel) or ""
        image = next((item for item in self.pictures.items(name) if item.file == rel), None) if name else None
        if image is None:   # a file that is not on disk (or no character): the plain viewer
            image = SimpleNamespace(path=os.path.join(core.interactive_dir(self.folder), rel), prompt="",
                                    aspect_ratio="", caption=(f"{name} - " if name else "")
                                    + core.picture_display_label(self.refs, rel))
        viewer = ImageViewer(self.ctx, image, key="ix-ref", items=lambda item: self.pictures.items(item.character),
                             characters=self.viewer_characters, pictures=self.pictures)
        self.sheet = self.viewer = viewer
        if self.ctx.page is not None:
            viewer.show(self.ctx.page)
        return viewer

    def viewer_characters(self) -> list:
        """↑ / ↓ in the viewer: the cards' characters that have pictures, in card order."""
        core = _core()
        return [name for name in self.card_order if core.character_pictures(self.refs, name)]

    # ---- one picture: the menu and the viewer's sheet actions (BookPictures; each one art undo step) ----------

    def picture_busy(self) -> str:
        """Why the pictures cannot change now ('' = they can): this screen's job, or any Interactive Images job on the
        book."""
        from glossarion_mobile.ui.library.book_pictures import interactive_job_running

        if self.watch.active() is not None or interactive_job_running(self.ctx, self.folder):
            return _core().PICTURE_BUSY_NOTE
        return ""

    def _begin_refs_edit(self) -> None:
        """``self.refs`` is edited from here on: a load still reading the file must not put the older copy back."""
        self.refs_saves += 1

    async def _save_pictures(self, _refs: dict) -> None:
        await self._save_refs()
        viewer = self.viewer
        if viewer is not None and viewer.sheet.open:
            viewer.refresh_items()
        await self.load_thumbs()

    async def picture_action(self, name: str, rel: str, what: str, argument: Any = None) -> Any:
        """The ⋯ menu of a card's picture (``BookPictures.run_action``; 🔍 Open opens the viewer)."""
        return await self.pictures.run_action(name, rel, what, argument,
                                              opener=lambda n, r: self.open_reference_image(r, n))

    async def set_picture_order(self, name: str, rels: Sequence[str]) -> bool:
        """The order a card's picture strip was dragged to (the order Sheets sent per character uses)."""
        return await self.pictures.set_order(name, rels)

    async def regenerate_sheet(self, name: str, rel: str, parent_rel: Optional[str] = None) -> Optional[str]:
        """**Regenerate sheet** (from…): the card's job path (working…, Stop) for one drawn sheet; it keeps its name
        and place, and the old picture goes to the art history (◀ Previous)."""
        if not self._need_book() or self.watch.active() is not None:
            return None
        return await self.generate_references([name], (_core().REGENERATE_SHEET_STEP,), False,
                                              {name: {rel: parent_rel}})

    async def create_picture_sheets(self, name: str, pictures: Sequence[Any]) -> Optional[str]:
        """**Create reference sheet** of ``pictures`` (``[[picture, crop box or None]]``, asked and cropped by
        ``BookPictures.create_sheets``) as the card's job."""
        if not self._need_book():
            return None
        return await self.generate_references([name], (), pictures=pictures)

    async def undo_art(self, name: str) -> Optional[str]:
        """**◀ Previous**: the character's last art change undone (its step label, or None)."""
        return await self.pictures.undo(name)

    async def redo_art(self, name: str) -> Optional[str]:
        """**Next ▶**."""
        return await self.pictures.redo(name)

    def profile_changed(self, name: str, text: str) -> None:
        """Typing in a profile field (the desktop's ``draft_changed`` and its autosave timer): a draft, saved once the
        typing pauses for ``PROFILE_AUTOSAVE_S`` (every change starts the pause again); back to the stored text,
        nothing is pending."""
        if text.strip() == _core().profile_text(self.refs, name):
            self.drafts.pop(name, None)
        else:
            self.drafts[name] = text
        generation = self._next_autosave(name)
        if name in self.drafts:
            self.ctx.spawn(self._autosave_after_pause(name, generation))
        self._show_profile_state(name)

    def _next_autosave(self, name: str) -> int:
        """A new pause for ``name``: the one still waiting (if any) saves nothing."""
        generation = self.autosave_gen[name] = self.autosave_gen.get(name, 0) + 1
        return generation

    def _show_profile_state(self, name: str) -> None:
        state = self.card_states.get(name)
        if state is not None:
            try:
                state.value = self._profile_state(name)
                self.ctx.push(state)
            except RuntimeError:
                # Flet freezes a keyed card that a later render rebuilt (it is diffed as immutable): the label
                # catches up at the next render (a save, a job update)
                log.debug("the profile state of %s is frozen", name)

    async def _autosave_after_pause(self, name: str, generation: int) -> None:
        await asyncio.sleep(PROFILE_AUTOSAVE_S)
        if self.autosave_gen.get(name) == generation:
            await self.save_drafts([name])

    def _take_drafts(self, names: Optional[Sequence[str]] = None) -> Optional[tuple]:
        """Put the pending profile texts of ``names`` (None: every one) into the references now, marked as yours (an
        empty text removes the profile; a text equal to the stored one changes nothing) and stop their pauses.
        ``(folder, a copy of the references)`` to write, or None when nothing changed."""
        core = _core()
        changed = False
        for name in [n for n in (self.drafts if names is None else names) if n in self.drafts]:
            self._next_autosave(name)
            text = self.drafts.pop(name)
            if self.folder and text.strip() != core.profile_text(self.refs, name):
                core.set_profile(self.refs, name, text, "edited")
                changed = True
        if not changed:
            return None
        self.refs_saves += 1   # a load still reading the file would bring back what this save replaces
        return self.folder, copy.deepcopy(self.refs)

    async def save_drafts(self, names: Optional[Sequence[str]] = None) -> bool:
        """Save the pending profile texts of ``names`` (None: every one) now; True when references.json changed."""
        if self.watch.active() is not None:
            return False   # the job saves the characters too: the text stays here and is saved when it ends
        pending = self._take_drafts(names)
        if pending is not None:
            await self.ctx.io(_core().save_references, *pending)
        if getattr(self, "characters_page", None) is not None:
            self._render_refs()
        return pending is not None

    def flush_profiles(self, names: Optional[Sequence[str]] = None) -> None:
        """Save what is being typed without waiting for the pause (a card folds or leaves, the field loses the
        focus, the screen closes, another book is chosen): taken now, so it goes to the book it was typed for."""
        if names is not None and self.watch.active() is not None:
            return   # as in save_drafts
        pending = self._take_drafts(names)
        if pending is not None:
            self.ctx.spawn(self._write_refs(*pending))

    def flush_profile(self, name: str) -> None:
        self.flush_profiles([name])

    async def _write_refs(self, folder: str, refs: dict) -> None:
        await self.ctx.io(_core().save_references, folder, refs)
        if folder == self.folder and getattr(self, "characters_page", None) is not None:
            self._render_refs()

    async def set_priority(self, name: str, value: Any) -> None:
        """A card's Priority slider (0-5): stored in the book's references.json at once (0 removes it)."""
        core = _core()
        if not self._need_book() or self.watch.active() is not None:
            self._render_refs()   # the slider goes back to the stored value
            return
        if core.character_priority(self.refs, name) == core.coerce_priority(round(float(value or 0))):
            return
        core.set_character_priority(self.refs, name, round(float(value or 0)))
        await self._save_refs()

    async def clear_not_visible(self, name: str) -> None:
        """A card's **Ask again**: the "Not a visible thing" mark of ``name`` is cleared and stored at once, so Auto
        Expand Profiles and Generate profile ask the text model about it again."""
        core = _core()
        if not self._need_book() or self.watch.active() is not None:
            return
        if not core.set_not_visible(self.refs, name, False):
            return
        await self._save_refs()

    async def set_narrator(self, name: str, checked: bool) -> None:
        """A card's Narrator box: ``name`` becomes the book's narrator (the other boxes clear), or none."""
        if not self._need_idle_book():
            self._render_refs()   # the box goes back to the stored value
            return
        if not checked and not _core().is_narrator(self.refs, name):
            return
        _core().set_narrator(self.refs, name if checked else None)
        await self._save_refs()

    async def remove_image(self, rel: str, name: Optional[str] = None) -> int:
        """**Delete sheet…** of one card picture (one question; ◀ Previous brings it back)."""
        if self.watch.active() is not None:
            return 0
        name = name or _core()._picture_owner(self.refs, rel)
        if not name:
            return 0
        return await self.pictures.delete([(name, rel)])

    async def remove_character(self, name: str) -> None:
        """Remove: the character's images and profile (asked first, as the desktop does)."""
        if not self._need_idle_book():
            return
        answer = await ask(self.ctx, "Remove character", f"Remove {name}'s reference images and profile from this book?",
                           [("remove", "Remove", "destructive"), ("cancel", "Cancel", "text")], key="ix-ref-remove")
        if answer != "remove":
            return
        self.drafts.pop(name, None)   # the profile being typed goes too
        self.selected.discard(name)
        self._next_autosave(name)
        await self.clear_character(name)

    # ---- manual generation (an interactive_images job with params["references"]) -----------------------

    async def choose_generate(self, names: Optional[Sequence[str]] = None) -> Optional[str]:
        """✨ Generate references…: one Yes / No question in which Profiles + art / Profiles only (review them first) /
        Art only is chosen."""
        if self.build_reason() is not None or not self._need_book():
            if self.build_reason():
                self.ctx.say(self.build_reason())
            return None
        core = _core()
        folder, note = self.folder, core.own_art_note(self.refs, self.selected_names())

        def question(choice: str) -> str:
            text = core.generate_references_question(choice)
            return text + (f"\n\n{note}" if note and choice != "profile" else "")

        def chosen(_e: Any = None) -> None:
            dialog = self.ctx.extras.get("last_dialog")
            if dialog is not None:
                dialog.body_text.value = question(self.generate_choice.value)
                self.ctx.push(dialog.body_text)

        self.generate_choice = ft.RadioGroup(value="both", on_change=chosen, key="ix-refs-choice", content=ft.Column(
            [ft.Radio(value=value, label=label, visual_density=ft.VisualDensity.COMPACT)
             for value, label in (("both", "Profiles + art"), ("profile", "Profiles only"), ("art", "Art only"))],
            spacing=0, tight=True))
        if not await ask_yes_no(self.ctx, core.GENERATE_REFERENCES_TITLE, question("both"), [self.generate_choice]) \
                or folder != self.folder:
            return None
        return await self.generate_references(names, GENERATE_CHOICES[self.generate_choice.value], False)

    async def card_versions(self, name: str) -> Optional[str]:
        """**Regenerate art ▾**: how many new versions of the art to draw at once (any number from 1; as many in
        parallel as the batch settings allow), each kept as its own version; the current one stays until you pick."""
        from glossarion_mobile.ui.glossary.common import prompt_text

        core = _core()
        text = await prompt_text(self.ctx, title="Regenerate art", label=core.REGENERATE_VERSIONS_LABEL, value="2",
                                 ok="🎨 Generate")
        if text is None:
            return None
        try:
            count = int(str(text).strip())
        except ValueError:
            self.ctx.say("Type a number of versions (1 or more)")
            return None
        if count < 1:
            self.ctx.say("Type a number of versions (1 or more)")
            return None
        return await self.card_generate(name, "art", min(count, core.MAX_REGENERATE_VERSIONS))

    async def card_generate(self, name: str, step: str, versions: int = 1) -> Optional[str]:
        """A card's Generate / Regenerate: you asked, so an existing profile is replaced (after a question when it
        is your own) and the pictures Glossarion drew are replaced (as a new version); your own pictures stay. **Add
        additional art** (``step`` ``additional_art``) draws the planned sheets not drawn yet, from the first
        sheet, else one more. ``versions`` above 1 (Regenerate art ▾): that many new versions, the current art kept."""
        if not self._need_book():
            return None
        core = _core()
        # a ticked card's button works on every ticked card, like the bar's
        names = self.selected_in_order() if name in self.selected and self.selected_count > 1 else [name]
        if len(names) > 1 and step != core.ADDITIONAL_ART_STEP:
            return await self.regenerate_selected((step,), versions)
        if step == core.ADDITIONAL_ART_STEP:
            names = [n for n in names if not (self.cards.get(n) is not None and self.cards[n].more_art_button.disabled)]
            if not names:
                return None
            return await self.generate_references(names, (step,), False)
        await self.save_drafts()   # what is being typed is yours before anything is replaced
        if step == "profile":
            if core.edited_profile_names(self.refs, names):
                answer = await ask(self.ctx, "Regenerate profile",
                                   f"{name}'s profile is your own text. Replace it with a new one?",
                                   [("replace", "Replace", "destructive"), ("cancel", "Cancel", "text")],
                                   key="ix-ref-regenerate")
                if answer != "replace":
                    return None
            self.drafts.pop(name, None)
        return await self.generate_references(names, (step,), True,
                                              versions=versions if step == "art" else 1)

    async def generate_references(self, names: Optional[Sequence[str]], steps: Sequence[str],
                                  regenerate: bool = False, sheets: Optional[dict] = None,
                                  versions: int = 1, pictures: Optional[Sequence[Any]] = None) -> Optional[str]:
        """Submit the job that writes the profiles / draws the reference art without a translation
        (``params["references"]`` = ``{"names", "steps", "regenerate", "sheets", "pictures"}``, ``job_kinds.interactive_images``;
        :func:`submit_references_job`)."""
        reason = self.build_reason()
        if reason is not None:
            self.ctx.say(reason)
            return None
        await self.save_drafts()   # the job reads the profiles as you typed them
        job_id = await submit_references_job(self.ctx, self.folder, self.target.title, self.target.bid, names, steps,
                                             regenerate, sheets, versions=versions, pictures=pictures)
        self.refs_job = job_id
        self.working = set(names or ())
        self.watch.watch(job_id)
        self._show_refs_status("Working…")
        self._render_refs()
        self._render_book()
        return job_id

    def stop_references(self, job_id: Optional[str] = None) -> bool:
        """⏹ Stop: ends the job (``job_id``: that one, not the one running before it) after the current request."""
        job_id = job_id or getattr(self.watch.active(), "id", None)
        jobs = self.ctx.jobs
        if job_id is None or jobs is None:
            return False
        jobs.request_stop(job_id)
        if job_id == self.expand_job:
            self._show_expand_note("Stopping…", running=True)
        else:
            self._show_refs_status("Stopping after the current request…")
        return True

    def _on_job_progress(self) -> None:
        """The references job finished more characters: their cards show it now, not at the end of the job."""
        snap = self.watch.active() if self.refs_job is not None else None
        if snap is None or snap.id != self.refs_job:
            return
        finished = list((getattr(snap, "result", None) or {}).get("references_finished") or ())
        if self.refs_progress == (snap.id, len(finished)):
            return
        self.refs_progress = (snap.id, len(finished))
        for name in self.working.intersection(finished):
            self.working.discard(name)
            card = self.cards.get(name)
            if card is not None:
                card.status.value, card.status.visible = "", False
                self.cards_dirty[name] = True
        if not str(getattr(snap.state, "value", snap.state)).endswith("STOPPING"):
            total = int(getattr(snap.progress, "total", 0) or 0)
            self._show_refs_status(f"{len(set(finished))} of {total} done" if finished and total else "Working…")
        self._settle()
        if finished:
            self.refs_behind = True
            if not self.refs_following:
                self.ctx.spawn(self._follow_references())

    async def _follow_references(self) -> None:
        """Read references.json again until nothing newer is known (one read at a time, however fast cards finish)."""
        self.refs_following = True
        try:
            while self.refs_behind and self.folder:
                self.refs_behind = False
                await self.load_references()
        finally:
            self.refs_following = False

    def _on_job_change(self, snap: Any) -> None:
        """Progress of the references job: the cards read references.json again (a profile or picture just landed)."""
        if getattr(snap, "id", None) == self.refs_job and not self.refs_loading and self.folder:
            phase = str(getattr(snap, "phase", "") or "")
            if phase and not str(getattr(snap.state, "value", snap.state)).endswith("STOPPING"):
                self._show_refs_status(phase)
            self.ctx.spawn(self.load_references())

    def _references_done(self, snap: Any) -> None:
        result = dict((getattr(snap, "result", None) or {}).get("references") or {})
        error, note = getattr(snap, "error", None), ""
        if result.get("note"):   # Create reference sheet
            status = result["note"]
            if result.get("failed"):
                self.ctx.say(status)
                note = status
        elif result:
            status = (
                f"Done: {result.get('profiles', 0)} profile(s), {result.get('images', 0)} picture(s)"
                + (f", {result['failed']} failed (see the log)" if result.get("failed") else "")
                + (", stopped" if result.get("stopped") else "")
                + (f". {result['no_image_model']}" if result.get("no_image_model") else ""))
        else:
            status = f"Failed: {error}" if error else "Stopped"
        self.working = set()
        self.refs_job = None
        self._show_refs_status(status)
        if error and not result:
            self.ctx.say(str(error))
        if self.folder:
            self.ctx.spawn(self._load_after_job(note))

    async def _load_after_job(self, note: str = "") -> None:
        """What the job wrote (``note``: what failed, for an open viewer: the page is behind it), then (after the usual
        pause) the profiles typed while it ran."""
        await self.load_references()
        if self.viewer is not None and self.viewer._remove_keys is not None \
                and self.viewer.refresh_items() and note:
            self.viewer.say(note)
        for name in self.drafts:
            self.ctx.spawn(self._autosave_after_pause(name, self._next_autosave(name)))

    def _need_book(self, *, loaded: bool = True) -> bool:
        """A book is chosen (``loaded``: and its references are read, so a change can be saved)."""
        if self.folder and not (loaded and self.book_loading):
            return True
        self.ctx.say("The characters are still loading" if self.folder else "Choose a translated book first")
        return False

    def _need_idle_book(self) -> bool:
        """:meth:`_need_book`, and no job of this screen runs: it saves the characters too and would undo the edit."""
        if not self._need_book():
            return False
        if self.watch.active() is not None:
            self.ctx.say("Interactive Images is running")
            return False
        return True

    async def _save_refs(self) -> None:
        if self.book_loading:
            return   # another book was chosen meanwhile: ``refs`` is not what was edited
        self.refs_saves += 1   # a load still reading the file would bring back what this save replaces
        refs = copy.deepcopy(self.refs)
        await self.ctx.io(_core().save_references, self.folder, refs)
        self._render_refs()

    async def add_character(self) -> int:
        """**+ Add character…**: asks for the name; a character that has a card (also by its original name or an alias) is
        scrolled to instead."""
        from glossarion_mobile.ui.glossary.common import prompt_text

        core = _core()
        if not self._need_idle_book():
            return 0
        folder = self.folder
        name = await prompt_text(self.ctx, title=core.ADD_CHARACTER_TITLE, label="Character name", ok="Add")
        name = " ".join(str(name or "").split())
        if not name or folder != self.folder or not self._need_idle_book():
            return 0
        name, there = core.character_to_add(self.glossary_entries, dict.fromkeys(self.card_order), name)
        if there is not None:
            await self.show_character(there)
            return 0
        added = core.add_reference_names(self.refs, [name])
        if self.search_field.value:   # the new card is shown whatever was searched
            self._empty_search_field()
            self.set_search("", scroll=False)
        await self._save_refs()
        await self.show_character(name)
        return added

    def glossary_in_use(self) -> Optional[str]:
        """Blocking: the glossary translation uses for this book (the Glossary Mode / auto-glossary output,
        resolved by the shared ``RunEnvMixin._resolve_book_glossary``), or None."""
        core = _core()
        return core.find_book_glossary(self.folder, core.glossary_resolver(self.ctx.config_snapshot())) \
            if self.folder else None

    async def pick_image_paths(self, title: str = "Select reference images", multiple: bool = True,
                               say: Optional[Callable[[str], Any]] = None) -> list:
        files, say = self.ctx.files, say or self.ctx.say
        if files is None:
            say("Picking files is not available in this session")
            return []
        try:
            picked = await files.pick_files(target="inbox", allowed_extensions=IMAGE_EXTENSIONS,
                                            allow_multiple=multiple, dialog_title=title)
        except Exception as exc:
            say(f"Could not pick the file: {exc}")
            return []
        return [getattr(f, "path", None) for f in picked or () if getattr(f, "path", None)]

    async def add_images(self, name: Optional[str]) -> list:
        if not self._need_idle_book():
            return []
        return await self.add_image_paths(name, await self.pick_image_paths())

    @staticmethod
    def replace_art_empty(folder: str, refs: dict) -> frozenset:
        """Blocking: the Replace art choices with no picture to pick (the book's own pictures, the generated ones)."""
        import interactive_images_progress_core as ipc

        core = _core()
        return frozenset(choice for choice, has in (
            (core.REPLACE_ART_BOOK, lambda: core.book_images(folder)),
            (core.REPLACE_ART_GENERATED, lambda: ipc.generated_pictures(folder, refs))) if not has())

    async def pick_pictures(self, title: str, paths: Sequence[str], labels: Optional[Sequence[str]] = None,
                            multiple: bool = True, current: Optional[str] = None) -> list:
        """The picture picker (``images_gallery.PicturePicker``): the picked paths, [] when cancelled."""
        from glossarion_mobile.ui.library.images_gallery import PicturePicker

        if not paths:
            return []
        picker = PicturePicker(self.ctx, paths, title=title, labels=labels, multiple=multiple, current=current)
        self.sheet = picker
        return await picker.choose()

    async def replace_art(self, name: str, choice: str = "own") -> list:
        """🖼 Replace art ▾: pick images of your own (``choice`` 'own'), pictures of the book's own file ('book') or
        pictures Interactive Images already made ('generated': the Gallery's chapter pictures and drawn sheets); the
        pictures Glossarion drew for this character are removed and those added (they are never redrawn
        automatically). Then the question whether a reference sheet of each takes its place."""
        import interactive_images_progress_core as ipc

        if not self._need_book() or self.watch.active() is not None:
            return []
        core = _core()
        if choice in (core.REPLACE_ART_BOOK, core.REPLACE_ART_GENERATED):
            folder, refs = self.folder, copy.deepcopy(self.refs)
            if choice == core.REPLACE_ART_BOOK:
                paths = await self.ctx.io(core.book_images, folder)
                labels = None
            else:
                items = await self.ctx.io(ipc.generated_pictures, folder, refs)
                paths, labels = [item.path for item in items], [item.caption for item in items]
            if not paths:
                self.ctx.say(core.REPLACE_ART_EMPTY[choice])
                return []
            paths = await self.pick_pictures(core.REPLACE_ART_PICKER_TITLES[choice].format(name=name), paths, labels)
        else:
            paths = await self.pick_image_paths()
        if not paths:
            return []
        added = await self.add_image_paths(name, paths, replace_drawn=True)
        if added:
            await self.pictures.create_sheets(name, added)
        return added

    async def add_image_paths(self, name: Optional[str], paths: Sequence[str], replace_drawn: bool = False) -> list:
        core = _core()
        if name:
            name = core.lookup_name(self.refs.get("characters", {}), name) or name
        added, refused = [], []
        # self.refs is edited from here on: a load still reading the file (opening the book starts one) must
        # not put the older copy back before the save below, or the added images would be dropped
        self.refs_saves += 1
        # Add own image / Replace art: one art undo step of the character (the drawn pictures Replace art takes off
        # go to the art history; ◀ Previous brings them back)
        before = core.art_state(self.refs, name) if name else None
        for path in paths:
            ok = await self.ctx.io(core.is_reference_image, path)
            if not ok:
                refused.append(os.path.basename(path))
                continue
            try:
                added.append(await self.ctx.io(core.add_reference_image, self.folder, self.refs, path, name))
            except OSError as exc:
                self.ctx.say(f"Could not copy {os.path.basename(path)}: {exc}")
        if refused:
            self.ctx.say("Not a PNG, JPEG or WebP image: " + ", ".join(refused[:3]))
        if replace_drawn and added and name:
            await self.ctx.io(thumbs.moving_files, core.remove_generated_images, self.folder, self.refs, name)
        if before is not None:
            await self.ctx.io(thumbs.moving_files, core.push_art_step, self.folder, self.refs, name,
                              core.ART_STEP_REPLACE if replace_drawn else core.ART_STEP_ADD_OWN, before)
        await self.load_after_save()
        return added

    async def load_after_save(self) -> None:
        """Save references.json, then re-read it with the new thumbnails."""
        await self._save_refs()
        await self.load_references()

    async def clear_character(self, name: str) -> None:
        self.refs_saves += 1   # as in add_image_paths: an older load must not undo this edit
        await self.ctx.io(thumbs.moving_files, _core().clear_reference_character, self.folder, self.refs, name)
        await self._save_refs()

    async def remove_style(self, rel: str) -> None:
        if not self._need_idle_book():
            return
        self.refs_saves += 1   # as in add_image_paths: an older load must not undo this edit
        await self.ctx.io(thumbs.moving_files, _core().remove_reference_image, self.folder, self.refs, rel)
        await self._save_refs()

    # ---- the Art style reference ------------------------------------------------------------------------

    def _style_reference_path(self) -> Optional[str]:
        core = _core()
        config = self.ctx.config_snapshot()
        values = core.settings_values(config)
        if values[core.STYLE_REFERENCE_KEY] == core.STYLE_REFERENCE_EXPANDED:   # the first in rotation
            return core.newest_expanded_reference(config) or values[core.STYLE_REFERENCE_EXPANDED_PATH_KEY]
        return core.style_reference_choice_path(values[core.STYLE_REFERENCE_KEY], values[core.STYLE_REFERENCE_PATH_KEY],
                                                self.folder or None, self.refs,   # Book's own image: this book's cover
                                                values[core.STYLE_REFERENCE_EXPANDED_PATH_KEY])

    def _book_style(self) -> bool:
        """The chosen art style picture is the book's own one (each book another)."""
        core = _core()
        return core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_KEY] in (
            core.STYLE_REFERENCE_BOOK, core.STYLE_REFERENCE_GENERATED)

    def _render_style_reference(self) -> None:
        """The dropdown, Choose image (Your own image only) and the thumbnail from the cache (``load_style_thumb``
        fills it off the UI loop)."""
        core = _core()
        config = self.ctx.config_snapshot()
        value = core.settings_values(config)[core.STYLE_REFERENCE_KEY]
        options = list(core.style_reference_options(config))
        if [(o.key, o.text) for o in self.style_ref_dropdown.options] != options:
            self.style_ref_dropdown.options = [ft.DropdownOption(key=key, text=text) for key, text in options]
        custom = value == core.STYLE_REFERENCE_CUSTOM
        generated = value == core.STYLE_REFERENCE_GENERATED
        self.style_ref_dropdown.value = value
        read = self.style_ref_read if self.style_ref_read.get("value") == value else {}
        path = read.get("path")
        # Generated image: one of the Gallery's pictures, picked with the Replace art picker (the first until then)
        self.style_ref_pick.visible = custom or (generated and bool(path))
        self.style_ref_pick.content = "Choose picture…" if generated else "Choose image…"
        self.style_ref_pick.tooltip = ("Pick which of the pictures Interactive Images made for this book is the art "
                                       "style (the first one until you pick)" if generated else None)
        self.expanded_button.visible = self.expanded_count.visible = bool(core.expanded_references(config))
        self.expanded_count.value = core.expanded_references_count(config)
        self.style_ref_thumb.visible = value != core.STYLE_REFERENCE_NONE
        data = read.get("data")
        self.style_ref_crop.visible = value != core.STYLE_REFERENCE_NONE and bool(data)
        self.style_ref_crop.content = "✂ Crop… (cropped)" if read.get("box") else "✂ Crop…"
        width, height = STYLE_REF_THUMB
        if data:
            content: ft.Control = ft.Image(src=data, width=width, height=height, fit=ft.BoxFit.CONTAIN,
                                           border_radius=tokens.RADII["card"])
        else:
            missing = bool(path)   # read, and not a picture (or gone)
            empty = (core.STYLE_REFERENCE_NO_GENERATED if generated else
                     core.STYLE_REFERENCE_NO_BOOK_IMAGES if value == core.STYLE_REFERENCE_BOOK and self.folder else
                     "No image chosen")
            content = ft.Text("…" if not read else "Image not found" if missing else empty,
                              theme_style=ft.TextThemeStyle.BODY_SMALL,
                              color=ft.Colors.ERROR if missing else ft.Colors.ON_SURFACE_VARIANT)
        self.style_ref_thumb.content = content
        self.style_ref_thumb.tooltip = path or None
        self.ctx.push(self.style_ref_dropdown, self.style_ref_pick, self.expanded_button, self.expanded_count,
                      self.style_ref_crop, self.style_ref_thumb)
        self._render_expand()

    # ---- the Expanded references gallery ------------------------------------------------------------------

    def change_expanded(self, edit: Callable[[dict], Any]) -> Any:
        """Run ``edit(config)`` (one of the core's gallery changes) and save the settings it changed."""
        core = _core()
        config = self.ctx.config_snapshot()
        before = core.expanded_reference_values(config)
        result = edit(config)
        for key, value in core.expanded_reference_values(config).items():
            if value != before[key]:
                self.ctx.set_cfg(key, value)
        self.ctx.spawn(self.load_style_thumb())
        return result

    def open_expanded(self) -> Any:
        """**🖼 Expanded references…**: the gallery of the pictures that take turns."""
        from glossarion_mobile.ui.library.expanded_references import ExpandedReferences

        core = _core()

        def crop(path: str, done: Callable[[], Any]) -> Any:
            crops = core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_CROPS_KEY]
            return self._open_crop(path, core.style_reference_crop(crops, path), done)

        self.expanded_gallery = ExpandedReferences(self.ctx, change=self.change_expanded, pick=self.add_expanded,
                                                   crop=crop)
        return self.expanded_gallery.show(self.ctx.page)

    async def add_expanded(self) -> None:
        """**📁 Add pictures…**: your own files, copied into the app's data folder like Your own image."""
        core = _core()
        picked = await self.pick_image_paths("Add pictures to the expanded references",
                                             say=self.expanded_gallery.say)
        if not picked:
            return
        folder = os.path.join(getattr(self.ctx, "data_dir", "") or os.getcwd(), core.STYLE_REFERENCE_FOLDER, "expanded")
        try:
            kept, refused = await self.ctx.io(self._keep_pictures, picked, folder)
        except OSError as exc:
            self.expanded_gallery.say(f"The pictures could not be copied: {exc}")
            return
        if refused:
            self.expanded_gallery.say("Not a PNG, JPEG or WebP image: " + ", ".join(refused[:3]))
        self.change_expanded(lambda config: core.add_expanded_references(config, kept))

    @staticmethod
    def _keep_pictures(paths: Sequence[str], folder: str) -> tuple:
        """Blocking: ``(the copies in folder, the names that are no pictures)``; the same picture is copied once."""
        import shutil

        from glossarion_mobile.services.files import same_content, unique_destination

        kept, refused = [], []
        for path in paths:
            if not _core().is_reference_image(path):
                refused.append(os.path.basename(path))
                continue
            os.makedirs(folder, exist_ok=True)
            # by content: two pictures of one name are kept as "name" and "name (2)"
            target = next((entry.path for entry in os.scandir(folder) if same_content(path, entry.path)), None)
            if target is None:
                target = unique_destination(folder, os.path.basename(path))
                shutil.copyfile(path, target)
            kept.append(target)
        return kept, refused

    # ---- Create Reference sheet / Expand Art style reference ----------------------------------------------

    def expand_reason(self) -> Optional[str]:
        """Why ✨ Expand Art style reference is off (None: it can start)."""
        core = _core()
        reason = self.build_reason()
        if reason is not None:
            return reason
        read = self.style_ref_read
        value = core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_KEY]
        return None if read.get("data") and read.get("value") == value else "Choose an art style picture first"

    def _render_expand(self) -> None:
        core = _core()
        for button, sheet, why, label, tip in (
                (self.sheet_button, True, self.build_reason, core.CREATE_SHEET_LABEL, core.CREATE_SHEET_TIP),
                (self.expand_button, False, self.expand_reason, core.EXPAND_STYLE_LABEL, core.EXPAND_STYLE_TIP)):
            running = self.expand_job is not None and self.expand_sheet == sheet
            reason = None if running else why()
            button.content = "⏹ Stop" if running else label
            button.disabled = reason is not None
            button.tooltip = None if running else reason or tip
        self.ctx.push(self.sheet_button, self.expand_button)

    def _show_expand_note(self, text: str, *, running: bool = False, error: bool = False,
                          link: bool = False) -> None:
        self.expand_text.value, self.expand_note.visible = text, bool(text)
        self.expand_text.color = ft.Colors.ERROR if error else ft.Colors.ON_SURFACE_VARIANT
        self.expand_ring.visible, self.expand_link.visible = running, link
        self.ctx.push(self.expand_note)

    def _show_expanding(self, job_id: str, *, sheet: bool = False, count: int = 1) -> None:
        self.expand_job, self.expand_sheet = job_id, sheet
        self._show_expand_note(_core().CREATE_SHEET_DRAWING if sheet else _core().expand_style_working(count),
                               running=True)

    async def create_reference_sheet(self) -> Optional[str]:
        """**📋 Create Reference sheet** (its Stop while it runs): pick a picture, a question, then the job draws a
        reference sheet of the character in it for the expanded references."""
        if self.expand_job is not None:
            if self.expand_sheet:
                self.stop_references(self.expand_job)
            return None
        if self.build_reason() is not None:
            return None
        core = _core()
        paths = (await self.pick_image_paths("Select a picture of the character", multiple=False))[:1]
        if not paths:
            return None
        if not await self.ctx.io(core.is_reference_image, paths[0]):
            self.ctx.say("Not a PNG, JPEG or WebP image: " + os.path.basename(paths[0]))
            return None
        if not await ask_yes_no(self.ctx, core.CREATE_SHEET_TITLE, core.create_reference_sheet_question(paths[0])) \
                or self.build_reason() is not None:
            return None
        return await self._submit_style_job(core.CREATE_SHEET_TITLE, {"create_reference_sheet": paths[0]}, sheet=True)

    async def expand_style_reference(self) -> Optional[str]:
        """**✨ Expand Art style reference** (its Stop while it runs): asks, then the job draws one picture in the
        shown art style and adds it to the expanded references."""
        if self.expand_job is not None:
            if not self.expand_sheet:
                self.stop_references(self.expand_job)
            return None
        core = _core()
        if self.expand_reason() is not None:
            return None
        count = await ask_count(self.ctx, core.EXPAND_STYLE_TITLE, core.EXPAND_STYLE_QUESTION,
                                core.EXPAND_STYLE_COUNT_LABEL, core.EXPAND_STYLE_MAX)
        if not count or self.expand_reason() is not None:
            return None
        return await self._submit_style_job(core.EXPAND_STYLE_TITLE, {"expand_style_reference": True, "count": count})

    async def _submit_style_job(self, title: str, params: dict, *, sheet: bool = False) -> Optional[str]:
        from glossarion_mobile.services.jobs import JobSpec

        job_id = await self.ctx.submit(JobSpec(
            kind=KIND, title=f"{title} · {self.target.title}", inputs=(self.folder,), params=params,
            origin={"type": "tool", "label": "Tools · Interactive Images", "bid": self.target.bid}))
        if job_id:
            self._show_expanding(job_id, sheet=sheet, count=int(params.get("count") or 1))
            self.watch.watch(job_id)
            self._render_book()
        return job_id

    def _style_expanded(self, snap: Any) -> None:
        """The job ended: the new picture (the job stored it), or why there is none."""
        core, sheet = _core(), self.expand_sheet
        self.expand_job, self.expand_sheet = None, False
        result = dict((getattr(snap, "result", None) or {}).get(
            "create_reference_sheet" if sheet else "expand_style_reference") or {})
        error = str(result.get("error") or getattr(snap, "error", None) or "")
        stopped = bool(result.get("stopped"))
        if not sheet:
            drawn = int(result.get("drawn") or 0)
            stopped = stopped or not (drawn or error)
            self._show_expand_note(core.expand_style_note(drawn, int(result.get("wanted") or 1), stopped, error),
                                   error=not drawn and not stopped, link=drawn > 0)
        elif result.get("path"):
            self._show_expand_note(core.reference_sheet_added_note(self.ctx.config_snapshot(), result["path"]), link=True)
        elif error and not stopped:
            self._show_expand_note("The reference sheet was not created: " + error, error=True)
        else:
            self._show_expand_note("Stopped. No reference sheet was created.")
        self.ctx.spawn(self.load_style_thumb())
        if self.expanded_gallery is not None and self.expanded_gallery.sheet is not None:
            self.ctx.spawn(self.expanded_gallery.load())

    def _read_style_reference(self) -> dict:
        """Blocking: the chosen picture, its crop and its thumbnail as the image model gets it."""
        core = _core()
        values = core.settings_values(self.ctx.config_snapshot())
        path = self._style_reference_path()
        read = {"value": values[core.STYLE_REFERENCE_KEY], "path": path, "box": None, "file": None, "data": None}
        if path and os.path.isfile(path):
            box = core.style_reference_crop(values[core.STYLE_REFERENCE_CROPS_KEY], path)
            shown = core.cropped_style_reference(path, box)
            read.update(box=box, file=shown, data=thumbs.read(shown, 2 * STYLE_REF_THUMB[0]))
        return read

    def crop_style_reference(self) -> Any:
        """**✂ Crop…**: choose the part of the picture that is sent as the art style (kept per picture in the settings;
        the file stays whole)."""
        path = self.style_ref_read.get("path")
        if not path or not self.style_ref_read.get("data"):
            return None
        return self._open_crop(path, self.style_ref_read.get("box"))

    def _open_crop(self, path: str, box: Any, done: Optional[Callable[[], Any]] = None) -> Any:
        """The crop sheet of the art style picture ``path``; ``done()`` (async) runs after its Save."""
        from glossarion_mobile.ui.library.crop_sheet import CropSheet

        core = _core()

        async def save(box: Any) -> None:
            crops = core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_CROPS_KEY]
            try:
                crops = core.with_style_reference_crop(crops, path, box)
            except OSError as exc:
                self.ctx.say(f"The crop could not be saved: {exc}")
                return
            self.set_value(core.STYLE_REFERENCE_CROPS_KEY, crops)
            await self.load_style_thumb()
            if done is not None:
                await done()

        self.crop_sheet = CropSheet(self.ctx, path, box, on_save=save,
                                    title="Crop the art style picture", key="ix-style-crop")
        return self.crop_sheet.show(self.ctx.page)

    async def load_style_thumb(self) -> Optional[bytes]:
        """Read the chosen picture's thumbnail (off the UI loop) and show it; a missing file shows as not found."""
        async with self.style_ref_lock:   # one after the other: the last one started is the last one shown
            folder = self.folder
            read = await self.ctx.io(self._read_style_reference)
            if folder == self.folder or not self._book_style():   # (another book's picture follows with its load)
                self.style_ref_read = read
                self._render_style_reference()
        return read["data"]

    async def set_style_reference(self, value: Any) -> str:
        """Pick an Art style reference (stored right away, like the other settings here); Your own image with no file
        yet asks for one."""
        core = _core()
        value = self.set_value(core.STYLE_REFERENCE_KEY, value)
        if self.expand_job is None:
            self._show_expand_note("")   # it was about the picture before
        if value == core.STYLE_REFERENCE_CUSTOM and not core.settings_values(
                self.ctx.config_snapshot())[core.STYLE_REFERENCE_PATH_KEY]:
            await self.pick_style_reference()
        await self.load_style_thumb()
        return value

    async def pick_style_reference(self) -> Optional[str]:
        """Choose image…: the picked picture is copied into the app's data folder (a picked file's path may not last
        on a phone) and that copy is remembered. Generated image: Choose picture… picks one of the book's generated
        pictures (the Replace art picker), remembered in the book's references.json."""
        core = _core()
        if core.settings_values(self.ctx.config_snapshot())[core.STYLE_REFERENCE_KEY] == core.STYLE_REFERENCE_GENERATED:
            return await self.pick_generated_style_reference()
        paths = [p for p in await self.pick_image_paths() if p][:1]
        if not paths:
            return None
        if not await self.ctx.io(core.is_reference_image, paths[0]):
            self.ctx.say("Not a PNG, JPEG or WebP image: " + os.path.basename(paths[0]))
            return None
        folder = os.path.join(getattr(self.ctx, "data_dir", "") or os.getcwd(), core.STYLE_REFERENCE_FOLDER)
        try:
            stored = await self.ctx.io(core.store_style_reference_image, paths[0], folder)
        except OSError as exc:
            self.ctx.say(f"Could not copy {os.path.basename(paths[0])}: {exc}")
            return None
        self.set_value(core.STYLE_REFERENCE_PATH_KEY, stored)
        self.set_value(core.STYLE_REFERENCE_KEY, core.STYLE_REFERENCE_CUSTOM)
        await self.load_style_thumb()
        return stored

    async def pick_generated_style_reference(self) -> Optional[str]:
        """**Generated image** › Choose picture…: one of the Gallery's pictures (the Replace art › From generated
        images… picker, one picture) becomes this book's art style reference (``references.json``)."""
        if not self._need_idle_book():
            return None
        core = _core()
        folder, refs = self.folder, copy.deepcopy(self.refs)
        items = await self.ctx.io(core.generated_style_images, folder, refs)
        if not items:
            self.ctx.say(core.STYLE_REFERENCE_NO_GENERATED)
            return None
        picked = await self.pick_pictures(core.STYLE_REFERENCE_GENERATED_TITLE, [item.path for item in items],
                                          [item.caption for item in items], multiple=False,
                                          current=await self.ctx.io(core.generated_style_image, folder, refs))
        if not picked:
            return None
        self.refs_saves += 1   # as in add_image_paths: an older load must not undo this edit
        core.set_generated_style_image(folder, self.refs, picked[0])
        await self._save_refs()
        await self.load_style_thumb()
        return picked[0]

    # ---- Styles -------------------------------------------------------------------------------------

    @property
    def style_name(self) -> str:
        return _presets().active_preset_name(self.ctx.config_snapshot())

    def _css_for(self, name: str) -> str:
        return _presets().preset_css(self.ctx.config_snapshot(), name) or ""

    def _styles_tab(self) -> ft.Control:
        presets = _presets()
        self.style_dropdown = ft.Dropdown(label="Style", dense=True, expand=True, key="ix-style",
                                          on_select=lambda e: self.select_style(e.control.value))
        self.style_warnings = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.TERTIARY,
                                      visible=False, key="ix-style-warnings")
        self.css_field = ft.TextField(multiline=True, min_lines=8, max_lines=18, dense=True, visible=False,
                                      text_size=12, text_style=ft.TextStyle(font_family=getattr(self.ctx, "mono", None)),
                                      on_change=lambda e: self.preview.update_css(e.control.value or ""),
                                      key="ix-css-editor")
        self.save_style_button = ft.TextButton(content="💾 Save", key="ix-style-save",
                                               on_click=lambda e: self.ctx.spawn(self.save_style()))
        self.delete_style_button = ft.TextButton(content="🗑 Delete", key="ix-style-delete",
                                                 on_click=lambda e: self.ctx.spawn(self.delete_style()))
        self.prompt_button = ft.TextButton(content="✨ New from prompt…", key="ix-style-prompt",
                                           on_click=lambda e: self.ctx.spawn(self.new_from_prompt()))
        actions = ft.Row([
            ft.TextButton(content="⧉ Duplicate", key="ix-style-duplicate", on_click=lambda e: self.duplicate_style()),
            self.prompt_button,
            ft.TextButton(content="✏ Edit CSS", key="ix-style-edit", on_click=lambda e: self.toggle_editor()),
            self.save_style_button, self.delete_style_button,
            ft.TextButton(content="📌 Apply to book", key="ix-style-apply",
                          on_click=lambda e: self.ctx.spawn(self.apply_to_book())),
        ], wrap=True, spacing=0)
        enabled = toggle(value=bool(self.ctx.config_snapshot().get(presets.ENABLED_KEY, False)),
                         key="ix-css-enabled",
                         on_change=lambda e: self.ctx.set_cfg(presets.ENABLED_KEY, bool(e.control.value)))
        self.css_enabled = enabled
        self._fill_styles(self.style_name)
        return self._page([
            card("Interactive styles", [
                hint_text("CSS-only styles for the translated chapters (EPUB readers strip scripts). Every rule is "
                          "scoped under a .glx- class; the book's stylesheet is glossarion_interactive.css, linked "
                          "after the CSS override."),
                switch_row(enabled, "Interactive styles (link the stylesheet, mark chapters with glx-book)"),
                ft.Row([self.style_dropdown], key="ix-style-row"), actions, self.style_warnings, self.css_field,
            ], icon="PALETTE", key="ix-styles-card"),
            card("Preview", [self.preview.control], icon="PREVIEW", key="ix-preview-card"),
        ], "ix-styles")

    def _fill_styles(self, selected: str) -> None:
        presets = _presets()
        config = self.ctx.config_snapshot()
        names = presets.preset_names(config)
        self.style_dropdown.options = [ft.DropdownOption(key=n, text=n) for n in names]
        self.style_dropdown.value = selected if selected in names else presets.DEFAULT_PRESET
        builtin = presets.is_builtin_preset(self.style_dropdown.value)
        self.css_field.value = presets.preset_css(config, self.style_dropdown.value) or ""
        self.css_field.read_only = builtin
        self.save_style_button.disabled = builtin
        self.delete_style_button.disabled = builtin
        self.ctx.push(self.style_dropdown, self.css_field, self.save_style_button, self.delete_style_button)

    def _show_warnings(self, warnings: Sequence[str]) -> None:
        warnings = list(warnings or ())
        self.style_warnings.value = ("Adjusted: " + "; ".join(warnings[:6]) + (" …" if len(warnings) > 6 else "")
                                     if warnings else "")
        self.style_warnings.visible = bool(warnings)
        self.ctx.push(self.style_warnings)

    def select_style(self, name: Any) -> str:
        presets = _presets()
        name = str(name or presets.DEFAULT_PRESET)
        if self.ctx.config_snapshot().get(presets.PRESET_KEY) != name:
            self.ctx.set_cfg(presets.PRESET_KEY, name)
        self._fill_styles(name)
        self._show_warnings(())
        self.preview.show(self._css_for(name))
        return name

    def toggle_editor(self) -> bool:
        self.css_field.visible = not self.css_field.visible
        self.ctx.push(self.css_field)
        return self.css_field.visible

    def _store(self, name: str, css: str) -> str:
        """A user preset saved (scoped) and selected: ``save_user_preset`` on a copy of the config."""
        stored = save_css_preset(self.ctx, name, css)
        if stored is None:
            return ""
        name, warnings = stored
        self._fill_styles(name)
        self._show_warnings(warnings)
        self.preview.show(self._css_for(name))
        return name

    def duplicate_style(self) -> str:
        presets = _presets()
        base = str(self.style_dropdown.value or presets.DEFAULT_PRESET)
        name = presets.duplicate_name(self.ctx.config_snapshot(), base)
        stored = self._store(name, str(self.css_field.value or "") or self._css_for(base))
        if stored and not self.css_field.visible:
            self.toggle_editor()
        return stored

    async def save_style(self) -> str:
        presets = _presets()
        name = str(self.style_dropdown.value or "")
        if presets.is_builtin_preset(name):
            return ""
        return self._store(name, str(self.css_field.value or ""))

    async def delete_style(self) -> bool:
        from glossarion_mobile.ui.glossary.common import ask

        presets = _presets()
        name = str(self.style_dropdown.value or "")
        if presets.is_builtin_preset(name):
            return False
        if not await ask(self.ctx, title="Delete Style", body=f"Delete the style '{name}'?", confirm="Delete",
                         cancel="Cancel", destructive=True):
            return False
        config = self.ctx.config_snapshot()
        presets.delete_user_preset(config, name)
        self.ctx.set_cfg(presets.USER_PRESETS_KEY, config.get(presets.USER_PRESETS_KEY, {}))
        self.ctx.set_cfg(presets.PRESET_KEY, config.get(presets.PRESET_KEY, presets.DEFAULT_PRESET))
        self.select_style(presets.active_preset_name(self.ctx.config_snapshot()))
        return True

    async def new_from_prompt(self) -> Optional[str]:
        job_id = await request_css_job(self.ctx)
        if job_id:
            self.last_css_job = job_id
            self.watch.watch(job_id)
        return job_id

    def store_generated(self, result: dict) -> str:
        """The finished New-from-prompt job's stylesheet as a user preset (named from the request)."""
        stored = self._store(generated_style_name(self.ctx, result), str(result.get("css") or ""))
        if stored:   # shown in the preview; the CSS editor stays as it was (desktop parity)
            self._show_warnings(result.get("warnings") or ())
        return stored

    async def apply_to_book(self) -> Optional[str]:
        presets = _presets()
        if not self._need_book(loaded=False):
            return None
        name = str(self.style_dropdown.value or presets.DEFAULT_PRESET)
        css = self._css_for(name) if presets.is_builtin_preset(name) else str(self.css_field.value or "")
        path, warnings = await self.ctx.io(presets.write_book_stylesheet, self.folder, css)
        self._show_warnings(warnings)
        self.ctx.say(f"Wrote {os.path.basename(path)} for this book; it is linked when the EPUB is compiled.")
        return path
