"""First-run Welcome (``/welcome``, UI_SPEC §4.17): 4 steps, re-runnable from About.

1. **Welcome · Sign in** (one page; the former step 2 "Other providers" merged in, owner 2026-10-16) -
   ChatGPT, Claude, Gemini, Grok, NanoGPT and DeepSeek two per row (U11 item 1: no provider is pushed;
   LoginSheet through the OAuthBridge, Grok shows its device code). After a sign-in the provider's models
   are polled (``ModelCatalogService.refresh``): ChatGPT keeps the default ``authgpt/gpt-6-luna`` while
   the provider still lists it, otherwise (and for the other providers) the model becomes that
   provider's most cost-efficient one (``model_catalog.recommended_model``: Sonnet, the newest Flash,
   the newest Grok); "Change model" opens the ModelSheet on that provider's models. Below them: the
   keyless routes; "Run on this phone (no account needed)": the on-device presets as one-tap buttons
   (size and a RAM hint for this phone from the engine's RAM gate, Light suggested, inline download
   progress; one tap downloads, loads and selects the model through the Model manager's
   ``OnDeviceFlow``; from the tap until the load ends the cell says "Loading…" or the NPU's line over a bar,
   and after a failed NPU files download the row says why with "Try the NPU again") and the Custom cells (a
   family's menu of sizes and quants, ``CustomModelSheet``); the heading's "🔍 Hugging Face" link opens the
   Search Hugging Face sheet (``hf_search.HfSearchSheet``; a picked quant becomes its own cell);
   then the Model field (ModelPicker, like the desktop's model dropdown) above your
   own API key (the desktop main key field, ``api_key``) and a local Ollama / LM Studio host on your PC
   (Settings › Endpoints). Next
   moves on (without a sign-in or a model it counts as skipped).
2. **Target language and glossary mode** - the desktop first-run "Choose Your
   Glossary Mode" cards (same eight modes, copy and ``balanced`` preselected), the
   target language (``output_language``) and, right below it, "Text extraction"
   (``text_extraction_method``: BeautifulSoup, recommended, or html2text; for every model,
   and an on-device model's translation profile follows it).
3. **Permissions** - notifications, battery optimisation (Android), the iOS
   background limits note.
4. **Done** - try-chips: Paste text to translate · Import a book · Open Library.

Finishing writes what the desktop welcome's final "Get Started" writes for the
glossary page (``welcome_glossary_updates``) plus ``glossary_mode_dialog_shown``;
"Skip" writes only ``glossary_mode_dialog_shown`` (desktop "Skip Welcome Setup").
Writes are sparse (MobileConfigStore); the HeadlessOwner replays the desktop
startup handlers from these keys at job start.

``WelcomeFlow`` is the pure step/selection state (host-tested); ``WelcomeScreen``
renders it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import motion
from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.components.content_width import FluidCap
from glossarion_mobile.ui.components.empty_state import HALGAKOS_ASSET
from glossarion_mobile.ui.components.reason_chip import ReasonChip
from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.screens.welcome_flow import (
    DEFAULT_EXTRACTION_METHOD,
    DEFAULT_GLOSSARY_MODE,
    EXTRACTION_CHOICES,
    GLOSSARY_MODE_CARDS,
    NOTE,
    OFF_GLOSSARY_MODES,
    STEP_TITLES,
    STEPS,
    TAGLINE,
    WelcomeFlow,
    welcome_glossary_updates,
)
from glossarion_mobile.services import platform_caps
from glossarion_mobile.ui.theme import number_keyboard, semantic

log = logging.getLogger(__name__)

#: the "Run on this phone" heading's link to the Hugging Face search sheet (short: it shares the heading's line)
HF_SEARCH_LINK = "🔍 Hugging Face"

#: Step 1 sign-ins, all equal (U11 item 1): (provider, button label).
#: "google" is the Gemini subscription (authgem/: the Gemini app on the in-app Google sign-in);
#: "authgem" is the Vertex OAuth sign-in (authgem-vertex/, Google Cloud billing per request).
SIGN_INS = (("authgpt", "Sign in with ChatGPT"), ("authcd", "Sign in with Claude"),
            ("google", "Sign in with Gemini"), ("authgem", "Sign in with Vertex (Pay as you go)"),
            ("authgrok", "Sign in with Grok"), ("authnan", "Sign in with NanoGPT"),
            ("authds", "Sign in with DeepSeek"))
#: sign-ins whose long label uses smaller type to fit its half row. authgem-vertex/ bills Google Cloud
#: Vertex AI per request; it is not a Gemini subscription, so it is not labelled "Gemini".
SMALL_LABELS = frozenset({"authgem"})
#: grid columns (of 12) of a sign-in cell; the rest take 4 (a third): ChatGPT · Claude · Gemini /
#: Vertex (Pay as you go) · Grok / NanoGPT · DeepSeek
SIGN_IN_COLS = {"authgem": 8}
#: a desktop window: every sign-in and no-account cell the same width, four to a row from a medium window up
#: (Vertex's long label shortens with ellipsis and the tooltip; no cell spans two)
DESKTOP_CELL_COLS = {"xs": 4, "md": 3}
DESKTOP_KEYLESS_COLS = {"xs": 6, "md": 3}
OTHER_SIGN_INS = SIGN_INS[1:]
#: Step 1 keyless routes (U13): (provider, button label). Their models are polled before the user picks one.
#: ocz/ (OpenCode Zen) runs through the desktop OpenCode CLI and cannot run on a phone.
KEYLESS = (("authchatgpt", "ChatGPT web chat"), ("authnd", "NVIDIA free models"))
#: the Halgakos logo beside the step-1 title (was 96 dp above it)
WELCOME_LOGO = 56
#: the desktop Welcome column (``WelcomeScreen.content_width``): 70 % of the window, never below 880 dp, with no
#: upper cap (owner, Flet Mini: the old 1240 dp cap kept it under 70 % on a large display, "restricted to a
#: narrow area"); it sits on the page background, no card (owner: "blend with the background on desktop")
WELCOME_CARD_MIN, WELCOME_CARD_SHARE, WELCOME_CARD_MAX = 880, 0.7, float("inf")
#: a desktop page's room on the right for its scrollbar, which stays visible there (``theme``: thumb 8 dp)
#: and was drawn over the text and the buttons of the last column
SCROLLBAR_GUTTER = 16
#: Step 4: shown under a button whose request left the permission off without saying why
PERMISSION_STILL_OFF = {
    "notifications": "Notifications are still off. Turn them on for Glossarion in the system settings.",
    "battery": "Battery optimisation is still on for Glossarion. Turn it off in the system settings.",
}
#: output-token slider range (the mobile default is 16,384; the field takes any value)
TOKEN_SLIDER = (1024, 131072)
#: batch-size slider range; the field takes any larger value
BATCH_SLIDER = (1, 50)
#: desktop defaults when nothing is saved (``translation_temperature`` 0.3; the API call delay of a config
#: without ``delay`` is the range 3-7 s: ``settings_rules.delay_range_text``)
DEFAULT_TEMPERATURE = 0.3
#: seconds after the Permissions page opens before its system dialogs come up (the page slides in first)
PERMISSIONS_ASK_DELAY = 0.4
#: the temperature for an on-device model (``setting_writes.ON_DEVICE_TEMPERATURE``)
from glossarion_mobile.state.setting_writes import ON_DEVICE_TEMPERATURE as ONDEVICE_TEMPERATURE  # noqa: E402
RATE_LIMIT_WARNING = ("Higher batch sizes send more requests at once and lower delays send them faster: respect your "
                      "provider's rate limits. authds/ (DeepSeek) and authchatgpt/ (ChatGPT) run on the sites' "
                      "own web chat; keep them at batch size 1 with a delay, or the site may limit or block you.")
#: ModelSheet search that lists a provider's sign-in models (step 2, after signing in): the default
#: model stays ``authgpt/gpt-6-luna`` until another model is chosen.
PROVIDER_MODEL_QUERY = {"authgpt": "authgpt/", "authcd": "authcd/", "authgem": "authgem-vertex", "google": "authgem/",
                        "authgrok": "authgrok/",
                        "authnan": "authnan/", "authds": "authds/", "authnd": "authnd/", "authchatgpt": "authchatgpt/"}

#: the on-device preset Welcome suggests (Qwen3.5 2B: quick drafts on most phones)
SUGGESTED_ONDEVICE = "Light"
#: on-device preset cells per row on page 1; every preset is shown, the user's own (Add from Hugging Face
#: › Save as a preset) wrap onto the next rows (owner 2026-10-21: they were cut off after the fourth)
ONDEVICE_CELLS = 4
#: a cell's second line by ``OnDeviceFlow.row_state`` (short: a quarter of a 360 dp row)
ONDEVICE_LABELS = {"checking": "Checking…", "paused": "Resume", "busy": "Starting…", "error": "Retry",
                   "in_use": "✓ In use", "use": "Tap to use"}
#: room above the "Run on" dropdown on Welcome: its floating label clears the cells above it
RUN_MODE_GAP = 8
#: the cells of a chosen quant (they must fit a quarter row): a smaller name, on up to two lines, and "Garbage
#: GPU" for a former preset "Garbage · GPU (Q4_0)" (the full name is the tooltip)
ONDEVICE_GPU_NAME_SIZE = 10
_GPU_NAME_SUFFIX = " · GPU (Q4_0)"


def ondevice_cell_name(preset: dict) -> str:
    """A preset's name in its Welcome cell: the stock Q4_0 suffix shortened to " GPU"."""
    name = str(preset.get("name") or "")
    if name.startswith("Qwen 3.5 9B · "):
        return "Qwen 9B\n" + name.split(" · ", 1)[1]
    return name[:-len(_GPU_NAME_SUFFIX)] + " GPU" if name.endswith(_GPU_NAME_SUFFIX) else name

__all__ = [
    "GLOSSARY_MODE_CARDS",
    "ONDEVICE_CELLS",
    "SUGGESTED_ONDEVICE",
    "OTHER_SIGN_INS",
    "SIGN_INS",
    "OFF_GLOSSARY_MODES",
    "PROVIDER_MODEL_QUERY",
    "STEPS",
    "WelcomeFlow",
    "WelcomeScreen",
    "welcome_glossary_updates",
]


class WelcomeScreen(Screen):
    #: a centred column on desktop windows instead of a phone column stretched across the window; it grows with
    #: the window (owner, Flet Mini: the first page "didn't auto fill for my display"): 70 %, from 880 dp up.
    #: No card: it blends with the page background (owner 2026-12-06)
    content_width = FluidCap(WELCOME_CARD_MIN, WELCOME_CARD_SHARE, WELCOME_CARD_MAX)
    content_card = False
    title = "Welcome"

    def __init__(
        self,
        match: Any,
        *,
        flow: Optional[WelcomeFlow] = None,
        login_panel_factory: Optional[Callable[[Callable[[dict], Any]], ft.Control]] = None,
        languages: Sequence[str] = ("English",),
        on_finish: Optional[Callable[[dict], Any]] = None,  # config updates
        on_skip: Optional[Callable[[dict], Any]] = None,
        on_choose_model: Optional[Callable[[], Any]] = None,
        on_use_provider: Optional[Callable[[str], Any]] = None,  # ModelSheet search query
        on_api_key: Optional[Callable[[str], Any]] = None,
        on_request_notifications: Optional[Callable[[], Any]] = None,
        on_request_battery: Optional[Callable[[], Any]] = None,
        on_try: Optional[Callable[[str], Any]] = None,
        is_android: bool = False,
        is_ios: bool = False,
        oauth: Any = None,
        navigate: Optional[Callable[..., Any]] = None,
        copy_text: Optional[Callable[[str], Any]] = None,
        page: Any = None,
        catalog: Any = None,  # ModelCatalogService: the post-sign-in model check (U11 item 1)
        current_model: Optional[Callable[[], str]] = None,
        on_set_model: Optional[Callable[[str], Any]] = None,
        default_max_tokens: Optional[int] = None,
        default_chunk_size: str = "",
        config_get: Optional[Callable[[str, Any], Any]] = None,  # saved delay / temperature / batch size
        local_engine: Any = None,  # the app's LocalEngineService (or a callable returning it): "Run on this phone"
        prefs: Any = None,  # the on-device presets (Prefs ``local_model_presets``)
    ) -> None:
        super().__init__(match)
        self.flow = flow or WelcomeFlow()
        self.login_panel_factory = login_panel_factory
        self.languages = list(languages) or ["English"]
        self.on_finish = on_finish
        self.on_skip = on_skip
        self.on_choose_model = on_choose_model
        self.on_use_provider = on_use_provider
        self.on_api_key = on_api_key
        self.on_request_notifications = on_request_notifications
        self.on_request_battery = on_request_battery
        #: async () -> {"notifications": bool, "battery": bool}: the real grants, so step 4 shows ✓ instead of
        #: a button for a permission that is already given (the launch dialog, or an earlier visit)
        self.on_permission_status: Optional[Callable[[], Any]] = None
        self.permission_state: dict = {}
        #: permission key -> opens the system settings page for it (shown with a "still off" / error note)
        self.on_open_settings: dict = {}
        #: permissions asked for on step 4 (a still-off one shows ``PERMISSION_STILL_OFF``)
        self._permissions_requested: set = set()
        self._permission_check: Any = None
        self._permissions_asked = False  # the Permissions page asked its dialogs (once per Welcome)
        self.on_try = on_try
        self.is_android = is_android
        self.is_ios = is_ios
        self.oauth = oauth  # OAuthBridge; else taken from the step-1 LoginPanel
        self.navigate = navigate  # app.navigate_to(route_name)
        self.copy_text = copy_text
        self.page = page
        self.login_sheet: Any = None
        self.provider_status: dict = {}
        self.signing_in: set = set()  # providers whose sign-in is under way (their button spins)
        self.catalog = catalog
        self.current_model = current_model
        self.on_set_model = on_set_model
        self.default_max_tokens = default_max_tokens  # the saved budget, else the mobile default
        self.default_chunk_size = default_chunk_size
        self.config_get = config_get
        self.model_notes: dict = {}  # provider -> the model check's line
        self.keyless_chosen: set = set()  # keyless routes whose recommended model is in use
        self.changing_provider: Optional[str] = None  # the row whose "Change model" opened the ModelSheet
        self.local_engine = local_engine
        self.prefs = prefs
        self.ondevice: Any = None  # OnDeviceFlow (local_models_panel), made on first render
        self.context_control: Any = None  # ContextControl of the Request size step (on-device models)
        self.ondevice_box = ft.Container(key="welcome-ondevice-box")
        self._ondevice_unsub: Optional[Callable[[], None]] = None
        self.page_area = ft.Container(expand=True)
        self.dots = ft.Row([], alignment=ft.MainAxisAlignment.CENTER, spacing=6)
        self.back_button = ft.TextButton(content="Back", on_click=lambda e: self.back())
        self.next_button = ft.FilledButton(content="Next", on_click=lambda e: self.next())
        self.skip_button = ft.TextButton(content="Skip", on_click=lambda e: self.skip())
        self.mode_cards: dict = {}
        self.api_key_field = ft.TextField(label="API key", password=True, can_reveal_password=True, dense=True)
        self.model_picker: Any = None  # the Model field above the API key (ModelPicker), made per render

    # ---- pages ----------------------------------------------------------------------------

    def _ensure_oauth(self) -> None:
        if self.oauth is None and self.login_panel_factory is not None:
            try:
                self.oauth = getattr(self.login_panel_factory(self._signed_in), "oauth", None)
            except Exception:
                self.oauth = None

    @staticmethod
    def _section(text: str) -> ft.Control:
        return ft.Text(text, theme_style=ft.TextThemeStyle.LABEL_MEDIUM, color=ft.Colors.PRIMARY)

    @staticmethod
    def _note(text: str, **kw: Any) -> ft.Control:
        return ft.Text(text, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT, **kw)

    @staticmethod
    def _scroll_page(controls: list, spacing: float) -> ft.Column:
        """A page that scrolls. On a desktop the scrollbar stays visible over the page's right edge, so the
        controls keep ``SCROLLBAR_GUTTER`` free there (inside the scrolling view: the bar sits in that gutter)."""
        if not platform_caps.is_desktop():
            return ft.Column(controls, spacing=spacing, scroll=ft.ScrollMode.AUTO)
        inner = ft.Column(controls, spacing=spacing)
        return ft.Column([ft.Container(content=inner, padding=ft.Padding.only(right=SCROLLBAR_GUTTER),
                                       key="welcome-scroll-gutter")],
                         spacing=0, scroll=ft.ScrollMode.AUTO,
                         horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _page_sign_in(self) -> ft.Control:
        """Step 1, one page (owner 2026-10-16: the former step 2 "Other providers" merged in): a compact
        header, the sign-ins two per row, the keyless routes, then your own API key / another model /
        a local host. Small type so it fits a 360-412 dp phone at 100 % text; it scrolls at large text."""
        self._ensure_oauth()
        return self._scroll_page(
            [
                ft.Row([ft.Image(src=HALGAKOS_ASSET, width=WELCOME_LOGO, height=WELCOME_LOGO),
                        ft.Column([ft.Text(STEP_TITLES["sign_in"], theme_style=ft.TextThemeStyle.TITLE_LARGE),
                                   self._note(TAGLINE)], spacing=2, tight=True, expand=True)],
                       spacing=12, vertical_alignment=ft.CrossAxisAlignment.CENTER, key="welcome-header"),
                self._section("Sign in with an AI subscription · no API key needed"),
                self._note("Glossarion checks its models and picks its most cost-efficient one; "
                           "you can change it any time."),
                ft.ResponsiveRow([self._sign_in_row(provider, label) for provider, label in SIGN_INS],
                                 spacing=8, run_spacing=4, key="welcome-sign-ins"),
                self._section("No account needed"),
                ft.ResponsiveRow([self._keyless_row(provider, label) for provider, label in KEYLESS],
                                 spacing=8, run_spacing=4, key="welcome-keyless"),
                self._ondevice_section(),  # "Run on this phone": its heading, the cells, "🔍 Hugging Face"
                self._section("Your own API key or a model on your PC"),
                # the Model field above the key, with the PC's local host beside it (one row: page 1 still
                # fits a 360 x 800 dp phone)
                ft.Row([ft.Container(content=self._model_field(), expand=True), self._local_control()],
                       spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER, key="welcome-model-row"),
                ft.Row([ft.Container(content=self.api_key_field, expand=True),
                        ft.TextButton(content="Save", tooltip="Save API key", on_click=lambda e: self._save_key(),
                                      key="welcome-save-key")],
                       spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER, key="welcome-api-key"),
            ],
            spacing=6,
        )

    # ---- "Run on this phone": the on-device presets (OnDeviceFlow of the Model manager) ------------------

    def ondevice_flow(self) -> Any:
        """The Model manager's ``OnDeviceFlow`` over the app's engine (None without one)."""
        if self.ondevice is None:
            service = self.local_engine() if callable(self.local_engine) else self.local_engine
            if service is None:
                return None
            from glossarion_mobile.ui.screens.local_models_panel import OnDeviceFlow

            self.ondevice = OnDeviceFlow(service=service, prefs=self.prefs, page=self.page,
                                         use_model=self._use_local_model, current_model=self.current_model,
                                         notify=self._ondevice_note, on_change=self.render_ondevice)
            self.ondevice.custom_used = self._ondevice_used
            unsubs = [service.downloads.subscribe(lambda state: self.render_ondevice())]
            subscribe = getattr(service, "subscribe", None)
            if subscribe is not None:  # the NPU check / files / start, "Run on": only when what they show changes
                unsubs.append(subscribe(lambda snap: self._npu_changed()))
            self._ondevice_unsub = lambda: [unsub() for unsub in unsubs]
        return self.ondevice

    @staticmethod
    def _ondevice_shown(flow: Any) -> tuple:
        """What an engine notice can change in the on-device row: the NPU progress line (its files' download: the
        bytes or the retry line), the "Run on" choices and value (the NPU check adds the NPU modes and changes what
        Auto names), the loading model (a cell's loading state; an indeterminate bar is not rebuilt while only the
        load runs) and a failed NPU files download's line ("Try the NPU again")."""
        if flow is None:
            return None, (), None, None, None
        modes = flow.run_mode_options()
        service = flow.service
        loading = (tuple(sorted(flow.loading_stems)), getattr(service, "loading_model", lambda: None)())
        return ((flow.npu_progress() or {}).get("text"), tuple((mode, service.run_mode_label(mode)) for mode in modes),
                service.run_mode_shown() if modes else None, loading, WelcomeScreen._npu_files_note(flow))

    @staticmethod
    def _npu_files_note(flow: Any) -> tuple:
        """``(stem, line)`` of the current on-device model while its NPU files download failed (the service's
        ``npu_files_note``), else ``(stem, None)``; only while the current model is ``local/<stem>`` (a cloud model
        with a local one still loaded shows nothing: the try-again reload would switch the model)."""
        model = str(flow.current_model() if flow.current_model else "")
        stem = model[len("local/"):] if model.lower().startswith("local/") else None
        note = getattr(flow.service, "npu_files_note", None)
        try:
            return stem, (note(stem) if callable(note) and stem else None)
        except Exception:
            return stem, None

    def _npu_changed(self) -> None:
        """An engine notice: re-render the on-device row only when what it shows from the engine changed."""
        shown = self._ondevice_shown(self.ondevice)
        if shown != getattr(self, "_npu_shown", None):
            self._npu_shown = shown
            self.render_ondevice()

    def _ondevice_section(self) -> ft.Control:
        self.ondevice_box.content = self._ondevice_content()
        return self.ondevice_box

    def _ondevice_content(self) -> ft.Control:
        flow = self.ondevice_flow()
        heading = self._section(f"Run on {platform_caps.this_device()} (no account needed)")
        if flow is None:
            return ft.Column([heading, ft.Row([ft.Text("On-device models", theme_style=ft.TextThemeStyle.BODY_SMALL),
                                               ReasonChip(reason="Model manager › On-device")],
                                              wrap=True, key="welcome-ondevice")], spacing=2, tight=True)
        rows = flow.presets()
        suggested = self.suggested_ondevice(rows)
        from glossarion_mobile.services.local_llm.presets import CUSTOM_FAMILIES

        cells = [self._ondevice_cell(flow, index, preset, preset.get("name") == suggested)
                 for index, preset in enumerate(rows)]
        cells.extend(self._custom_cell(flow, family) for family in CUSTOM_FAMILIES)
        run_row = bool(flow.run_mode_options())
        # "🔍 Hugging Face" shares a row that is a 48 dp tap target already: "Run on" when it shows, else the heading
        lines: list[ft.Control] = [heading if run_row else self._ondevice_heading(heading),
                                   ft.ResponsiveRow(cells, spacing=6, run_spacing=4, key="welcome-ondevice")]
        if run_row:
            # the Model manager's "Run on" dropdown and its Q4_0 hint; the mode's line, the layer slider and the
            # GPU fallback line stay in On-device settings to keep Welcome compact.
            section = flow._run_section(key_prefix="welcome")
            # the dropdown's floating label sits above its border: room so it clears the cells above
            lines.extend(ft.Container(content=ft.Row([ft.Container(content=control, expand=True), self._hf_link()],
                                                     spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER),
                                      padding=ft.Padding.only(top=RUN_MODE_GAP),
                                      key="welcome-run-mode-box") if control is flow.run_mode else control
                         for control in section if control is flow.run_mode or control is flow.gpu_swap_box)
        # what this render shows, read first: ``_npu_changed`` re-renders when a later notice differs from it
        self._npu_shown = self._ondevice_shown(flow)
        busy = flow.npu_progress_row("welcome")  # the NPU check / files / start: a bar, never a wait
        if busy is not None:
            lines.append(busy)
        else:
            retry = self._npu_retry_row(flow, *self._npu_shown[4])
            if retry is not None:
                lines.append(retry)
        note = self.model_notes.get("local")
        if note:
            lines.append(ft.Text(note, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                 key="welcome-model-local", max_lines=2, overflow=ft.TextOverflow.ELLIPSIS))
        return ft.Column(lines, spacing=2, tight=True)

    def suggested_ondevice(self, rows: Sequence[dict]) -> Optional[str]:
        """Light, unless it is too big for this phone: then the biggest preset that fits."""
        flow = self.ondevice
        verdicts = {row.get("name"): (flow.ram_hint(row)[0] if flow is not None else "unknown") for row in rows}
        if any(row.get("name") == SUGGESTED_ONDEVICE for row in rows) and verdicts.get(SUGGESTED_ONDEVICE) != "refuse":
            return SUGGESTED_ONDEVICE
        fitting = [row for row in rows if verdicts.get(row.get("name")) == "ok"]
        return str(max(fitting, key=lambda r: int(r.get("size") or 0)).get("name")) if fitting else None

    @staticmethod
    def ondevice_key(preset: dict) -> str:
        slug = "".join(ch if ch.isalnum() else "-" for ch in str(preset.get("name") or "").lower()).strip("-")
        return f"welcome-ondevice-{slug or 'model'}"

    def _ondevice_cell(self, flow: Any, index: int, preset: dict, suggested: bool) -> ft.Control:
        """One preset: its name (⭐ suggested) over its size and RAM mark, or its download progress; one
        tap runs ``OnDeviceFlow.get_preset`` (download incl. image support, load, use)."""
        from glossarion_mobile.services.local_llm import downloads as dl
        from glossarion_mobile.services.local_llm import presets as lp

        stem = flow.stem_of_preset(preset)
        state, status = flow.row_state(preset, stem)
        verdict, mark, words = flow.ram_hint(preset)
        download = flow.active_download(stem)
        if state == "downloading" and download is not None:
            # tapping a downloading cell offers to cancel it (use_ondevice)
            detail = (f"{download.percent}% · ✕" if download.phase == "downloading"
                      else ONDEVICE_LABELS["checking"])
        elif state == "loading":
            detail = status  # "Loading…", or the NPU's own line while its files download or it starts
        elif state == "use" and lp.is_sigma(preset.get("repo")):
            detail = "Installed"
        elif state in ONDEVICE_LABELS:
            detail = platform_caps.desktop_words(ONDEVICE_LABELS[state])
        else:
            detail = " ".join(x for x in (dl.format_bytes(lp.download_size(preset)) if lp.download_size(preset)
                                          else "", mark) if x)
            if lp.is_sigma(preset.get("repo")) and not lp.download_size(preset):
                detail = "Quants"
        gpu = " · " in str(preset.get("name") or "")  # a chosen quant ("Qwen 3.5 2B · Q4_0"), a former GPU preset
        name = ondevice_cell_name(preset) + (" ⭐" if suggested else "")
        color = {"refuse": ft.Colors.ERROR, "confirm": ft.Colors.TERTIARY}.get(verdict) if state == "download" else None
        tooltip = " · ".join(x for x in (str(preset.get("name") or "") if gpu else "", str(preset.get("note") or ""),
                                         words if state == "download" else status) if x)
        lines: list[ft.Control] = [
            ft.Text(name,
                    theme_style=ft.TextThemeStyle.LABEL_MEDIUM, max_lines=2 if gpu or lp.is_sigma(preset.get("repo")) else 1,
                    overflow=ft.TextOverflow.ELLIPSIS, size=ONDEVICE_GPU_NAME_SIZE if gpu else None),
            ft.Text(detail, theme_style=ft.TextThemeStyle.LABEL_SMALL, max_lines=2 if state == "loading" else 1,
                    overflow=ft.TextOverflow.ELLIPSIS, color=color or ft.Colors.ON_SURFACE_VARIANT),
        ]
        if state in ("downloading", "paused") and download is not None:
            lines.append(ft.ProgressBar(value=download.fraction, bar_height=3, border_radius=2))
        elif state == "loading":  # from the tap until the load ends: the NPU files' fraction, else indeterminate
            from glossarion_mobile.ui.screens.local_models_panel import _loading_bar

            lines.append(_loading_bar(flow.loading_state(stem), f"{self.ondevice_key(preset)}-loading"))
        return ft.Container(
            content=ft.Column(lines, spacing=0, tight=True),
            padding=ft.Padding.symmetric(horizontal=6, vertical=5),
            border_radius=10,
            # only the model in use is highlighted; the suggestion is just the ⭐ (owner 2026-10-18: a
            # highlighted Light cell read as an auto-selected model; the user picks one)
            border=ft.Border.all(2 if state == "in_use" else 1,
                                 ft.Colors.PRIMARY if state == "in_use" else ft.Colors.OUTLINE_VARIANT),
            bgcolor=ft.Colors.SECONDARY_CONTAINER if state == "in_use" else None,
            tooltip=tooltip or None,
            on_click=lambda e, i=index: call_handler(self.use_ondevice, i),
            key=self.ondevice_key(preset),
            col={"xs": 12 // ONDEVICE_CELLS},
        )

    def _custom_cell(self, flow: Any, family: dict) -> ft.Control:
        """A Custom row as a cell: its family's name over "Custom"; a tap opens its menu of sizes and quants."""
        return ft.Container(
            content=ft.Column([
                ft.Text(family["name"], theme_style=ft.TextThemeStyle.LABEL_MEDIUM, max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS),
                ft.Text("Custom", theme_style=ft.TextThemeStyle.LABEL_SMALL, max_lines=1,
                        overflow=ft.TextOverflow.ELLIPSIS, color=ft.Colors.ON_SURFACE_VARIANT),
            ], spacing=0, tight=True),
            padding=ft.Padding.symmetric(horizontal=6, vertical=5),
            border_radius=10,
            border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
            tooltip=f"Custom · {family['name']}: choose a size and a quant",
            on_click=lambda e, f=family["id"]: self._open_custom(f, e),
            key=f"welcome-ondevice-custom-{family['id']}",
            col={"xs": 12 // ONDEVICE_CELLS},
        )

    def _hf_link(self) -> ft.Control:
        """"🔍 Hugging Face": the search sheet (``OnDeviceFlow.open_hf_search``); a picked quant joins the presets
        as its own cell and counts like a sign-in. A full 48 dp tap target (the text alone is ~20 dp tall), so it
        sits in a row that is that tall anyway ("Run on", or the heading's own row): page 1 keeps its height."""
        from glossarion_mobile.ui.tokens import SIZES

        return ft.Container(
            content=ft.Text(HF_SEARCH_LINK, theme_style=ft.TextThemeStyle.LABEL_MEDIUM,
                            color=ft.Colors.PRIMARY, weight=ft.FontWeight.W_600, max_lines=1),
            height=SIZES["hit_target"], alignment=ft.Alignment.CENTER,
            padding=ft.Padding.symmetric(horizontal=8), border_radius=8, ink=True,
            tooltip="Search Hugging Face for a GGUF model to run on this phone",
            on_click=lambda e: self.open_hf_search(e), key="welcome-ondevice-hf-search")

    def _ondevice_heading(self, heading: ft.Text) -> ft.Control:
        """"Run on this phone" with "🔍 Hugging Face" at the end of its line (no "Run on" row to share)."""
        heading.max_lines, heading.overflow = 1, ft.TextOverflow.ELLIPSIS  # one line beside the link at 360 dp
        return ft.Row([ft.Container(content=heading, expand=True), self._hf_link()], spacing=4,
                      vertical_alignment=ft.CrossAxisAlignment.CENTER, key="welcome-ondevice-heading")

    def open_hf_search(self, e: Any = None) -> Any:
        flow = self.ondevice_flow()
        if flow is None:
            return None
        from glossarion_mobile.ui.screens.local_models_panel import tapped_page

        self._find_flow_page(flow)
        return flow.open_hf_search(page=tapped_page(e))

    def _open_custom(self, family_id: str, e: Any = None) -> Any:
        flow = self.ondevice_flow()
        if flow is None:
            return None
        from glossarion_mobile.ui.screens.local_models_panel import tapped_page

        self._find_flow_page(flow)
        return flow.open_custom(family_id, page=tapped_page(e))

    def _find_flow_page(self, flow: Any) -> None:
        """The big-download / tight-RAM questions need the page (as open_sign_in finds it)."""
        if flow.page is None:
            try:
                flow.page = self.page or (self.body.page if self.body is not None else None)
            except Exception:
                flow.page = None

    async def use_ondevice(self, index: int) -> Optional[str]:
        """One tap: download (with its image support), load and select the preset's model; the Welcome
        can then go on (it counts like a sign-in)."""
        flow = self.ondevice_flow()
        if flow is None:
            return None
        self.model_notes.pop("local", None)
        self._find_flow_page(flow)
        rows = flow.presets()
        if 0 <= index < len(rows):
            stem = flow.stem_of_preset(rows[index])
            state, _status = flow.row_state(rows[index], stem)
            download = flow.active_download(stem)
            if state == "loading":
                return None  # a second tap while it loads starts nothing
            if state == "downloading" and download is not None:
                # a second tap on a downloading cell is the undo of a mis-tap
                name = str(rows[index].get("name") or "this model")
                if await flow.ask(f"Cancel the {name} download?",
                                  f"{download.percent}% is downloaded. Cancelling deletes the partial file.",
                                  "Cancel download", cancel_label="Keep downloading"):
                    flow.cancel(download.stem)
                    self.render_ondevice()
                return None
        model = await flow.get_preset(index)
        if model:
            self._ondevice_used(model)
        return model

    def _ondevice_used(self, model: str) -> None:
        """An on-device model is in use: the Welcome can go on (it counts like a sign-in)."""
        self.flow.signed_in = True
        self.flow.skipped_sign_in = False
        self.model_chosen(model)
        self.model_notes["local"] = f"✓ Using {model} · runs on {platform_caps.this_device()}"
        self.render()

    def _use_local_model(self, model: str) -> None:
        if self.on_set_model is not None:
            call_handler(self.on_set_model, model)

    def _ondevice_note(self, message: str) -> None:
        if not str(message).startswith("Model: "):  # the flow's own "Model: …" line; use_ondevice says it
            self.model_notes["local"] = str(message)

    def _npu_retry_row(self, flow: Any, stem: Optional[str], line: Optional[str]) -> Optional[ft.Control]:
        """After a failed NPU files download for the current on-device model: why (the service's line) and the Model
        manager row's "Try the NPU again", right here; None otherwise (and never while that model loads)."""
        if not stem or not line or flow.loading_state(stem) is not None:
            return None
        return ft.Row([
            ft.Text(line, theme_style=ft.TextThemeStyle.BODY_SMALL, color=semantic("warning"), max_lines=2,
                    overflow=ft.TextOverflow.ELLIPSIS, expand=True, key="welcome-npu-files-note"),
            ft.TextButton(content="Try the NPU again", icon=ft.Icons.MEMORY, key="welcome-npu-retry",
                          on_click=lambda e, s=stem: call_handler(self.retry_npu, s)),
        ], spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER, key="welcome-npu-files")

    async def retry_npu(self, stem: str) -> bool:
        """"Try the NPU again" on Welcome (``OnDeviceFlow.retry_npu``: the failed download is forgotten), then the
        model loads again at once, so the NPU files download right away with the cell's loading state and the NPU
        progress line (on a phone still offline it loads on the CPU again and the line comes back)."""
        flow = self.ondevice_flow()
        if flow is None or flow.loading_state(stem) is not None:
            return False
        if not flow.retry_npu(stem):
            self.render_ondevice()
            return False
        self.model_notes.pop("local", None)
        return bool(await flow._use_other(stem))

    def render_ondevice(self) -> None:
        """Re-render only the on-device row (download progress arrives several times a second)."""
        if self.flow.step_id != "sign_in" or self.ondevice_box.content is None:
            return
        self.ondevice_box.content = self._ondevice_content()
        try:
            self.ondevice_box.update()
        except Exception:
            pass

    def dispose(self) -> None:
        if self._ondevice_unsub is not None:
            self._ondevice_unsub()
            self._ondevice_unsub = None
        super().dispose()

    def _local_control(self) -> ft.Control:
        if self.navigate is not None:
            return ft.TextButton(content="Ollama / LM Studio", tooltip="Set up Ollama / LM Studio on your PC or network",
                                 on_click=lambda e: self._go("settings.endpoints"), key="welcome-local")
        return ft.Row([ft.Text("Ollama / LM Studio", theme_style=ft.TextThemeStyle.BODY_SMALL),
                       ReasonChip(reason="Settings › Endpoints")], wrap=True, key="welcome-local")

    def _sign_in_row(self, provider: str, label: str) -> ft.Control:
        """One sign-in cell, signed in or not: a third of the row (three per row on a phone); Vertex's long
        "Pay as you go" label takes two thirds. Seven sign-ins stay three rows, so page 1 still fits."""
        cols = dict(DESKTOP_CELL_COLS) if platform_caps.is_desktop() else {"xs": SIGN_IN_COLS.get(provider, 4)}
        return ft.Container(content=self._sign_in_control(provider, label), col=cols)

    def _sign_in_control(self, provider: str, label: str) -> ft.Control:
        """The provider's button, in place through the whole sign-in (v9.15.7 hotfix 4, owner: it "stayed silent
        and disappeared"): it spins while the sign-in is under way, then shows a checkmark and opens the
        ModelSheet on that provider's models; the model check's line sits under it."""
        short = label.replace("Sign in with ", "")
        small = provider in SMALL_LABELS and not platform_caps.is_desktop()  # a desktop cell is wide enough
        if provider in self.provider_status:
            done = self.provider_status.get(provider) or {}
            who = done.get("email") or done.get("name") or ""
            tip = f"{short} signed in" + (f" · {who}" if who else "") + " · change model"
            lines: list[ft.Control] = [self._cell_button(short, tip, lambda e, p=provider: self.use_provider(p),
                                                         f"welcome-use-{provider}", small=small, state="done")]
            note = self.model_notes.get(provider)
            if note:
                lines.append(ft.Text(note, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                     key=f"welcome-model-{provider}"))
            return ft.Column(lines, spacing=2, tight=True, key=f"welcome-signed-{provider}")
        state = "busy" if provider in self.signing_in else "idle"
        if provider == "google":  # the Gemini subscription: the in-app Google sign-in (not an OAuth slot)
            from glossarion_mobile.services import google_signin

            available = google_signin.current() is not None
            self._google_drawn_available = available
            if not available:
                return ft.Row([ft.Text(short, theme_style=ft.TextThemeStyle.BODY_SMALL),
                               ReasonChip(reason="Needs the in-app sign-in", detail=google_signin.UNAVAILABLE)],
                              wrap=True, key="welcome-signin-google")
            return self._cell_button(short, label, lambda e: self.open_gemini_sign_in(), "welcome-signin-google",
                                     state=state)
        if provider == "authds":  # DeepSeek's own site in the in-app browser (not an OAuth sign-in)
            from glossarion_mobile.services import webview_bridge

            available, reason = webview_bridge.deepseek_availability()
            self._authds_drawn_available = available
            if not available:
                return ft.Row([ft.Text(short, theme_style=ft.TextThemeStyle.BODY_SMALL),
                               ReasonChip(reason=webview_bridge.needs_chip(), detail=reason)],
                              wrap=True, key="welcome-signin-authds")
            return self._cell_button(short, label, lambda e: self.open_deepseek_sign_in(), "welcome-signin-authds",
                                     state=state)
        if self.oauth is None:
            return ft.Row([ft.Text(short, theme_style=ft.TextThemeStyle.BODY_SMALL),
                           ReasonChip(reason="Sign-in unavailable in this build")], wrap=True)
        return self._cell_button(short, label, lambda e, p=provider: self.open_sign_in(p),
                                 f"welcome-signin-{provider}", small=small, state=state)

    @staticmethod
    def _cell_button(text: str, tooltip: str, on_click: Callable[[Any], Any], key: str,
                     small: bool = False, state: str = "idle") -> ft.Control:
        """A grid-cell button: the provider's name only (the section title says what it does).
        ``small`` uses smaller type for a long name. ``state``: "busy" spins (and ignores taps), "done" shows
        a checkmark; the label cross-fades between them."""
        style = ft.TextThemeStyle.LABEL_SMALL if small else None
        name = ft.Text(text, max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, theme_style=style,
                       expand=True, expand_loose=True)
        mark: Optional[ft.Control] = None
        if state == "busy":
            mark = ft.ProgressRing(width=14, height=14, stroke_width=2)
        elif state == "done":
            mark = ft.Icon(ft.Icons.CHECK_CIRCLE, size=16, color=ft.Colors.PRIMARY)
        label = ft.Row([mark, name] if mark is not None else [name], spacing=6, tight=True,
                       alignment=ft.MainAxisAlignment.CENTER, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                       key=f"{state}:{key}")
        content = ft.AnimatedSwitcher(content=label, duration=motion.duration(), reverse_duration=motion.duration(),
                                      transition=motion.switcher_transition(ft.AnimatedSwitcherTransition.SCALE))
        return ft.Row([ft.OutlinedButton(content=content, tooltip=tooltip, key=key, expand=True,
                                         on_click=None if state == "busy" else on_click, disabled=state == "busy",
                                         style=ft.ButtonStyle(padding=ft.Padding.symmetric(horizontal=8)))])

    def _keyless_row(self, provider: str, label: str) -> ft.Control:
        note = self.model_notes.get(provider)
        lines: list[ft.Control] = [self._cell_button(label, label, lambda e, p=provider: call_handler(
            self.use_keyless, p), f"welcome-keyless-{provider}")]
        if provider in self.keyless_chosen:
            lines.append(ft.TextButton(content="Change model", key=f"welcome-use-{provider}",
                                       on_click=lambda e, p=provider: self.use_provider(p)))
        if note:
            lines.append(ft.Text(note, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                 key=f"welcome-model-{provider}"))
        cols = dict(DESKTOP_KEYLESS_COLS) if platform_caps.is_desktop() else {"xs": 6}
        return ft.Container(content=ft.Column(lines, spacing=2, tight=True), col=cols)

    async def use_keyless(self, provider: str) -> None:
        """A keyless route: poll its models first, then use its recommended model (authchatgpt/: auto; authnd/: the highest
        Nemotron) and say which; without one, the ModelSheet on its models (a model that exists right now)."""
        from glossarion_mobile.services import model_catalog as mc

        self.model_notes[provider] = "Checking the models you can use…"
        self.render()
        count = 0
        models: tuple = ()
        if self.catalog is not None:
            try:
                await self.catalog.refresh(provider, explicit=True)
            except Exception:
                pass
            models = tuple(getattr(getattr(self.catalog, "snapshot", None), "models", ()) or ())
            count = sum(1 for m in models if str(m).lower().startswith(provider + "/"))
        chosen = mc.recommended_model(provider, models) if count else None
        self.flow.signed_in = True  # a usable route: the next step follows
        if chosen and self.on_set_model is not None:
            call_handler(self.on_set_model, chosen)
            self.keyless_chosen.add(provider)
            self.model_notes[provider] = f"✓ Using {chosen}"
            self.render()
            return
        self.model_notes[provider] = (f"{count} models available · pick one" if count
                                      else "Couldn't list its models right now; you can still pick one")
        self.render()
        self.use_provider(provider)

    def local_context(self) -> Optional[Any]:
        """The on-device flow when the chosen model is an on-device ``local/`` one (its Context applies)."""
        model = str(self.current_model() if self.current_model is not None else "") or ""
        if not model.lower().startswith("local/"):
            return None
        return self.ondevice_flow()

    def apply_welcome_context(self) -> None:
        """An on-device model with no saved Context starts at ``WELCOME_CONTEXT``, shown or skipped past alike."""
        ondevice = self.local_context()
        if ondevice is None or ondevice.service.settings()["n_ctx"]:
            return
        from glossarion_mobile.services.local_llm.service import WELCOME_CONTEXT

        ondevice.service.save_context(WELCOME_CONTEXT)

    def shown_max_output_tokens(self) -> int:
        """The output-token limit Request size shows: the value set here, else (on-device) half the context or
        the saved one / 16,384; an on-device model's never exceeds its context (owner 2026-10-20)."""
        ondevice = self.local_context()
        if ondevice is not None:
            context = ondevice.current_context()
            value = int(self.flow.max_output_tokens or 0) or max(256, context // 2)
            return min(value, context)
        return int(self.flow.max_output_tokens or self.default_max_tokens or 16384)

    def _clamp_output(self, value: int) -> int:
        """An on-device model's output limit is at most its context."""
        ondevice = self.local_context()
        return min(int(value), ondevice.current_context()) if ondevice is not None else int(value)

    def _run_budget(self) -> ft.Control:
        """U13: the output-token budget (slider + field; mobile default 16,384) and the chunk size (blank: auto).

        With an on-device model: its Context (``ContextControl``, saved at once like Model manager's) above
        the budget, which is then half the context and read-only (jobs on ``local/`` use that; the saved
        budget stays for cloud models)."""
        self.apply_welcome_context()
        ondevice = self.local_context()
        current = self.shown_max_output_tokens()
        low, high = TOKEN_SLIDER
        field = ft.TextField(label="Output token limit" + (" (up to the context)" if ondevice is not None else ""),
                             value=str(current), dense=True, width=170,
                             keyboard_type=number_keyboard(), key="welcome-max-tokens")
        slider = ft.Slider(min=low, max=high, value=max(low, min(high, current)), expand=True,
                           key="welcome-max-tokens-slider")
        context_rows: list[ft.Control] = []
        if ondevice is not None:
            from glossarion_mobile.ui.screens.local_models_panel import ContextControl

            def on_context(tokens: int) -> None:
                ondevice.service.save_context(tokens)
                if self.flow.max_output_tokens and self.flow.max_output_tokens > tokens:
                    self.flow.max_output_tokens = tokens  # the output never exceeds the context
                shown = self.shown_max_output_tokens()
                field.value = str(shown)
                slider.value = max(low, min(high, shown))
                for control in (field, slider):
                    try:
                        control.update()
                    except Exception:
                        pass

            self.context_control = ContextControl(ondevice.current_context(), on_context, key="welcome-ctx",
                                                  label="Context (tokens)", ram_level=ondevice.context_ram_level)
            context_rows = [self.context_control.control,
                            ft.Text("On-device model: the context holds the prompt and the answer, so the output limit "
                                    "can't exceed it (half of it by default); requests go one at a time.",
                                    theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)]

        def from_slider(e: Any) -> None:
            value = self._clamp_output(int(round(float(e.control.value) / 1024.0)) * 1024 or low)
            self.flow.max_output_tokens = value
            field.value = str(value)
            try:
                field.update()
            except Exception:
                pass

        def from_field(e: Any) -> None:
            text = str(e.control.value or "").strip()
            if text.isdigit() and int(text) > 0:
                value = self._clamp_output(int(text))
                self.flow.max_output_tokens = value
                if value != int(text):  # more than the context: shown clamped
                    field.value = str(value)
                    try:
                        field.update()
                    except Exception:
                        pass
                slider.value = max(low, min(high, value))
                try:
                    slider.update()
                except Exception:
                    pass

        slider.on_change = from_slider
        field.on_change = from_field
        chunk = ft.TextField(label="Chunk size (tokens)", hint_text="Blank = auto", dense=True, width=170,
                             value=self.flow.chunk_size or self.default_chunk_size or "",
                             keyboard_type=number_keyboard(), key="welcome-chunk-size",
                             on_change=lambda e: setattr(self.flow, "chunk_size",
                                                         str(e.control.value or "").strip()))
        return ft.Column([
            ft.Text("Request size", theme_style=ft.TextThemeStyle.TITLE_SMALL),
            *context_rows,
            ft.Row([slider, field], spacing=8),
            chunk,
            ft.Text(("Lower limits suit free tiers" if platform_caps.is_desktop() else "Lower limits suit phones and free tiers")
                    + "; leave the chunk size blank to let Glossarion choose.",
                    theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
            self._request_pacing(),
            self._batch_size(),
            ft.Text(RATE_LIMIT_WARNING, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ERROR,
                    key="welcome-rate-limit-warning"),
        ], spacing=6, tight=True)

    def _saved(self, key: str, default: Any) -> Any:
        if self.config_get is None:
            return default
        try:
            value = self.config_get(key, None)
        except Exception:
            return default
        return default if value in (None, "") else value

    def default_batch_size(self) -> int:
        """The batch size shown when the user has not set one: the saved one, else the current model's
        default (1 for authds/, authchatgpt/ and on-device local/, else 5; ``setting_writes.default_batch_size``)."""
        from glossarion_mobile.state.setting_writes import default_batch_size
        from glossarion_mobile.ui.chat.send_state import DEFAULT_MODEL

        saved = self._saved("batch_size", None)
        try:
            if saved is not None and int(saved) > 0:
                return int(saved)
        except (TypeError, ValueError):
            pass
        model = str(self.current_model() if self.current_model is not None else "") or DEFAULT_MODEL
        return default_batch_size(model)

    def shown_temperature(self) -> float:
        """The temperature Request size shows: the one set here, else 0.4 for an on-device model, else the
        saved one, else the desktop default 0.3."""
        if self.flow.temperature is not None:
            return float(self.flow.temperature)
        model = str(self.current_model() if self.current_model is not None else "") or ""
        from glossarion_mobile.state.setting_writes import uses_on_device_defaults
        if uses_on_device_defaults(model):
            return ONDEVICE_TEMPERATURE
        try:
            return float(self._saved("translation_temperature", DEFAULT_TEMPERATURE))
        except (TypeError, ValueError):
            return DEFAULT_TEMPERATURE

    def _request_pacing(self) -> ft.Control:
        """The API call delay, the temperature and Disable temperature (one row, above the batch size)."""
        from settings_rules import delay_range_text, format_delay_range, parse_delay_range

        saved = {key: value for key in ("delay", "delay_max")
                 if (value := self._saved(key, None)) is not None}
        delay = self.flow.delay if self.flow.delay is not None else delay_range_text(saved)
        temperature = self.shown_temperature()
        disabled = (self.flow.disable_temperature if self.flow.disable_temperature is not None
                    else bool(self._saved("disable_temperature", False)))
        delay_field = ft.TextField(label="API call delay (s, or 5-7)", value=delay, dense=True, width=150,
                                   keyboard_type=number_keyboard(), key="welcome-delay")
        temperature_field = ft.TextField(label="Temperature", value=f"{temperature:g}", dense=True, width=120,
                                         keyboard_type=number_keyboard(), disabled=disabled,
                                         key="welcome-temperature")
        disable = ft.Checkbox(label="Disable temperature", value=disabled, key="welcome-disable-temperature")

        def on_delay(e: Any) -> None:  # "5" or a range "5-7"
            parsed = parse_delay_range(str(e.control.value or ""))
            if parsed is not None:
                self.flow.delay = format_delay_range(*parsed)

        def on_temperature(e: Any) -> None:
            try:
                value = float(str(e.control.value or "").strip())
            except ValueError:
                return
            if 0 <= value <= 2:
                self.flow.temperature = value

        def on_disable(e: Any) -> None:
            self.flow.disable_temperature = bool(e.control.value)
            temperature_field.disabled = self.flow.disable_temperature
            try:
                temperature_field.update()
            except Exception:
                pass

        delay_field.on_change = on_delay
        temperature_field.on_change = on_temperature
        disable.on_change = on_disable
        return ft.Row([delay_field, temperature_field, disable], spacing=8, wrap=True,
                      vertical_alignment=ft.CrossAxisAlignment.CENTER, key="welcome-pacing")

    def _batch_size(self) -> ft.Control:
        """Batch size: a 1-50 slider and a field that takes any larger value."""
        low, high = BATCH_SLIDER
        current = int(self.flow.batch_size or self.default_batch_size())
        field = ft.TextField(label="Batch size", value=str(current), dense=True, width=120,
                             keyboard_type=number_keyboard(), key="welcome-batch-size")
        slider = ft.Slider(min=low, max=high, divisions=high - low, value=max(low, min(high, current)), expand=True,
                           label="{value}", key="welcome-batch-size-slider")

        def from_slider(e: Any) -> None:
            value = max(low, int(round(float(e.control.value))))
            self.flow.batch_size = value
            field.value = str(value)
            try:
                field.update()
            except Exception:
                pass

        def from_field(e: Any) -> None:
            text = str(e.control.value or "").strip()
            if text.isdigit() and int(text) > 0:
                self.flow.batch_size = int(text)  # may go beyond the slider's 50
                slider.value = max(low, min(high, int(text)))
                try:
                    slider.update()
                except Exception:
                    pass

        slider.on_change = from_slider
        field.on_change = from_field
        return ft.Row([slider, field], spacing=8, key="welcome-batch")

    def shown_extraction_method(self) -> str:
        """The "Text extraction" choice shown: the one picked here, else the saved method (a legacy
        ``extraction_mode`` 'enhanced' counts, as at run time: ``owner_state.initialize_extraction_variables``),
        else BeautifulSoup."""
        if self.flow.text_extraction_method:
            return self.flow.text_extraction_method
        if self._saved("extraction_mode", None) == "enhanced":
            return "enhanced"
        saved = self._saved("text_extraction_method", DEFAULT_EXTRACTION_METHOD)
        return saved if saved in {choice[0] for choice in EXTRACTION_CHOICES} else DEFAULT_EXTRACTION_METHOD

    def _extraction_choice(self) -> ft.Control:
        """"Text extraction": BeautifulSoup (recommended) or html2text, a line on each. Next to the target
        language because both decide what the translation looks like (Request size is about the budget)."""
        def on_change(e: Any) -> None:
            self.flow.select_extraction(str(e.control.value or ""))

        radios = []
        for value, label, explanation in EXTRACTION_CHOICES:
            radios.append(ft.Radio(value=value, label=label, key=f"welcome-extraction-{value}"))
            radios.append(ft.Container(content=ft.Text(explanation, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                                       color=ft.Colors.ON_SURFACE_VARIANT),
                                       padding=ft.Padding.only(left=40)))
        return ft.Column([
            ft.Text("Text extraction", theme_style=ft.TextThemeStyle.TITLE_SMALL),
            ft.RadioGroup(value=self.shown_extraction_method(), on_change=on_change, key="welcome-extraction",
                          content=ft.Column(radios, spacing=0, tight=True)),
        ], spacing=4, tight=True)

    def _mode_card(self, card: tuple) -> ft.Control:
        value, emoji, title, subtitle, features, rec = card
        selected = value == self.flow.glossary_mode
        lines: list[ft.Control] = [
            ft.Text(f"{emoji} {title}", weight=ft.FontWeight.W_600),
            ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.PRIMARY),
            *[ft.Text(f, theme_style=ft.TextThemeStyle.BODY_SMALL) for f in features],
        ]
        if rec:
            lines.append(ft.Text(rec, theme_style=ft.TextThemeStyle.LABEL_SMALL))
        control = ft.Container(
            content=ft.Column(lines, spacing=2, tight=True),
            padding=10,
            border_radius=12,
            on_click=lambda e, v=value: self.select_mode(v),
            key=f"glossary-mode-{value}",
            col={"xs": 12, "sm": 6},
        )
        self._style_mode_card(control, selected)
        self.mode_cards[value] = control
        return control

    @staticmethod
    def _style_mode_card(control: ft.Container, selected: bool) -> None:
        control.bgcolor = ft.Colors.SECONDARY_CONTAINER if selected else ft.Colors.SURFACE_CONTAINER_HIGHEST
        control.border = ft.Border.all(2, ft.Colors.PRIMARY) if selected else None

    def _page_language_glossary(self) -> ft.Control:
        self.mode_cards = {}
        self.flow.default_mode_for_model(str(self.current_model() if self.current_model is not None else "") or "")
        # editable: pick a listed language or type any other one (owner 2026-10-19); typing filters the list
        options = list(dict.fromkeys([*self.languages, self.flow.target_language] if self.flow.target_language
                                     else self.languages))
        language = ft.Dropdown(
            label="Target language",
            value=self.flow.target_language,
            options=[ft.DropdownOption(key=lang, text=lang) for lang in options],
            editable=True,
            enable_filter=True,
            expand=True,
            key="welcome-language",
            on_select=lambda e: self.set_target_language(e.control.value),
            on_text_change=lambda e: self.set_target_language(e.control.text),
        )
        return self._scroll_page(
            [
                ft.Text(STEP_TITLES["language_glossary"], theme_style=ft.TextThemeStyle.HEADLINE_SMALL),
                ft.Text("Select how glossary extraction runs when you translate", theme_style=ft.TextThemeStyle.BODY_SMALL),
                language,
                self._extraction_choice(),
                self._run_budget(),
                ft.ResponsiveRow([self._mode_card(card) for card in GLOSSARY_MODE_CARDS], spacing=8, run_spacing=8),
                ft.Text(NOTE, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
            ],
            spacing=10,
        )

    def set_target_language(self, value: Any) -> str:
        """The Target language (picked or typed): blank keeps the previous one."""
        text = str(value or "").strip()
        if text:
            self.flow.target_language = text
        return self.flow.target_language

    def _page_permissions(self) -> ft.Control:
        rows: list[ft.Control] = [
            ft.Text(STEP_TITLES["permissions"], theme_style=ft.TextThemeStyle.HEADLINE_SMALL),
            ft.Text("Notifications show translation progress and let you stop a job from the notification.",
                    theme_style=ft.TextThemeStyle.BODY_MEDIUM),
            self._permission_control("notifications", "Notifications allowed", "Allow notifications",
                                     self.on_request_notifications),
        ]
        if self.is_android:
            rows += [
                ft.Text("Long translations keep running with the screen off when battery optimisation is disabled for "
                        "Glossarion.", theme_style=ft.TextThemeStyle.BODY_MEDIUM),
                self._permission_control("battery", "Battery optimisation is off for Glossarion",
                                         "Disable battery optimisation", self.on_request_battery),
            ]
        if not platform_caps.is_desktop():  # a desktop keeps running in the background: no iOS note there
            rows.append(
                ft.Text(
                    "iPhone and iPad: iOS pauses translations about 30 seconds after you leave the app (iOS 26 can "
                    "continue in the background). A paused job resumes from its saved progress.",
                    theme_style=ft.TextThemeStyle.BODY_SMALL,
                    color=ft.Colors.ON_SURFACE_VARIANT,
                )
            )
        if not self._permissions_asked and (self.on_request_notifications or self.on_request_battery):
            self._permissions_asked = True
            self._permission_check = call_handler(self._ask_missing_permissions)
        elif self.on_permission_status is not None and self._permission_check is None:
            self._permission_check = call_handler(self.refresh_permissions)
        return self._scroll_page(rows, spacing=10)

    async def _ask_missing_permissions(self) -> None:
        """The Permissions page's first visit asks the dialogs itself, notifications then (Android) the battery
        exemption, skipping what is already granted (v9.15.7 hotfix 6, owner: they "should also appear on
        their own existing page in the welcome screen"); its buttons stay for a later try."""
        await asyncio.sleep(PERMISSIONS_ASK_DELAY)
        await self.refresh_permissions()
        for key, handler in (("notifications", self.on_request_notifications),
                             ("battery", self.on_request_battery if self.is_android else None)):
            if handler is None or self.permission_state.get(key) or self.flow.step_id != "permissions":
                continue  # nothing to ask, already granted, or the user moved on
            await self._ask_permission(handler, key)

    def _permission_control(self, key: str, granted_label: str, button_label: str,
                            handler: Optional[Callable[[], Any]]) -> ft.Control:
        if self.permission_state.get(key):
            return ft.Row([ft.Icon(ft.Icons.CHECK_CIRCLE, color=ft.Colors.PRIMARY), ft.Text(granted_label)],
                          key=f"welcome-granted-{key}")
        button = ft.FilledTonalButton(content=button_label, key=f"welcome-ask-{key}",
                                      on_click=lambda e: call_handler(self._ask_permission, handler, key))
        error = self.permission_state.get(f"{key}_error")
        if not error:
            return button
        # the request could not be made (Windows: the notification service did not answer) or it left the permission
        # off: say so, never silence; the system settings are one tap away where the app can open them
        lines: list[ft.Control] = [button, ft.Text(str(error), theme_style=ft.TextThemeStyle.BODY_SMALL,
                                                   color=ft.Colors.ERROR, key=f"welcome-error-{key}")]
        opener = self.on_open_settings.get(key)
        if opener is not None:
            lines.append(ft.TextButton(content="Open system settings", key=f"welcome-settings-{key}",
                                       on_click=lambda e: call_handler(opener)))
        return ft.Column(lines, spacing=4, tight=True)

    async def _ask_permission(self, handler: Optional[Callable[[], Any]], key: Optional[str] = None) -> None:
        if handler is not None:
            try:
                result = handler()
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                log.exception("permission request failed")
        if key in PERMISSION_STILL_OFF and handler is not None:
            self._permissions_requested.add(key)
        await self.refresh_permissions()

    def _with_still_off_notes(self, state: dict) -> dict:
        """A permission asked for here that is still off, with no reason from the system, gets the "still off"
        note (Flet Mini: the button looked dead because nothing on the page changed)."""
        if not state:
            return state
        out = dict(state)
        for key in self._permissions_requested:
            if not out.get(key) and not out.get(f"{key}_error"):
                out[f"{key}_error"] = PERMISSION_STILL_OFF[key]
        return out

    async def refresh_permissions(self) -> None:
        """Read the real grants; re-render step 4 only when they changed."""
        try:
            state = dict(await self.on_permission_status() or {}) if self.on_permission_status else {}
            state = self._with_still_off_notes(state)
        except Exception:
            log.exception("permission status failed")
            state = {}
        finally:
            self._permission_check = None
        if state and state != self.permission_state:
            self.permission_state = state
            self._permission_check = False  # checked: no re-check on this render
            self.render()
            self._permission_check = None

    def _page_done(self) -> ft.Control:
        chips = [
            ft.Chip(label=ft.Text(label), on_click=lambda e, t=tid: self._try(t), key=f"try-{tid}")
            for tid, label in (("paste", "Paste text to translate"), ("import", "Import a book"), ("library", "Open Library"))
        ]
        return ft.Container(
            content=ft.Column(
                [
                    ft.Image(src=HALGAKOS_ASSET, width=72, height=72),
                    ft.Text(STEP_TITLES["done"], theme_style=ft.TextThemeStyle.HEADLINE_SMALL),
                    ft.Row(chips, wrap=True, spacing=8, alignment=ft.MainAxisAlignment.CENTER),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                alignment=ft.MainAxisAlignment.CENTER,
                spacing=12,
                tight=True,
            ),
            alignment=ft.Alignment.CENTER,  # the whole width and height of the page area (was left-aligned)
            expand=True,
        )

    def _page(self) -> ft.Control:
        return {
            "sign_in": self._page_sign_in,
            "language_glossary": self._page_language_glossary,
            "permissions": self._page_permissions,
            "done": self._page_done,
        }[self.flow.step_id]()

    def render(self) -> None:
        self.page_area.content = self._page()
        self.dots.controls = [
            ft.Container(width=8, height=8, border_radius=4,
                         bgcolor=ft.Colors.PRIMARY if i == self.flow.step else ft.Colors.OUTLINE_VARIANT)
            for i in range(len(STEPS))
        ]
        self.back_button.visible = self.flow.step > 0
        self.next_button.content = "Get started" if self.flow.is_last else "Next"
        self.skip_button.visible = not self.flow.is_last
        try:
            self.body.update()
        except Exception:
            pass

    def build_body(self) -> ft.Control:
        self.render()
        return ft.Container(
            padding=16,
            content=ft.Column(
                [self.page_area, self.dots, ft.Row([self.skip_button, ft.Container(expand=True), self.back_button,
                                                     self.next_button])],
                expand=True,
            ),
        )

    # ---- actions ----------------------------------------------------------------------------

    def go(self, step_id: str) -> None:
        self.flow.go(step_id)
        self.render()

    def next(self) -> None:
        if self.flow.is_last:
            self.finish()
            return
        self.flow.next()
        self.render()

    def back(self) -> None:
        self.flow.back()
        self.render()

    def handle_back(self) -> bool:
        """The app bar's arrow and Android back go to the previous Welcome page like the Back button; only on the
        first page do they leave Welcome."""
        if self.flow.step > 0:
            self.back()
            return True
        return False

    def select_mode(self, mode: str) -> None:
        """Highlight the chosen card in place: rebuilding the page (``render``) scrolled it back to the top
        on every tap (owner 2026-10-18)."""
        self.flow.select_mode(mode)
        if self.flow.step_id != "language_glossary" or not self.mode_cards:
            self.render()
            return
        for value, card in self.mode_cards.items():
            self._style_mode_card(card, value == self.flow.glossary_mode)
            try:
                card.update()
            except Exception:  # not on a page (tests)
                pass

    def finish(self) -> dict:
        self.apply_welcome_context()
        self.flow.default_mode_for_model(str(self.current_model() if self.current_model is not None else "") or "")
        # Save what Request size showed even when it was left untouched (owner 2026-10-18: an on-device
        # model shows batch size 1 and half the context, yet Run options kept 5 and 128,000).
        if self.flow.batch_size is None:
            self.flow.batch_size = self.default_batch_size()
        if self.flow.max_output_tokens is None or self.local_context() is not None:
            self.flow.max_output_tokens = self.shown_max_output_tokens()  # on-device: clamped to the context
        if self.flow.temperature is None:
            self.flow.temperature = self.shown_temperature()
        if self.flow.text_extraction_method is None:  # every model: the choice is what sets the method
            self.flow.text_extraction_method = self.shown_extraction_method()
        updates = self.flow.finish_updates()
        if self.on_finish is not None:
            self.on_finish(updates)
        return updates

    def skip(self) -> dict:
        updates = self.flow.skip_updates()
        if self.on_skip is not None:
            self.on_skip(updates)
        return updates

    def _signed_in(self, status: dict) -> None:
        self.flow.mark_signed_in()
        self.render()

    def open_sign_in(self, provider: str) -> Any:
        """Step 2: the LoginSheet for Claude / Gemini / Grok (slot #0)."""
        if self.oauth is None:
            return None
        from glossarion_mobile.ui.screens.accounts import LoginSheet

        sheet = LoginSheet(self.oauth, provider=provider, account_id=0, copy_text=self.copy_text,
                           on_done=lambda status, p=provider: self._provider_signed_in(p, status),
                           on_closed=lambda p=provider: self._sign_in_ended(p))
        self.login_sheet = sheet
        page = self.page
        if page is None and self.body is not None:
            try:
                page = self.body.page  # raises while the body is not on a page
            except Exception:
                page = None
        if page is not None:
            self._sign_in_started(provider)
            sheet.show(page)
        return sheet

    def refresh_availability(self) -> bool:
        """The app installed the in-app browser after this page was drawn (the Welcome opens before every
        feature is up, v9.15.7 hotfix 5): draw the DeepSeek button now. True when it re-rendered."""
        from glossarion_mobile.services import google_signin, webview_bridge

        if self.flow.step_id != "sign_in":
            return False
        deepseek_late = not getattr(self, "_authds_drawn_available", True) and webview_bridge.deepseek_availability()[0]
        gemini_late = not getattr(self, "_google_drawn_available", True) and google_signin.current() is not None
        if not (deepseek_late or gemini_late):
            return False
        self.render()
        return True

    def open_gemini_sign_in(self) -> Any:
        """Gemini (the subscription, authgem/): Google's own sign-in page, full screen; used at once when a
        sign-in is already saved."""
        call_handler(self._gemini_sign_in)
        return None

    async def _gemini_sign_in(self) -> None:
        from glossarion_mobile.services import google_signin

        service = google_signin.current()
        if service is None or "google" in self.signing_in:
            return
        self._sign_in_started("google")
        if service.has_session():
            self._provider_signed_in("google", {})
            return
        try:
            signed = await service.sign_in()
        except Exception as exc:
            log.info("Gemini sign-in failed: %s", exc)
            signed = False
        if signed:
            self._provider_signed_in("google", {})
        else:
            self._sign_in_ended("google")

    def _sign_in_started(self, provider: str) -> None:
        self.signing_in.add(provider)
        self.render()

    def _sign_in_ended(self, provider: str) -> None:
        """The sign-in sheet went away without a sign-in: the button is tappable again."""
        if provider in self.signing_in:
            self.signing_in.discard(provider)
            self.render()

    def open_deepseek_sign_in(self) -> Any:
        """DeepSeek: the same in-app browser sheet as Accounts; it closes by itself once signed in."""
        from glossarion_mobile.ui.screens.accounts import show_deepseek_sign_in

        page = self.page
        if page is None and self.body is not None:
            try:
                page = self.body.page
            except Exception:
                page = None
        if page is None:
            return None
        call_handler(self._deepseek_sign_in, page)
        return None

    async def _deepseek_sign_in(self, page: Any) -> None:
        """Already signed in to DeepSeek (Accounts, an earlier visit): use it at once; else the sign-in sheet,
        which reports the sign-in when it closes by itself, or when it is closed after signing in. The slow
        check (a hidden DeepSeek page) runs only when a sign-in was seen before; the button spins meanwhile."""
        from glossarion_mobile.ui.screens.accounts import (deepseek_session_marked, deepseek_session_present,
                                                           show_deepseek_sign_in)

        if "authds" in self.signing_in:
            return
        self._sign_in_started("authds")
        if deepseek_session_marked() and await deepseek_session_present():
            self._provider_signed_in("authds", {})
            return
        show_deepseek_sign_in(page, on_signed_in=lambda: self._provider_signed_in("authds", {}),
                              on_closed=lambda: self._sign_in_ended("authds"))

    def _provider_signed_in(self, provider: str, status: dict) -> None:
        self.signing_in.discard(provider)
        self.provider_status[provider] = dict(status or {})
        self.flow.signed_in = True
        self.flow.skipped_sign_in = False
        self.model_notes[provider] = "Checking the models you can use…"
        self.render()
        call_handler(self.check_model, provider)

    async def check_model(self, provider: str) -> Optional[str]:
        """After a sign-in (U11 item 1): poll the provider's models, keep the current model when it is that
        provider's and still listed (the default GPT-6 Luna for ChatGPT), else switch to the provider's most
        cost-efficient model; nothing found -> the ModelSheet on its models. The model in use, or None."""
        from glossarion_mobile.services import model_catalog as mc

        name = mc.LOGIN_TITLES.get(provider, provider)
        models: tuple = ()
        if self.catalog is not None:
            try:
                await self.catalog.refresh(provider, explicit=True)
            except Exception:
                pass  # the cached catalog still decides
            models = tuple(getattr(getattr(self.catalog, "snapshot", None), "models", ()) or ())
        from glossarion_mobile.ui.chat.send_state import DEFAULT_MODEL

        current = str(self.current_model() if self.current_model is not None else "") or DEFAULT_MODEL
        listed = {str(m).casefold() for m in models}
        if mc.login_route(current)[0] == provider and current.casefold() in listed:
            note = f"✓ Using {current}"
            chosen: Optional[str] = current
        else:
            chosen = mc.recommended_model(provider, models)
            if chosen and self.on_set_model is not None:
                call_handler(self.on_set_model, chosen)
                gone = (provider == "authgpt" and current.casefold() == mc.DEFAULT_AUTH_MODEL
                        and current.casefold() not in listed)
                note = (f"{current} is no longer offered · using {chosen}" if gone
                        else f"✓ Using {chosen} ({name}'s most cost-efficient model)")
            else:
                chosen = None
                count = sum(1 for m in models if mc.login_route(str(m))[0] == provider)
                note = (f"{count} {name} models available: choose one" if count  # no cost rule for it (NanoGPT)
                        else f"Couldn't list {name}'s models: choose one")
        self.model_notes[provider] = note
        self.render()
        if chosen is None:
            self.use_provider(provider)
        return chosen

    def _go(self, route_name: str) -> None:
        if self.navigate is not None:
            self.navigate(route_name)

    def _choose_model(self) -> None:
        self.changing_provider = None  # "Choose another model": the pick's own provider row
        self._call(self.on_choose_model)

    def use_provider(self, provider: str) -> None:
        """After a step-2 sign-in: the ModelSheet searching that provider's models (the default
        model stays ``authgpt/gpt-6-luna``, which needs ChatGPT, until another one is chosen).
        The pick sets the global model and comes back through :meth:`model_chosen`."""
        if self.on_use_provider is not None:
            call_handler(self.on_use_provider, PROVIDER_MODEL_QUERY.get(provider, provider))
        else:
            self._choose_model()
        self.changing_provider = provider

    def model_chosen(self, model: str) -> None:
        """A model picked in the ModelSheet (the global model now): the row that opened it says so; the
        other rows' "Using …" lines no longer hold (one model is in use)."""
        from glossarion_mobile.services import model_catalog as mc

        model = str(model or "")
        provider = self.changing_provider or mc.login_route(model)[0] or model.split("/", 1)[0]
        self.changing_provider = None
        for other in [p for p, note in self.model_notes.items() if p != provider and str(note).startswith("✓")]:
            self.model_notes.pop(other, None)
        self.model_notes[provider] = f"✓ Using {model}"
        if provider in dict(KEYLESS):
            self.keyless_chosen.add(provider)  # its row keeps "Change model"
        self.render()

    def _model_field(self) -> ft.Control:
        """The model the API key is for, above the key (owner 2026-10-21: like the desktop's model dropdown):
        the ModelPicker field (the ModelSheet in field mode, any model or a typed one); a pick sets the
        global model like "Choose another model" did."""
        from glossarion_mobile.ui.sheets.model_sheet import ModelPicker, sheet_env

        current = str(self.current_model() if self.current_model is not None else "") or ""
        self.model_picker = ModelPicker(value=current, label="Model", env=sheet_env(), on_change=self._pick_model,
                                        key="welcome-model")
        return self.model_picker

    def _pick_model(self, model: str) -> None:
        model = str(model or "").strip()
        if not model:
            return
        self.changing_provider = None
        if self.on_set_model is not None:
            call_handler(self.on_set_model, model)
        self.model_chosen(model)

    def _save_key(self) -> None:
        value = (self.api_key_field.value or "").strip()
        if value and self.on_api_key is not None:
            self.on_api_key(value)
            self.flow.api_key_set = True

    def _try(self, try_id: str) -> None:
        self.finish()
        if self.on_try is not None:
            self.on_try(try_id)

    @staticmethod
    def _call(handler: Optional[Callable[[], Any]]) -> None:
        call_handler(handler)  # sync or async (permission requests are coroutines)
