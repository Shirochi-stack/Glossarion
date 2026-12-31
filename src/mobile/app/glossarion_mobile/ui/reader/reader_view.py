"""ReaderScreen (UI_SPEC §3.11, §5.8 ``ReaderView``): the full-screen Reader for ``/reader/<bid>``.

Layers (a ``Stack``): the page (``flet_webview.WebView`` loading the document
from ``ReaderServer``, or the native ``FallbackPage``) in a ``SafeArea`` (the app
runs edge to edge on Android 15+: the page never lies under the status or
navigation bar, so its viewport is the area the reader sees), the chrome bars
(edge to edge, each with its own ``SafeArea``), the floating selection menu and
a loading / error overlay. The chapters drawer
is the View's ``end_drawer`` on phones; on a tablet (>= 900 dp, UI_SPEC §3.11) ☰ toggles the same
drawer content as a persistent 320 dp side panel to the right of the page instead.

Flow: resolve the route id (``LibraryService.book_for_bid`` or a file opened
from Open-with) → ``session.plan_open`` → ``ReaderSession.load`` on the io
pool → render the chapter (``document.DocumentBuilder`` → ``server.publish`` →
the first page is the new ``WebView``'s ``url``; every later page navigates that
WebView with ``load_request``, see :func:`navigate_webview`). The page reports
``ready`` / ``page`` / ``edge`` / ``tap`` /
``sel`` / ``pinch`` / ``scroll`` / ``link`` events (``bridge``); Python answers
with ``run_javascript`` commands. Settings changes restyle live
(``GLRDR.applyStyle``); layout, flavour and family switches re-render with the
proportional page hint. In-progress books poll ``reader_overlay`` every 3 s
while the Reader is on screen. Reading positions are saved to Prefs
``reader_positions`` (1 s debounce, and when the Reader closes); bookmarks to
``reader_bookmarks``, highlights to ``reader_highlights`` (``annotations``).

The chapters drawer has Lithium-style tabs, Contents · Bookmarks · Highlights (``open_bookmarks`` opens it on
Bookmarks). The selection menu has the highlight colours behind its dots menu: in the page view a dot marks the
selection (``GLRDR.hlSelect``) and the page reports the anchor (``hl``), which is stored; a tap on a mark
(``hltap``) opens its colour / note / delete sheet. The lightweight reader marks a long-pressed paragraph and
draws the highlights as span backgrounds. A highlight in the list opens its chapter and pages to it.

Settings › Translate this chapter runs a ``single_chapter`` job (``force_stream_all``) and opens
the native ``LivePanel`` fed from the job's log buffer (Settings › Live view while it runs).

The top bar follows the Lithium reader (back, search, mode menu, TT with a cog, chapters, ⋮). TT opens the
compact settings card under it (``AaSheet``: flow, brightness, theme circles, text size); its ⋯ opens the Themes
page and "All settings" the Settings page. ⋮ is a small menu at the top right: Add / Remove bookmark and Settings.
Settings, Themes and Search are full-screen pages on the Reader's own Stack (``push_page``; Back closes the top
one). The bars hide after "Hide bars after" (4 s by default) with nothing touched; any touch starts the wait
again, and they never hide while a menu, the card, a page, the drawer, a selection, a slider drag or a sheet is
up (``_bars_held``). A centre tap shows or hides them; pages turn by swiping (a side tap only turns a page with
"Tap edges to turn pages" on).

The page sits between the bars at all times (``page_slot`` keeps a top and bottom inset of the bar heights,
filled with the page colour): the bars never cover the page's heading or last lines, and showing or hiding
them never resizes the page, so the reading position cannot move. (Re-fitting the page on every toggle was
tried against the page's own resize handler: it maps the page number proportionally, which on a 4-5 page
chapter lands a page off after two toggles.) The bars, the settings card and the system status bar icons take
the colours of the page in use (``_page_colours``: the forced preset, else the book's own style, else the
reader theme); the app's normal status bar style comes back when the Reader closes.

Settings › Open Book Details (hotfix 3 issue 6) opens the book's Book page (the desktop Book
Details) over the Reader, so Back returns to the same page: the Library row the Reader was opened on, the row
a file opened by path belongs to, else the EPUB / TXT / workspace's own page (``ReaderFeature.book_details``,
looked up once the first chapter is up).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Optional

import flet as ft

from glossarion_mobile.services.library import CoreMissing
from glossarion_mobile.ui import motion
from glossarion_mobile.ui.components.action_sheet import ActionItem
from glossarion_mobile.ui.components.dialogs import ConfirmDialog, close_dialog
from glossarion_mobile.ui.foreground import poll_sleep
from glossarion_mobile.ui.reader import bridge
from glossarion_mobile.ui.reader import model as rm
from glossarion_mobile.ui.reader.aa_sheet import PANEL_WIDTH, SCOPE_ALL, SCOPE_BOOK, AaSheet
from glossarion_mobile.ui.reader.annotations import (DEFAULT_COLOUR, MAX_HIGHLIGHT_CHARS, bookmark_at,
                                                      highlight_snippet, new_highlight_id, valid_colour)
from glossarion_mobile.ui.reader.chrome import BOTTOM_BAR_HEIGHT, TOP_BAR_HEIGHT, ReaderChrome, SelectionChipRow
from glossarion_mobile.ui.reader.document import EMPTY_CHAPTER_TEXT, DocumentBuilder, blocks_empty, build_native_blocks
from glossarion_mobile.ui.reader.fallback_view import PAGE_EDGE, TEXT_COLUMN_MAX, FallbackPage
from glossarion_mobile.ui.reader.live import (
    RETRANSLATE_TITLE,
    LiveFeed,
    finish_outcome,
    retranslate_question,
    return_delay,
)
from glossarion_mobile.ui.reader.live_panel import LivePanel
from glossarion_mobile.ui.reader.pages import ReaderPage
from glossarion_mobile.ui.reader.search_page import ReaderSearchPage
from glossarion_mobile.ui.reader.session import (
    MODE_OVERLAY,
    MODE_PLAIN,
    MODE_WORKSPACE,
    READER_FILE_EXTENSIONS,
    DocEngine,
    OpenPlan,
    ReaderSession,
    chapter_index_for_file,
    plan_for_file,
    plan_open,
    unsupported_file_message,
    workspace_for_chapter_file,
)
from glossarion_mobile.ui.reader.settings_page import ReaderSettingsPage
from glossarion_mobile.ui.reader.sheets import GlossaryEntryStub, HighlightEditSheet
from glossarion_mobile.ui.reader.themes_page import TAB_COLOURS, ThemesPage
from glossarion_mobile.ui.reader.tts_view import TTS_KEYS_ROUTE, ReaderTts
from glossarion_mobile.ui.reader.toc_drawer import TAB_BOOKMARKS, TAB_CONTENTS, ChaptersDrawer, TocRow, toc_rows
from glossarion_mobile.ui.responsive import SizeClass, size_class_for
from glossarion_mobile.ui.router import RouteMatch
from glossarion_mobile.ui.screens.base import Screen

__all__ = ["ReaderDeps", "ReaderScreen", "make_webview", "navigate_webview", "webview_class", "webview_supported"]

log = logging.getLogger("glossarion.reader")

OVERLAY_POLL_SECONDS = 3.0
POSITION_SAVE_DELAY = 1.0
STYLE_SAVE_DELAY = 0.4
WEB_ERROR_GRACE = 4.0  # seconds the page has to report in after a WebView resource error
LIVE_FINAL_DRAIN = 0.3  # seconds for the dispatcher to deliver a finished job's last log lines
TOC_PANEL_WIDTH = 320  # UI_SPEC §3.11: the chapters list as a side panel on tablet
TOC_PANEL_WIDTH_EXTRA_WIDE = 380  # extra-wide desktop windows (>= 1600 dp)
# From this width the chapters list is a side panel the ☰ button shows and hides (below it, a drawer). Lower
# than the shell's 900 dp tablet class so an unfolded foldable (an 800 dp inner screen) is not a phone here:
# the panel leaves the page at least 400 dp.
TOC_PANEL_MIN_WIDTH = 720
SLIDE_SHIFT = 0.24  # a native chapter turn: the new page starts this share of its width to the side
SLIDE_SETTLE = 0.034  # seconds between placing the page off to the side and sliding it in (two frames)
PREFETCH_DELAY = 0.4  # seconds after a page is up before the neighbour chapter is prepared
TEXT_SIZE_HINT = "Text size in Aa: the page follows the Reader's own size, not the system text size"
BOOK_SETTINGS_PREF = "reader_book_settings"
MOBILE_PREFS_KEY = "reader_prefs"
SPECIAL_FILES_KEY = "epub_details_show_special_files"
OPEN_LINK_TITLE = "Open link?"
ALREADY_RUNNING = ("A translation is already running.\n"
                   "Please wait for it to finish (or stop it) first.")
#: ⋯ › the Book page (the Library card ⋯ "📑 Open Book Details", the desktop context menu's label)
DETAILS_TOOLTIP = "Book Details"  # the title of the explanation shown when the book has no Book page
DETAILS_LABEL = "Open Book Details"
NOT_A_LIBRARY_BOOK = "Not a Library book"
IMAGE_UNAVAILABLE = "This image cannot be shown full screen"
HIGHLIGHT_MISSING = "This highlight's text was not found on this page"
PAGE_VIEW_REASON = "The page view needs Android, iOS, macOS or the Windows app"
SHARE_REASON = "No translated file for this chapter"
HIDE_POLL_SECONDS = 0.5  # the bars' auto-hide checks this often whether something holds them up
APP_READER_SECTION = "library.reader"  # Settings › Reader & Library › Reader: rows on the Reader's Settings page
#: Page images the full-screen viewer shows (``screens.files.IMAGE_VIEW_EXTENSIONS``), by content type.
_IMAGE_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp",
                     "image/bmp": ".bmp"}


def tempfile_dir() -> str:
    import tempfile

    return os.path.join(tempfile.gettempdir(), "glossarion-reader")


def image_cache_file(data: bytes, cache_dir: Optional[str] = None) -> Optional[str]:
    """Write a page image to ``<cache>/images/<hash><ext>`` for the full-screen viewer (once per image)
    and return the path; None when the bytes are no image the viewer can show (SVG, AVIF) or the
    file cannot be written. Without the app's cache folder it goes to the system temp folder."""
    import hashlib
    import tempfile

    from glossarion_mobile.services.reader_server import sniff_image_mime

    ext = _IMAGE_EXTENSIONS.get(sniff_image_mime(data) or "")
    if not data or ext is None:
        return None
    folder = os.path.join(cache_dir or os.path.join(tempfile.gettempdir(), "glossarion-reader"), "images")
    path = os.path.join(folder, hashlib.sha1(bytes(data)).hexdigest()[:20] + ext)
    try:
        if not os.path.isfile(path) or os.path.getsize(path) != len(data):
            os.makedirs(folder, exist_ok=True)
            partial = path + ".part"
            with open(partial, "wb") as handle:
                handle.write(bytes(data))
            os.replace(partial, path)
    except OSError as exc:
        log.warning("reader image could not be cached: %s", exc)
        return None
    return path


def webview_class(page: Any) -> Any:
    """The WebView control class ``page``'s client renders, or None (never on web):

    * Android, iOS, macOS: flet-webview's ``WebView``;
    * the Windows desktop build (``flet build windows``): the in-repo ``WindowsWebView``
      (``flet-glossarion-webview-windows``, WebView2) with the API the Reader, the QA report, the SDLXLIFF
      Notepad and the hidden pages use (``url``, ``prevent_links``, ``bgcolor``, the page / console / error
      events, ``load_request`` / ``run_javascript`` / ``get_title``). Under ``flet run`` the stock desktop
      client has no such control (``windows_webview_available`` is False), so the native views stay;
    * Linux (Flet Mini's Linux build too): None. No maintained Flutter plugin embeds WebKitGTK in a Flutter 3.44
      window (flutter_inappwebview's Linux port is a WPE WebKit pre-release, webview_cef downloads CEF), so the
      Reader uses its lightweight view and the QA report / Notepad their native views.
    """
    if page is None or getattr(page, "web", False):
        return None
    platform = str(getattr(getattr(page, "platform", None), "value", getattr(page, "platform", None)) or "").lower()
    if platform in ("android", "ios", "macos"):
        try:
            import flet_webview
        except Exception:
            return None
        return flet_webview.WebView
    if platform == "windows":
        try:
            from flet_glossarion_webview_windows import WindowsWebView, windows_webview_available
        except Exception:
            return None
        return WindowsWebView if windows_webview_available(page) else None
    return None


def webview_supported(page: Any) -> bool:
    """A WebView renders here (:func:`webview_class`: Android, iOS, macOS, the Windows desktop build)."""
    return webview_class(page) is not None


def make_webview(page: Any, **kwargs: Any) -> Any:
    """A WebView control for ``page`` (:func:`webview_class`; flet-webview's where none is known, so a caller
    that already checked :func:`webview_supported` gets the class it checked)."""
    cls = webview_class(page)
    if cls is None:
        import flet_webview as fwv

        cls = fwv.WebView
    return cls(**kwargs)


async def navigate_webview(webview: Any, url: str) -> None:
    """Load ``url`` in a ``flet_webview.WebView`` that is already built (the Reader's pages, the
    hidden WebViewBridge pages).

    flet-webview 1.0.3 reads ``url`` only when the control is built (``initState``; there is no
    ``didUpdateWidget``), so a changed ``url`` property never navigates a WebView on screen: only
    the ``load_request`` method does. The property follows along (sent before the request), so a
    State that Flutter builds again, or a first load still waiting in ``initState``, gets this page.
    Exceptions propagate: the caller rebuilds the control or reports the failure."""
    webview.url = url
    update = getattr(webview, "update", None)
    if callable(update):
        try:
            update()
        except Exception:  # not mounted yet: load_request below raises the real error
            pass
    await webview.load_request(url)


@dataclass
class ReaderDeps:
    """What the Reader needs from the app (``ReaderFeature`` fills it)."""

    page: Any
    dispatcher: Any = None
    prefs: Any = None
    config: Any = None  # MobileConfigStore (get / set_many)
    jobs: Any = None  # JobService
    resolve: Optional[Callable[[str], Optional[dict]]] = None  # bid -> {"book": row} | {"path": file}
    server: Any = None  # ReaderServer (started)
    core: Any = None  # services.library.SharedCore
    notify: Optional[Callable[..., Any]] = None
    navigate_to: Optional[Callable[..., Any]] = None
    go_back: Optional[Callable[[], Any]] = None
    copy_text: Optional[Callable[[str], Any]] = None
    open_url: Optional[Callable[[str], Any]] = None
    haptics: Any = None
    cache_dir: Optional[str] = None
    width_signal: Any = None
    ask_in_chat: Optional[Callable[[str], Any]] = None
    # add_to_glossary(term, book=row): the Glossary Manager's new-entry sheet on the book's glossary (U6)
    add_to_glossary: Optional[Callable[..., Any]] = None
    open_auto_redaction: Optional[Callable[[], Any]] = None  # the Auto Redaction page over the Reader
    # book_details(bid, {"book": row} | {"path": file}) -> (Book page route id, "") | (None, reason), sync or
    # async (ReaderFeature.book_details); open_book_details(page id) shows that Book page over the Reader
    book_details: Optional[Callable[..., Any]] = None
    open_book_details: Optional[Callable[[str], Any]] = None
    webview_ok: Optional[Callable[[], bool]] = None
    wakelock: Any = None  # the Reader's holder of the shared wakelock (services.wakelock)
    # the shell's overlay stack: a page image opens in the full-screen MediaViewer (a pushed ft.View);
    # pop_overlay() closes the top overlay (the app's back)
    push_overlay: Optional[Callable[[Any], Any]] = None
    pop_overlay: Optional[Callable[[], Any]] = None
    files: Any = None  # FileBridge: the image viewer's Save to… / Share
    extras: dict = field(default_factory=dict)


@dataclass
class LiveRun:
    job_id: str
    chapter_file: str
    row: int
    epub_path: str
    panel: LivePanel
    feed: LiveFeed
    active: bool = True
    unsub_log: Optional[Callable[[], None]] = None
    unsub_transition: Optional[Callable[[], None]] = None
    flush_log: Optional[Callable[[], None]] = None  # whole-message listener: feed what is queued now


class _LiveMessages:
    """The live panel's whole-message feed (``JobService.add_log_listener``, desktop parity).

    The job thread queues each message (blank ones included, so plain-text paragraph breaks
    survive) and posts one flush to the UI loop at a time; the flush feeds the queued
    messages to the panel's ``LiveLineClassifier`` in order."""

    def __init__(self, panel: Any, dispatcher: Any) -> None:
        self.panel = panel
        self.dispatcher = dispatcher
        self.pending: list = []
        self.posted = False
        self.lock = threading.Lock()

    def on_message(self, message: str) -> None:
        with self.lock:
            self.pending.append(message)
            if self.posted:
                return
            self.posted = True
        dispatcher = self.dispatcher
        if dispatcher is not None and getattr(dispatcher, "bound", False) and dispatcher.post(self.flush):
            return
        self.flush()  # host tests without a bound dispatcher

    def flush(self) -> None:
        with self.lock:
            self.posted = False
            batch, self.pending = self.pending, []
        if batch:
            self.panel.add_lines(batch)


class ReaderScreen(Screen):
    title = "Reader"

    def __init__(self, match: RouteMatch, deps: ReaderDeps, *, args: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(match)
        self.deps = deps
        self.page = deps.page
        self.args = dict(args or {})
        self.bid = match.params.get("bid", "") if match is not None else ""
        self.route_chapter = _int_or_none(match.get("ch")) if match is not None else None
        self.route_mode = match.get("mode") if match is not None else None
        self.engine = DocEngine(deps.core, config=self._config_snapshot())
        self.session: Optional[ReaderSession] = None
        self.builder: Optional[DocumentBuilder] = None
        self.builtin_themes = self.engine.themes()  # reader_doc.READER_THEMES
        # the colour themes ``epub_reader_theme`` indexes: the built-in ones, then the reader's own (Themes page)
        self.themes = rm.theme_list(self.builtin_themes, self._config_get(rm.CUSTOM_THEMES_KEY, []))
        self.settings = self._resolve_settings()
        self.scope: Optional[str] = None  # This book / All books once picked on the card or the Settings page
        self.index = 0
        self.page_no = 0
        self.page_count = 0
        self.fraction = 0.0
        self.last_page = False
        self.layout = rm.LAYOUT_SINGLE
        self.renderer = "native"
        self.state = "loading"
        self.doc_serial = 0
        self.current_doc = ""
        self.render_generation = 0
        self.deduper = bridge.EventDeduper()
        self.console_ok = False
        self.http_off_doc = ""  # the page whose fetch fallback was switched off
        self.view: Optional[ft.View] = None
        self.edge_to_edge = False  # the Reader built its own View (``build_view``): no SafeArea around the body
        self._preset_colours_for: tuple = ("", None)  # (preset name, its page colours) of ``_preset_colours``
        self._painted_bg: Any = None  # the theme background last given to the body / View (``_paint_background``)
        self._book_colours: Optional[tuple] = None  # (page, text) of the book's own style on the page on screen
        self._overlay: Any = None  # (page themes before, themes set, dark) while the Reader styles the status bar
        self._palette: Any = None  # the nested theme in the page's colours (bars, settings card): ``_page_palette``
        self._palette_dark = False
        self._covered = False  # another screen is over the Reader (``did_cover``): the app's status bar style
        self._mode_busy = False  # a flavour switch is loading (one at a time, ``set_mode``)
        self.panel_open = False  # tablet: the chapters side panel is shown
        self.image_viewer: Any = None  # the full-screen MediaViewer of a page image (``view_image``)
        self.custom_families: list = []  # Aa › Text: fonts imported with Converter › Load Font…
        self.font_faces: dict = {}  # imported family -> URL served by ReaderServer (@font-face)
        self.scale_hint_shown = False  # UI_SPEC §7.5 "Text size in Aa" (once per Reader)
        self.webview: Any = None
        self.webview_serial = 0  # per-build WebView keys (``_make_webview``)
        self.fallback_chapter: Optional[int] = None  # the chapter the native page shows
        self.fallback_generation = -1  # the render whose chapter the native page shows
        self._native_prefetch: dict = {}  # (chapter, session generation, flavour) -> (blocks, images)
        self.live: Optional[LiveRun] = None
        self.disposed = False
        self.aa_sheet: Optional[AaSheet] = None
        # full-screen pages over the Reader (Settings, Themes, Search), the top one last (``push_page``)
        self.pages: list = []
        self.search_page: Optional[ReaderSearchPage] = None
        self.settings_page: Optional[ReaderSettingsPage] = None
        self.themes_page: Optional[ThemesPage] = None
        self._app_rows: list = []  # the app's Reader settings tiles on the Settings page (``_app_setting_rows``)
        self._app_unsub: Optional[Callable[[], None]] = None
        self._hide_task: Any = None  # the bars' auto-hide wait (``_hide_loop``)
        self._hide_deadline = 0.0  # time.monotonic() when the bars hide unless touched again
        self._recent_mem: list = []  # the card's recent circles without Prefs (``_recent_styles``)
        self._drawer_open = False  # the chapters drawer is out (phones)
        self._poll_task: Optional[asyncio.Task] = None
        self._save_handle: Optional[asyncio.TimerHandle] = None
        self._style_handle: Optional[asyncio.TimerHandle] = None
        self._pending_style: dict = {}
        self._pending_scope = SCOPE_ALL
        self._unsubs: list = []
        self._redaction_unsub: Optional[Callable[[], None]] = None
        self._wakelock: Any = None
        self._screen_brightness: Any = None  # ft.ScreenBrightness (Android / iOS), made when the panel first needs it
        self._brightness_set = False  # this Reader changed the app's brightness: give it back when it closes
        self._web_error_check: Any = None
        self._selection_rect: Optional[tuple] = None
        self._selection_lines: list = []  # the whole lines the selection touches
        self._pending_highlights: dict = {}  # id -> {"note": bool}: hlSelect sent, the page's ``hl`` not back yet
        self._pinch_steps = 0
        self.events: list = []  # handled events (diagnostics / tests)
        self.resume_offer: Optional[rm.Position] = None
        self._hold_position = False  # a resume offer is pending and the reader has not moved yet
        self._jobs_unsub: Optional[Callable[[], None]] = None
        self._motion_unsub: Optional[Callable[[], None]] = None  # Reduce motion flips the page-turn slide
        self._target_book: dict = {}
        self._target_path = ""  # the file / workspace the Reader opened when it has no Library row
        # ⋯ › Book Details: (Book page route id, "") or (None, reason) once looked up (``_lookup_details``)
        self.details: Optional[tuple] = None
        self._details_task: Any = None
        # Files › Open with › Reader on a chapter file of a translation workspace: the workspace opens
        # at that chapter (``chapter_index_for_file`` after the load).
        self._chapter_file = str(self.args.get("chapter_file") or "")
        self._file_chapter: Optional[int] = None
        self._build_controls()

    # ---- settings ----------------------------------------------------------------------------

    def _config_snapshot(self) -> dict:
        config = self.deps.config
        if config is None:
            return {}
        snap = getattr(config, "snapshot", None)
        if callable(snap):
            try:
                return dict(snap() or {})
            except Exception:
                return {}
        return dict(config) if isinstance(config, Mapping) else {}

    def _config_get(self, key: str, default: Any = None) -> Any:
        config = self.deps.config
        if config is None:
            return default
        try:
            value = config.get(key, default)
        except Exception:
            return default
        return default if value is None else value

    def _prefs_get(self, key: str, default: Any = None) -> Any:
        prefs = self.deps.prefs
        if prefs is None:
            return default
        try:
            value = prefs.get(key, default)
        except Exception:
            return default
        return default if value is None else value

    def _book_overrides(self) -> dict:
        prefs = self.deps.prefs
        getter = getattr(prefs, "reader_book_settings", None) if prefs is not None and self.bid else None
        if callable(getter):
            try:
                return dict(getter(self.bid) or {})
            except Exception:
                return {}
        data = self._prefs_get(BOOK_SETTINGS_PREF, {}) or {}
        entry = data.get(self.bid) if isinstance(data, Mapping) else None
        return dict(entry) if isinstance(entry, Mapping) else {}

    def _resolve_settings(self) -> rm.ReaderSettings:
        return rm.resolve_settings(self._config_get, self._book_overrides(), self._reader_prefs(),
                                   theme_count=max(1, len(self.themes)))

    def _reader_prefs(self) -> dict:
        """Prefs ``reader_prefs``, migrated once (``model.migrate_reader_prefs``: tap-zone paging is opt-in now)."""
        stored = dict(self._prefs_get(MOBILE_PREFS_KEY, {}) or {})
        migrated = rm.migrate_reader_prefs(stored)
        if migrated is None:
            return stored
        prefs = self.deps.prefs
        if prefs is not None:
            try:
                prefs.set(MOBILE_PREFS_KEY, migrated)
            except Exception:
                log.exception("migrating the reader prefs failed")
        return migrated

    def _app_dark(self) -> Optional[bool]:
        try:
            from glossarion_mobile.ui.theme import is_dark

            return bool(is_dark(self.page))
        except Exception:
            return None

    @property
    def theme(self) -> dict:
        theme = rm.theme_for(self.themes, self.settings, app_dark=self._app_dark())
        colours = self._preset_colours()
        # a forced style preset paints the page: the strips around it (and the bars' scrim) take its colours
        return dict(theme, bg=colours[0], fg=colours[1]) if colours else theme

    def _preset_colours(self) -> Optional[tuple]:
        """``(page, text)`` colours of the forced style preset, ``None`` without one."""
        name = self.settings.style_preset
        if not name:
            return None
        if self._preset_colours_for[0] != name:
            self._preset_colours_for = (name, rm.page_colours(rm.preset_stylesheet(self._config_snapshot(), name)))
        return self._preset_colours_for[1]

    def _size(self) -> tuple:
        page = self.page
        return float(getattr(page, "width", 0) or 412), float(getattr(page, "height", 0) or 860)

    def _page_insets(self) -> tuple:
        """(left, top, right, bottom) of the page area inside the full-screen Stack: the system insets
        (``_system_insets``) plus the top and bottom bars, which the page always stays clear of."""
        left, top, right, bottom = self._system_insets()
        return left, top + TOP_BAR_HEIGHT, right, bottom + BOTTOM_BAR_HEIGHT

    def _system_insets(self) -> tuple:
        """(left, top, right, bottom): what the page's SafeArea keeps it away from (the system bars and
        cutouts, ``page.media.padding``). Zero while the shell's own SafeArea holds the whole body
        (no ``build_view``: ``_adopt_view``), where the page area is the full Stack."""
        if not self.edge_to_edge:
            return 0.0, 0.0, 0.0, 0.0
        padding = getattr(getattr(self.page, "media", None), "padding", None)
        insets = []
        for side in ("left", "top", "right", "bottom"):
            try:
                insets.append(max(0.0, float(getattr(padding, side, 0) or 0)))
            except (TypeError, ValueError):
                insets.append(0.0)
        return tuple(insets)

    def _page_size(self) -> tuple:
        """The page area's size: the screen less the insets (system bars, the Reader's bars) and, on a tablet,
        the open chapters panel."""
        width, height = self._size()
        left, top, right, bottom = self._page_insets()
        if self.panel_open:
            width -= TOC_PANEL_WIDTH
        return max(1.0, width - left - right), max(1.0, height - top - bottom)

    def _stack_rect(self, rect: Optional[tuple]) -> Optional[tuple]:
        """A page selection rect (fractions of the page viewport) as fractions of the full-screen Stack
        the selection menu floats in: the page area starts ``left`` / ``top`` into the Stack."""
        if rect is None:
            return None
        width, height = self._size()
        left, top, _right, _bottom = self._page_insets()
        inner_width, inner_height = self._page_size()
        if self.panel_open:
            width -= TOC_PANEL_WIDTH  # the Stack ends where the side panel starts
        x, y, w, h = (float(v) for v in rect)
        return ((left + x * inner_width) / width, (top + y * inner_height) / height,
                w * inner_width / width, h * inner_height / height)

    def _stack_width(self) -> float:
        return self._size()[0] - (TOC_PANEL_WIDTH if self.panel_open else 0)

    def _effective_layout(self) -> str:
        width, height = self._size()
        return rm.effective_layout(self.settings.layout, width, height)

    # ---- controls ---------------------------------------------------------------------------

    def _build_controls(self) -> None:
        width, height = self._size()
        self.chrome = ReaderChrome(
            on_back=lambda e=None: self._leave(),
            on_mode=self._on_mode,
            on_search=lambda e=None: self.open_search(),
            on_chapters=lambda e=None: self._spawn(self.open_chapters()),
            on_settings=lambda e=None: self.toggle_aa(),
            # paged layouts: a whole-book page (chapter + how far through it); scroll layouts: a chapter
            on_slider=lambda index, fraction=None: self._spawn(self.go_chapter(
                index, hint=None if fraction is None else {"fraction": fraction})),
            on_bookmark=lambda: self.toggle_bookmark(),
            on_open_settings=lambda: self.open_settings_page(),
            on_interaction=self._bars_touched,
            on_read_aloud=lambda e=None: self.toggle_read_aloud(),
            on_more=lambda kind="more": self.toggle_more(kind),
            on_more_close=lambda e=None: self.close_more(),
        )
        self.selection = SelectionChipRow(
            on_copy=self._copy, on_translate=self._google_translate, on_define=self._define,
            on_glossary=self._add_to_glossary, on_chat=self._ask_in_chat,
            on_highlight=lambda text, colour: self.highlight_selection(colour),
            on_note=lambda text, colour: self.highlight_selection(colour, note=True),
            on_redact=self._add_to_redaction,
            on_redact_list=self._open_redaction_list if self.deps.open_auto_redaction is not None else None,
            on_hide=lambda: self.fallback.mark_selected(None),
        )
        self.toc = ChaptersDrawer(on_open=self._on_toc_row, on_native_toc=self._on_native_toc,
                                  on_special_files=self._on_special_files, dark=bool(self._app_dark()),
                                  bookmark_label=self._bookmark_label, on_bookmark_open=self.open_bookmark,
                                  on_bookmark_remove=self.remove_bookmark, on_bookmark_toggle=self.toggle_bookmark,
                                  highlight_chapter=self._highlight_chapter, on_highlight_open=self.open_highlight,
                                  on_highlight_edit=lambda h: self.edit_highlight(h.get("id")),
                                  on_highlight_remove=lambda h: self.remove_highlight(h.get("id")))
        self.toc.set_height(height)
        self.toc.drawer.on_dismiss = self._on_drawer_dismiss
        self.fallback = FallbackPage(
            on_tap_zone=self._on_fallback_tap, on_pinch=self._on_pinch_step, on_pinch_end=self._on_pinch_end,
            on_paragraph=self._on_paragraph, on_scroll=self._on_fallback_scroll,
            on_image=lambda data: self._spawn(self.view_image(data)),
            on_highlight=lambda hid: self.edit_highlight(hid),
        )
        self.fallback.set_size(*self._page_size())
        # The page sits between the bars, shown or not: their heights stay as a top / bottom inset in the page
        # colour, so the bars never cover a heading or the last lines and a toggle never resizes the page.
        self.page_slot = ft.Container(expand=True, content=None, bgcolor=self._page_bg(),
                                      padding=ft.Padding.only(top=TOP_BAR_HEIGHT, bottom=BOTTOM_BAR_HEIGHT))
        # The page layer never lies under the status / navigation bar or a cutout (the app runs edge to
        # edge on Android 15+): the WebView's viewport, and so its paged columns, is the area the reader
        # sees. ``page_slot`` stays the swap target (WebView, native page, empty state).
        self.page_area = ft.SafeArea(content=self.page_slot, expand=True, key="reader-page-safe")
        self.loading_text = ft.Text("Loading…", theme_style=ft.TextThemeStyle.BODY_MEDIUM)
        self.loading = ft.Container(
            expand=True,
            alignment=ft.Alignment.CENTER,
            bgcolor=ft.Colors.with_opacity(0.6, ft.Colors.SURFACE),
            content=ft.Column([ft.ProgressRing(), self.loading_text], tight=True,
                              horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=12),
            key="reader-loading",
        )
        self.top_slot = ft.Container(content=self.chrome.top, left=0, right=0, top=0)
        self.bottom_slot = ft.Container(content=self.chrome.bottom, left=0, right=0, bottom=0)
        self.tts = self._make_tts()  # read aloud: the strip floats over the bottom bar (``toggle_read_aloud``)
        # The settings panel hangs under the top bar; the scrim below the bars takes a tap outside it (it
        # draws nothing: the page stays undimmed and previews every change).
        self.settings_scrim = ft.GestureDetector(content=ft.Container(expand=True), on_tap=lambda e=None: self.close_aa(),
                                                 visible=False, left=0, right=0, top=0, bottom=0,
                                                 key="reader-settings-scrim")
        self.settings_slot = ft.Container(visible=False, key="reader-settings-slot")
        # the full-screen pages (Settings, Themes, Search) over everything else; the top one is shown
        self.page_layer = ft.Container(visible=False, left=0, right=0, top=0, bottom=0, key="reader-page-layer")
        self.stack = ft.Stack(
            controls=[self.page_area, self.settings_scrim, self.top_slot, self.bottom_slot, self.tts.strip, self.settings_slot,
                      self.selection.container, self.loading, self.page_layer],
            expand=True,
            key="reader-stack",
        )
        # tablet: the chapters list as a persistent side panel (``toggle_side_panel``)
        self.side_panel = ft.Container(width=TOC_PANEL_WIDTH, visible=False, bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
                                       border=ft.Border.only(left=ft.BorderSide(1, ft.Colors.OUTLINE_VARIANT)),
                                       key="reader-toc-panel")
        self.body_row = ft.Row([ft.Container(content=self.stack, expand=True), self.side_panel], spacing=0,
                               expand=True, vertical_alignment=ft.CrossAxisAlignment.STRETCH, key="reader-body")
        self._paint_bars(*self._page_colours(), status=False)  # the status bar follows once on screen (did_show)

    def build_body(self) -> ft.Control:
        return ft.Container(content=self.body_row, expand=True, bgcolor=self._page_bg())

    # ---- tablet chapters panel (UI_SPEC §3.11) -----------------------------------------------------------

    def tablet_layout(self) -> bool:
        """The chapters list is a persistent side panel at >= 900 dp (the shell's tablet / wide classes)."""
        return self._size()[0] >= TOC_PANEL_MIN_WIDTH

    def toggle_side_panel(self, show: Optional[bool] = None, *, auto: bool = False) -> bool:
        """☰ on a tablet: show / hide the side panel (the drawer's content moves into it). Returns the state."""
        wanted = (not self.panel_open) if show is None else bool(show)
        if not auto and not wanted:
            self.panel_dismissed = True  # the reader closed it: desktop windows stop re-opening it
        self.panel_open = bool(wanted and self.tablet_layout())
        self._apply_side_panel()
        return self.panel_open

    def desktop_panel(self) -> bool:
        """Desktop windows (the wide classes, >= 1200 dp): the Contents panel stays open beside the page from the
        start, wider on extra-wide windows, until the reader closes it with ☰. Smaller windows keep ☰."""
        width = self._size()[0]
        self.fallback.text_max = TEXT_COLUMN_MAX if size_class_for(width).wide else None  # a centred text column
        if not size_class_for(width).wide:
            return False
        self.side_panel.width = TOC_PANEL_WIDTH_EXTRA_WIDE if size_class_for(width) is SizeClass.EXTRA_WIDE \
            else TOC_PANEL_WIDTH
        if self.panel_open or getattr(self, "panel_dismissed", False):
            return self.panel_open
        return self.toggle_side_panel(True, auto=True)

    def _apply_side_panel(self) -> None:
        box = self.toc.box
        if self.panel_open:
            if self.toc.drawer.controls:
                self.toc.drawer.controls = []
            self.side_panel.content = box
            self.side_panel.visible = True
        else:
            self.side_panel.content = None
            self.side_panel.visible = False
            if box not in (self.toc.drawer.controls or []):
                self.toc.drawer.controls = [box]
        self.fallback.set_size(*self._page_size())
        for control in (self.body_row, self.toc.drawer):
            try:
                control.update()
            except Exception:
                pass

    def build_view(self, route: str) -> ft.View:
        """The full-screen View (no app bar; ``base.build_screen_view`` uses this when present). It is
        edge to edge: the chrome bars reach under the system bars, the page sits in its SafeArea."""
        view = ft.View(route=route, padding=0, spacing=0, controls=[self.get_body()], bgcolor=self._page_bg(),
                       end_drawer=self.toc.drawer, can_pop=False, on_confirm_pop=self._on_confirm_pop)
        self.view = view
        self.edge_to_edge = True
        self._painted_bg = self._page_bg()
        return view

    def _adopt_view(self) -> None:
        """Without the ``build_view`` hook the shell gave the View an app bar: make it full screen."""
        if self.view is not None:
            return
        for view in list(getattr(self.page, "views", []) or []):
            if getattr(view, "route", None) == self.route:
                view.appbar = None
                view.padding = 0
                view.bgcolor = self._page_bg()
                view.end_drawer = self.toc.drawer
                view.can_pop = False
                view.on_confirm_pop = self._on_confirm_pop
                self.view = view
                try:
                    view.update()
                except Exception:
                    pass
                return

    # ---- lifecycle ---------------------------------------------------------------------------

    def did_show(self) -> None:
        self._adopt_view()
        self._covered = False
        self._style_status_bar(self._bars_dark())
        if self.session is None and self.state == "loading":
            self._spawn(self.open())
        if self._motion_unsub is None:
            self._motion_unsub = motion.subscribe(lambda _reduced: self._apply_turn())
        if self._redaction_unsub is None and callable(getattr(self.deps.config, "observe_keys", None)):
            from auto_redaction import ENABLED_KEY, WORDS_KEY

            # the list was changed on its page (or in Settings): the marks follow
            self._redaction_unsub = self.deps.config.observe_keys(
                (WORDS_KEY, ENABLED_KEY), lambda key, value: self._post(self._mark_redacted, True))
        signal = self.deps.width_signal
        if signal is not None and not self._unsubs:
            try:
                self._unsubs.append(signal.subscribe(self._on_width))
            except Exception:
                pass

    def did_cover(self) -> None:
        """A screen opened over the Reader (Book Details): it gets the app's own status bar style."""
        self._covered = True
        self._restore_status_bar()

    def did_uncover(self) -> None:
        self._covered = False
        self._style_status_bar(self._bars_dark())

    def _bars_dark(self) -> bool:
        """The bars' (and the status bar icons') brightness: the theme's dark interface flag, else the page colour."""
        flag = self._interface_dark()
        return rm.colour_is_dark(self._page_bg()) if flag is None else flag

    def dispose(self) -> None:
        if self.disposed:
            return
        self.disposed = True
        tts = getattr(self, "tts", None)
        if tts is not None:
            tts.dispose()
        self._cancel_poll()
        self._cancel_hide()
        for page in list(self.pages):
            page.did_close()
        self.pages = []
        self._drop_app_rows()
        details_task, self._details_task = self._details_task, None
        if details_task is not None and not details_task.done():
            details_task.cancel()
        unsub, self._jobs_unsub = self._jobs_unsub, None
        if unsub is not None:
            try:
                unsub()
            except Exception:
                pass
        self.save_position(flush=True)
        self._flush_style()
        motion_unsub, self._motion_unsub = self._motion_unsub, None
        if motion_unsub is not None:
            motion_unsub()
        redaction_unsub, self._redaction_unsub = self._redaction_unsub, None
        if redaction_unsub is not None:
            redaction_unsub()
        for unsub in self._unsubs:
            try:
                unsub()
            except Exception:
                pass
        self._unsubs = []
        if self.live is not None:
            self.live.panel.close()
            self._detach_live_listeners(self.live)
        self._set_wakelock(False)
        self._reset_brightness()
        self._restore_status_bar()
        builder, self.builder = self.builder, None
        if builder is not None:
            builder.close()
        session = self.session
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    async def _on_confirm_pop(self, e: Any = None) -> None:
        """Android back: hide visible chrome first; a second back leaves the Reader (UI_SPEC §1.6)."""
        view = self.view
        if self.pages:  # a full-screen page (Settings, Themes, Search): back to what is under it
            self.close_page()
            should_pop = False
        elif self._drawer_open:  # the chapters drawer: back closes it (it hid the bars behind it and stayed out)
            await self._close_drawer()
            self._bars_touched()
            should_pop = False
        elif self.selection.visible:
            self.selection.hide()
            await self._js(bridge.js_call("clearSelection"))
            should_pop = False
        elif self.aa_sheet is not None:
            self.close_aa()
            should_pop = False
        elif self.chrome.visible and self.state == "ready":
            self.set_bars(False)
            should_pop = False
        else:
            should_pop = True
        if view is not None:
            try:
                await view.confirm_pop(should_pop)
            except Exception:
                if should_pop:
                    self._leave()

    def _leave(self) -> None:
        self.save_position(flush=True)
        if self.deps.go_back is not None:
            try:
                self.deps.go_back()
                return
            except Exception:
                log.exception("leaving the reader failed")

    # ---- helpers ------------------------------------------------------------------------------

    def _spawn(self, coro: Any) -> Any:
        dispatcher = self.deps.dispatcher
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            return dispatcher.spawn(coro)
        try:
            return asyncio.ensure_future(coro)
        except RuntimeError:
            coro.close()
            return None

    async def _io(self, fn: Callable[..., Any], *args: Any) -> Any:
        dispatcher = self.deps.dispatcher
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            return await dispatcher.run_in_thread(fn, *args, name="gl-reader-io")
        return await asyncio.to_thread(fn, *args)

    def _post(self, fn: Callable[..., Any], *args: Any) -> None:
        dispatcher = self.deps.dispatcher
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            dispatcher.post(fn, *args)
        else:
            try:
                asyncio.get_running_loop().call_soon_threadsafe(fn, *args)
            except RuntimeError:
                fn(*args)

    def notify(self, message: str, action_label: Optional[str] = None, on_action: Any = None) -> None:
        notify = self.deps.notify
        if notify is None:
            log.info("reader: %s", message)
            return
        try:
            notify(message, action_label, on_action)
        except TypeError:
            notify(message)

    def _update(self, *controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass

    def _page_colours(self) -> tuple:
        """``(page, text)`` colours of the page in use: the forced style preset, else the book's own interactive
        style on the page on screen (the Default circle's colours), else the reader theme."""
        colours = self._preset_colours() or self._book_colours
        if colours:
            return colours[0], colours[1]
        theme = rm.theme_for(self.themes, self.settings, app_dark=self._app_dark())
        return theme.get("bg") or "#1e1e1e", theme.get("fg") or "#d4d4d4"

    def _page_bg(self) -> str:
        return self._page_colours()[0]

    def _note_book_colours(self) -> None:
        """The book's own style colours for the page now on screen (a WebView page; the native page uses the theme)."""
        builder = self.builder
        css = builder.book_css() if builder is not None and self.renderer == "webview" else ""
        self._book_colours = rm.page_colours(css) if css else None

    def _page_palette(self, bg: str, dark: bool, card: Optional[str] = None) -> Any:
        """A nested theme in the page's colours for the bars and the settings card: the app theme (text styles,
        density) seeded from the page colour, its surfaces the bar colour (``card``)."""
        import dataclasses

        from glossarion_mobile.ui.theme import build_theme

        page = self.page
        base = getattr(page, "dark_theme" if dark else "theme", None)
        if not isinstance(base, ft.Theme):
            base = build_theme(dark=dark)
        card = card or rm.bar_colours(bg)[0]
        shade = rm.bar_colours(card)[0]
        scheme = ft.ColorScheme(surface=card, surface_container_high=card, surface_container_highest=shade,
                                surface_container=card, surface_container_low=card)
        return dataclasses.replace(base, color_scheme_seed=bg, color_scheme=scheme, system_overlay_style=None)

    def _paint_background(self) -> None:
        """The page colour on the page slot and, beside the page's SafeArea (the strips under the system bars),
        on the body and the View; the bars, the settings card and the status bar icons follow it."""
        bg, fg = self._page_colours()
        self.page_slot.bgcolor = bg
        controls: list = [self.page_slot]
        if bg != self._painted_bg:
            self._painted_bg = bg
            for control in (self.body, self.view):
                if control is not None:
                    control.bgcolor = bg
                    controls.append(control)
        self._update(*controls)
        self._paint_bars(bg, fg)

    def _interface_dark(self) -> Optional[bool]:
        """The colour theme's "Use dark interface" flag while that theme paints the page (no forced style, no book
        style on screen), else None (the bars follow the page colour)."""
        if self._preset_colours() or self._book_colours:
            return None
        theme = rm.theme_for(self.themes, self.settings, app_dark=self._app_dark())
        return bool(theme["dark"]) if "dark" in theme else None

    def _page_surface(self) -> tuple:
        """``(colour, dark)`` of the Reader's full-screen pages: the page colour, or the bar colour when a dark
        (light) interface was asked for on a light (dark) page."""
        bg, fg = self._page_colours()
        flag = self._interface_dark()
        if flag is not None and flag != rm.colour_is_dark(bg):
            return rm.bar_colours(bg, fg, dark=flag)[0], flag
        return bg, rm.colour_is_dark(bg)

    def _paint_bars(self, bg: str, fg: str, *, status: bool = True) -> None:
        flag = self._interface_dark()
        bar, ink = rm.bar_colours(bg, fg, dark=flag)
        dark = rm.colour_is_dark(bg) if flag is None else flag
        if self.chrome.colours != (bar, ink) or self._palette_dark != dark:
            self._palette = self._page_palette(bg, dark, bar)
            self._palette_dark = dark
        self.chrome.set_colours(bar, ink, self._palette, dark=dark)
        self.toc.set_colours(bar, ink, self._palette, dark=dark)
        self.selection.set_colours(bar, self._palette, dark=dark)
        if self.side_panel.bgcolor != bar:
            self.side_panel.bgcolor = bar
            self._update(self.side_panel)
        if self.aa_sheet is not None:
            self.aa_sheet.set_colours(bar, ink, self._palette, dark=dark)
        if self.pages:
            surface, _dark = self._page_surface()
            for page in self.pages:
                page.set_colours(surface, self._palette, dark=dark)
        if status:
            self._style_status_bar(dark)

    # ---- the system status bar (UI_SPEC §3.11: it follows the page) ------------------------------------------

    def _style_status_bar(self, dark: bool) -> None:
        """Light status / navigation bar icons on a dark page, dark ones on a light page. Flet 1.0.3 reads the
        page theme's ``system_overlay_style`` for a View without an app bar (an ``AnnotatedRegion`` around the
        Reader's Scaffold), so both page themes get it while the Reader is open; ``_restore_status_bar`` puts the
        app's own themes back."""
        page = self.page
        if self.disposed or self._covered or not hasattr(page, "theme"):
            return
        if self._overlay is not None and self._overlay[2] == dark:
            return
        import dataclasses

        icons = ft.Brightness.LIGHT if dark else ft.Brightness.DARK
        style = ft.SystemOverlayStyle(status_bar_color=ft.Colors.TRANSPARENT, status_bar_icon_brightness=icons,
                                      status_bar_brightness=ft.Brightness.DARK if dark else ft.Brightness.LIGHT,
                                      system_navigation_bar_icon_brightness=icons)
        before = self._overlay[0] if self._overlay is not None else (page.theme, getattr(page, "dark_theme", None))
        themes = tuple(dataclasses.replace(t if isinstance(t, ft.Theme) else ft.Theme(), system_overlay_style=style)
                       for t in before)
        page.theme, page.dark_theme = themes
        self._overlay = (before, themes, dark)
        self._update(page)

    def _restore_status_bar(self) -> None:
        overlay, self._overlay = self._overlay, None
        if overlay is None:
            return
        page = self.page
        before, themes, _dark = overlay
        # the app's appearance changed while the Reader was open (new themes): those are the ones to keep
        if page.theme is themes[0]:
            page.theme = before[0]
        if getattr(page, "dark_theme", None) is themes[1]:
            page.dark_theme = before[1]
        self._update(page)

    def _set_loading(self, text: Optional[str]) -> None:
        self.loading.visible = text is not None
        if text is not None:
            self.loading_text.value = text
        self._update(self.loading)

    def _show_error(self, message: str) -> None:
        self.state = "error"
        self.loading.visible = True
        self.loading.content = ft.Column(
            [ft.Icon(ft.Icons.ERROR_OUTLINE, size=40, color=ft.Colors.ERROR),
             ft.Text(message, text_align=ft.TextAlign.CENTER),
             ft.TextButton(content="Back", on_click=lambda e: self._leave())],
            tight=True, horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=12)
        self.chrome.set_visible(True)
        self._update(self.loading)

    # ---- opening --------------------------------------------------------------------------------

    def _resolve_target(self) -> Optional[dict]:
        if self.args.get("path") or self.args.get("book"):
            return {"path": self.args.get("path"), "book": self.args.get("book")}
        resolver = self.deps.resolve
        if resolver is None or not self.bid:
            return None
        return resolver(self.bid)

    def _plan(self) -> OpenPlan:
        target = self._resolve_target()
        if not target:
            raise LookupError("This item is no longer available")
        book = target.get("book")
        raw_only = bool(self.args.get("raw_only"))
        self._target_book = dict(book) if book else {}
        if book:
            return plan_open(book, raw_only=raw_only, engine=self.engine)
        path = str(target.get("path") or "")
        self._target_path = os.path.abspath(path) if path else ""
        if path and os.path.isfile(path):
            # A chapter of a translation workspace (response_*.html...): the book, at that chapter
            workspace = workspace_for_chapter_file(path)
            if workspace:
                self._chapter_file = os.path.abspath(path)
                path = self._target_path = workspace
            elif path.lower().endswith(READER_FILE_EXTENSIONS):
                # A file from Open-with, the Converter or Files: EPUB, TXT / Markdown, one HTML file
                return plan_for_file(path)
            else:
                raise LookupError(unsupported_file_message(path))
        if path and os.path.isdir(path):
            if not os.path.isfile(os.path.join(path, "translation_progress.json")):
                raise LookupError("The Reader opens translation output folders; this folder is not one")
            return plan_open({"path": path, "output_folder": path, "is_in_progress": True,
                              "name": os.path.basename(os.path.normpath(path))}, raw_only=raw_only, engine=self.engine)
        raise LookupError("This item is no longer available")

    async def open(self) -> None:
        """Resolve, load and show the first chapter."""
        self._set_loading("Loading book…")
        try:
            plan = await self._io(self._plan)
            show_special = bool(self._config_get(SPECIAL_FILES_KEY, False))
            session = ReaderSession(plan, engine=self.engine, cache_dir=self.deps.cache_dir,
                                    show_special=show_special)
            saved = self._saved_position()
            flavor = self._initial_flavor(saved)
            if plan.mode == "dual" and flavor == rm.ORIGINAL:
                session.flavor = rm.ORIGINAL
            try:
                await self._io(session.load)
            except CoreMissing:
                raise
            except Exception:
                if session.flavor != rm.ORIGINAL or plan.mode != "dual":
                    raise
                # the raw EPUB of a saved Original view does not load: the book opens on its translation
                log.warning("the original EPUB did not load; opening the translation", exc_info=True)
                session.flavor = flavor = rm.TRANSLATED
                await self._io(session.load)
                self.notify("The original could not be opened; showing the translation")
            if self._chapter_file:
                session = await self._open_chapter_file(session)
        except CoreMissing as exc:
            self._show_error(f"The reader engine is not available in this build ({exc.name}).")
            return
        except Exception as exc:
            log.exception("opening the reader failed")
            self._show_error(str(exc) or "This book could not be opened.")
            return
        if self.disposed:
            session.close()
            return
        self.session = session
        if not session.count:
            self._show_error("No readable content found for this book.")
            return
        if flavor != session.flavor:
            # Bilingual may fall back for the current chapter while staying selected for the book.
            if not session.has_alternate:
                flavor = rm.TRANSLATED
            if flavor != session.flavor:
                await self._switch_flavor(session, flavor, session.flavor)  # a failure keeps the loaded one
                if self.disposed:  # left while the flavour loaded (dispose closed the session)
                    return

        async def prefetch() -> None:  # Original / Translated / Bilingual then switch without re-reading files
            try:
                await self._io(session.prefetch)
            except Exception:
                log.debug("reader prefetch failed", exc_info=True)

        self._spawn(prefetch())
        self.renderer = self._choose_renderer()
        self.layout = self._effective_layout()
        start = self._start_chapter(session)
        positions = (await self._io(session.position_from_pref, saved)) if saved else None
        if self.disposed:
            return
        hint: Optional[dict] = None
        offer: Optional[rm.Position] = None
        # a chapter the caller asked for (a Chapters row, ?ch=, a chapter file) is the reader's choice
        explicit = bool(self.args.get("chapter_filename")) or self.route_chapter is not None \
            or self._file_chapter is not None
        if positions is not None and not positions.at_start and (self.args.get("resume") or not explicit):
            # ▶ Continue, and every plain open: straight to the saved position (owner 2026-10-20: no
            # "Resume at Ch N · P%" snackbar to tap; UI_SPEC §3.2)
            start, hint = positions.chapter, positions.hint()
        self._hold_position = False
        self.state = "ready"
        self._refresh_toc()
        self.desktop_panel()
        custom_family = self.settings.font_family not in rm.FONT_FAMILIES
        if custom_family:  # the saved Aa family is an imported font: its @font-face goes into this page
            await self.load_custom_fonts()
        await self.render(start, hint=hint)
        if self.disposed:
            # Back while the first chapter was still loading: no wakelock, resume offer or job
            # subscription for a screen that is gone (dispose already released and unsubscribed).
            return
        self._set_loading(None)
        self._set_wakelock(self.settings.keep_screen_on)
        self._bars_touched()  # the bars hide after "Hide bars after" with nothing touched
        self.text_size_hint()
        if not custom_family:
            self._spawn(self.load_custom_fonts())  # the Aa list, off the first render's path
        self._lookup_details()  # ⋯ › Book Details: which Book page this book has (off the first page's path)
        if offer is not None:
            self.offer_resume(offer)
        if session.plan.mode == MODE_OVERLAY:
            self._watch_jobs()
        try:
            self._rejoin_live()
        except Exception:
            log.exception("rejoining the live translate failed")

    async def _open_chapter_file(self, session: ReaderSession) -> ReaderSession:
        """The workspace opened for a chapter file: remember that file's chapter; a file that is not
        one of the book's chapters (a notice or other special file the chapter list hides) opens on
        its own as a one-chapter document instead."""
        path = self._chapter_file
        self._file_chapter = await self._io(chapter_index_for_file, session, path)
        if self._file_chapter is not None or not os.path.isfile(path):
            return session
        session.close()
        single = ReaderSession(plan_for_file(path), engine=self.engine, cache_dir=self.deps.cache_dir)
        await self._io(single.load)
        self._chapter_file = ""
        self.notify(f"{os.path.basename(path)} is not one of this book's chapters; showing the file on its own")
        return single

    def _saved_position(self) -> Optional[dict]:
        prefs = self.deps.prefs
        if prefs is None or not self.bid:
            return None
        try:
            return prefs.reader_position(self.bid)
        except Exception:
            return None

    def _initial_flavor(self, saved: Optional[Mapping[str, Any]]) -> str:
        if self.route_mode in rm.READER_MODES:
            return self.route_mode
        if self.args.get("raw_only"):
            return rm.ORIGINAL
        if self._chapter_file:  # a translated chapter file was opened: its translation
            return rm.TRANSLATED
        if saved and saved.get("mode") in rm.READER_MODES:
            return saved["mode"]
        return rm.TRANSLATED

    def _start_chapter(self, session: ReaderSession) -> int:
        """The chapter to open: the caller's chapter file name first (the desktop resolves the Book
        page's spine index to a file name because the two chapter lists can be ordered differently),
        then the route's ``ch`` index, then the shared open decision's chapter file, then 0."""
        def index_of(name: Any) -> Optional[int]:
            wanted = os.path.basename(str(name or "")).lower()
            return session.filenames.index(wanted) if wanted and wanted in session.filenames else None

        chapter = index_of(self.args.get("chapter_filename"))
        if chapter is None:
            chapter = self.route_chapter
        if chapter is None:
            chapter = self._file_chapter
        if chapter is None:
            chapter = index_of(session.plan.initial_chapter_filename)
        return max(0, min(int(chapter or 0), session.count - 1))

    def offer_resume(self, position: rm.Position) -> None:
        session = self.session
        if session is None:
            return
        # remembered, no "… · Resume" snackbar (owner 2026-10-20: informational pop-ups are removed)
        self.resume_offer = position

    def _choose_renderer(self) -> str:
        if self.settings.lightweight:
            return "native"
        check = self.deps.webview_ok
        ok = check() if check is not None else webview_supported(self.page)
        if not ok:
            return "native"
        if self.deps.server is None:
            return "native"
        return "webview"

    # ---- rendering ------------------------------------------------------------------------------

    def _make_webview(self, url: str) -> Any:
        """A new page WebView; flet-webview loads ``url`` when the control is built (``initState``).

        Each one gets its own key: Flet skips assigning a control equal to the current one (same
        fields), so a rebuilt WebView for the same URL would otherwise never replace the old one,
        and the new key gives it a fresh Flutter State (which loads the URL)."""
        self.webview_serial += 1
        webview = make_webview(
            self.page,
            url=url,
            key=f"reader-webview-{self.webview_serial}",
            expand=True,
            bgcolor=self._page_bg(),
            on_console_message=self._on_console,
            on_web_resource_error=self._on_web_error,
            # The page only ever navigates to the in-app server (http://127.0.0.1); book links are
            # intercepted by the page bridge and opened in the in-app browser view instead.
            prevent_links=["https:", "intent:", "javascript:", "file:", "content:", "mailto:", "tel:", "data:"],
        )
        return webview

    def _mount_webview(self, url: str) -> None:
        """Put a WebView built with ``url`` into the page slot (it loads the page itself)."""
        self.webview = self._make_webview(url)
        self.page_slot.content = self.webview
        self.page_slot.bgcolor = self._page_bg()
        self._set_slot_motion(False)
        self._update(self.page_slot)

    async def _show_webview_page(self, url: str, generation: int) -> bool:
        """Show a published page: the first one builds the WebView with its URL; later ones navigate
        the same WebView with ``load_request`` (:func:`navigate_webview`). When navigating fails,
        a new WebView is built with the URL. False when a newer render or dispose took over."""
        webview = self.webview
        if webview is None or self.page_slot.content is not webview:
            self._mount_webview(url)
            return True
        webview.bgcolor = self._page_bg()
        try:
            await navigate_webview(webview, url)
        except Exception as exc:
            if generation != self.render_generation or self.disposed:
                return False
            log.warning("navigating the reader WebView failed (%s); building a new one", exc)
            self._mount_webview(url)
            return True
        return generation == self.render_generation and not self.disposed

    async def render(self, index: int, *, hint: Optional[Mapping[str, Any]] = None,
                     find: Optional[Mapping[str, Any]] = None, anchor: Optional[str] = None,
                     enter: int = 0, highlight: Optional[str] = None) -> None:
        """Show chapter ``index``. ``enter`` is the side a page turn came from (1: the next chapter, its
        page slides in from the right; -1: the previous one, from the left; 0: no turn animation);
        ``highlight`` the id of a stored highlight to page to."""
        session = self.session
        if session is None or not session.count or self.disposed:
            return
        index = max(0, min(int(index), session.count - 1))
        self.render_generation += 1
        generation = self.render_generation
        self.index = index
        self._tts_chapter_changed()
        self.page_no, self.page_count = 0, 0
        self.fraction = float((hint or {}).get("fraction") or 0.0)
        self.last_page = bool((hint or {}).get("last"))
        self.selection.hide()
        self._refresh_chrome()
        if self.renderer == "webview":
            server = self.deps.server
            self.doc_serial += 1
            doc_id = f"d{self.doc_serial}"
            if self.builder is None or self.builder.session is not session:
                self.builder = DocumentBuilder(session, server.register_image)
            builder = self.builder
            builder.font_faces = dict(self.font_faces)
            settings, layout, theme = self.settings, self.layout, self.theme
            turn = self._turn_config(index, enter)
            # (resolving a TXT book's other section layout may count its sections once: off the event loop)
            marks = await self._io(lambda: self.mode_highlights() if layout == rm.LAYOUT_ALL
                                   else self.chapter_highlights(index))
            if generation != self.render_generation or self.disposed:
                return
            try:
                built = await self._io(lambda: builder.build(
                    index, settings=settings, layout=layout, theme=theme, doc_id=doc_id,
                    event_url=server.event_path, hint=hint, find=find, anchor=anchor, turn=turn,
                    highlights=marks, reveal_highlight=highlight))
            except (LookupError, CoreMissing) as exc:
                log.info("WebView document unavailable (%s); using the native reader", exc)
                self.renderer = "native"
                await self.render(index, hint=hint)
                return
            except Exception:
                log.exception("building the reader document failed")
                self.renderer = "native"
                await self.render(index, hint=hint)
                return
            if generation != self.render_generation or self.disposed:
                return
            self._note_book_colours()  # the book's own style is known now: the bars and strips take its colours
            self._paint_background()
            url = server.publish(built.html, script_nonce=built.nonce or None) + (
                f"#{built.fragment}" if built.fragment else "")
            self.current_doc = doc_id
            # from here on the outgoing page's late events (its chapter, no doc) are dropped
            self.deduper.set_document(doc_id, None if layout == rm.LAYOUT_ALL else index)
            if not await self._show_webview_page(url, generation):
                return
        else:
            try:
                cached = self._native_prefetch.pop((index, session.generation, session.flavor), None)
                if cached is not None:  # drawn ahead by _prefetch_neighbour
                    blocks, images = cached
                else:
                    blocks = await self._io(build_native_blocks, session, index)
                    images = await self._io(self._block_images, session, blocks)
            except Exception:
                log.exception("rendering the chapter natively failed")
                blocks, images = [], {}
            marks = await self._io(self.chapter_highlights, index)
            if generation != self.render_generation or self.disposed:
                return
            if self._book_colours is not None:  # the native page draws in the reader theme
                self._book_colours = None
                self._paint_background()
            self.deduper.set_document("", None if self.layout == rm.LAYOUT_ALL else index)
            if blocks_empty(blocks):
                # UI_SPEC §7.4 Reader Empty state (not a blank page); the chrome stays for ◀ ▶ / Chapters
                from glossarion_mobile.ui.components.empty_state import EmptyState

                self.page_slot.content = EmptyState(icon="AUTO_STORIES", title=EMPTY_CHAPTER_TEXT,
                                                    body="Use ◀ ▶ or Chapters to move on.", key=f"reader-empty-{index}")
                self.page_slot.bgcolor = self._page_bg()
                self._set_slot_motion(True)  # shown in place (an interrupted turn may have hidden the slot)
                self._update(self.page_slot)
                self.toc.set_current(index)
                self.schedule_position_save()
                return
            # the list keeps its scroll offset when only its controls change: another chapter starts at
            # its top (the end after a previous-chapter turn), a re-render of this one stays put
            fresh = self.page_slot.content is not self.fallback.control or self.fallback_chapter != index
            if self.page_slot.content is not self.fallback.control:
                self.page_slot.content = self.fallback.control
            self.fallback_chapter = index
            self.fallback.set_size(*self._page_size())
            self._mark_redacted()
            self.fallback.render(blocks, theme=self.theme, settings=self.settings, images=images,
                                 keep_offset=not fresh, highlights=marks)
            self.fallback_generation = generation
            self.page_slot.bgcolor = self._page_bg()
            # a chapter turn: the new chapter starts off to the side it comes from, hidden ...
            sliding = self._set_slot_motion(True, enter=enter if fresh else 0)
            self._update(self.page_slot)
            if highlight and await self.fallback.scroll_to_highlight(highlight):
                pass
            elif highlight and highlight not in self.fallback.highlight_keys:
                self.notify(HIGHLIGHT_MISSING)
                if fresh:
                    await self.fallback.scroll_to_fraction(0.0)
            elif self.last_page:
                await self.fallback.scroll_to_fraction(1.0)
            elif fresh:
                await self.fallback.scroll_to_fraction(0.0)
            if generation != self.render_generation or self.disposed:
                return
            if sliding:  # ... and slides in once it is laid out at its start (end)
                await asyncio.sleep(SLIDE_SETTLE)
                if generation != self.render_generation or self.disposed:
                    return
                self._set_slot_motion(True)
                self._update(self.page_slot)
        self.toc.set_current(index)
        self.schedule_position_save()
        self._spawn(self._prefetch_neighbour(index, -1 if enter < 0 else 1, generation))

    async def _prefetch_neighbour(self, index: int, direction: int, generation: int) -> None:
        """Once the page is up, prepare the chapter a turn in ``direction`` opens: the WebView's processed
        body (``DocumentBuilder.prefetch``) or the native page's blocks and images. Never in the way of
        the page on screen: it waits ``PREFETCH_DELAY`` and gives up when the reader moved on."""
        session = self.session
        target = index + direction
        if session is None or not 0 <= target < session.count or self.layout == rm.LAYOUT_ALL:
            return
        await asyncio.sleep(PREFETCH_DELAY)
        if generation != self.render_generation or self.disposed or self.session is not session:
            return
        try:
            if self.renderer == "webview":
                builder = self.builder
                if builder is not None and builder.session is session:
                    await self._io(builder.prefetch, target, self.layout)
                return
            key = (target, session.generation, session.flavor)
            if key in self._native_prefetch:
                return
            if session.plan.mode == MODE_WORKSPACE and session.flavor in (rm.ORIGINAL, rm.BILINGUAL):
                return  # raw workspace pages are produced on demand
            blocks = await self._io(build_native_blocks, session, target)
            images = await self._io(self._block_images, session, blocks)
            if generation == self.render_generation and not self.disposed:
                self._native_prefetch = {key: (blocks, images)}  # one chapter ahead (images can be large)
        except Exception:
            log.debug("prefetching chapter %s failed", target, exc_info=True)

    @staticmethod
    def _block_images(session: ReaderSession, blocks: list) -> dict:
        images: dict = {}
        for block in blocks:
            if block.kind == "image" and block.src and block.src not in images:
                data = session.image_bytes(block.src)
                if data:
                    images[block.src] = data
        return images

    def _refresh_chrome(self) -> None:
        session = self.session
        if session is None:
            return
        index = self.index
        self.chrome.set_titles(session.chapter_title(index), session.plan.title)
        modes = session.available_modes(index)
        reason = "" if modes.get(rm.BILINGUAL) else (
            "Needs both versions of this chapter" if session.has_alternate else "")
        self.chrome.set_modes(modes, session.flavor, show=session.has_alternate, bilingual_reason=reason)
        percent = rm.book_percent(index, self.fraction, session.count)
        self.chrome.set_progress(index=index, total=session.count, percent=percent, page=self.page_no,
                                 count=self.page_count, paged=rm.is_paged(self.layout),
                                 show_percent=self.settings.show_progress,
                                 weights=session.chapter_weights() if rm.is_paged(self.layout) else None)
        self.chrome.set_bookmarked(self.bookmark_here() is not None)
        self._refresh_reader_actions()

    def _refresh_reader_actions(self) -> None:
        """The Settings page's reader options again (another chapter, Book Details found, a live run changed)."""
        if self.settings_page is not None:
            self.settings_page.set_actions(self.reader_actions())

    def _refresh_toc(self) -> None:
        session = self.session
        if session is None:
            return
        native = session.native_toc if self.settings.native_toc else None
        rows = toc_rows(session.titles(), session.display_numbers, session.statuses(), native)
        self.toc.set_rows(rows, self.index, native_available=bool(session.native_toc),
                          native_on=self.settings.native_toc, show_special=session.show_special)
        self._refresh_annotations()

    def _refresh_annotations(self) -> None:
        """The drawer's Bookmarks and Highlights tabs, and the bookmark icon of the page on screen."""
        prefs = self.deps.prefs
        available = prefs is not None and bool(self.bid)
        here = self.bookmark_here()
        self.toc.set_bookmarks(self.bookmarks(), here=here is not None, available=available)
        self.toc.set_highlights(self.highlights())
        self.chrome.set_bookmarked(here is not None)

    # ---- read aloud (text-to-speech; the strip and its controller: ui/reader/tts_view) -------------------

    def _make_tts(self) -> ReaderTts:
        def config_set(key: str, value: Any) -> None:
            config = self.deps.config
            if config is not None:
                try:
                    config.set(key, value)
                except Exception:
                    log.debug("saving %s failed", key, exc_info=True)

        def next_chapter() -> None:
            session = self.session
            if session is None or self.index + 1 >= session.count:
                self.tts.continue_pending = False
                self.tts.show_status("Finished the book.")
                return
            self._spawn(self.go_chapter(self.index + 1, enter=1))

        def open_keys() -> None:
            if self.deps.navigate_to is not None:
                self.deps.navigate_to(*TTS_KEYS_ROUTE)
            else:
                self.notify("Open Settings > API keys > Audio / TTS to set a voice.")

        def present_dialog(dialog: Any) -> None:
            # the "choose a voice" popup (no TTS model set): tts_view.TtsSetupDialog
            page = self.page
            if page is not None:
                page.show_dialog(dialog)

        def dismiss_dialog(dialog: Any) -> None:
            close_dialog(self.page, dialog)

        return ReaderTts(
            chapter_html=self._tts_chapter_html, resolve_audio=self._tts_resolve_audio, mark=self._tts_mark,
            clear_mark=self._tts_clear_mark, post=self._post, spawn=self._spawn, run_io=self._io,
            config_get=self._config_get, config_set=config_set, config_snapshot=self._config_snapshot,
            open_keys=open_keys, next_chapter=next_chapter, update=self._update, notify=self.notify,
            cache_dir=self.deps.cache_dir, present_dialog=present_dialog, dismiss_dialog=dismiss_dialog,
            next_chapter_html=self._tts_next_chapter_html)

    def toggle_read_aloud(self) -> None:
        """The headphones button: show (or close) the read-aloud strip."""
        if self.tts.visible:
            self.tts.close()
        else:
            self.tts.set_width(self._size()[0])   # capped and centred on a wide window
            self.tts.show_strip(True)
            self.tts.set_bottom(BOTTOM_BAR_HEIGHT)

    def _tts_chapter_html(self) -> str:
        session = self.session
        return session.chapter_html(self.index) if session is not None else ""

    def _tts_next_chapter_html(self) -> str:
        """The chapter auto-continue reads next ('' at the book's end): its first clips are generated ahead."""
        session = self.session
        if session is None or self.index + 1 >= session.count:
            return ""
        return session.chapter_html(self.index + 1)

    def _tts_resolve_audio(self, src: str) -> str:
        import tts_core

        session = self.session
        if session is None:
            return ""
        return tts_core.resolve_embedded_audio(src, list(getattr(session, "extra_image_dirs", []) or []),
                                               str(getattr(session.plan, "epub_path", "") or ""),
                                               os.path.join(self.deps.cache_dir or tempfile_dir(), "tts_audio"))

    def _tts_mark(self, text: str) -> None:
        """The paragraph being read: marked on the page and brought into view (WebView or native page)."""
        if self.renderer == "webview":
            self._spawn(self._js(f"GLRDR.ttsMark({json.dumps(text, ensure_ascii=False)})"))
        else:
            self._spawn(self.fallback.set_tts_paragraph(text))

    def _tts_clear_mark(self) -> None:
        if self.renderer == "webview":
            self._spawn(self._js("GLRDR.ttsClear()"))
        else:
            self._spawn(self.fallback.set_tts_paragraph(None))

    def _tts_chapter_changed(self) -> None:
        tts = getattr(self, "tts", None)
        if tts is not None:
            tts.chapter_changed()

    async def _js(self, script: str) -> bool:
        webview = self.webview
        if webview is None or self.renderer != "webview":
            return False
        try:
            await webview.run_javascript(script)
            return True
        except Exception as exc:
            log.debug("run_javascript failed: %s", exc)
            return False

    # ---- navigation ---------------------------------------------------------------------------------

    async def go_chapter(self, index: int, *, hint: Optional[Mapping[str, Any]] = None, last: bool = False,
                         find: Optional[Mapping[str, Any]] = None, anchor: Optional[str] = None,
                         enter: int = 0, highlight: Optional[str] = None) -> None:
        session = self.session
        if session is None or not 0 <= index < session.count:
            return
        self._release_position_hold()
        if last:
            hint = {"last": True}
        await self.render(index, hint=hint, find=find, anchor=anchor, enter=enter, highlight=highlight)

    # ---- page-turn motion ---------------------------------------------------------------------------

    def turn_ms(self) -> int:
        """One page turn's slide in ms: 0 with Aa > Layout "Page turn animation" off or Reduce motion on."""
        return rm.PAGE_TURN_MS if self.settings.page_turn and not motion.reduced() else 0

    def _turn_config(self, index: int, enter: int = 0) -> Optional[dict]:
        """The page's ``GLRDR.setTurn`` motion (paged layouts only: Scroll / Scroll all never turn)."""
        if not rm.is_paged(self.layout):
            return None
        count = self.session.count if self.session is not None else 0
        return bridge.turn_config(self.turn_ms(), enter=enter, has_next=index + 1 < count, has_prev=index > 0)

    def _apply_turn(self) -> None:
        """The switch or Reduce motion changed: the page on screen follows (no reload)."""
        if self.disposed or self.renderer != "webview" or not rm.is_paged(self.layout):
            return
        self._spawn(self._js(bridge.js_call("setTurn", {"ms": self.turn_ms()})))

    def _set_slot_motion(self, native: bool, *, enter: int = 0) -> bool:
        """The native page's chapter-turn slide on ``page_slot`` (``offset`` / ``opacity`` animations).

        The WebView page animates itself (the shell's ``setTurn``): its slot carries no animation, so
        the platform view is never wrapped in a Flutter transform. The native page always keeps the same
        animated wrappers (a changed wrapper would rebuild the list). ``enter`` != 0 puts the page off to
        that side and hidden at once (a 1 ms animation); the next call slides it in. True when it moved."""
        slot = self.page_slot
        if not native:
            slot.offset = slot.animate_offset = slot.animate_opacity = None
            slot.opacity = 1.0
            return False
        ms = self.turn_ms()
        if enter and ms:
            slot.animate_offset = ft.Animation(1, ft.AnimationCurve.LINEAR)
            slot.animate_opacity = ft.Animation(1, ft.AnimationCurve.LINEAR)
            slot.offset = ft.Offset(SLIDE_SHIFT if enter > 0 else -SLIDE_SHIFT, 0)
            slot.opacity = 0.0
            return True
        slot.animate_offset = ft.Animation(max(1, ms), ft.AnimationCurve.EASE_OUT_CUBIC)
        slot.animate_opacity = ft.Animation(max(1, ms), ft.AnimationCurve.EASE_OUT)
        slot.offset = ft.Offset(0, 0)
        slot.opacity = 1.0
        return False

    async def open_chapters(self, tab: str = TAB_CONTENTS) -> None:
        self._refresh_toc()
        self.toc.select_tab(tab)
        if self.tablet_layout():  # ☰ toggles the persistent panel on a tablet
            if tab == TAB_CONTENTS or not self.panel_open:
                self.toggle_side_panel()
            return
        view = self.view
        if view is not None:
            self._drawer_open = True  # the bars stay up while the drawer is out
            try:
                await view.show_end_drawer()
            except Exception:
                self._drawer_open = False
                log.debug("show_end_drawer failed", exc_info=True)

    def _on_drawer_dismiss(self, e: Any = None) -> None:
        self._drawer_open = False
        self._bars_touched()

    async def _close_drawer(self) -> None:
        if self.panel_open:  # the tablet panel stays open while reading
            return
        self._drawer_open = False
        view = self.view
        if view is not None:
            try:
                await view.close_end_drawer()
            except Exception:
                pass

    async def _on_toc_row(self, row: TocRow) -> None:
        await self._close_drawer()
        await self.go_chapter(row.chapter, anchor=row.fragment or None)

    def _on_native_toc(self, value: bool) -> None:
        self._apply_settings({"native_toc": bool(value)}, SCOPE_ALL)
        self._refresh_toc()

    def _on_special_files(self, value: bool) -> None:
        config = self.deps.config
        if config is not None:
            try:
                config.set_many({SPECIAL_FILES_KEY: bool(value)})
            except Exception:
                log.exception("saving %s failed", SPECIAL_FILES_KEY)
        session = self.session
        if session is None:
            return
        session.show_special = bool(value)
        session.dual_cache.clear()
        self._spawn(self._reload_keeping_position())

    async def _reload_keeping_position(self) -> None:
        session = self.session
        if session is None:
            return
        href = session.filenames[self.index] if self.index < len(session.filenames) else ""
        hint = rm.capture_hint(self.page_no, self.page_count)
        self._set_loading("Loading book…")
        builder, self.builder = self.builder, None
        if builder is not None:
            builder.close()
        try:
            await self._io(session.load)
        except Exception as exc:
            self._show_error(str(exc))
            return
        self._set_loading(None)
        index = session.filenames.index(href) if href in session.filenames else min(self.index, session.count - 1)
        self._refresh_toc()
        await self.render(index, hint=hint)

    def _on_mode(self, mode: str) -> None:
        self._spawn(self.set_mode(mode))

    async def set_mode(self, mode: str) -> None:
        """Original / Translated / Bilingual; the position survives with the page hint.

        One switch at a time (desktop ``_raw_toggle_in_flight``): a tap while a switch loads (a large
        raw EPUB takes seconds on a phone) snaps the segment back to the flavour being loaded. A switch
        that cannot load the other version keeps the one on screen and says so (desktop
        ``_restore_raw_toggle_value``)."""
        session = self.session
        if session is None:
            return
        if self._mode_busy:
            self._refresh_chrome()
            return
        if mode == session.flavor:
            return
        if not session.available_modes(self.index).get(mode):
            self._refresh_chrome()
            return
        hint = rm.capture_hint(self.page_no, self.page_count) if rm.is_paged(self.layout) else \
            {"fraction": self.fraction, "last": False}
        href = session.filenames[self.index] if self.index < len(session.filenames) else ""
        previous = session.flavor
        self._mode_busy = True
        try:
            if not await self._switch_flavor(session, mode, previous):
                return
            if self.disposed or session is not self.session:
                return
            index = session.filenames.index(href) if href in session.filenames else min(self.index, session.count - 1)
            self._refresh_toc()
            await self.render(index, hint=hint)
            if not self.disposed and session is self.session:
                self.save_position()
        finally:
            self._mode_busy = False
            if not self.disposed and session is self.session:
                self._refresh_chrome()  # the segment shows the flavour on screen (Dart moved it on the tap)

    async def _switch_flavor(self, session: ReaderSession, mode: str, previous: str) -> bool:
        """``session.set_flavor`` on the io pool. When it fails (the other EPUB does not load), the
        session goes back to ``previous``: ``set_flavor`` names the new flavour before it loads, and
        the page would say Original / Bilingual over the translated text. False after a failure."""
        try:
            await self._io(session.set_flavor, mode)
            return True
        except Exception as exc:
            log.exception("switching the reader flavour failed")
            if session.flavor != previous:
                try:  # the session's own switch puts the previous EPUB back (cached)
                    await self._io(session.set_flavor, previous)
                except Exception:
                    log.exception("restoring the reader flavour failed")
                    session.flavor = previous
            self.notify(f"Could not switch: {exc}")
            return False

    # ---- page events ------------------------------------------------------------------------------

    def _on_console(self, e: Any) -> None:
        payload = bridge.parse_console_message(getattr(e, "message", ""))
        if payload is None:
            return
        payload["_channel"] = "console"
        self.console_ok = True
        # The console channel works: every new page (the shell starts each one on both
        # channels) is switched to console-only on its first event.
        if self.http_off_doc != self.current_doc:
            self.http_off_doc = self.current_doc
            self._spawn(self._js(bridge.js_call("httpOff")))
        self.handle_payload(payload)

    def on_http_event(self, payload: dict) -> None:
        """``ReaderServer`` event callback (server thread)."""
        self._post(self.handle_payload, payload)

    def _on_web_error(self, e: Any) -> None:
        """A resource failed. When the page itself never reported in (cleartext to 127.0.0.1
        blocked, a broken WebView), switch to the native reader; a missing image does not."""
        log.warning("reader WebView resource error: %s", getattr(e, "data", e))
        if self.renderer != "webview" or self.console_ok or self._web_error_check is not None:
            return
        doc = self.current_doc

        async def check() -> None:
            try:
                await asyncio.sleep(WEB_ERROR_GRACE)
                server = self.deps.server
                heard = self.console_ok or (server is not None and server.events_received > 0)
                if (not heard and not self.disposed and self.renderer == "webview" and self.state == "ready"
                        and self.current_doc == doc):
                    self.renderer = "native"
                    self.notify("The page view is unavailable here; using the lightweight reader")
                    await self.render(self.index, hint={"fraction": self.fraction})
            finally:
                self._web_error_check = None

        self._web_error_check = self._spawn(check())

    def handle_payload(self, payload: Mapping[str, Any]) -> Optional[bridge.ReaderEvent]:
        event = bridge.normalize_event(payload)
        if event is None or self.disposed:
            return None
        if not self.deduper.accept(event):
            return None
        self.events.append(event)
        del self.events[:-200]
        kind = event.type
        if kind in ("page", "scroll", "edge", "pinch", "sel", "selrect"):
            self._bars_touched()  # reading restarts the bars' hide wait
        if kind == "page" and event.page or kind == "scroll" and (event.fraction or 0) > 0:
            self._release_position_hold()  # the reader paged / scrolled away from the start
        if kind == "ready":
            self._mark_redacted()
        if kind in ("ready", "page"):
            if event.count is not None:
                self.page_count = event.count
            if event.page is not None:
                self.page_no = event.page
            if rm.is_paged(self.layout) and self.page_count:
                hint = rm.capture_hint(self.page_no, self.page_count)
                self.fraction, self.last_page = hint["fraction"], hint["last"]
            elif event.fraction is not None:
                self.fraction = event.fraction
            self._note_scroll_all(event)
            self._refresh_chrome()
            self.schedule_position_save()
        elif kind == "scroll":
            if event.fraction is not None:
                self.fraction = event.fraction
            self._note_scroll_all(event)
            self._refresh_chrome()
            self.schedule_position_save()
        elif kind == "edge":
            # only the chapter on screen turns: a second swipe on the outgoing page (its chapter, until the
            # next page replaces it) must not turn again from the chapter that is already loading
            if event.chapter is None or event.chapter == self.index:
                self._turn_chapter(event.direction)
        elif kind == "tap":
            if self.selection.visible:
                self.selection.hide()
                self._bars_touched()
            else:
                self._toggle_bars()
        elif kind == "sel":
            self._on_selection(event)
        elif kind == "selrect":
            self._selection_rect = event.rect
            lines = event.raw.get("lines")
            self._selection_lines = [str(line) for line in lines] if isinstance(lines, list) else []
            if self.selection.visible and event.rect is not None:
                self.selection.min_top = self._page_insets()[1]
                self.selection.place(self._stack_rect(event.rect), self._size()[1], self._stack_width())
        elif kind == "pinch":
            for _ in range(abs(event.step)):
                self._on_pinch_step(1 if event.step > 0 else -1)
            if event.ended:
                self._on_pinch_end()
        elif kind == "link":
            self._on_link(event.href, event.external)
        elif kind == "img":
            self._spawn(self._show_image(event.href))
        elif kind == "hl":
            self._on_page_highlight(event)
        elif kind == "hltap":
            self.edit_highlight(str(event.raw.get("id") or ""))
        elif kind == "hlmiss":
            self.notify(HIGHLIGHT_MISSING)
        elif kind == "found" and event.ok is False:
            self.notify("The match could not be highlighted on this page")
        elif kind == "err":
            log.info("reader page script error: %s", event.text)
        return event

    def _note_scroll_all(self, event: bridge.ReaderEvent) -> None:
        if self.layout != rm.LAYOUT_ALL or event.chapter is None or self.session is None:
            return
        if 0 <= event.chapter < self.session.count and event.chapter != self.index:
            self.index = event.chapter
            self.toc.set_current(self.index)
        if event.chapter_fraction is not None:
            self.fraction = event.chapter_fraction

    def _on_selection(self, event: bridge.ReaderEvent) -> None:
        text = event.text.strip()
        if not text:
            self.selection.hide()
            self._selection_lines = []
            return
        session = self.session
        original = session is not None and session.flavor == rm.ORIGINAL
        self.selection.min_top = self._page_insets()[1]
        platform = str(getattr(getattr(self.page, "platform", None), "value", getattr(self.page, "platform", None)) or "")
        self.selection.show(text, original_mode=original, target_language=self._target_language(),
                            rect=self._stack_rect(self._selection_rect), height=self._size()[1],
                            width=self._stack_width(),
                            above=platform.lower() in ("windows", "macos", "linux"))  # a phone's own toolbar is there

    def _mark_redacted(self, redraw: bool = False) -> None:
        """Mark the words Auto Redaction hides from the AI on the page (``redraw``: the native page too, which
        otherwise takes them with its next chapter)."""
        import auto_redaction

        words = auto_redaction.marked_words({key: self._config_get(key) for key in (
            auto_redaction.WORDS_KEY, auto_redaction.ENABLED_KEY)})
        changed, self.fallback.redacted_words = words != self.fallback.redacted_words, words
        if self.renderer == "webview":
            if words or changed:
                self._spawn(self._js(bridge.js_call("redacted", words)))
        elif redraw and changed:
            self.fallback.redraw()

    def _target_language(self) -> str:
        return str(self._config_get("output_language", "English") or "English").strip() or "English"

    def _on_link(self, href: str, external: bool) -> None:
        if not href:
            return
        if external:
            self._spawn(self._confirm_external_link(href))
            return
        if href.startswith("#"):
            self._spawn(self._js(bridge.js_call("anchor", href[1:])))
            return
        session = self.session
        if session is None:
            return
        path, _sep, fragment = href.partition("#")
        name = os.path.basename(path.replace("\\", "/")).lower()
        if name.startswith("response_"):
            name = name[len("response_"):]
        stem = os.path.splitext(name)[0]
        for index, filename in enumerate(session.filenames):
            if filename == name or os.path.splitext(filename)[0] == stem:
                self._spawn(self.go_chapter(index, anchor=fragment or None))
                return

    async def _confirm_external_link(self, href: str) -> bool:
        """A book's external link opens only for http(s) / mailto and only after the reader says so:
        the page cannot open a URL by itself (U5 review)."""
        url = str(href or "").strip()
        scheme = url.split(":", 1)[0].lower() if ":" in url else ""
        if scheme not in ("http", "https", "mailto"):
            self.notify("This link cannot be opened")
            return False
        if not await self._confirm(OPEN_LINK_TITLE, url):
            return False
        self._open_url(url)
        return True

    async def _show_image(self, src: str) -> None:
        if not src:
            return
        server = self.deps.server
        data: Optional[bytes] = None
        if server is not None and "/img/" in src:
            found = await self._io(server.image, src.rsplit("/img/", 1)[1].split("?", 1)[0])
            data = found[0] if found else None
        elif self.session is not None:
            data = await self._io(self.session.image_bytes, src)
        if data:
            await self.view_image(data)

    def _image_viewer_open(self) -> bool:
        viewer = self.image_viewer
        views = getattr(self.page, "views", None) or []
        return viewer is not None and any(v is viewer.view for v in views)

    async def view_image(self, data: bytes) -> Any:
        """A page image full screen: the app's MediaViewer (black, pinch zoom and pan, double tap to zoom,
        ✕ Close, Save to… / Share) pushed over the Reader with the shell's overlay stack, so Android back
        and the iOS back gesture close it first and the Reader underneath keeps its page, scroll position
        and chrome. The bytes go to a cache file first (the viewer, Save and Share work on files). A
        second request while it is open (a double tap right after a pinch) is ignored."""
        if self.disposed or self._image_viewer_open():
            return None
        push = self.deps.push_overlay
        if push is None:
            log.info("reader: no overlay stack for the image viewer")
            return None
        path = await self._io(image_cache_file, data, self.deps.cache_dir)
        if not path:
            self.notify(IMAGE_UNAVAILABLE)
            return None
        if self.disposed or self._image_viewer_open():
            return None
        from glossarion_mobile.ui.screens.files import open_media_viewer

        viewer = open_media_viewer(path, push_overlay=push, pop_overlay=self._close_image_viewer,
                                   files=self.deps.files, page=self.page, notify=self.deps.notify,
                                   tablet=self.tablet_layout(), spawn=self._spawn)
        self.image_viewer = viewer
        return viewer

    def _close_image_viewer(self, view: Any) -> None:
        """✕ Close: pop the viewer unless Android back already did (popping again would leave the Reader)."""
        views = getattr(self.page, "views", None) or []
        if not any(v is view for v in views):
            return
        if self.deps.pop_overlay is not None:
            self.deps.pop_overlay()

    def _turn_chapter(self, direction: int) -> None:
        """Past the last page: the next chapter; before the first: the previous chapter's last page
        (the page's ``edge`` event and the native reader's edge taps; desktop
        ``_advance_paginated_next`` / ``_prev_chapter``)."""
        if direction > 0 and self.session is not None and self.index + 1 < self.session.count:
            self._spawn(self.go_chapter(self.index + 1, enter=1))
        elif direction < 0 and self.index > 0:
            self._spawn(self.go_chapter(self.index - 1, last=True, enter=-1))

    # ---- fallback events ---------------------------------------------------------------------------

    def _on_fallback_tap(self, zone: str) -> None:
        if self.selection.visible:  # a tap beside the menu closes it, as on the page view
            self.selection.hide()
            return
        if zone == "centre" or not self.settings.tap_zones:
            self._toggle_bars()
            return
        self._bars_touched()
        self._spawn(self._fallback_page(-1 if zone == "prev" else 1))

    async def _fallback_page(self, direction: int) -> None:
        """An edge tap in the native reader scrolls a screen; at the end (start) of the chapter it
        turns to the next (previous) chapter like the page's ``edge`` event."""
        index, generation = self.index, self.render_generation
        if self.fallback_generation != generation:
            return  # the next chapter is still being drawn: a second quick tap must not skip it
        result = await self.fallback.page_by(direction)
        if (result != PAGE_EDGE or self.disposed or self.renderer != "native" or self.index != index
                or self.render_generation != generation):
            return  # it scrolled, or the reader moved on while the list was checked
        self._turn_chapter(direction)

    def _on_fallback_scroll(self, fraction: float) -> None:
        self.selection.hide()  # its paragraph moved away from it
        self._bars_touched()
        self.fraction = fraction
        if fraction and fraction > 0:
            self._release_position_hold()
        self.schedule_position_save()

    def _on_paragraph(self, text: str) -> None:
        """A long press (a right click with a mouse) on a paragraph of the lightweight reader: the selection menu at
        that point, with the paragraph marked as what it is for."""
        session = self.session
        extra = []
        for hid in self.fallback.paragraph_highlights:  # the highlights already on this paragraph
            entry = self._find_highlight(hid)
            if entry is not None:
                extra.append((f"Edit highlight \u201c{highlight_snippet(entry, 24)}\u201d", ft.Icons.EDIT,
                              lambda h=hid: self._edit_from_menu(h)))
        self._bars_touched()
        self._selection_lines = text.splitlines()
        width, height = self._stack_width(), self._size()[1]
        point = self.fallback.paragraph_point
        rect = (point[0] / width, (point[1] - 12) / height, 0.0, 24 / height) if point is not None else None
        self.selection.min_top = self._page_insets()[1]
        self.selection.show(text, original_mode=session is not None and session.flavor == rm.ORIGINAL,
                            target_language=self._target_language(), rect=rect, height=height, width=width,
                            above=True, extra=extra)

    def _edit_from_menu(self, hid: str) -> None:
        self.selection.hide()
        self.edit_highlight(hid)

    # ---- pinch / Aa ------------------------------------------------------------------------------------

    def _on_pinch_step(self, step: int) -> None:
        size = rm.clamp_font_size(self.settings.font_size + (1 if step > 0 else -1))
        if size == self.settings.font_size:
            return
        haptics = self.deps.haptics
        if haptics is not None:
            try:
                haptics.fire("selection_click")
            except Exception:
                pass
        self._apply_settings({"font_size": size}, self._pending_scope or SCOPE_ALL, save=False)
        if self.aa_sheet is not None:
            self.aa_sheet.apply_settings(self.settings)

    def _on_pinch_end(self) -> None:
        self._schedule_style_save({"font_size": self.settings.font_size}, self._default_scope())

    def keyboard_font_size(self, step: int) -> int:
        """Hardware keyboard Ctrl+= / Ctrl+- / Ctrl+0 (``ui.keyboard``): one Aa size step, or the
        default size for 0; applied and saved like Aa (same scope rule). Returns the new size."""
        size = rm.clamp_font_size(rm.DEFAULTS["font_size"] if step == 0 else self.settings.font_size + step)
        if size != self.settings.font_size:
            self._apply_settings({"font_size": size}, self._default_scope())
            if self.aa_sheet is not None:
                self.aa_sheet.apply_settings(self.settings)
        return size

    def _default_scope(self) -> str:
        return SCOPE_BOOK if self.settings.overridden else SCOPE_ALL

    def toggle_aa(self) -> None:
        """The settings icon: open the panel, or close it when it is open."""
        if self.aa_sheet is not None:
            self.close_aa()
        else:
            self.open_aa()

    def toggle_more(self, kind: str = "more") -> None:
        """⋮ ("more": bookmark, read aloud, settings) and the mode button ("mode": Original / Translated /
        Bilingual): a small card in the settings panel's place under the top bar, top right; a tap outside or on a
        row closes it, and the same button again too."""
        if getattr(self, "more_open", False):
            same = getattr(self, "more_kind", "more") == kind
            self.close_more()
            if same:
                return
        if self.aa_sheet is not None:
            self.close_aa()
        self.more_kind = kind
        insets = self._system_insets()
        slot = self.settings_slot
        slot.content = self.chrome.menu_card(kind)
        slot.top = insets[1] + TOP_BAR_HEIGHT + 4
        slot.right = 8 + insets[2]
        slot.left = None
        slot.visible = True
        self.settings_scrim.visible = True
        self.more_open = True
        self.chrome.menu_open = True
        self._update(self.settings_scrim, slot)

    def close_more(self) -> None:
        if not getattr(self, "more_open", False):
            return
        self.more_open = False
        self.chrome.menu_open = False
        self.settings_slot.visible = False
        self.settings_slot.content = None
        self.settings_scrim.visible = False
        self._update(self.settings_scrim, self.settings_slot)
        self._bars_touched()

    def open_aa(self) -> None:
        """The settings panel under the top bar, top right (most of the width on a phone); the page stays
        undimmed behind it and a tap outside closes it (``settings_scrim``)."""
        if self.aa_sheet is not None:
            return
        self.close_more()   # the ⋮ card shares the slot
        width, height = self._size()
        insets = self._system_insets()
        top = insets[1] + TOP_BAR_HEIGHT + 4
        wide = width >= PANEL_WIDTH + 32
        book_css = self.builder.book_css() if self.builder is not None else ""
        sheet = AaSheet(self.settings, self.themes, scope=self._current_scope(),
                        double_allowed=rm.double_page_allowed(width, height),
                        on_change=lambda changes, scope: self._on_panel_change(changes, scope),
                        width=PANEL_WIDTH if wide else None,
                        max_height=max(240.0, height - top - 24 - insets[3]),
                        presets=rm.style_preset_choices(self._config_snapshot()),
                        has_book_style=bool(book_css), book_colours=rm.page_colours(book_css),
                        on_brightness=self._on_brightness if self._brightness_service() is not None else None,
                        card_width=PANEL_WIDTH if wide else width - 16 - insets[0] - insets[2],
                        recent=self._recent_styles(), on_themes=lambda: self.open_themes_page(),
                        on_all_settings=lambda: self.open_settings_page())
        sheet.set_colours(*self.chrome.colours, self._palette, dark=self._palette_dark)
        self.aa_sheet = sheet
        slot = self.settings_slot
        slot.content = sheet.container
        slot.top = top
        slot.right = 8 + insets[2]
        slot.left = None if wide else 8 + insets[0]
        slot.visible = True
        self.settings_scrim.visible = True
        self._update(self.settings_scrim, slot)
        if sheet.brightness_row is not None:
            self._spawn(self._show_brightness(sheet))

    def _brightness_service(self) -> Any:
        """Flet's ``ScreenBrightness`` service on Android / iOS (the app's window brightness: no permission, no
        native code of ours), else None: the panel then has no Brightness row."""
        platform = getattr(getattr(self.page, "platform", None), "value", None)
        if platform not in ("android", "ios") or getattr(self.page, "web", False):
            return None
        if self._screen_brightness is None:
            try:
                self._screen_brightness = ft.ScreenBrightness()
            except Exception:
                log.debug("screen brightness unavailable", exc_info=True)
                return None
        return self._screen_brightness

    async def _show_brightness(self, sheet: AaSheet) -> None:
        """The slider starts at the brightness in use."""
        service = self._screen_brightness
        try:
            value = float(await service.get_application_screen_brightness())
        except Exception:
            log.debug("reading the screen brightness failed", exc_info=True)
            return
        if self.aa_sheet is sheet and sheet.brightness_row is not None:
            sheet.brightness_slider.value = max(0.05, min(1.0, value))
            self._update(sheet.brightness_slider)

    def _on_brightness(self, value: float) -> None:
        service = self._screen_brightness
        if service is None:
            return
        self._brightness_set = True
        self._spawn(service.set_application_screen_brightness(max(0.05, min(1.0, float(value)))))

    def _reset_brightness(self) -> None:
        """Leaving the Reader gives the system's brightness back."""
        service = self._screen_brightness
        if service is None or not self._brightness_set:
            return
        self._brightness_set = False
        try:
            self._spawn(service.reset_application_screen_brightness())
        except Exception:
            log.debug("resetting the screen brightness failed", exc_info=True)

    def close_aa(self) -> None:
        if getattr(self, "more_open", False):   # the scrim's tap closes the ⋮ card too
            self.close_more()
        if self.aa_sheet is None:
            return
        self.aa_sheet = None
        self.settings_slot.visible = False
        self.settings_slot.content = None
        self.settings_scrim.visible = False
        self._update(self.settings_scrim, self.settings_slot)
        self._bars_touched()

    def _on_panel_change(self, changes: Mapping[str, Any], scope: str) -> None:
        self._apply_settings(changes, scope)

    def _settings_applied(self, cleaned: Mapping[str, Any]) -> None:
        """After a change: remember the circle picked (the card's recent circles), restart or stop the bars' hide
        wait for a new "Hide bars after", and show the new values on every open settings surface."""
        if self.disposed:
            return
        settings = self.settings
        if cleaned.get("style_preset"):
            self._remember_style(rm.style_token("p", str(cleaned["style_preset"])))
        elif "theme" in cleaned and not settings.follow_app_theme and 0 <= settings.theme < len(self.themes):
            name = str(self.themes[settings.theme].get("name") or f"Theme {settings.theme + 1}")
            self._remember_style(rm.style_token("t", name))
        if "hide_bars_after" in cleaned:
            self._bars_touched()
        self._refresh_surfaces()

    def _refresh_surfaces(self) -> None:
        """The settings card, the Settings page and the Themes page show the settings in use."""
        if self.aa_sheet is not None:
            self.aa_sheet.apply_settings(self.settings, themes=self.themes, recent=self._recent_styles(),
                                         scope=self.scope)
        if self.settings_page is not None:
            self.settings_page.apply_settings(self.settings, theme_name=self._theme_name(), scope=self.scope)
            self._refresh_reader_actions()
        if self.themes_page is not None:
            self.themes_page.apply(self.settings, self.themes)

    def _theme_name(self) -> str:
        """The Settings page's Themes row subtitle: the style or colour theme in use."""
        settings = self.settings
        if settings.style_preset:
            return f"Style: {settings.style_preset}"
        name = str(rm.theme_for(self.themes, settings, app_dark=self._app_dark()).get("name") or "")
        return f"{name} · follows the app theme" if settings.follow_app_theme else name

    # ---- the card's recent circles ------------------------------------------------------------------------

    def _recent_styles(self) -> list:
        """The circles picked last (``style_token``s, newest first): Prefs ``reader_prefs["recent_styles"]``."""
        if self.deps.prefs is None:
            return list(self._recent_mem)
        value = self._reader_prefs().get(rm.RECENT_STYLES_KEY)
        return [str(v) for v in value if isinstance(v, str)] if isinstance(value, (list, tuple)) else []

    def _remember_style(self, token: str) -> None:
        recent = rm.remember_style(self._recent_styles(), token)
        self._recent_mem = recent
        prefs = self.deps.prefs
        if prefs is None:
            return
        data = self._reader_prefs()
        if data.get(rm.RECENT_STYLES_KEY) == recent:
            return
        data[rm.RECENT_STYLES_KEY] = recent
        try:
            prefs.set(MOBILE_PREFS_KEY, data)
        except Exception:
            log.exception("saving the recent reader styles failed")

    # ---- the bars' auto-hide ---------------------------------------------------------------------------------

    def set_bars(self, visible: bool) -> None:
        """Show or hide the top and bottom bars; shown, they hide again after "Hide bars after"."""
        self.chrome.set_visible(visible)
        if visible:
            self._bars_touched()
        else:
            self._cancel_hide()

    def _toggle_bars(self) -> None:
        """A centre tap."""
        self.set_bars(not self.chrome.visible)

    def _bars_touched(self, *_args: Any) -> None:
        """Something was touched (a bar button, the page, a page turn): the hide wait starts again."""
        if self.disposed or not self.chrome.visible:
            return
        delay = self.settings.hide_bars_after
        if not delay:
            self._cancel_hide()
            return
        self._hide_deadline = time.monotonic() + delay
        task = self._hide_task
        if task is None or (callable(getattr(task, "done", None)) and task.done()):
            self._hide_task = self._spawn(self._hide_loop())

    def _cancel_hide(self) -> None:
        task, self._hide_task = self._hide_task, None
        if task is not None and callable(getattr(task, "done", None)) and not task.done():
            task.cancel()

    def _dialog_open(self) -> bool:
        """A sheet or dialog is up over the page (``page.show_dialog``)."""
        dialogs = getattr(getattr(self.page, "_dialogs", None), "controls", None)
        try:
            return any(getattr(dialog, "open", False) for dialog in dialogs or ())
        except Exception:
            return False

    def _bars_held(self) -> bool:
        """The bars stay up while the reader is busy with them or with anything over the page: the ⋮ menu, the
        settings card, a Settings / Themes / Search page, the chapters drawer (phones: the tablet's side panel stays
        open while reading, so it holds nothing), a selection, a slider being dragged, a sheet or dialog, a page image
        full screen, another screen over the Reader (Book Details), or a page still loading."""
        chrome = self.chrome
        return bool(self._covered or self.aa_sheet is not None or self.pages or chrome.menu_open or chrome.slider_dragging
                    or self._drawer_open or self.selection.visible
                    or self.image_viewer is not None or self.state != "ready" or self._dialog_open())

    async def _hide_loop(self) -> None:
        """Hide the bars once nothing touched them for "Hide bars after". Checks every ``HIDE_POLL_SECONDS``
        (``poll_sleep``: parked while the app is in the background); while something holds the bars up the wait
        starts again, so they get the full time after it closes, and after the app comes back."""
        while not self.disposed and self.chrome.visible and self.state != "error":
            delay = self.settings.hide_bars_after
            if not delay:
                break
            now = time.monotonic()
            if self._bars_held():
                self._hide_deadline = now + delay
            elif now >= self._hide_deadline:
                self._hide_task = None
                self.chrome.set_visible(False)
                return
            wait = max(0.01, min(HIDE_POLL_SECONDS, self._hide_deadline - now))
            if await poll_sleep(self.page, wait):
                self._hide_deadline = time.monotonic() + delay  # back from the background: the full time again
        self._hide_task = None

    # ---- full-screen pages (Settings, Themes, Search) -----------------------------------------------------

    def push_page(self, page: ReaderPage) -> ReaderPage:
        """Show ``page`` over the Reader (on top of any page already open); the settings card closes."""
        self.close_aa()
        if page in self.pages:
            self.pages.remove(page)
        self.pages.append(page)
        surface, _dark = self._page_surface()
        page.set_colours(surface, self._palette, dark=self._palette_dark)
        self.page_layer.content = page.control
        self.page_layer.visible = True
        self._update(self.page_layer)
        return page

    def close_page(self, page: Optional[ReaderPage] = None) -> bool:
        """Take ``page`` (the top one by default) off; the one under it, else the Reader, shows again."""
        if not self.pages:
            return False
        if page is None or page not in self.pages:
            page = self.pages[-1]
        self.pages.remove(page)
        page.did_close()
        if page is self.settings_page:
            self.settings_page = None
            self._drop_app_rows()
        if page is self.themes_page:
            self.themes_page = None
        if page is self.search_page:
            self.search_page = None
        top = self.pages[-1] if self.pages else None
        self.page_layer.content = top.control if top is not None else None
        self.page_layer.visible = top is not None
        self._update(self.page_layer)
        self._bars_touched()
        return True

    def _close_pages(self) -> None:
        while self.pages:
            self.close_page()

    def open_settings_page(self) -> ReaderSettingsPage:
        """⋮ › Settings (and the card's "All settings"): the Reader's full-screen Settings page."""
        if self.settings_page is not None and self.settings_page in self.pages:
            return self.push_page(self.settings_page)
        page = ReaderSettingsPage(
            self.settings, scope=self._current_scope(),
            on_change=lambda changes, scope: self._apply_settings(changes, scope),
            on_scope=self._on_scope, on_close=self.close_page, actions=self.reader_actions(),
            lightweight_reason=None if self._webview_ok() else PAGE_VIEW_REASON,
            extra_families=[family for family, _path in self.custom_families],
            on_themes=lambda: self.open_themes_page(), theme_name=self._theme_name(),
            app_rows=self._app_setting_rows(), page=self.page)
        self.settings_page = page
        return self.push_page(page)

    def open_themes_page(self, tab: Optional[str] = None) -> ThemesPage:
        """The card's ⋯ (and Settings › Themes): colour themes, the reader's own themes, interactive styles."""
        if self.themes_page is not None and self.themes_page in self.pages:
            if tab:
                self.themes_page.select_tab(tab)
            return self.push_page(self.themes_page)
        book_css = self.builder.book_css() if self.builder is not None else ""
        page = ThemesPage(self.settings, self.themes, builtin_count=len(self.builtin_themes),
                          presets=rm.style_preset_choices(self._config_snapshot()),
                          book_colours=rm.page_colours(book_css),
                          on_change=lambda changes: self._apply_settings(changes, self._current_scope()),
                          on_custom=self._store_custom_themes, on_remove=self._remove_custom_theme,
                          on_reset=self.reset_themes, on_close=self.close_page,
                          page=self.page, tab=tab or TAB_COLOURS)
        page.sheet_colours = self._sheet_colours()
        self.themes_page = page
        return self.push_page(page)

    def _store_custom_themes(self, stored: list) -> None:
        """The Themes page changed the reader's own themes: config ``epub_reader_custom_themes`` (in config.json,
        so the config backups keep it), then the theme list, the page and every settings surface."""
        config = self.deps.config
        if config is not None:
            try:
                config.set_many({rm.CUSTOM_THEMES_KEY: list(stored)})
            except Exception:
                log.exception("saving the custom reader themes failed")
        self.themes = rm.theme_list(self.builtin_themes, stored)
        if self.settings.theme >= len(self.themes):
            self._apply_settings({"theme": 0}, self._current_scope())
        self._paint_background()
        self._restyle_page()
        self._refresh_surfaces()

    def _remap_theme_choices(self, remap: Callable[[int], int]) -> None:
        """The theme list changed under the stored choices (they are list indexes): ``remap`` every one of them,
        All books (config ``epub_reader_theme``), every book's This book override (Prefs ``reader_book_settings``)
        and the settings in use, whatever the scope in use."""
        if self._style_handle is not None:  # a pending save writes the old index: write it first
            self._style_handle.cancel()
        self._flush_style()
        config = self.deps.config
        key = rm.CONFIG_KEYS["theme"]
        if config is not None:
            stored = self._config_get(key, 0)
            moved = remap(stored)
            if moved != stored:
                try:
                    config.set_many({key: moved})
                except Exception:
                    log.exception("moving the reader theme failed")
        prefs = self.deps.prefs
        books = self._prefs_get(BOOK_SETTINGS_PREF, {}) if prefs is not None else {}
        for bid, entry in list(books.items()) if isinstance(books, Mapping) else ():
            if not isinstance(entry, Mapping) or "theme" not in entry:
                continue
            moved = remap(entry["theme"])
            if moved == entry["theme"]:
                continue
            try:
                setter = getattr(prefs, "set_reader_book_settings", None)
                if callable(setter):
                    setter(str(bid), {**entry, "theme": moved})
                else:
                    books = dict(books)
                    books[bid] = {**entry, "theme": moved}
                    prefs.set(BOOK_SETTINGS_PREF, books)
            except Exception:
                log.exception("moving a book's reader theme failed")
        self.settings = self.settings.with_changes(theme=remap(self.settings.theme))

    def _remove_custom_theme(self, index: int) -> None:
        """Themes › Delete: the stored choices of the later themes move down one place; the deleted one's go back to
        the first theme (``model.shift_theme_index``). The Themes page then stores the shorter list."""
        self._remap_theme_choices(lambda value: rm.shift_theme_index(value, index))

    def reset_themes(self) -> None:
        """Themes › Reset: the first built-in theme, the Default style, Follow app theme off, no themes of one's own
        (every book that used one goes back to the first theme) and no recent circles."""
        self._apply_settings({"theme": 0, "style_preset": "", "follow_app_theme": False}, self._current_scope())
        builtin = len(self.builtin_themes)

        def builtin_only(value: Any) -> int:
            try:
                value = int(value)
            except (TypeError, ValueError):
                return 0
            return value if 0 <= value < builtin else 0

        self._remap_theme_choices(builtin_only)
        self._recent_mem = []
        prefs = self.deps.prefs
        if prefs is not None:
            data = self._reader_prefs()
            if data.pop(rm.RECENT_STYLES_KEY, None) is not None:
                try:
                    prefs.set(MOBILE_PREFS_KEY, data)
                except Exception:
                    log.exception("clearing the recent reader styles failed")
        self._store_custom_themes([])

    # ---- the app's Reader settings on the Settings page ------------------------------------------------------

    def _app_setting_rows(self) -> list:
        """Settings › Reader & Library › Reader's own rows (``settings.tiles.make_tile``, the same tiles the
        Settings section shows) for the Settings page; a change there applies to this Reader too. Empty when the
        app's settings are not available (tests, a build without the schema)."""
        self._drop_app_rows()
        getter = (self.deps.extras or {}).get("settings_ctx")
        try:
            ctx = getter() if callable(getter) else getter
        except Exception:
            ctx = None
        schema = getattr(ctx, "schema", None)
        if ctx is None or not getattr(schema, "available", False):
            return []
        try:
            from glossarion_mobile.ui.settings.tiles import EffectiveConfig, listed_setting, make_tile

            section = schema.section(APP_READER_SECTION)
            if section is None:
                return []
            config = EffectiveConfig(ctx.store)
            tiles = [make_tile(spec, ctx, config=config) for spec in schema.specs_for(section)
                     if listed_setting(ctx, spec)]
            self._app_unsub = ctx.store.observe_all(lambda key, value: ctx.on_ui(self._on_app_setting, key))
        except Exception:
            log.exception("building the Reader settings rows failed")
            return []
        self._app_rows = tiles
        return [tile.control for tile in tiles]

    def _on_app_setting(self, key: str) -> None:
        """A row on the Settings page (or anything else) changed an app setting: the tiles show it, and a reader
        setting this book does not override applies at once."""
        if self.disposed:
            return
        for tile in self._app_rows:
            try:
                tile.refresh()
            except Exception:
                log.debug("refreshing a Reader settings row failed", exc_info=True)
        name = next((n for n, k in rm.CONFIG_KEYS.items() if k == key), None)
        if name is None or name in self.settings.overridden:
            return
        value = rm.coerce_setting(name, self._config_get(key, rm.DEFAULTS.get(name)), max(1, len(self.themes)))
        if value != getattr(self.settings, name, None):
            self._apply_settings({name: value}, SCOPE_ALL, save=False)

    def _drop_app_rows(self) -> None:
        unsub, self._app_unsub = self._app_unsub, None
        if unsub is not None:
            try:
                unsub()
            except Exception:
                pass
        self._app_rows = []

    async def load_custom_fonts(self) -> list:
        """Aa › Text families from the Converter's "Load Font…" folder (``compile_model.custom_fonts_dir``,
        the folder the EPUB compiler mirrors fonts from), served by ReaderServer as ``@font-face``."""
        def scan() -> list:
            from glossarion_mobile.ui.tools.compile_model import custom_fonts_dir

            return rm.custom_font_families(custom_fonts_dir())

        try:
            families = await self._io(scan)
        except Exception:
            log.debug("custom font scan failed", exc_info=True)
            families = []
        self.custom_families = list(families or [])
        server = self.deps.server
        faces: dict = {}
        register = getattr(server, "register_font", None) if server is not None else None
        if callable(register):
            for family, path in self.custom_families:
                try:
                    faces[family] = register(path)
                except Exception:
                    log.debug("registering font %s failed", family, exc_info=True)
        self.font_faces = faces
        return self.custom_families

    def text_size_hint(self) -> bool:
        """UI_SPEC §7.5: at >= 160 % effective text size, say once that page text follows Aa (the OS
        text scale does not resize the page)."""
        if self.scale_hint_shown:
            return False
        from glossarion_mobile.ui import tokens as ui_tokens
        from glossarion_mobile.ui.text_scale import effective

        state = (self.deps.extras or {}).get("state")
        if effective(state) < ui_tokens.COMPACT_TEXT_SCALE:
            return False
        self.scale_hint_shown = True  # no text-size snackbar (owner 2026-10-20); Aa is in the chrome
        return True

    def _current_scope(self) -> str:
        """Where changes go: the one picked on the Settings page this time, else This book when the book has its
        own settings."""
        return self.scope or self._default_scope()

    def _on_scope(self, scope: str) -> None:
        if self._pending_style:  # changes made for the scope before go there, not to the new one
            if self._style_handle is not None:
                self._style_handle.cancel()
            self._flush_style()
        self.scope = scope
        self._pending_scope = scope
        if scope == SCOPE_ALL:
            self._clear_book_overrides()
        if self.aa_sheet is not None:
            self.aa_sheet.apply_settings(self.settings, scope=scope)

    def _apply_settings(self, changes: Mapping[str, Any], scope: str, *, save: bool = True) -> None:
        """Apply card / Settings page / Themes page / pinch changes now; persist them for ``scope`` (debounced).
        Every open settings surface then shows the new values (``_settings_applied``)."""
        old = self.settings
        count = max(1, len(self.themes))
        cleaned = {k: rm.coerce_setting(k, v, count) for k, v in changes.items()
                   if k in rm.CONFIG_KEYS or k in rm.MOBILE_DEFAULTS}
        if not cleaned:
            return
        try:
            self._apply_cleaned(old, cleaned, scope, save=save)
        finally:
            self._settings_applied(cleaned)

    def _apply_cleaned(self, old: rm.ReaderSettings, cleaned: dict, scope: str, *, save: bool) -> None:
        if scope == SCOPE_BOOK:
            overridden = old.overridden | frozenset(cleaned)
        else:
            overridden = old.overridden - frozenset(cleaned)
        new = old.with_changes(**cleaned, overridden=overridden)
        self.settings = new
        if save:
            self._schedule_style_save(cleaned, scope)
        if "page_turn" in cleaned:
            self._apply_turn()
            if set(cleaned) == {"page_turn"}:
                return  # nothing to restyle or re-render
        # a forced style preset is part of the page itself (it replaces the book's stylesheet): the page is built again
        relayout = (old.layout != new.layout or old.embedded_css != new.embedded_css
                    or old.lightweight != new.lightweight or old.style_preset != new.style_preset)
        if "keep_screen_on" in cleaned:
            self._set_wakelock(new.keep_screen_on)
        if old.lightweight != new.lightweight:
            self.renderer = self._choose_renderer()
            self.webview = None if self.renderer == "native" else self.webview
        if old.layout != new.layout:
            self.layout = self._effective_layout()
        if old.tap_zones != new.tap_zones and self.renderer == "webview":
            relayout = True
        if old.native_toc != new.native_toc:
            self._refresh_toc()
        self._paint_background()
        if relayout:
            self._spawn(self.render(self.index, hint=self._current_hint()))
            return
        self._restyle_page()

    def _restyle_page(self) -> None:
        """The page on screen in the current settings and theme colours (no new layout)."""
        if self.renderer == "webview":
            if self.webview is not None:
                self.webview.bgcolor = self._page_bg()
            in_force = self.builder is not None and self.builder.style_in_force()
            self._spawn(self._js(bridge.js_call("applyStyle", rm.override_css(self.theme, self.settings,
                                                                               layout=self.layout,
                                                                               font_faces=self.font_faces,
                                                                               book_style=in_force))))
        elif self.session is not None:
            self._spawn(self.render(self.index, hint={"fraction": self.fraction}))
        self._refresh_chrome()

    def _current_hint(self) -> dict:
        if rm.is_paged(self.layout) and self.page_count:
            return rm.capture_hint(self.page_no, self.page_count)
        return {"fraction": self.fraction, "last": False}

    def _schedule_style_save(self, changes: Mapping[str, Any], scope: str) -> None:
        self._pending_style.update(changes)
        self._pending_scope = scope
        if self._style_handle is not None:
            self._style_handle.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._flush_style()
            return
        self._style_handle = loop.call_later(STYLE_SAVE_DELAY, self._flush_style)

    def _flush_style(self) -> None:
        self._style_handle = None
        changes, self._pending_style = dict(self._pending_style), {}
        if not changes:
            return
        scope = self._pending_scope
        config_names = {k: v for k, v in changes.items() if k in rm.CONFIG_KEYS}
        mobile_names = {k: v for k, v in changes.items() if k in rm.MOBILE_DEFAULTS}
        prefs = self.deps.prefs
        if scope == SCOPE_BOOK and self.bid and prefs is not None:
            entry = self._book_overrides()
            entry.update(changes)
            self._store_book_overrides(entry)
            return
        updates = rm.config_updates(config_names, theme_count=max(1, len(self.themes)))
        config = self.deps.config
        if updates and config is not None:
            try:
                config.set_many(updates)
            except Exception:
                log.exception("saving the reader settings failed")
        if mobile_names and prefs is not None:
            data = self._reader_prefs()
            data.update(mobile_names)
            try:
                prefs.set(MOBILE_PREFS_KEY, data)
            except Exception:
                log.exception("saving the reader prefs failed")
        self._drop_book_overrides(changes)

    def _drop_book_overrides(self, names: Mapping[str, Any]) -> None:
        prefs = self.deps.prefs
        if prefs is None or not self.bid:
            return
        entry = self._book_overrides()
        if not any(name in entry for name in names):
            return
        for name in names:
            entry.pop(name, None)
        self._store_book_overrides(entry)
        self.settings = self.settings.with_changes(overridden=frozenset(entry))

    def _store_book_overrides(self, entry: Mapping[str, Any]) -> None:
        """Prefs ``reader_book_settings[bid]`` (the Aa sheet's "This book" scope)."""
        prefs = self.deps.prefs
        if prefs is None or not self.bid:
            return
        try:
            setter = getattr(prefs, "set_reader_book_settings", None)
            if callable(setter):
                setter(self.bid, dict(entry))
                return
            data = dict(self._prefs_get(BOOK_SETTINGS_PREF, {}) or {})
            if entry:
                data[self.bid] = dict(entry)
            else:
                data.pop(self.bid, None)
            prefs.set(BOOK_SETTINGS_PREF, data)
        except Exception:
            log.exception("saving the book's reader settings failed")

    def _clear_book_overrides(self) -> None:
        self._drop_book_overrides({name: None for name in list(rm.CONFIG_KEYS) + list(rm.MOBILE_DEFAULTS)})

    def _set_wakelock(self, enabled: bool) -> None:
        """Keep the screen on while reading. The Reader holds the app's shared, reference-counted
        wakelock (``deps.wakelock``), so closing it never releases a running job's lock, and a job
        ending never releases the Reader's; a private ``ft.Wakelock`` only without one."""
        if not enabled and self._wakelock is None:
            return
        if enabled and self.disposed:  # nothing would release it again
            return
        try:
            if self._wakelock is None:
                self._wakelock = self.deps.wakelock if self.deps.wakelock is not None else ft.Wakelock()
            method = self._wakelock.enable if enabled else self._wakelock.disable
            self._spawn(method())
        except Exception:
            log.debug("wakelock unavailable", exc_info=True)

    def _on_width(self, _value: Any = None) -> None:
        tts = getattr(self, "tts", None)
        if tts is not None:
            tts.set_width(self._size()[0])
        if self.session is None or self.state != "ready":
            return
        layout = self._effective_layout()
        self.toc.set_height(self._size()[1])  # the drawer / side panel: outside the page area, own SafeArea
        if self.panel_open and not self.tablet_layout():  # back to a phone width: the end drawer again
            self.panel_open = False
            self._apply_side_panel()
        self.desktop_panel()
        self.fallback.set_size(*self._page_size())
        if layout != self.layout:
            self.layout = layout
            self._spawn(self.render(self.index, hint=self._current_hint()))

    # ---- positions & bookmarks ----------------------------------------------------------------------

    def current_position(self) -> Optional[rm.Position]:
        session = self.session
        if session is None or not session.filenames:
            return None
        index = max(0, min(self.index, len(session.filenames) - 1))
        if rm.is_paged(self.layout) and self.page_count and self.renderer == "webview":
            hint = rm.capture_hint(self.page_no, self.page_count)
            fraction, last = hint["fraction"], hint["last"]
        else:
            fraction, last = self.fraction, False
        return rm.Position(chapter=index, href=session.filenames[index], page=self.page_no, pages=self.page_count,
                           fraction=fraction, last=last, mode=session.flavor)

    def schedule_position_save(self) -> None:
        if self._save_handle is not None:
            self._save_handle.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.save_position(flush=False)
            return
        self._save_handle = loop.call_later(POSITION_SAVE_DELAY, self.save_position)

    def _release_position_hold(self) -> None:
        """The reader moved (chapter change, paging, scrolling): its position is the one to keep."""
        self._hold_position = False

    def save_position(self, flush: bool = False) -> Optional[dict]:
        if self._save_handle is not None:
            self._save_handle.cancel()
            self._save_handle = None
        if self._hold_position:
            # The Reader opened at the start with a Resume offer up and has not moved: keep the
            # saved position (the offer's) instead of overwriting it with the untouched start.
            return None
        prefs = self.deps.prefs
        position = self.current_position()
        if prefs is None or position is None or not self.bid:
            return None
        try:
            saved = prefs.set_reader_position(self.bid, position.href, position.fraction, page=position.page,
                                              mode=position.mode, chapter=position.chapter, pages=position.pages,
                                              last=position.last)
            if flush:
                flush_fn = getattr(prefs, "flush", None)
                if callable(flush_fn):
                    flush_fn()
            return saved
        except TypeError:  # an older Prefs without the extra fields
            return prefs.set_reader_position(self.bid, position.href, position.fraction, page=position.page,
                                             mode=position.mode)
        except Exception:
            log.exception("saving the reading position failed")
            return None

    def _bookmark_label(self, mark: Mapping[str, Any]) -> str:
        label = str(mark.get("label") or "")
        if label:
            return label
        session = self.session
        href = str(mark.get("href") or "")
        if session is not None and href in session.filenames:
            index = session.filenames.index(href)
            percent = int(round(float(mark.get("fraction") or 0) * 100))
            return f"{session.chapter_title(index)} · {percent}%"
        return href

    def bookmarks(self) -> list:
        prefs = self.deps.prefs
        if prefs is None or not self.bid:
            return []
        return prefs.bookmarks(self.bid)

    def bookmark_here(self) -> Optional[int]:
        """The index of the bookmark on the page on screen (``annotations.bookmark_at``), or None."""
        position = self.current_position()
        if position is None or self.deps.prefs is None or not self.bid:
            return None
        return bookmark_at(self.bookmarks(), position.href, position.fraction,
                           position.pages if rm.is_paged(self.layout) else 0)

    def add_bookmark(self) -> Optional[dict]:
        prefs = self.deps.prefs
        position = self.current_position()
        if prefs is None or position is None or not self.bid or self.session is None:
            self.notify("Bookmarks need a Library book")
            return None
        number = self.session.chapter_info(position.chapter).number
        label = f"Ch {number} · {self.session.chapter_title(position.chapter)} · {int(round(position.fraction * 100))}%"
        mark = prefs.add_bookmark(self.bid, position.href, position.fraction, label)
        self._refresh_annotations()
        return mark

    def remove_bookmark(self, index: int) -> bool:
        prefs = self.deps.prefs
        if prefs is None or not self.bid:
            return False
        removed = prefs.remove_bookmark(self.bid, int(index))
        self._refresh_annotations()
        return removed

    def toggle_bookmark(self) -> Optional[dict]:
        """Bookmark the page on screen, or remove its bookmark when it has one."""
        here = self.bookmark_here()
        if here is not None:
            self.remove_bookmark(here)
            return None
        return self.add_bookmark()

    def open_bookmark(self, mark: Mapping[str, Any]) -> None:
        """A bookmark tapped in the list: its chapter at its place."""
        session = self.session
        if session is None:
            return

        async def go() -> None:
            await self._close_drawer()
            position = await self._io(session.position_from_pref, mark)
            if position is not None and not self.disposed:
                await self.go_chapter(position.chapter, hint={"fraction": position.fraction})

        self._spawn(go())

    def _sheet_colours(self) -> dict:
        """The page's colours for a reader sheet (``bg`` the bar colour, ``theme`` the page palette), like the bars,
        the settings card and the drawer; empty before the first page is painted (the sheet keeps the app's)."""
        bar = (getattr(self.chrome, "colours", None) or (None, None))[0]
        if not bar:
            return {}
        return {"bg": bar, "theme": self._palette, "dark": bool(getattr(self, "_palette_dark", False))}

    def open_bookmarks(self) -> bool:
        """The bookmark list: the chapters drawer's Bookmarks tab (the side panel on a tablet)."""
        if self.deps.prefs is None or not self.bid:
            self.notify("Bookmarks need a Library book")
            return False
        self.close_aa()
        self._close_pages()
        self._spawn(self.open_chapters(TAB_BOOKMARKS))
        return True

    # ---- highlights ---------------------------------------------------------------------------------

    def highlights(self) -> list:
        prefs = self.deps.prefs
        getter = getattr(prefs, "highlights", None)
        if not callable(getter) or not self.bid:
            return []
        return getter(self.bid)

    def _highlight_index(self, entry: Mapping[str, Any]) -> Optional[int]:
        """The chapter a stored highlight belongs to, resolved like a bookmark (``session.position_from_pref``:
        the href's basename without case, a TXT book's other section layout by its place in the book)."""
        session = self.session
        if session is None or not isinstance(entry, Mapping):
            return None
        try:
            position = session.position_from_pref(entry)
        except Exception:
            log.debug("resolving a highlight's chapter failed", exc_info=True)
            return None
        return None if position is None else int(position.chapter)

    def _highlight_in_view_mode(self, entry: Mapping[str, Any]) -> bool:
        """A highlight belongs to the text it was made on (Original / Translated / Bilingual)."""
        session = self.session
        mode = entry.get("mode")
        return session is None or mode not in rm.READER_MODES or mode == session.flavor

    def mode_highlights(self) -> list:
        """The book's highlights made on the text on screen (what a page can draw)."""
        return [h for h in self.highlights() if self._highlight_in_view_mode(h)]

    def chapter_highlights(self, index: int) -> list:
        session = self.session
        if session is None or not 0 <= index < len(session.filenames):
            return []
        return [h for h in self.mode_highlights() if self._highlight_index(h) == index]

    def _highlight_chapter(self, entry: Mapping[str, Any]) -> str:
        session = self.session
        index = self._highlight_index(entry)
        if session is None or index is None:
            label = str(entry.get("href") or "")
        else:
            number = session.chapter_info(index).number
            title = session.chapter_title(index)
            label = f"Ch {number} · {title}" if number is not None else str(title or entry.get("href") or "")
        if not self._highlight_in_view_mode(entry):  # made on the other text: opening it switches there
            label += f" · {rm.MODE_LABELS.get(entry.get('mode'), '')}"
        return label

    def highlight_selection(self, colour: str = DEFAULT_COLOUR, *, note: bool = False) -> Optional[str]:
        """Mark what is selected in ``colour``: the page view marks its selection and reports the anchor back
        (``hl``); the lightweight reader marks the long-pressed paragraph. Returns the new highlight's id."""
        session = self.session
        if self.deps.prefs is None or not self.bid or session is None:
            self.notify("Highlights need a Library book")
            return None
        hid = new_highlight_id()
        colour = valid_colour(colour)
        self.selection.hide()
        if self.renderer == "webview":
            self._pending_highlights[hid] = {"note": bool(note)}
            self._spawn(self._js(bridge.js_call("hlSelect", hid, colour)))
            return hid
        anchor = self.fallback.paragraph_anchor
        if not anchor or not 0 <= self.index < len(session.filenames):
            self.notify("Long-press a paragraph to highlight it")
            return None
        entry = self._store_highlight(hid, anchor, colour, self.index)
        self.fallback.set_highlights(self.chapter_highlights(self.index))
        if entry is not None and note:
            self.edit_highlight(hid, focus_note=True)
        return hid

    def _store_highlight(self, hid: str, anchor: Mapping[str, Any], colour: str, chapter: int) -> Optional[dict]:
        session = self.session
        prefs = self.deps.prefs
        if session is None or prefs is None or not 0 <= chapter < len(session.filenames):
            return None
        entry = {"id": hid, "href": session.filenames[chapter], "chapter": chapter, "mode": session.flavor,
                 "text": str(anchor.get("text") or "")[:MAX_HIGHLIGHT_CHARS],
                 "prefix": str(anchor.get("prefix") or ""),
                 "suffix": str(anchor.get("suffix") or ""), "offset": int(anchor.get("offset", -1)),
                 "length": int(anchor.get("length") or 0), "fraction": float(anchor.get("fraction") or 0.0),
                 "colour": valid_colour(colour), "note": ""}
        stored = prefs.add_highlight(self.bid, entry)
        self._refresh_annotations()
        return stored

    def _on_page_highlight(self, event: bridge.ReaderEvent) -> Optional[dict]:
        """The page marked a selection (``hlSelect``): store it with the anchor it reports."""
        raw = event.raw
        hid = str(raw.get("id") or "")
        pending = self._pending_highlights.pop(hid, None)
        if not hid or pending is None:
            return None
        text = str(raw.get("text") or "")  # the whole text (the event's own ``text`` is cut for other events)
        if not event.ok or not text.strip():
            self.notify("This selection is too long to highlight" if raw.get("reason") == "long"
                        else "This selection could not be highlighted")
            return None
        chapter = event.chapter if self.layout == rm.LAYOUT_ALL and event.chapter is not None else self.index
        fraction = event.chapter_fraction if self.layout == rm.LAYOUT_ALL else raw.get("fraction")
        anchor = {"text": text, "prefix": raw.get("pre"), "suffix": raw.get("suf"),
                  "offset": _int_or_none(raw.get("off")) if _int_or_none(raw.get("off")) is not None else -1,
                  "length": _int_or_none(raw.get("len")) or 0, "fraction": fraction or 0.0}
        colour = valid_colour(raw.get("c"))
        entry = self._store_highlight(hid, anchor, colour, int(chapter))
        if entry is not None and pending.get("note"):
            self.edit_highlight(hid, focus_note=True)
        return entry

    def _find_highlight(self, hid: Any) -> Optional[dict]:
        return next((h for h in self.highlights() if h.get("id") == hid), None)

    def edit_highlight(self, hid: Any, *, focus_note: bool = False) -> Optional[HighlightEditSheet]:
        """A tapped highlight (page or list): its colour, note and Delete."""
        entry = self._find_highlight(hid)
        if entry is None:
            return None
        sheet = HighlightEditSheet(entry, on_save=lambda colour, note: self.update_highlight(hid, colour, note),
                                   on_delete=lambda: self.remove_highlight(hid), focus_note=focus_note,
                                   **self._sheet_colours())
        sheet.show(self.page)
        return sheet

    def update_highlight(self, hid: Any, colour: Optional[str] = None, note: Optional[str] = None) -> Optional[dict]:
        prefs = self.deps.prefs
        if prefs is None or not self.bid:
            return None
        fields = {k: v for k, v in (("colour", None if colour is None else valid_colour(colour)), ("note", note))
                  if v is not None}
        entry = prefs.update_highlight(self.bid, hid, **fields)
        if entry is None:
            return None
        if self.renderer == "webview":
            self._spawn(self._js(bridge.js_call("hlSet", str(hid), entry.get("colour") or "", bool(entry.get("note")))))
        else:
            self.fallback.set_highlights(self.chapter_highlights(self.index))
        self._refresh_annotations()
        return entry

    def remove_highlight(self, hid: Any) -> bool:
        prefs = self.deps.prefs
        if prefs is None or not self.bid:
            return False
        removed = prefs.remove_highlight(self.bid, hid)
        if removed:
            if self.renderer == "webview":
                self._spawn(self._js(bridge.js_call("hlRemove", str(hid))))
            else:
                self.fallback.set_highlights(self.chapter_highlights(self.index))
            self._refresh_annotations()
        return removed

    def open_highlight(self, entry: Mapping[str, Any]) -> None:
        """A highlight tapped in the list: its chapter, paged to the mark."""
        session = self.session
        if session is None:
            return
        hid = str(entry.get("id") or "")

        async def go() -> None:
            await self._close_drawer()
            position = await self._io(session.position_from_pref, entry)
            if position is None or self.disposed:
                self.notify(f"\u201c{highlight_snippet(entry, 40)}\u201d is not in this book any more")
                return
            mode = entry.get("mode")
            if not self._highlight_in_view_mode(entry):  # made on the other text: show that text first
                label = rm.MODE_LABELS.get(mode, str(mode))
                if not session.available_modes(position.chapter).get(mode):
                    self.notify(f"This highlight is in the {label} text, which is not available now")
                    return
                await self.set_mode(mode)
                if self.disposed or session is not self.session or session.flavor != mode:
                    self.notify(f"This highlight is in the {label} text, which could not be opened")
                    return
            await self.go_chapter(position.chapter, hint={"fraction": position.fraction}, highlight=hid)

        self._spawn(go())

    # ---- Settings page › reader options (the former ⋯ rows) -------------------------------------------------

    def reader_actions(self) -> list:
        """The reader options at the top of the Settings page under the Lightweight switch: Translate this chapter
        (or Live view), Open Book Details, Share chapter, each with its reason when unavailable. Translate and Book
        Details close the Settings pages first (what they open belongs over the page)."""
        session = self.session
        details = self.details  # still looking: the row is available and its tap waits for the lookup
        details_reason = (details[1] or NOT_A_LIBRARY_BOOK) if details is not None and not details[0] else None
        share_path = ""
        if session is not None:
            entry = session.overlay_entry(self.index)
            share_path = str(entry.get("path") or "")

        def leaving(handler: Callable[[], Any]) -> Callable[[], Any]:
            def run() -> Any:
                self._close_pages()
                return handler()
            return run

        return [
            *[replace(item, on_select=leaving(item.on_select)) for item in self._translate_items()],
            ActionItem(DETAILS_LABEL, leaving(lambda: self._spawn(self.open_book_details())), icon="INFO_OUTLINE",
                       disabled_reason=details_reason, key="reader-more-details"),
            ActionItem("Share chapter", lambda: self._share(share_path), icon="IOS_SHARE",
                       disabled_reason=None if share_path and os.path.isfile(share_path) else SHARE_REASON,
                       key="reader-more-share"),
        ]

    def _webview_ok(self) -> bool:
        return bool(self.deps.webview_ok()) if self.deps.webview_ok else webview_supported(self.page)

    def _translate_items(self) -> list:
        """⋯ › Live view while a live run is open, else Translate this chapter (where this book offers it; a
        reason makes the row unavailable and says why)."""
        session = self.session
        if session is None:
            return []
        live = self.live is not None and self.live.active
        if live:
            return [ActionItem("Live view", lambda: self._spawn(self.translate_chapter()), icon="SATELLITE_ALT",
                               key="reader-more-live")]
        if not session.translate_visible(self.index):
            return []
        _epub, _name, reason = session.translate_target(self.index)
        return [ActionItem("Translate this chapter", lambda: self._spawn(self.translate_chapter()), icon="TRANSLATE",
                           disabled_reason=reason or None, key="reader-more-translate")]

    # ---- ⋯ › Book Details (hotfix 3 issue 6) -----------------------------------------------------------------

    def _details_target(self) -> Optional[dict]:
        """What the Reader opened: its Library row, else the file / workspace (None before ``_plan`` ran)."""
        if self._target_book:
            return {"book": dict(self._target_book)}
        if self._target_path:
            return {"path": self._target_path}
        return None

    async def _resolve_details(self) -> tuple:
        """Ask the app which Book page this book has; remembers the answer (⋯ › Open Book Details)."""
        try:
            target = self._details_target()
            if target is None:  # the book did not open (error state): the route's own target
                target = dict(await self._io(self._resolve_target) or {})
            hook = self.deps.book_details
            if hook is not None:
                result = hook(self.bid, target)
                if asyncio.iscoroutine(result):
                    result = await result
                bid, reason = result
            else:  # no Library lookup in this session: the Reader's own id names a Library row
                bid, reason = (self.bid, "") if target.get("book") and self.bid else (None, NOT_A_LIBRARY_BOOK)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("looking up the Book page failed")
            bid, reason = None, f"Could not find this book's details: {exc}"
        details = (str(bid), "") if bid else (None, str(reason or NOT_A_LIBRARY_BOOK))
        if not self.disposed:
            self.details = details
            self._refresh_reader_actions()
        return details

    def _lookup_details(self, *, fresh: bool = False) -> Any:
        """Start (once, or again with ``fresh``) the Book page lookup; returns its task (None: no loop)."""
        task = self._details_task
        if fresh or task is None or (task.done() and self.details is None):
            if fresh:
                self.details = None
            task = self._details_task = self._spawn(self._resolve_details())
        return task

    async def open_book_details(self) -> Optional[str]:
        """⋯ › Open Book Details: the book's Book page over the Reader (Back returns to this page; the
        position is saved first). A lookup that found no page is tried again (the Library may have scanned
        since), then its reason is shown. Returns the Book page's route id."""
        details = self.details
        if details is None or not details[0]:
            task = self._lookup_details(fresh=details is not None)
            details = await asyncio.shield(task) if task is not None else await self._resolve_details()
        if self.disposed:
            return None
        bid, reason = details
        if not bid:
            from glossarion_mobile.ui.components.info_sheet import InfoSheet

            try:
                InfoSheet(title=DETAILS_TOOLTIP, body=reason).show(self.page)
            except Exception:
                self.notify(reason)
            return None
        self.selection.hide()
        self.save_position(flush=True)
        opener = self.deps.open_book_details
        if opener is not None:
            opener(bid)
        elif self.deps.navigate_to is not None:
            self.deps.navigate_to("library.book", {"bid": bid})
        return bid

    def _share(self, path: str) -> None:
        share = self.deps.extras.get("share_files")
        if share is None or not path:
            self.notify("Sharing is not available in this session")
            return
        result = share([path])
        if asyncio.iscoroutine(result):
            self._spawn(result)

    # ---- search -----------------------------------------------------------------------------------------

    def keyboard_search(self) -> Any:
        """Ctrl+F (``ui.keyboard``): the search page."""
        return self.open_search() is not None

    def open_search(self) -> Optional[ReaderSearchPage]:
        """The search page at the top (back arrow, the query field, the results above the keyboard)."""
        session = self.session
        if session is None:
            return None
        if self.search_page is not None and self.search_page in self.pages:
            return self.push_page(self.search_page)
        reason = None if session.engine.has("reader_doc", "search_chapters") else \
            "Search needs reader_doc.search_chapters (not in this build)"
        page = ReaderSearchPage(on_search=self._run_search, on_pick=self._on_search_pick, on_close=self.close_page,
                                unavailable_reason=reason)
        self.search_page = page
        return self.push_page(page)

    def _run_search(self, search_id: int, query: str) -> None:
        page = self.search_page
        session = self.session
        if page is None or session is None:
            return

        def worker() -> None:
            done = []

            def on_batch(rows: list, finished: bool) -> None:
                if finished:
                    done.append(True)
                self._post(page.add_batch, search_id, list(rows), bool(finished))

            try:
                session.search(query, on_batch=on_batch, cancelled=lambda: not page.is_current(search_id))
            except Exception as exc:
                self._post(page.fail, search_id, f"Search failed: {exc}")
                return
            if not done:  # stopped, or a core without batch callbacks
                self._post(page.add_batch, search_id, [], True)

        self._spawn(self._io(worker))

    def _on_search_pick(self, row: Mapping[str, Any]) -> None:
        try:
            index = int(row.get("chapter_idx", 0))
        except (TypeError, ValueError):
            return
        find = {"text": str(row.get("text") or ""), "occurrence": int(row.get("local_occurrence") or 0)}
        if index == self.index and self.renderer == "webview":
            self._spawn(self._js(bridge.js_call("find", find["text"], find["occurrence"])))
            return
        self._spawn(self.go_chapter(index, find=find))

    # ---- selection actions ------------------------------------------------------------------------------

    def _copy(self, text: str) -> None:
        copy = self.deps.copy_text
        if copy is not None:
            result = copy(text)
            if asyncio.iscoroutine(result):
                self._spawn(result)
        self.selection.hide()

    def _open_url(self, url: str) -> None:
        opener = self.deps.open_url
        if opener is None:
            self.notify("No browser is available in this session")
            return
        result = opener(url)
        if asyncio.iscoroutine(result):
            self._spawn(result)

    def _google_translate(self, text: str) -> None:
        session = self.session
        try:
            url = (session.engine if session else self.engine).google_translate_url(text, self._target_language())
        except CoreMissing:
            self.notify("Google Translate needs reader_doc.google_translate_url (not in this build)")
            return
        self._open_url(url)
        self.selection.hide()

    def _define(self, text: str) -> None:
        session = self.session
        try:
            url = (session.engine if session else self.engine).define_url(text)
        except CoreMissing:
            self.notify("Define needs reader_doc.define_url (not in this build)")
            return
        self._open_url(url)
        self.selection.hide()

    def _add_to_glossary(self, text: str) -> None:
        adder = self.deps.add_to_glossary
        self.selection.hide()
        if adder is not None:
            self.save_position(flush=True)
            result = adder(text.strip(), book=dict(self._target_book) or None)
            if asyncio.iscoroutine(result):
                self._spawn(result)
            return
        session = self.session
        GlossaryEntryStub(text, on_copy=self._copy, book_title=session.plan.title if session else "").show(self.page)

    def _add_to_redaction(self, text: str, lines: Optional[list] = None) -> None:
        """The whole lines of the selection go to the Auto Redaction list (Settings › Response handling)."""
        import auto_redaction

        lines = list(lines or self._selection_lines or text.splitlines())
        self.selection.hide()
        config = self.deps.config
        words = {key: self._config_get(key) for key in (auto_redaction.WORDS_KEY, auto_redaction.ENABLED_KEY)}
        added, _skipped = auto_redaction.add_lines(words, lines)
        if added:
            try:
                config.set(auto_redaction.WORDS_KEY, words[auto_redaction.WORDS_KEY])
            except Exception:
                log.exception("saving the redaction list failed")
                self.notify("The redaction list could not be saved")
                return
        self._mark_redacted(redraw=True)
        self.notify(auto_redaction.added_message(lines, added, auto_redaction.load_enabled(words)))

    def _open_redaction_list(self, _text: str = "") -> None:
        self.selection.hide()
        self.deps.open_auto_redaction()

    def _ask_in_chat(self, text: str) -> None:
        ask = self.deps.ask_in_chat
        if ask is None:
            self.notify("The chat is not available in this session")
            return
        self.save_position(flush=True)
        quoted = "\n".join(f"> {line}" for line in text.strip().splitlines()) + "\n\n"
        result = ask(quoted)
        if asyncio.iscoroutine(result):
            self._spawn(result)
        self.selection.hide()

    # ---- overlay polling -------------------------------------------------------------------------------

    def _watch_jobs(self) -> None:
        """Overlay mode: poll the workspace (every 3 s) only while a job for this book runs
        (UI_SPEC §3.11 Modes); the job's end triggers one last refresh."""
        if self._jobs_unsub is not None or self.disposed:
            return
        jobs = self.deps.jobs
        subscribe = getattr(jobs, "subscribe", None) if jobs is not None else None
        if not callable(subscribe):
            return
        try:
            self._jobs_unsub = subscribe(self._on_jobs)
            view = jobs.view() if hasattr(jobs, "view") else None
        except Exception:
            log.debug("watching the jobs failed", exc_info=True)
            return
        if view is not None:
            self._on_jobs(view)

    def _job_book(self) -> dict:
        """What identifies this book's jobs: the Library row, else the plan's workspace / raw EPUB."""
        book = dict(self._target_book)
        session = self.session
        if session is not None:
            plan = session.plan
            if not book.get("output_folder"):
                book["output_folder"] = plan.output_folder or plan.workspace_dir or None
            if not book.get("raw_source_path"):
                book["raw_source_path"] = plan.raw_path or plan.source_path or None
        return book

    def _on_jobs(self, view: Any) -> None:
        session = self.session
        if not self.disposed:
            self._sync_live(view)
        if self.disposed or session is None or session.plan.mode != MODE_OVERLAY:
            return
        from glossarion_mobile.ui.library.book_page import job_for_book

        # Only a running job writes chapters: one that waits in the queue (behind another book's
        # job) is not polled for (UI_SPEC §3.11).
        running = job_for_book(view, self.bid, self._job_book(), include_queued=False) is not None
        if running:
            self._start_poll()
        elif self._poll_task is not None:
            self._cancel_poll()
            self._spawn(self.refresh_overlay())  # the chapters the job wrote last

    def _sync_live(self, view: Any) -> None:
        """The live panel follows its job as the strip and the Jobs page do."""
        live = self.live
        if live is None or not live.active:
            return
        active = getattr(view, "active", None)
        jobs = [active] if active is not None else []
        for snap in jobs + list(getattr(view, "queue", ()) or ()):
            if getattr(snap, "id", None) == live.job_id:
                live.panel.sync_job(snap)
                return

    def _start_poll(self) -> None:
        if self._poll_task is not None or self.disposed:
            return
        self._poll_task = self._spawn(self._poll_loop())

    def _cancel_poll(self) -> None:
        task, self._poll_task = self._poll_task, None
        if task is not None:
            task.cancel()

    def _visible(self) -> bool:
        if self.disposed:
            return False
        page = self.page
        visible = getattr(page, "app_visible", True)
        if visible is False:
            return False
        views = list(getattr(page, "views", []) or [])
        return not views or views[-1] is self.view or self.view is None

    async def _poll_loop(self) -> None:
        try:
            while not self.disposed:
                await poll_sleep(self.page, OVERLAY_POLL_SECONDS)  # parks while the app is hidden
                if not self._visible() or self.session is None:
                    continue
                await self.refresh_overlay()
        except asyncio.CancelledError:
            pass

    async def refresh_overlay(self) -> set:
        session = self.session
        if session is None or session.plan.mode != MODE_OVERLAY:
            return set()
        hint = self._current_hint()
        changed = await self._io(session.refresh_overlay)
        if not changed and not self.disposed:
            self._refresh_chrome()
            return set()
        self._refresh_toc()
        if self.index in changed or (self.layout == rm.LAYOUT_ALL and changed):
            await self.render(self.index, hint=hint)
        else:
            self._refresh_chrome()
        return changed

    # ---- live "Translate this chapter" ---------------------------------------------------------------------

    async def translate_chapter(self) -> None:
        live = self.live
        if live is not None and live.active:
            live.panel.show(self.page, self._size()[1])
            return
        session = self.session
        jobs = self.deps.jobs
        if session is None:
            return
        epub, chapter_file, reason = session.translate_target(self.index)
        if reason:
            self.notify(reason)
            return
        if jobs is None or not getattr(jobs, "has_kind", lambda k: False)("single_chapter"):
            self.notify("Single-chapter translation is not available in this build")
            return
        busy = getattr(jobs, "busy", False)
        if callable(busy):
            busy = busy()
        if busy:
            ConfirmDialog(title="Translate chapter", body=ALREADY_RUNNING, confirm_label="OK",
                          cancel_label="Close").show(self.page)
            return
        entry = session.overlay_entry(self.index)
        if entry.get("path"):
            status = str(entry.get("status") or "").strip().lower()
            if status in ("", "completed"):
                confirmed = await self._confirm(RETRANSLATE_TITLE, retranslate_question(session.chapter_title(self.index)))
                if not confirmed:
                    return
            out_dir = os.path.dirname(str(entry["path"]))
            if out_dir and os.path.isdir(out_dir):
                try:
                    await self._io(session.engine.mark_pending, out_dir, chapter_file)
                except CoreMissing:
                    self.notify("Resetting the chapter needs library_core (not in this build)")
                    return
        self.start_live(epub, chapter_file, self.index)

    async def _confirm(self, title: str, body: str) -> bool:
        future: asyncio.Future = asyncio.get_running_loop().create_future()

        def done(value: bool) -> None:
            if not future.done():
                future.set_result(value)

        dialog = ConfirmDialog(title=title, body=body, confirm_label="Yes", cancel_label="No",
                               on_confirm=lambda: done(True), on_cancel=lambda: done(False))
        dialog.show(self.page)
        return await future

    def start_live(self, epub: str, chapter_file: str, row: int) -> Optional[LiveRun]:
        from glossarion_mobile.services.jobs import JobSpec

        jobs = self.deps.jobs
        session = self.session
        if jobs is None or session is None:
            return None
        try:
            feed = LiveFeed(chapter_file)
        except Exception as exc:
            log.info("live stream classifier unavailable: %s", exc)
            self.notify("The live view needs live_stream (not in this build)")
            return None
        panel = LivePanel(chapter_file=chapter_file, feed=feed, on_stop=self._stop_live, on_hide=self._on_live_hidden,
                          mono_family=self.deps.extras.get("mono_family", "monospace"))
        from glossarion_mobile.state.setting_writes import streaming_enabled

        if not streaming_enabled(self._config_snapshot()):  # devfix4 #14: nothing streams, so no "waiting for stream…"
            panel.waiting_text = (f"🛰️ Translating “{os.path.basename(chapter_file)}” — Streaming is off: "
                                  "the chapter appears when it is done")
            panel.status.value = panel.waiting_text
        spec = JobSpec(
            kind="single_chapter",
            title=f"{session.plan.title or os.path.splitext(os.path.basename(epub))[0]} · {chapter_file}",
            inputs=(epub,),
            params={"chapter_file": chapter_file, "force_stream_all": True},
            origin={"type": "library", "bid": self.bid, "label": f"Reader · {session.plan.title}"} if self.bid
            else {"type": "reader", "label": "Reader"},
        )
        try:
            job_id = jobs.submit(spec)
        except Exception as exc:
            self.notify(f"Could not start translation: {exc}")
            return None
        live = LiveRun(job_id=job_id, chapter_file=chapter_file, row=row, epub_path=epub, panel=panel, feed=feed)
        self.live = live
        try:
            live.unsub_transition = jobs.on_transition(lambda snap, previous: self._on_live_transition(live, snap))
        except Exception:
            log.exception("watching the live job failed")
        self._attach_live_log(live)
        panel.show(self.page, self._size()[1])
        self._refresh_chrome()
        self._watch_jobs()  # the panel follows its job (_sync_live); an overlay polls while a job runs
        return live

    def _rejoin_live(self) -> Optional[LiveRun]:
        """The Reader was closed while this book's live translate ran, and the Jobs page still shows it: 🌐 is
        "Live view" again, its panel with what the job logged so far (not "A translation is already running")."""
        jobs = self.deps.jobs
        session = self.session
        view = jobs.view() if session is not None and hasattr(jobs, "view") else None
        snap = getattr(view, "active", None)
        spec = getattr(snap, "spec", None)
        if self.live is not None or spec is None or spec.kind != "single_chapter" or not spec.inputs:
            return None
        from glossarion_mobile.services.jobs import target_key

        chapter_file = str((spec.params or {}).get("chapter_file") or "")
        row = session.filenames.index(chapter_file) if chapter_file in session.filenames else -1
        epub, _name, reason = session.translate_target(row) if row >= 0 else ("", "", "none")
        if reason or target_key(epub) != target_key(spec.inputs[0]):
            return None
        try:
            feed = LiveFeed(chapter_file)
        except Exception as exc:
            log.info("live stream classifier unavailable: %s", exc)
            return None
        panel = LivePanel(chapter_file=chapter_file, feed=feed, on_stop=self._stop_live, on_hide=self._on_live_hidden,
                          mono_family=self.deps.extras.get("mono_family", "monospace"))
        live = LiveRun(job_id=snap.id, chapter_file=chapter_file, row=row, epub_path=epub, panel=panel, feed=feed)
        self.live = live
        try:
            live.unsub_transition = jobs.on_transition(lambda s, previous: self._on_live_transition(live, s))
        except Exception:
            log.exception("watching the live job failed")
        buffer = jobs.log_buffer(snap.id) if hasattr(jobs, "log_buffer") else None
        if buffer is not None:
            panel.add_lines(buffer.snapshot())
        self._attach_live_log(live)
        panel.sync_job(snap)
        self._watch_jobs()
        self._refresh_chrome()
        return live

    def _attach_live_log(self, live: LiveRun) -> None:
        if live.unsub_log is not None:
            return
        jobs = self.deps.jobs
        dispatcher = self.deps.dispatcher
        add_listener = getattr(jobs, "add_log_listener", None) if jobs is not None else None
        if callable(add_listener):
            # Whole messages (desktop add_log_listener): the job's LogBuffer drops blank lines,
            # which are the paragraph breaks of a plain-text stream.
            feed = _LiveMessages(live.panel, dispatcher)
            remove = add_listener(live.job_id, feed.on_message)
            if remove is not None:
                live.unsub_log = remove
                live.flush_log = feed.flush
                return
        buffer = jobs.log_buffer(live.job_id) if jobs is not None and hasattr(jobs, "log_buffer") else None
        if buffer is None:
            return
        if dispatcher is not None and hasattr(dispatcher, "subscribe_log"):
            live.unsub_log = dispatcher.subscribe_log(buffer, lambda lines, gap: live.panel.add_lines(lines),
                                                      backlog=getattr(buffer, "maxlen", 5000))
        else:  # host tests without a dispatcher: read what is there
            live.panel.add_lines(buffer.snapshot())
            live.unsub_log = lambda: None

    def _on_live_transition(self, live: LiveRun, snap: Any) -> None:
        if getattr(snap, "id", None) != live.job_id or not live.active:
            return
        self._attach_live_log(live)
        if getattr(snap, "is_terminal", False):
            self._spawn(self._finish_live(live, snap))

    def _detach_live_listeners(self, live: LiveRun) -> None:
        for name in ("unsub_log", "unsub_transition"):
            unsub = getattr(live, name)
            setattr(live, name, None)
            if unsub is not None:
                try:
                    unsub()
                except Exception:
                    pass

    def _stop_live(self) -> None:
        live = self.live
        jobs = self.deps.jobs
        if live is None or jobs is None:
            return
        try:
            jobs.request_stop(live.job_id)
        except Exception:
            log.exception("stopping the live translation failed")

    def _on_live_hidden(self) -> None:
        self._refresh_chrome()

    def _live_output_folder(self, live: LiveRun, snap: Any) -> str:
        folder = str(getattr(snap, "output_dir", "") or "")
        if not folder:
            dirs = dict(getattr(snap, "output_dirs", {}) or {})
            folder = next((str(v) for v in dirs.values() if v), "")
        if folder and os.path.isdir(folder):
            return folder
        return self.session.live_output_folder(live.row) if self.session is not None else ""

    async def _finish_live(self, live: LiveRun, snap: Any) -> None:
        if not live.active:
            return
        live.active = False
        buffer = self.deps.jobs.log_buffer(live.job_id) if self.deps.jobs is not None else None
        if buffer is not None and live.unsub_log is None:
            live.panel.add_lines(buffer.snapshot())
        elif live.unsub_log is not None:
            # The final drain (desktop _finish_live_translation): the dispatcher delivers the
            # last lines on its next pump tick (120 ms), after the terminal transition.
            await asyncio.sleep(LIVE_FINAL_DRAIN)
            if live.flush_log is not None:
                live.flush_log()  # whole-message feed: whatever is still queued
        self._detach_live_listeners(live)
        session = self.session
        folder = self._live_output_folder(live, snap)
        completed_fn, cleanup_fn = (session.engine.completion_fns() if session is not None else (None, None))
        outcome = await self._io(lambda: finish_outcome(folder, live.chapter_file,
                                                        stopped=bool(getattr(snap, "stopped", False)),
                                                        chapter_completed=completed_fn,
                                                        cleanup_incomplete=cleanup_fn))
        live.panel.finish(outcome.text, stopped=outcome.stopped, completed=outcome.completed)
        if session is not None:
            try:
                if session.plan.mode == MODE_PLAIN and outcome.completed and folder:
                    await self._io(session.adopt_output_folder, folder)
                    self._watch_jobs()  # now an overlay: poll while a job for it runs
                elif session.plan.mode == MODE_OVERLAY:
                    await self._io(session.refresh_overlay)
            except Exception:
                log.exception("re-merging the overlay after the live run failed")
        await asyncio.sleep(return_delay(outcome.completed))
        if self.disposed or (self.live is not live):
            return
        live.panel.close()
        self._refresh_toc()
        if session is not None and 0 <= live.row < session.count:
            await self.render(live.row)
        self._refresh_chrome()


def _int_or_none(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None and str(value).strip() != "" else None
    except (TypeError, ValueError):
        return None
