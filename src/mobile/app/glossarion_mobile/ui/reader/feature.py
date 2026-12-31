"""ReaderFeature: wires the U5 Reader into GlossarionApp.

``await ReaderFeature.install(app)``, called in ``GlossarionApp.start`` after
``_install_chat()`` (it reads the chat feature for "Ask in chat") and after the
Library feature (whose ``LibraryService.book_for_bid`` resolves route ids):

1. wraps the shell's screen factory for ``/reader/<bid>`` (``ReaderScreen``);
   every other route falls through;
2. owns one ``ReaderServer`` (127.0.0.1, random port, token paths), started
   lazily on the first open and stopped by ``detach``; its event fallback is
   routed to the Reader on screen;
3. offers ``open_book`` / ``open_file`` for the Library, the Book page, job
   cards and the IntentRouter's "Open in Reader": they register the target
   (Prefs file ref → opaque id; the book row or file is passed in-process,
   never in the route) and navigate to ``/reader/<bid>[?ch=&mode=]``;
4. finds the Book page (the desktop Book Details) of what a Reader shows, for its ⓘ / ⋯ › Open Book
   Details (``book_details``): the Library row it was opened on, else the row a file opened by path
   belongs to (``library.feature.library_book_for_path``), else the EPUB / TXT / workspace's own page
   (``LibraryService.book_for_bid`` synthesises its row);
5. marks the ``reader`` route implemented (``IMPLEMENTED_ROUTES``).

No desktop logic lives here: the Reader binds to ``reader_doc``,
``reader_overlay``, ``workspace_reader``, ``live_stream`` and ``library_core``.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, Callable, Mapping, Optional

from glossarion_mobile.ui.router import RouteMatch

__all__ = ["DETAILS_NO_LIBRARY", "DETAILS_NOT_A_BOOK", "IMPLEMENTED_ROUTES", "ReaderFeature", "SCREEN_ROUTES"]

log = logging.getLogger("glossarion.reader")

SCREEN_ROUTES = ("reader",)
MAX_PENDING = 64  # in-process open requests kept (book rows / files by route id)
IMPLEMENTED_ROUTES = frozenset(SCREEN_ROUTES)
#: Files that have a Book page of their own when no Library row holds them (the Library's book types).
DETAILS_FILE_EXTENSIONS = (".epub", ".txt")
DETAILS_NO_LIBRARY = "The Library is not available in this session"
DETAILS_NOT_A_BOOK = ("Book Details are for EPUB and TXT books and translation workspaces; "
                      "this file is not in the Library")
DETAILS_GONE = "This book is no longer available"
SCAN_WAIT_SECONDS = 30.0  # the Book page lookup waits this long for a Library scan that another screen runs


class ReaderFeature:
    def __init__(self, app: Any, *, server_factory: Optional[Callable[..., Any]] = None,
                 core: Any = None) -> None:
        self.app = app
        self.page = getattr(app, "page", None)
        self._server_factory = server_factory
        self._core = core
        self.server: Any = None
        self._fallback_factory: Optional[Callable[[RouteMatch], Any]] = None
        self.pending: dict = {}  # bid -> what the id resolves to in-process (book row / file path)
        # bid -> one open request's arguments (chapter file name / raw_only / resume): consumed by the
        # screen it opens, so a later route-only open (deep link, notification) never reuses them.
        self.once: dict = {}
        self.screens: list = []
        self.active: Any = None

    # ---- install --------------------------------------------------------------------------

    @classmethod
    async def install(cls, app: Any, **kwargs: Any) -> "ReaderFeature":
        feature = cls(app, **kwargs)
        feature.attach()
        return feature

    def attach(self) -> None:
        app = self.app
        app.reader = self
        shell = getattr(app, "shell", None)
        if shell is not None and self._fallback_factory is None:
            self._fallback_factory = shell.screen_factory
            shell.screen_factory = self.screen_factory

    def detach(self) -> None:
        server, self.server = self.server, None
        if server is not None:
            try:
                server.stop()
            except Exception:
                pass

    # ---- shared services ----------------------------------------------------------------------

    @property
    def core(self) -> Any:
        if self._core is None:
            library = self.library
            core = getattr(library, "core", None)
            if core is None:
                from glossarion_mobile.services.library import SharedCore

                core = SharedCore()
            self._core = core
        return self._core

    @property
    def library(self) -> Any:
        app = self.app
        for name in ("library", "library_service"):
            candidate = getattr(app, name, None)
            if candidate is not None and hasattr(candidate, "book_for_bid"):
                return candidate
        for name in ("library_feature", "library"):
            feature = getattr(app, name, None)
            service = getattr(feature, "service", None)
            if service is not None and hasattr(service, "book_for_bid"):
                return service
        return None

    def ensure_server(self) -> Any:
        if self.server is not None and getattr(self.server, "running", True):
            return self.server
        factory = self._server_factory
        if factory is None:
            from glossarion_mobile.services.reader_server import ReaderServer

            factory = ReaderServer
        try:
            server = factory(on_event=self._on_server_event)
            server.start()
        except Exception:
            log.exception("the reader server could not start; the native reader is used")
            return None
        self.server = server
        return server

    def _on_server_event(self, payload: dict) -> None:
        screen = self.active
        if screen is not None and not getattr(screen, "disposed", True):
            screen.on_http_event(payload)

    # ---- resolving ids ----------------------------------------------------------------------------

    def resolve(self, bid: str) -> Optional[dict]:
        """Route id → ``{"book": row}`` or ``{"path": file}`` (blocking; the Reader calls it on the io pool)."""
        pending = self.pending.get(bid) or {}
        if pending.get("book"):
            return {"book": dict(pending["book"])}
        if pending.get("path"):
            return {"path": pending["path"]}
        library = self.library
        if library is not None:
            try:
                book = library.book_for_bid(bid)
            except Exception:
                log.exception("resolving book %s failed", bid)
                book = None
            if book:
                return {"book": dict(book)}
        prefs = getattr(self.app, "prefs", None)
        if prefs is not None and hasattr(prefs, "resolve_file_ref"):
            try:
                path = prefs.resolve_file_ref(bid)
            except Exception:
                path = None
            if path:
                return {"path": path}
        return None

    # ---- Book Details (hotfix 3 issue 6) ------------------------------------------------------------

    def book_details_blocking(self, bid: str, target: Optional[Mapping[str, Any]] = None) -> tuple:
        """``(Book page route id, "")`` for what the Reader at ``bid`` shows, else ``(None, reason)``.

        ``target`` is the Reader's ``{"book": row}`` / ``{"path": file or folder}`` (default: ``resolve(bid)``).
        A Library row is its own Book page; a file or workspace opened by path is the Library row it belongs
        to (``library_book_for_path``: its compiled EPUB, a file in its workspace, its raw); otherwise an EPUB,
        a TXT or a translation workspace gets its own Book page (``LibraryService.book_for_bid`` synthesises
        the row: the EPUB's details). Blocking (the folder checks)."""
        library = self.library
        if library is None or not hasattr(library, "bid_for"):
            return None, DETAILS_NO_LIBRARY
        target = dict(target or {}) or dict(self.resolve(bid) or {})
        book = target.get("book")
        if book and not book.get("synthesised"):
            return library.bid_for(dict(book)), ""
        if book:  # a row the Library made up from a file's route id (a deep link): the file's own book
            from glossarion_mobile.services.library import book_identity

            target = {"path": book_identity(book)}
        path = os.path.abspath(str(target.get("path") or "")) if target.get("path") else ""
        if not path or not os.path.exists(path):
            return None, DETAILS_GONE
        from glossarion_mobile.ui.library.feature import library_book_for_path

        found = library_book_for_path(library, path)
        if found is not None:
            return library.bid_for(found), ""
        own = os.path.isfile(os.path.join(path, "translation_progress.json")) if os.path.isdir(path) \
            else path.lower().endswith(DETAILS_FILE_EXTENSIONS)
        if not own:
            return None, DETAILS_NOT_A_BOOK
        synthesise = getattr(type(library), "_synthesise", None)  # as ToolsContext.bid_for_folder
        row = synthesise(path) if callable(synthesise) else None
        if row is None:
            return None, DETAILS_NOT_A_BOOK
        return (library.remember(row) if hasattr(library, "remember") else library.bid_for(row)), ""

    async def book_details(self, bid: str, target: Optional[Mapping[str, Any]] = None) -> tuple:
        """:meth:`book_details_blocking` off the UI loop. A file opened by path before the Library was ever
        scanned (the Reader from the chat, Files or Open with) scans it quietly first, like the chat's
        attachment lookup, so the file finds its book."""
        library = self.library
        snapshot = getattr(library, "snapshot", None)
        book = (target or {}).get("book")
        by_path = bool((target or {}).get("path")) if not book else bool(book.get("synthesised"))
        if by_path and snapshot is not None and not getattr(snapshot, "scanned_at", None) \
                and hasattr(library, "refresh"):
            try:
                scanned = await library.refresh(quiet=True, reason="reader")  # first use: scan quietly
                if scanned is None and getattr(library, "scanning", False):
                    await self._next_scan(library)  # another scan runs (Library home, cloud sync): read its result
            except Exception:
                log.debug("scanning the Library for the Reader failed", exc_info=True)
        return await self._run_io(self.book_details_blocking, bid, target)

    @staticmethod
    async def _next_scan(library: Any) -> None:
        """Wait (at most ``SCAN_WAIT_SECONDS``) for the scan that is running to publish its snapshot."""
        subscribe = getattr(library, "subscribe", None)
        if not callable(subscribe):
            return
        loop = asyncio.get_running_loop()
        published = loop.create_future()

        def on_snapshot(_snapshot: Any) -> None:
            loop.call_soon_threadsafe(lambda: published.done() or published.set_result(True))

        unsubscribe = subscribe(on_snapshot)
        try:
            await asyncio.wait_for(published, SCAN_WAIT_SECONDS)
        except asyncio.TimeoutError:
            log.debug("the running Library scan did not finish in %ss", SCAN_WAIT_SECONDS)
        finally:
            unsubscribe()

    def open_book_details(self, bid: str) -> None:
        """Show the Book page ``bid`` from the Reader: pushed over it, so Back returns to the Reader where it
        was (a Book page already under the Reader is the one shown: the shell returns to that depth). On a
        tablet the Book page is a main-area screen and would open behind the full-screen Reader, so the
        Reader closes first (its position is saved) - like the glossary's Add to glossary sheet rule."""
        shell = getattr(self.app, "shell", None)
        stack = list(getattr(shell, "stack", None) or [])
        if getattr(shell, "tablet", False) and stack and getattr(stack[-1], "fullscreen", False):
            self._go_back()
        navigate = getattr(self.app, "navigate_to", None)
        if navigate is not None:
            navigate("library.book", {"bid": bid})

    async def _run_io(self, fn: Callable[..., Any], *args: Any) -> Any:
        dispatcher = getattr(self.app, "dispatcher", None)
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            return await dispatcher.run_in_thread(fn, *args, name="gl-reader-io")
        return await asyncio.to_thread(fn, *args)

    def _register(self, *, book: Optional[Mapping[str, Any]] = None, path: Optional[str] = None) -> Optional[str]:
        library = self.library
        if book is not None and library is not None and hasattr(library, "bid_for"):
            try:
                return library.bid_for(book)
            except Exception:
                log.exception("registering the book failed")
        target = path or (str(book.get("output_folder") or book.get("path") or "") if book else "")
        if not target:
            return None
        prefs = getattr(self.app, "prefs", None)
        if prefs is not None and hasattr(prefs, "file_ref"):
            try:
                return prefs.file_ref(os.path.abspath(target), kind="book")
            except Exception:
                log.exception("registering %s failed", target)
        from glossarion_mobile.state.prefs import file_ref_id

        return file_ref_id(target)

    # ---- opening -----------------------------------------------------------------------------------

    def open_book(self, book: Optional[Mapping[str, Any]] = None, *, path: Optional[str] = None,
                  chapter: Optional[int] = None, chapter_filename: Optional[str] = None, mode: Optional[str] = None,
                  raw_only: bool = False, resume: bool = False) -> Optional[str]:
        """Open the Reader on a Library row or a file (no Library row needed); returns the route id.

        ``resume`` (the card's ▶ Continue, the Overview's "Continue · Ch N · P%") opens at the
        saved reading position instead of offering it.

        A chapter file of a translation workspace (Files › Open with › Reader on ``response_*.html``)
        opens that workspace -- its id, so its reading position and bookmarks are the book's -- at
        the file's chapter."""
        chapter_file = ""
        if path and book is None:
            from glossarion_mobile.ui.reader.session import workspace_for_chapter_file

            workspace = workspace_for_chapter_file(path)
            if workspace:
                chapter_file, path = os.path.abspath(path), workspace
        bid = self._register(book=book, path=path)
        if not bid:
            notify = getattr(self.app, "notify", None)
            if notify is not None:
                notify("This book could not be opened in the Reader")
            return None
        args: dict = {}
        if book is not None:
            args["book"] = dict(book)
        if path:
            args["path"] = os.path.abspath(path)
        once: dict = {"raw_only": bool(raw_only)}
        if chapter_filename:
            once["chapter_filename"] = str(chapter_filename)
        if chapter_file:
            once["chapter_file"] = chapter_file
        if resume:
            once["resume"] = True
        self.pending.pop(bid, None)
        self.pending[bid] = args
        self.once[bid] = once
        while len(self.pending) > MAX_PENDING:
            self.pending.pop(next(iter(self.pending)))
        while len(self.once) > MAX_PENDING:
            self.once.pop(next(iter(self.once)))
        query: dict = {}
        if chapter is not None:
            query["ch"] = int(chapter)
        if mode in ("translated", "original", "bilingual"):
            query["mode"] = mode
        navigate = getattr(self.app, "navigate_to", None)
        if navigate is not None:
            navigate("reader", {"bid": bid}, query or None)
        return bid

    def open_file(self, path: str) -> Optional[str]:
        """IntentRouter "Open in Reader" for a shared EPUB (imported into the Inbox)."""
        return self.open_book(path=path)

    # ---- screens ------------------------------------------------------------------------------------

    def _deps(self) -> Any:
        from glossarion_mobile.ui.reader.reader_view import ReaderDeps, webview_supported

        app = self.app
        page = self.page
        paths = getattr(app, "paths", None)
        cache_dir = None
        if paths is not None and getattr(paths, "cache", None):
            cache_dir = os.path.join(os.fspath(paths.cache), "reader")
        chat_view = getattr(app, "chat_view", None)
        files = getattr(app, "files", None)
        extras: dict = {}
        try:
            from glossarion_mobile.ui.theme import mono_family

            extras["mono_family"] = mono_family(page)
        except Exception:
            pass
        share = getattr(files, "share", None) if files is not None else None  # FileBridge.share(paths)
        if share is not None:
            extras["share_files"] = share
        opener = getattr(app, "opener", None)
        state = getattr(app, "state", None)
        extras["state"] = state  # the effective text scale (the Reader's "Text size in Aa" hint)
        # the app's settings context: the Reader Settings page shows the app's Reader settings rows (make_tile)
        extras["settings_ctx"] = lambda: getattr(getattr(app, "settings", None), "ctx", None)
        server = self.ensure_server() if webview_supported(page) else None
        # The jobs feature owns the one platform wakelock (reference-counted, services.wakelock).
        wakelock_owner = getattr(getattr(app, "jobs", None), "wakelock_owner", None)
        wakelock = wakelock_owner.holder("reader") if wakelock_owner is not None else None
        return ReaderDeps(
            page=page,
            dispatcher=getattr(app, "dispatcher", None),
            prefs=getattr(app, "prefs", None),
            config=getattr(app, "config_store", None),
            jobs=getattr(app, "job_service", None),
            resolve=self.resolve,
            server=server,
            core=self.core,
            notify=getattr(app, "notify", None),
            navigate_to=getattr(app, "navigate_to", None),
            go_back=self._go_back,
            copy_text=getattr(app, "_copy_text", None),
            open_url=getattr(opener, "launch", None),
            haptics=getattr(app, "haptics", None),
            cache_dir=cache_dir,
            width_signal=getattr(state, "width", None),
            ask_in_chat=self._ask_in_chat if chat_view is not None else None,
            add_to_glossary=self._add_to_glossary,
            open_auto_redaction=lambda: self.app.models_keys.open_auto_redaction(),
            book_details=self.book_details,
            open_book_details=self.open_book_details,
            webview_ok=lambda: webview_supported(page) and self.server is not None,
            wakelock=wakelock,
            push_overlay=self._push_overlay,
            pop_overlay=self._go_back,
            files=files,
            extras=extras,
        )

    def _go_back(self) -> None:
        back = getattr(self.app, "back", None)
        if callable(back):
            back()

    def _push_overlay(self, view: Any) -> None:
        """A full-screen View over the Reader (the page image viewer), on the shell's overlay stack."""
        shell = getattr(self.app, "shell", None)
        if shell is None:
            return
        shell.push_overlay(view)
        try:
            self.page.update()
        except Exception:
            pass

    def _add_to_glossary(self, term: str, book: Optional[dict] = None) -> Any:
        """Selection › Add to glossary: the GlossaryFeature (installed after the Reader) opens the book's
        glossary with a new entry for the term; without it the copy-only sheet stays."""
        feature = getattr(self.app, "glossary_feature", None)
        adder = getattr(feature, "add_term", None)
        if adder is None:
            from glossarion_mobile.ui.reader.sheets import GlossaryEntryStub

            copy = getattr(self.app, "_copy_text", None) or (lambda _text: None)
            GlossaryEntryStub(term, on_copy=copy, book_title=str((book or {}).get("name") or "")).show(self.page)
            return None
        return adder(term, book=book)

    def _ask_in_chat(self, text: str) -> None:
        """"Ask in chat": a fresh chat with the quoted selection as its draft."""
        app = self.app
        chat_view = getattr(app, "chat_view", None)
        try:
            env = getattr(chat_view, "env", None)
            chats = getattr(env, "chats", None)
            if chats is not None and getattr(chat_view, "bound", False):
                cid = chats.new_chat()
                open_chat = getattr(app, "_open_chat", None)
                if open_chat is not None:
                    open_chat(cid)
                if chat_view.cid != cid:
                    chat_view.load_chat(cid)
        except Exception:
            log.exception("creating a chat for the selection failed")
        prefill = getattr(app, "prefill_composer", None)
        if prefill is not None:
            prefill(text)

    def make_screen(self, match: RouteMatch) -> Any:
        from glossarion_mobile.ui.reader.reader_view import ReaderScreen

        bid = match.params.get("bid", "")
        args = dict(self.pending.get(bid) or {})
        args.update(self.once.pop(bid, None) or {})
        screen = ReaderScreen(match, self._deps(), args=args)
        self.active = screen
        self.screens.append(bid)
        del self.screens[:-20]
        return screen

    def screen_factory(self, match: RouteMatch) -> Any:
        if match.name in SCREEN_ROUTES:
            try:
                return self.make_screen(match)
            except Exception:
                log.exception("building the reader failed")
        if self._fallback_factory is None:
            raise LookupError(f"no screen for {match.name}")
        return self._fallback_factory(match)
