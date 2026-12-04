"""Read-aloud in the Reader (phone, tablet and Flet Mini on the desktop: one control for all of them).

The playback logic is ``tts_core.ReadAloud`` (the same one the desktop EPUB reader uses): a chapter with an
embedded ``<audio>`` file plays that file, any other chapter is read live through the Audio / TTS key pool,
paragraph by paragraph, the next paragraphs generated ahead. The sound comes from one ``flet_audio.Audio`` service
(already a dependency; it plays on Android, iOS and desktop alike, so there is one route and the highlight stays in
step from Python). The paragraph being read is marked on the page by ``mark(text)``: the WebView bridge
(``GLRDR.ttsMark``) or the native page (``FallbackPage.set_tts_paragraph``), whichever the Reader is showing.

``ReaderTts.strip`` is the floating control strip (previous / play-pause / stop / next, speed, auto-continue,
TTS keys, close) the Reader's headphones button shows over its bottom bar. Speed and auto-continue are remembered
in ``epub_reader_tts_speed`` / ``epub_reader_tts_auto_continue`` (the desktop reader's own keys).
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from typing import Any, Callable, Optional

import flet as ft

import tts_core

log = logging.getLogger(__name__)

__all__ = ["AUTO_CONTINUE_KEY", "ReaderAudioPlayer", "ReaderTts", "SPEED_KEY", "TTS_KEYS_ROUTE"]

SPEED_KEY = "epub_reader_tts_speed"
AUTO_CONTINUE_KEY = "epub_reader_tts_auto_continue"
TTS_KEYS_ROUTE = ("settings.keys.pool", {"pool": "tts"})
STRIP_BOTTOM = 8  # the strip floats this far above the bottom bar
STRIP_SIDE = 12  # the strip's gap to the screen edges on a phone
STRIP_MAX_WIDTH = 520  # on a wider window (tablet, desktop) the strip stays this wide, centred


def strip_side_margin(width: Any) -> float:
    """The strip's left / right offset for a window ``width`` wide: the phone gap, or what centres a
    :data:`STRIP_MAX_WIDTH` strip on a wider window."""
    try:
        w = float(width or 0)
    except (TypeError, ValueError):
        w = 0.0
    return max(float(STRIP_SIDE), (w - STRIP_MAX_WIDTH) / 2.0) if w > 0 else float(STRIP_SIDE)


class ReaderAudioPlayer:
    """The ``player`` ``tts_core.ReadAloud`` drives, on one lazily created ``flet_audio.Audio`` service.

    ``ReadAloud`` calls ``play`` from a worker thread: every call is posted to the UI loop (``post``) and run there
    (``spawn``). ``on_completed()`` is called (on the UI loop) when a clip played to its end."""

    def __init__(self, *, post: Callable[..., Any], spawn: Callable[[Any], Any], on_completed: Callable[[], Any],
                 on_error: Optional[Callable[[str], Any]] = None) -> None:
        self.post = post
        self.spawn = spawn
        self.on_completed = on_completed
        self.on_error = on_error
        self.audio: Any = None
        self.path = ""

    def _ensure(self) -> Any:
        if self.audio is not None:
            return self.audio
        import flet_audio as fa

        self.audio = fa.Audio(src="", autoplay=False, volume=1.0, release_mode=fa.ReleaseMode.STOP,
                              on_state_change=self._on_state)
        return self.audio

    def _on_state(self, e: Any) -> None:
        value = getattr(getattr(e, "state", None), "value", None) or str(getattr(e, "state", "") or "")
        if str(value).lower() == "completed":
            self.on_completed()

    # ---- the ReadAloud player interface (any thread) ---------------------------------------------------

    def play(self, path: str, rate: float) -> None:
        self.post(self._play, str(path), float(rate))

    def pause(self) -> None:
        self.post(self._spawn_call, "pause")

    def resume(self) -> None:
        self.post(self._spawn_call, "resume")

    def stop(self) -> None:
        self.post(self._spawn_call, "release")

    # ---- UI loop ---------------------------------------------------------------------------------------

    def _play(self, path: str, rate: float) -> None:
        self.spawn(self._play_async(path, rate))

    async def _play_async(self, path: str, rate: float) -> None:
        try:
            audio = self._ensure()
            self.path = path
            audio.src = path
            audio.playback_rate = rate
            try:
                audio.update()
            except Exception:
                pass
            await audio.play(0)
        except Exception as exc:
            log.info("read-aloud playback failed: %s", exc)
            if self.on_error is not None:
                self.on_error(f"The audio could not be played ({type(exc).__name__}).")

    def _spawn_call(self, name: str) -> None:
        async def run() -> None:
            audio = self.audio
            if audio is None:
                return
            try:
                await getattr(audio, name)()
            except Exception:
                log.debug("audio %s failed", name, exc_info=True)

        self.spawn(run())

    def set_rate(self, rate: float) -> None:
        audio = self.audio
        if audio is not None:
            audio.playback_rate = float(rate)
            try:
                audio.update()
            except Exception:
                pass


class ReaderTts:
    """The read-aloud controller and its strip; the Reader supplies what it knows through callables."""

    def __init__(
        self,
        *,
        chapter_html: Callable[[], str],
        resolve_audio: Callable[[str], str],
        mark: Callable[[str], Any],
        clear_mark: Callable[[], Any],
        post: Callable[..., Any],
        spawn: Callable[[Any], Any],
        run_io: Callable[..., Any],
        config_get: Callable[[str, Any], Any],
        config_set: Callable[[str, Any], Any],
        config_snapshot: Callable[[], dict],
        open_keys: Callable[[], Any],
        next_chapter: Callable[[], Any],
        update: Callable[..., Any],
        notify: Optional[Callable[[str], Any]] = None,
        cache_dir: Optional[str] = None,
        player_factory: Optional[Callable[..., Any]] = None,
        synth_factory: Optional[Callable[[dict, str], tuple]] = None,
        on_close: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.chapter_html = chapter_html
        self.resolve_audio = resolve_audio
        self.mark = mark
        self.clear_mark = clear_mark
        self.post = post
        self.spawn = spawn
        self.run_io = run_io
        self.config_get = config_get
        self.config_set = config_set
        self.config_snapshot = config_snapshot
        self.open_keys = open_keys
        self.next_chapter = next_chapter
        self.update = update
        self.notify = notify
        self.on_close = on_close
        self.cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "glossarion-reader")
        self.synth_factory = synth_factory or tts_core.make_live_synth
        self.continue_pending = False
        self.visible = False
        speed = _float(config_get(SPEED_KEY, 1.0), 1.0)
        self.speed = speed if speed in tts_core.READER_SPEEDS else 1.0
        self.auto_continue = bool(config_get(AUTO_CONTINUE_KEY, False))
        make_player = player_factory or ReaderAudioPlayer
        self.player = make_player(post=post, spawn=spawn, on_completed=self._on_completed, on_error=self.show_error)
        self.read = tts_core.ReadAloud(
            self.player, cache_dir=os.path.join(self.cache_dir, "tts_clips"), speed=self.speed,
            on_highlight=lambda n: post(self._on_highlight, int(n)),
            on_state=lambda s: post(self._on_state, str(s)),
            on_error=lambda m: post(self.show_error, str(m)),
            on_end=lambda: post(self._on_end))
        self._build_strip()

    # ---- strip -----------------------------------------------------------------------------------------

    def _build_strip(self) -> None:
        def button(icon: Any, tooltip: str, handler: Callable[..., Any], key: str) -> ft.IconButton:
            return ft.IconButton(icon=icon, tooltip=tooltip, on_click=handler, key=key, icon_size=22,
                                 style=ft.ButtonStyle(padding=ft.Padding.all(6)))

        self.prev_button = button(ft.Icons.SKIP_PREVIOUS, "Previous paragraph", lambda e=None: self.previous(),
                                  "reader-tts-prev")
        self.play_button = button(ft.Icons.PLAY_ARROW, "Play / pause", lambda e=None: self.spawn(self.play_pause()),
                                  "reader-tts-play")
        self.stop_button = button(ft.Icons.STOP, "Stop", lambda e=None: self.stop(), "reader-tts-stop")
        self.next_button = button(ft.Icons.SKIP_NEXT, "Next paragraph", lambda e=None: self.forward(),
                                  "reader-tts-next")
        self.speed_button = ft.PopupMenuButton(
            content=ft.Container(content=ft.Text(_speed_label(self.speed), key="reader-tts-speed-text"),
                                 padding=ft.Padding.symmetric(horizontal=8, vertical=6)),
            tooltip="Reading speed",
            items=[ft.PopupMenuItem(content=_speed_label(v), on_click=lambda e, v=v: self.set_speed(v),
                                    key=f"reader-tts-speed-{_speed_label(v)}") for v in tts_core.READER_SPEEDS],
            key="reader-tts-speed")
        self.auto_button = ft.IconButton(
            icon=ft.Icons.PLAYLIST_PLAY, tooltip="Auto-continue into the next chapter", icon_size=22,
            selected=self.auto_continue, on_click=lambda e=None: self.toggle_auto(), key="reader-tts-auto",
            style=ft.ButtonStyle(padding=ft.Padding.all(6)))
        self.keys_button = button(ft.Icons.KEY, "TTS keys: the Audio / TTS key pool", lambda e=None: self.open_keys(),
                                  "reader-tts-keys")
        self.close_button = button(ft.Icons.CLOSE, "Close read-aloud", lambda e=None: self.close(), "reader-tts-close")
        self.status = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, max_lines=2,
                              overflow=ft.TextOverflow.ELLIPSIS, key="reader-tts-status", visible=False)
        self.row = ft.Row([self.prev_button, self.play_button, self.stop_button, self.next_button, self.speed_button,
                           self.auto_button, self.keys_button, self.close_button], spacing=0, wrap=False,
                          scroll=ft.ScrollMode.AUTO, alignment=ft.MainAxisAlignment.CENTER)
        self.strip = ft.Container(
            content=ft.Column([self.row, self.status], spacing=0, tight=True),
            padding=ft.Padding.symmetric(horizontal=8, vertical=4), border_radius=16,
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH, visible=False, left=STRIP_SIDE, right=STRIP_SIDE,
            bottom=STRIP_BOTTOM,
            shadow=ft.BoxShadow(blur_radius=8, color=ft.Colors.with_opacity(0.25, ft.Colors.BLACK)),
            key="reader-tts-strip")

    def set_width(self, width: float) -> None:
        """The window width: the strip is capped at :data:`STRIP_MAX_WIDTH` and centred on a wide window."""
        side = strip_side_margin(width)
        if side == self.strip.left and side == self.strip.right:
            return
        self.strip.left = self.strip.right = side
        if self.visible:
            self.update(self.strip)

    def set_bottom(self, bottom: float) -> None:
        self.strip.bottom = bottom + STRIP_BOTTOM
        if self.visible:
            self.update(self.strip)

    def show_strip(self, visible: bool = True) -> None:
        self.visible = bool(visible)
        self.strip.visible = self.visible
        self.update(self.strip)

    # ---- transport -------------------------------------------------------------------------------------

    async def prepare(self) -> str:
        """Load the chapter on screen into the core and set the provider up. Returns the mode."""
        read = self.read
        mode = read.load(self.chapter_html(), self.resolve_audio)
        config = self.config_snapshot()
        info = tts_core.resolve_tts_setup(config)
        synth = None
        if mode == tts_core.MODE_LIVE:
            try:
                synth, info = await self.run_io(self.synth_factory, config, "")
            except Exception as exc:
                log.info("read-aloud setup failed: %s", exc)
                info = dict(info, ok=False, error=f"Text-to-speech is not available: {exc}")
        read.configure(synth, info)
        if mode == tts_core.MODE_EMPTY:
            self.show_status("No text to read in this chapter.")
        elif mode == tts_core.MODE_LIVE and synth is None:
            self.show_error(info.get("error") or "No text-to-speech provider is set.")
        elif mode == tts_core.MODE_EMBEDDED:
            self.show_status("Playing the chapter's embedded audio.")
        else:
            self.show_status("")
        return mode

    async def play_pause(self) -> None:
        state = self.read.state
        if state == tts_core.READ_IDLE:
            mode = await self.prepare()
            if mode == tts_core.MODE_EMPTY or (mode == tts_core.MODE_LIVE and self.read.synth is None):
                return
            self.read.start()
        else:
            self.read.toggle()

    def stop(self) -> None:
        self.continue_pending = False
        self.read.stop()
        self.clear_mark()

    def previous(self) -> None:
        self.read.prev_paragraph()

    def forward(self) -> None:
        self.read.next_paragraph()

    def set_speed(self, speed: float) -> None:
        self.speed = self.read.set_speed(speed)
        self.config_set(SPEED_KEY, self.speed)
        if hasattr(self.player, "set_rate"):
            self.player.set_rate(self.speed)
        self.speed_button.content.content.value = _speed_label(self.speed)
        self.update(self.speed_button)

    def toggle_auto(self) -> None:
        self.auto_continue = not self.auto_continue
        self.config_set(AUTO_CONTINUE_KEY, self.auto_continue)
        self.auto_button.selected = self.auto_continue
        self.update(self.auto_button)

    def close(self) -> None:
        self.stop()
        self.show_strip(False)
        if self.on_close is not None:
            self.on_close()

    def dispose(self) -> None:
        try:
            self.read.close()
        except Exception:
            pass

    # ---- the Reader's side -----------------------------------------------------------------------------

    def chapter_changed(self) -> None:
        """Another chapter is drawn: stop the clip of the old one; an auto-continue starts the new one."""
        pending, self.continue_pending = self.continue_pending, False
        if self.read.state != tts_core.READ_IDLE:
            self.read.stop()
        self.clear_mark()
        self.read.mode = tts_core.MODE_EMPTY
        if pending and self.visible:
            async def go() -> None:
                await asyncio.sleep(1.0)  # the page is loading: the mark needs it on screen
                await self.play_pause()

            self.spawn(go())

    # ---- callbacks (UI loop) -----------------------------------------------------------------------------

    def _on_completed(self) -> None:
        self.read.clip_finished()

    def _on_highlight(self, number: int) -> None:
        text = next((p["text"] for p in self.read.paragraphs if p["n"] == number), "")
        if text:
            self.mark(text)

    def _on_state(self, state: str) -> None:
        playing = state == tts_core.READ_PLAYING
        self.play_button.icon = ft.Icons.PAUSE if playing else ft.Icons.PLAY_ARROW
        if state == tts_core.READ_LOADING:
            self.show_status("Generating speech…")
        elif playing and self.read.mode == tts_core.MODE_LIVE:
            self.show_status("")
        self.update(self.play_button)

    def _on_end(self) -> None:
        self.clear_mark()
        if not self.auto_continue:
            self.show_status("Finished the chapter.")
            return
        self.continue_pending = True
        try:
            self.next_chapter()
        except Exception:
            self.continue_pending = False

    def show_status(self, text: str, *, error: bool = False) -> None:
        self.status.value = text
        self.status.visible = bool(text)
        self.status.color = ft.Colors.ERROR if error else ft.Colors.ON_SURFACE_VARIANT
        self.update(self.status, self.strip)

    def show_error(self, message: str) -> None:
        self.show_status(message, error=True)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _speed_label(value: float) -> str:
    return f"{value:g}x"
