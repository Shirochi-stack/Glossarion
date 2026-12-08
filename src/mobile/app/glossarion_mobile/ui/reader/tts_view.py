"""Read-aloud in the Reader (phone, tablet and Flet Mini on the desktop: one control for all of them).

The playback logic is ``tts_core.ReadAloud`` (the same one the desktop EPUB reader uses): a chapter with an
embedded ``<audio>`` file plays that file, any other chapter is read live through the Audio / TTS key pool,
paragraph by paragraph, the next paragraphs generated ahead. The sound comes from one ``flet_audio.Audio`` service
(already a dependency; it plays on Android, iOS and desktop alike, so there is one route and the highlight stays in
step from Python). The paragraph being read is marked on the page by ``mark(text)``: the WebView bridge
(``GLRDR.ttsMark``) or the native page (``FallbackPage.set_tts_paragraph``), whichever the Reader is showing.

Read-aloud on a chapter with no audio of its own while no TTS model is set opens ``TtsSetupDialog`` ("choose a
voice", ``tts_voice_setup``): the Halgakos voice on Inworld with the reader's own key (every build, phones included),
the local Halgakos voice (only where PyTorch is importable and the build ships the voice clip: never on phones) or
the Audio / TTS key pool. A ``koboldpull/`` voice in that pool (Search Hugging Face › "Use with KoboldCpp") is read
through ``koboldpull.speech`` like any pool entry: KoboldCpp's CUDA build speaks on an NVIDIA card by itself.

Reading goes on by itself (auto-continue, on by default like the desktop reader): paragraph after paragraph, the page
following the voice (``mark`` turns / scrolls to the paragraph), the next clips generated while one plays and, near
a chapter's end, the next chapter's first clips too (``tts_core.ReadAloud.prefetch_chapter``), then on into that
chapter. Before reading with the local Halgakos voice on a computer with an NVIDIA card, the strip asks once per run
whether to download the GPU speech engine (``tts_voice_setup.gpu_offer``, its size in the question); the download's
progress shows in the strip while the processor reads.

``ReaderTts.strip`` is the floating control strip (previous / play-pause / stop / next, speed, auto-continue,
Text to Speech Reasoning, TTS keys, close) the Reader's headphones button shows over its bottom bar. Speed and
auto-continue are remembered in ``epub_reader_tts_speed`` / ``epub_reader_tts_auto_continue`` (the desktop reader's
own keys); the reasoning toggle is ``tts_reasoning_enabled``, the switch Settings › Text to Speech Reasoning and the
desktop app show too (``tts_reasoning``: a text model writes each clip's speaking direction).
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui.theme import HIT_TARGET

import tts_core
import tts_reasoning
import tts_voice_setup

log = logging.getLogger(__name__)
#: the Text to Speech Reasoning toggle's picture (src/mobile/app/assets, a copy of src/ui_icons/tts_reasoning.png)
REASONING_ICON = "tts_reasoning.png"

__all__ = ["AUTO_CONTINUE_KEY", "GPU_TITLE", "ReaderAudioPlayer", "ReaderTts", "SPEED_KEY", "TTS_KEYS_ROUTE",
           "TtsSetupDialog"]

SPEED_KEY = "epub_reader_tts_speed"
AUTO_CONTINUE_KEY = "epub_reader_tts_auto_continue"
TTS_KEYS_ROUTE = ("settings.keys.pool", {"pool": "tts"})
STRIP_BOTTOM = 8  # the strip floats this far above the bottom bar
STRIP_SIDE = 12  # the strip's gap to the screen edges on a phone
STRIP_MAX_WIDTH = 520  # on a wider window (tablet, desktop) the strip stays this wide, centred
GPU_TITLE = "Read aloud: GPU speech engine"
#: the GPU speech engine offer is made once per app run (a "Use the processor" answer is not asked again until then)
_GPU_ASKED: list = []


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


class TtsSetupDialog:
    """"Choose a voice" (``dialog``: an ``ft.AlertDialog``). The reader's choice comes back through ``on_inworld(key)``,
    ``on_local(model_id)`` (after the download), ``on_other()`` and ``on_cancel()``. ``run_io(fn, *args)`` runs the
    download off the UI loop, ``post`` brings its progress back, ``installer(model_id, progress)`` installs the speech
    engine when it is missing and downloads (``tts_voice_setup.install_local_voice``; tests pass a fake)."""

    def __init__(self, *, on_inworld: Callable[[str], Any], on_local: Callable[[str], Any],
                 on_other: Callable[[], Any], on_cancel: Callable[[], Any], spawn: Callable[[Any], Any],
                 run_io: Callable[..., Any], post: Callable[..., Any], update: Callable[..., Any],
                 local_status: Optional[dict] = None, installer: Optional[Callable[..., Any]] = None) -> None:
        self.on_inworld, self.on_local, self.on_other, self.on_cancel = on_inworld, on_local, on_other, on_cancel
        self.spawn, self.run_io, self.post, self.update = spawn, run_io, post, update
        self.local_status = dict(local_status if local_status is not None else tts_voice_setup.local_voice_status())
        self.installer = installer
        self.installing = False
        small = ft.TextThemeStyle.BODY_SMALL
        steps = [ft.Text(f"{i}. {text}", theme_style=small) for i, text in enumerate(tts_voice_setup.INWORLD_STEPS, 1)]
        self.signup = ft.TextButton(content=tts_voice_setup.INWORLD_SIGNUP_URL, url=tts_voice_setup.INWORLD_SIGNUP_URL,
                                    key="reader-tts-setup-signup")
        self.key_field = ft.TextField(label="Inworld API key", password=True, can_reveal_password=True, dense=True,
                                      on_submit=lambda e=None: self.use_inworld(), key="reader-tts-setup-key")
        self.key_error = ft.Text("", color=ft.Colors.ERROR, theme_style=small, visible=False,
                                 key="reader-tts-setup-key-error")
        self.inworld_button = ft.FilledButton(content="Use this voice", on_click=lambda e=None: self.use_inworld(),
                                              key="reader-tts-setup-inworld")
        sections = [
            ft.Text("This chapter has no audio of its own and no text-to-speech voice is set up yet. Pick a voice "
                    "to read it aloud:"),
            _section("Halgakos voice on Inworld", [
                *steps, self.signup,
                ft.Text(tts_voice_setup.INWORLD_NOTE, theme_style=small, color=ft.Colors.ON_SURFACE_VARIANT),
                self.key_field, self.key_error, self.inworld_button]),
        ]
        self.model_choice = self.local_button = self.local_progress = self.local_label = None
        if self.local_status.get("offered"):
            self.model_choice = ft.Dropdown(
                value=tts_voice_setup.LOCAL_DEFAULT_MODEL, dense=True, key="reader-tts-setup-model",
                options=[ft.DropdownOption(key=mid, text=f"{label}: about {size:g} GB")
                         for mid, label, size in tts_voice_setup.LOCAL_MODELS])
            self.local_button = ft.FilledTonalButton(
                content="Install and read", on_click=lambda e=None: self.install_local(),
                disabled=not (self.local_status.get("ready") or self.local_status.get("installable")),
                key="reader-tts-setup-local")
            self.local_progress = ft.ProgressBar(value=0, visible=False, key="reader-tts-setup-progress")
            reason = str(self.local_status.get("reason") or "")
            self.local_label = ft.Text(reason, theme_style=small, color=ft.Colors.ON_SURFACE_VARIANT,
                                       visible=bool(reason), key="reader-tts-setup-local-status")
            sections.append(_section("Install the local Halgakos voice", [
                ft.Text(tts_voice_setup.LOCAL_NOTE, theme_style=small),
                self.model_choice, self.local_button, self.local_progress, self.local_label]))
        self.other_button = ft.OutlinedButton(content="TTS keys…", icon=ft.Icons.KEY,
                                              on_click=lambda e=None: self.use_other(), key="reader-tts-setup-other")
        sections.append(_section("Another TTS model", [
            ft.Text("OpenAI-compatible or local servers, Gemini, Google Cloud, other Inworld voices.",
                    theme_style=small), self.other_button]))
        self.cancel_button = ft.TextButton(content="Not now", on_click=lambda e=None: self.cancel(),
                                           key="reader-tts-setup-cancel")
        self.dialog = ft.AlertDialog(
            title=ft.Text("Read aloud: choose a voice"), modal=True,
            content=ft.Container(ft.Column(sections, tight=True, spacing=12, scroll=ft.ScrollMode.AUTO), width=460),
            actions=[self.cancel_button], key="reader-tts-setup")

    def use_inworld(self) -> None:
        key = str(self.key_field.value or "").strip()
        error = tts_voice_setup.inworld_key_error(key)
        self.key_error.value = error
        self.key_error.visible = bool(error)
        self.update(self.key_error)
        if not error:
            self.on_inworld(key)

    def use_other(self) -> None:
        self.on_other()

    def cancel(self) -> None:
        if not self.installing:
            self.on_cancel()

    def install_local(self) -> None:
        if self.installing or self.model_choice is None:
            return
        self.installing = True
        model_id = str(self.model_choice.value or tts_voice_setup.LOCAL_DEFAULT_MODEL)
        for control in (self.local_button, self.model_choice, self.cancel_button):
            control.disabled = True
        self.local_progress.visible = True
        self.local_label.value = f"Downloading {model_id}…"
        self.local_label.visible = True
        self.update(self.local_button, self.model_choice, self.cancel_button, self.local_progress, self.local_label)
        installer = self.installer or (lambda mid, progress: tts_voice_setup.install_local_voice(
            mid, progress=progress))

        def progress(done: float, total: float) -> None:
            self.post(self._progress, float(done), float(total))

        async def run() -> None:
            try:
                await self.run_io(installer, model_id, progress)
            except Exception as exc:
                self.installing = False
                self.local_label.value = f"The install failed: {exc}"
                for control in (self.local_button, self.model_choice, self.cancel_button):
                    control.disabled = False
                self.local_progress.visible = False
                self.update(self.local_button, self.model_choice, self.cancel_button, self.local_progress,
                            self.local_label)
                return
            self.installing = False
            self.on_local(model_id)

        self.spawn(run())

    def _progress(self, done: float, total: float) -> None:
        if self.local_progress is None or total == 0:
            return
        self.local_progress.value = min(1.0, done / abs(total))
        if total < 0:   # the speech engine (a negative total), before the model
            self.local_label.value = (f"Downloading the speech engine… {done / 1024 ** 2:.0f} of "
                                      f"{-total / 1024 ** 2:.0f} MB")
            self.update(self.local_progress, self.local_label)
            return
        self.local_label.value = f"Downloading… {done / 1024 ** 3:.2f} of about {total / 1024 ** 3:.1f} GB"
        self.update(self.local_progress, self.local_label)


def _section(title: str, controls: list) -> ft.Container:
    return ft.Container(
        content=ft.Column([ft.Text(title, weight=ft.FontWeight.BOLD), *controls], spacing=6, tight=True),
        padding=ft.Padding.all(10), border_radius=12, bgcolor=ft.Colors.SURFACE_CONTAINER)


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
        present_dialog: Optional[Callable[[Any], Any]] = None,
        dismiss_dialog: Optional[Callable[[Any], Any]] = None,
        local_status: Optional[Callable[[], dict]] = None,
        installer: Optional[Callable[..., Any]] = None,
        next_chapter_html: Optional[Callable[[], str]] = None,
        gpu_offer: Optional[Callable[[], str]] = None,
        gpu_install: Optional[Callable[..., bool]] = None,
    ) -> None:
        self.chapter_html = chapter_html
        self.next_chapter_html = next_chapter_html  # the chapter auto-continue reads next ('' at the book's end)
        self.gpu_offer = gpu_offer or tts_voice_setup.gpu_offer
        self.gpu_install = gpu_install or tts_voice_setup.install_gpu_engine_in_background
        self.gpu_dialog: Any = None
        self.gpu_note = ""
        self._gpu_percent: Optional[int] = None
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
        self.present_dialog = present_dialog
        self.dismiss_dialog = dismiss_dialog
        self.local_status = local_status or tts_voice_setup.local_voice_status
        self.installer = installer
        self.setup: Optional[TtsSetupDialog] = None
        self.setup_dismissed = False
        self.cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "glossarion-reader")
        self.synth_factory = synth_factory or tts_core.make_live_synth
        self.continue_pending = False
        self.visible = False
        speed = _float(config_get(SPEED_KEY, 1.0), 1.0)
        self.speed = speed if speed in tts_core.READER_SPEEDS else 1.0
        self.auto_continue = bool(config_get(AUTO_CONTINUE_KEY, True))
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
                                 size_constraints=HIT_TARGET, style=ft.ButtonStyle(padding=ft.Padding.all(6)))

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
            icon=ft.Icons.PLAYLIST_PLAY, tooltip="Read on through the pages and into the next chapter", icon_size=22,
            selected=self.auto_continue, on_click=lambda e=None: self.toggle_auto(), key="reader-tts-auto",
            size_constraints=HIT_TARGET, style=ft.ButtonStyle(padding=ft.Padding.all(6)))
        # Text to Speech Reasoning: the same switch as Settings › Text to Speech Reasoning (tts_reasoning_enabled)
        self.reasoning = tts_reasoning.enabled(self.config_snapshot())
        self.reasoning_button = ft.IconButton(
            icon=ft.Image(src=REASONING_ICON, width=24, height=24, opacity=1.0 if self.reasoning else 0.45),
            tooltip=tts_reasoning.TOGGLE_TOOLTIP, selected=self.reasoning,
            on_click=lambda e=None: self.toggle_reasoning(), key="reader-tts-reasoning",
            size_constraints=HIT_TARGET, style=ft.ButtonStyle(padding=ft.Padding.all(6)))
        self.keys_button = button(ft.Icons.KEY, "TTS keys: the Audio / TTS key pool", lambda e=None: self.open_keys(),
                                  "reader-tts-keys")
        self.close_button = button(ft.Icons.CLOSE, "Close read-aloud", lambda e=None: self.close(), "reader-tts-close")
        self.status = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, max_lines=2,
                              overflow=ft.TextOverflow.ELLIPSIS, key="reader-tts-status", visible=False)
        self.row = ft.Row([self.prev_button, self.play_button, self.stop_button, self.next_button, self.speed_button,
                           self.auto_button, self.reasoning_button, self.keys_button, self.close_button], spacing=0,
                          wrap=False,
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
        if visible:
            self.sync_settings()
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
            if mode == tts_core.MODE_LIVE and self.offer_setup_if_needed():
                return
            if mode == tts_core.MODE_EMPTY or (mode == tts_core.MODE_LIVE and self.read.synth is None):
                return
            if mode == tts_core.MODE_LIVE and self.offer_gpu_if_wanted():
                return
            self.read.start()
        else:
            self.read.toggle()

    # ---- the GPU speech engine offer (local voice, NVIDIA card; the desktop reader's own question) -----------

    def offer_gpu_if_wanted(self) -> bool:
        """Ask once per run, before reading with the local voice, whether to download the GPU speech engine
        (``tts_voice_setup.gpu_offer``: the card, the size and the folder). True: the question is open and reading
        starts from its answer."""
        setup = self.read.setup or {}
        if (_GPU_ASKED or self.present_dialog is None
                or str(setup.get("provider") or "").strip().lower() not in tts_core.TTS_PROVIDER_HALGAKOS_LOCAL):
            return False
        try:
            text = str(self.gpu_offer() or "")
        except Exception:
            text = ""
        if not text:
            return False
        _GPU_ASKED.append(True)
        download = ft.FilledButton(content=f"Download ({tts_voice_setup.GPU_DOWNLOAD_GB:g} GB)",
                                   on_click=lambda e=None: self._gpu_answered(True), key="reader-tts-gpu-download")
        processor = ft.TextButton(content="Use the processor", on_click=lambda e=None: self._gpu_answered(False),
                                  key="reader-tts-gpu-processor")
        self.gpu_dialog = ft.AlertDialog(title=ft.Text(GPU_TITLE), modal=True, content=ft.Text(text),
                                         actions=[processor, download], key="reader-tts-gpu")
        self.gpu_dialog.on_dismiss = lambda e=None: self._gpu_answered(False)
        self.present_dialog(self.gpu_dialog)
        return True

    def _gpu_answered(self, download: bool) -> None:
        dialog, self.gpu_dialog = self.gpu_dialog, None
        if dialog is None:  # answered already (a button, then the dismiss it causes)
            return
        if self.dismiss_dialog is not None:
            try:
                self.dismiss_dialog(dialog)
            except Exception:
                log.debug("closing the GPU question failed", exc_info=True)
        if download:
            self.start_gpu_download()
        if self.read.state == tts_core.READ_IDLE and self.read.mode == tts_core.MODE_LIVE and self.read.synth is not None:
            self.read.start()

    def start_gpu_download(self) -> bool:
        """The GPU engine downloads in the background (the processor reads meanwhile); its progress shows here."""
        try:
            started = bool(self.gpu_install(
                on_progress=lambda done, total: self.post(self._gpu_progress, float(done), float(total)),
                on_done=lambda error: self.post(self._gpu_done, str(error or ""))))
        except Exception as exc:
            self.show_error(f"The GPU speech engine could not be downloaded ({exc}); the processor reads.")
            return False
        if started and not self.gpu_note:   # (a first progress report may have come already)
            self.gpu_note = "the GPU speech engine is downloading"
            self.show_status("Downloading the GPU speech engine…")
        return started

    def _gpu_progress(self, done: float, total: float) -> None:
        if total <= 0:
            return
        percent = int(done * 100 / total)
        if percent == self._gpu_percent:
            return
        self._gpu_percent = percent
        self.gpu_note = f"GPU speech engine {done / 1048576:,.0f} of {total / 1048576:,.0f} MB"
        self.show_status(f"Downloading the {self.gpu_note}; the processor reads meanwhile.")

    def _gpu_done(self, error: str) -> None:
        self.gpu_note = ""
        if error:
            self.show_error(f"The GPU speech engine could not be downloaded ({error}); the processor reads.")
        else:
            self.show_status("GPU speech engine ready: the next paragraphs are spoken on the graphics card.")

    # ---- "choose a voice" ------------------------------------------------------------------------------

    def offer_setup_if_needed(self) -> bool:
        """Show the voice setup when no TTS model is set (once, unless a voice gets added). True: it is shown."""
        if self.present_dialog is None or self.setup_dismissed or self.setup is not None:
            return False
        if not tts_voice_setup.tts_setup_needed(self.config_snapshot()):
            return False
        self.setup = TtsSetupDialog(
            on_inworld=self._use_inworld, on_local=self._use_local, on_other=self._use_other,
            on_cancel=self._setup_cancelled, spawn=self.spawn, run_io=self.run_io, post=self.post,
            update=self.update, local_status=self.local_status(), installer=self.installer)
        self.present_dialog(self.setup.dialog)
        return True

    def _close_setup(self) -> None:
        setup, self.setup = self.setup, None
        if setup is not None and self.dismiss_dialog is not None:
            try:
                self.dismiss_dialog(setup.dialog)
            except Exception:
                log.debug("closing the voice setup failed", exc_info=True)

    def _setup_cancelled(self) -> None:
        self._close_setup()
        self.setup_dismissed = True
        if self.read.synth is not None:
            self.read.start()

    def _use_other(self) -> None:
        self._close_setup()
        self.open_keys()

    def add_voice(self, entry: dict) -> None:
        """Add (and enable) ``entry`` in the Audio / TTS key pool; the config store saves (and encrypts) it."""
        config = self.config_snapshot()
        keys, _index = tts_voice_setup.add_tts_pool_entry(config, entry)
        self.config_set("tts_keys", keys)
        self.config_set("use_tts_keys", True)

    def _read_with_new_voice(self, entry: dict, label: str) -> None:
        self._close_setup()
        self.add_voice(entry)
        self.setup_dismissed = False
        self.show_status(f"{label} added to the TTS key pool.")
        self.spawn(self.play_pause())

    def _use_inworld(self, api_key: str) -> None:
        self._read_with_new_voice(tts_voice_setup.inworld_entry(api_key), "The Halgakos voice on Inworld")

    def _use_local(self, model_id: str) -> None:
        self._read_with_new_voice(tts_voice_setup.local_voice_entry(model_id), "The local Halgakos voice")

    def stop(self) -> None:
        self.continue_pending = False
        self.read.stop()
        self.read.drop_ahead()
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

    def toggle_reasoning(self) -> None:
        """The strip's Text to Speech Reasoning toggle: stored in the shared key (the settings section shows the
        same switch); while reading live, reading goes on from the paragraph being read with the new setting."""
        self.set_reasoning(not self.reasoning, store=True)
        read = self.read
        if read.state != tts_core.READ_IDLE and read.mode == tts_core.MODE_LIVE:
            number = read.current_number()
            read.stop()
            self.spawn(self._restart_at(number))

    async def _restart_at(self, number: Any) -> None:
        mode = await self.prepare()
        if mode == tts_core.MODE_LIVE and self.read.synth is not None:
            self.read.start(number)

    def set_reasoning(self, on: bool, *, store: bool = False) -> None:
        """Show the reasoning switch as ``on`` (``store``: also write the setting)."""
        self.reasoning = bool(on)
        if store:
            self.config_set(tts_reasoning.ENABLED_KEY, self.reasoning)
        self.reasoning_button.selected = self.reasoning
        self.reasoning_button.icon.opacity = 1.0 if self.reasoning else 0.45
        self.update(self.reasoning_button)

    def sync_settings(self) -> None:
        """Re-read the shared settings the strip shows (the settings section may have changed them), and say on
        the toggle when the read-aloud voice takes no speaking direction (reasoning is then skipped)."""
        config = self.config_snapshot()
        on = tts_reasoning.enabled(config)
        if on != self.reasoning:
            self.set_reasoning(on)
        try:
            note = tts_core.reasoning_voice_note(config)
        except Exception:
            note = ''
        tooltip = tts_reasoning.TOGGLE_TOOLTIP + (f"\n\n{note}." if note else '')
        if self.reasoning_button.tooltip != tooltip:
            self.reasoning_button.tooltip = tooltip
            self.update(self.reasoning_button)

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
        """A chapter is drawn. The same text again (font, theme, layout) keeps the clip playing: only its paragraph
        is marked again on the new page. Another chapter, or the same one in the other language (the raw /
        translated toggle), stops the old clip and reads what the page shows from its start when reading was on
        (auto-continue, a chapter turn while reading), like the desktop reader."""
        pending, self.continue_pending = self.continue_pending, False
        state = self.read.state
        if not pending and state != tts_core.READ_IDLE and self._same_text():
            self._mark_again()
            return
        reading = state in (tts_core.READ_PLAYING, tts_core.READ_LOADING)
        if state != tts_core.READ_IDLE:
            self.read.stop()
        self.clear_mark()
        self.read.mode = tts_core.MODE_EMPTY
        if (pending or reading) and self.visible:
            async def go() -> None:
                await asyncio.sleep(1.0)  # the page is loading: the mark needs it on screen
                await self.play_pause()

            self.spawn(go())

    def _same_text(self) -> bool:
        try:
            return bool(self.read.html) and self.chapter_html() == self.read.html
        except Exception:
            return False

    def _mark_again(self) -> None:
        async def go() -> None:
            await asyncio.sleep(1.0)  # the new page is loading
            queue = self.read.queue
            item = queue.current if (queue is not None and self.read.mode == tts_core.MODE_LIVE) else None
            if item is not None and self.read.state != tts_core.READ_IDLE:
                self._on_highlight(int(item["n"]))

        self.spawn(go())

    def _prefetch_next_chapter(self) -> None:
        """Near the chapter's end (the clips generated ahead reach it), with auto-continue on: the next chapter's
        first clips are generated now, so reading goes on into it without a pause."""
        read, queue = self.read, self.read.queue
        if (not self.auto_continue or self.next_chapter_html is None or queue is None
                or read.mode != tts_core.MODE_LIVE or queue.index + max(1, int(read.prefetch or 0)) < len(queue) - 1):
            return
        try:
            html = self.next_chapter_html() or ""
        except Exception:
            html = ""
        if not html:
            return

        async def go() -> None:
            try:
                await self.run_io(read.prefetch_chapter, html, self.resolve_audio)
            except Exception:
                log.debug("generating the next chapter's first clips failed", exc_info=True)

        self.spawn(go())

    # ---- callbacks (UI loop) -----------------------------------------------------------------------------

    def _on_completed(self) -> None:
        self.read.clip_finished()

    def _on_highlight(self, number: int) -> None:
        text = next((p["text"] for p in self.read.paragraphs if p["n"] == number), "")
        if text:
            self.mark(text)  # the page turns / scrolls to it: the view follows the voice
        self._prefetch_next_chapter()

    def _on_state(self, state: str) -> None:
        playing = state == tts_core.READ_PLAYING
        reading = playing or state == tts_core.READ_LOADING   # Pause also holds a clip still being generated
        self.play_button.icon = ft.Icons.PAUSE if reading else ft.Icons.PLAY_ARROW
        if state == tts_core.READ_LOADING:
            note = self.gpu_note
            self.show_status(f"Generating speech on the processor… ({note})" if note else "Generating speech…")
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
