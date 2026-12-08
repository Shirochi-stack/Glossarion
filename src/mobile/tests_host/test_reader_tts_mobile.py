"""Read-aloud in the Flet Reader (phone, tablet and Flet Mini on the desktop): the ⋮ menu entry, the floating strip
(play / pause, stop, previous / next paragraph, speed, auto-continue, TTS keys), the shared playback core
(``tts_core.ReadAloud``: embedded audio first, otherwise live paragraph by paragraph with prefetch), the paragraph
mark on the native page and in the WebView bridge, and the TTS key pool redirect. Providers and the audio service are
fakes: no real request is made.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \
        tests_host/test_reader_tts_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MOBILE_DIR = HERE.parent
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")

import tts_core  # noqa: E402

HTML = "<html><body><h1>Chapter One</h1><p>First paragraph of text.</p><p>Second paragraph of text.</p></body></html>"
HTML_AUDIO = ('<html><body><audio controls src="Interactive_Images/audio/Glossarion_ch001.mp3"></audio>'
              "<p>First paragraph of text.</p></body></html>")


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _fit():
    return _load("_glossarion_reader_chrome_fit_for_tts", "test_reader_chrome_fit.py")


class FakePlayer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.events = []
        self.played = []
        self.rate = None

    def play(self, path, rate):
        self.events.append(("play", path))
        self.played.append(path)

    def pause(self):
        self.events.append(("pause",))

    def resume(self):
        self.events.append(("resume",))

    def stop(self):
        self.events.append(("stop",))

    def set_rate(self, rate):
        self.rate = rate


def _synth_ok(calls):
    def factory(config, output_dir):
        def synth(text, out_path):
            calls.append(text)
            Path(out_path).write_bytes(b"ID3" + text.encode("utf-8"))

        return synth, {"ok": True, "voice": "v", "model": "m"}

    return factory


def _synth_missing(config, output_dir):
    return None, {"ok": False, "error": "No text-to-speech provider is set. Add a key to the Audio / TTS key pool."}


def _tts(tmp_path, html=HTML, config=None, synth_factory=None, resolve=None):
    from glossarion_mobile.ui.reader.tts_view import ReaderTts

    store = dict(config or {})
    state = {"marks": [], "cleared": 0, "next": 0, "keys": 0, "html": html}
    tasks = []

    async def run_io(fn, *args):
        return fn(*args)

    def spawn(coro):
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    tts = ReaderTts(
        chapter_html=lambda: state["html"], resolve_audio=resolve or (lambda src: "/book/" + os.path.basename(src)),
        mark=state["marks"].append, clear_mark=lambda: state.__setitem__("cleared", state["cleared"] + 1),
        post=lambda fn, *a: fn(*a), spawn=spawn, run_io=run_io,
        config_get=lambda k, d=None: store.get(k, d), config_set=store.__setitem__, config_snapshot=lambda: dict(store),
        open_keys=lambda: state.__setitem__("keys", state["keys"] + 1),
        next_chapter=lambda: state.__setitem__("next", state["next"] + 1), update=lambda *c: None,
        cache_dir=str(tmp_path), player_factory=FakePlayer, synth_factory=synth_factory or _synth_ok([]))
    return tts, state, store, tasks


async def _until(predicate, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


# ---- the Reader screen --------------------------------------------------------------------------------


def test_the_more_menu_has_read_aloud_and_it_shows_the_strip():
    screen = _fit()._screen(412, 915, (0, 52, 0, 48))
    chrome = screen.chrome
    assert chrome.read_item in chrome.more_items and chrome.read_item.content == "Read aloud"
    assert screen.tts.strip in screen.stack.controls and screen.tts.strip.visible is False
    chrome.read_item.on_click(None)
    assert screen.tts.visible and screen.tts.strip.visible
    chrome.read_item.on_click(None)
    assert not screen.tts.visible


def test_the_strip_is_capped_and_centred_on_a_desktop_size_window():
    from glossarion_mobile.ui.reader import tts_view

    phone = _fit()._screen(412, 915, (0, 52, 0, 48))
    phone.chrome.read_item.on_click(None)
    assert phone.tts.strip.left == phone.tts.strip.right == tts_view.STRIP_SIDE
    desktop = _fit()._screen(1400, 900, (0, 0, 0, 0))
    desktop.chrome.read_item.on_click(None)
    strip = desktop.tts.strip
    assert strip.left == strip.right == (1400 - tts_view.STRIP_MAX_WIDTH) / 2
    assert tts_view.STRIP_MAX_WIDTH == 520
    desktop.tts.set_width(500)                           # the window narrowed: the phone gap again
    assert strip.left == strip.right == tts_view.STRIP_SIDE


def test_the_top_bar_gains_no_icon_for_it():
    screen = _fit()._screen(320, 640, (0, 24, 0, 48))
    row = screen.chrome.top.content.content.controls[0]
    assert [getattr(c, "key", None) for c in row.controls][-1] == "reader-more"
    assert "reader-tts" not in [getattr(c, "key", None) for c in row.controls]


def test_the_strip_has_the_transport_speed_auto_continue_and_keys_controls(tmp_path):
    tts, state, store, tasks = _tts(tmp_path)
    keys = [c.key for c in tts.row.controls]
    assert keys == ["reader-tts-prev", "reader-tts-play", "reader-tts-stop", "reader-tts-next", "reader-tts-speed",
                    "reader-tts-auto", "reader-tts-reasoning", "reader-tts-keys", "reader-tts-close"]
    tts.keys_button.on_click(None)
    assert state["keys"] == 1


def test_the_screen_keys_button_goes_to_the_tts_key_pool(monkeypatch):
    screen = _fit()._screen(412, 915, (0, 52, 0, 48))
    routes = []
    screen.deps.navigate_to = lambda *a: routes.append(a)
    screen.tts.keys_button.on_click(None)
    assert routes == [("settings.keys.pool", {"pool": "tts"})]


def test_the_screen_marks_the_paragraph_on_the_native_page():
    from glossarion_mobile.ui.reader import blocks as rb
    from glossarion_mobile.ui.reader import model as rm

    async def scenario():
        screen = _fit()._screen(412, 915, (0, 52, 0, 48))
        blocks = rb.html_to_blocks(HTML)
        theme = _load("_glossarion_reader_for_tts", "test_reader.py").DESKTOP_THEMES[0]
        screen.fallback.set_size(400, 800)
        screen.fallback.render(blocks, theme=theme, settings=rm.ReaderSettings())
        screen.renderer = "native"
        screen._tts_mark("Second paragraph of text.")
        await asyncio.sleep(0.05)
        assert screen.fallback.tts_index == 2
        box = screen.fallback.block_boxes[2]
        assert box.bgcolor is not None
        screen._tts_clear_mark()
        await asyncio.sleep(0.05)
        assert screen.fallback.tts_index is None and box.bgcolor is None
    asyncio.run(scenario())


def test_the_bridge_marks_the_paragraph_in_the_webview():
    from glossarion_mobile.ui.reader import bridge

    js = bridge.READER_EXTRAS_JS
    assert "G.ttsMark = function" in js and "G.ttsClear = function" in js and "glrdr-tts-now" in js


# ---- the controller -----------------------------------------------------------------------------------


def test_an_embedded_audio_chapter_plays_the_file_and_makes_no_request(tmp_path):
    async def scenario():
        calls = []
        tts, state, store, tasks = _tts(tmp_path, html=HTML_AUDIO, synth_factory=_synth_ok(calls))
        await tts.play_pause()
        assert tts.player.played == ["/book/Glossarion_ch001.mp3"] and not calls
        assert tts.read.mode == tts_core.MODE_EMBEDDED
        tts.player.kwargs["on_completed"]()
        assert tts.read.state == tts_core.READ_IDLE
    asyncio.run(scenario())


def test_a_chapter_without_audio_is_read_live_with_the_next_paragraph_prefetched(tmp_path):
    async def scenario():
        calls = []
        tts, state, store, tasks = _tts(tmp_path, synth_factory=_synth_ok(calls))
        await tts.play_pause()
        assert await _until(lambda: len(tts.player.played) == 1 and len(calls) >= 2)
        assert state["marks"][0] == "Chapter One"
        assert tts.player.played[0].startswith(str(tmp_path))
        tts.player.kwargs["on_completed"]()
        assert await _until(lambda: len(tts.player.played) == 2)
        assert state["marks"][1] == "First paragraph of text."
        tts.forward()
        assert await _until(lambda: len(tts.player.played) == 3)
        tts.previous()
        assert await _until(lambda: len(tts.player.played) == 4)
        tts.dispose()
    asyncio.run(scenario())


def test_no_provider_shows_a_clear_error_in_the_strip(tmp_path):
    async def scenario():
        tts, state, store, tasks = _tts(tmp_path, synth_factory=_synth_missing)
        await tts.play_pause()
        assert "No text-to-speech provider" in tts.status.value and tts.status.visible
        assert not tts.player.played and tts.read.state == tts_core.READ_IDLE
    asyncio.run(scenario())


def test_speed_and_auto_continue_are_remembered(tmp_path):
    from glossarion_mobile.ui.reader.tts_view import AUTO_CONTINUE_KEY, SPEED_KEY

    tts, state, store, tasks = _tts(tmp_path, config={SPEED_KEY: 1.5, AUTO_CONTINUE_KEY: True})
    assert tts.speed == 1.5 and tts.auto_continue and tts.auto_button.selected
    tts.set_speed(2.0)
    assert store[SPEED_KEY] == 2.0 and tts.player.rate == 2.0 and tts.read.speed == 2.0
    tts.toggle_auto()
    assert store[AUTO_CONTINUE_KEY] is False


def test_auto_continue_moves_to_the_next_chapter_and_starts_it(tmp_path, monkeypatch):
    from glossarion_mobile.ui.reader.tts_view import AUTO_CONTINUE_KEY

    async def scenario():
        calls = []
        tts, state, store, tasks = _tts(tmp_path, config={AUTO_CONTINUE_KEY: True}, synth_factory=_synth_ok(calls))
        state["html"] = "<p>Only paragraph.</p>"
        tts.show_strip(True)
        await tts.play_pause()
        assert await _until(lambda: len(tts.player.played) == 1)
        tts.player.kwargs["on_completed"]()
        assert state["next"] == 1 and tts.continue_pending
        state["html"] = "<p>Next chapter text.</p>"
        sleeps = []
        real_sleep = asyncio.sleep

        async def quick(delay):
            sleeps.append(delay)
            await real_sleep(0)

        monkeypatch.setattr("glossarion_mobile.ui.reader.tts_view.asyncio.sleep", quick)
        tts.chapter_changed()
        assert await _until(lambda: len(tts.player.played) == 2)
        assert calls[-1] == "Next chapter text."
        tts.dispose()
    asyncio.run(scenario())


def test_without_auto_continue_the_chapter_end_just_stops(tmp_path):
    from glossarion_mobile.ui.reader.tts_view import AUTO_CONTINUE_KEY

    async def scenario():
        tts, state, store, tasks = _tts(tmp_path, config={AUTO_CONTINUE_KEY: False})
        state["html"] = "<p>Only paragraph.</p>"
        await tts.play_pause()
        assert await _until(lambda: len(tts.player.played) == 1)
        tts.player.kwargs["on_completed"]()
        assert state["next"] == 0 and "Finished" in tts.status.value
        tts.dispose()
    asyncio.run(scenario())


def test_a_chapter_turn_stops_the_clip_of_the_old_one(tmp_path):
    async def scenario():
        tts, state, store, tasks = _tts(tmp_path)
        await tts.play_pause()
        assert await _until(lambda: len(tts.player.played) == 1)
        state["html"] = "<p>Another chapter.</p>"   # a chapter turn draws another chapter's text
        tts.chapter_changed()
        assert tts.read.state == tts_core.READ_IDLE and ("stop",) in tts.player.events
        tts.dispose()
    asyncio.run(scenario())


def test_the_audio_player_follows_the_completed_event_only():
    from glossarion_mobile.ui.reader.tts_view import ReaderAudioPlayer
    import types

    done = []
    player = ReaderAudioPlayer(post=lambda fn, *a: fn(*a), spawn=lambda coro: coro.close(),
                               on_completed=lambda: done.append(1))
    for name in ("playing", "paused", "stopped", "completed"):
        player._on_state(types.SimpleNamespace(state=types.SimpleNamespace(value=name)))
    assert done == [1]
