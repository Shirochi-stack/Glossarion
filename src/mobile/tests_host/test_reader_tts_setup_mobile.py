"""Read-aloud "choose a voice" in the Flet Reader: shown when a chapter has no audio of its own and no TTS model is
set; the Halgakos voice on Inworld (the reader's key goes into the Audio / TTS pool, enabled), the local Halgakos voice
(only when the build offers it; the download is a fake) and the TTS key pool redirect. No real request is made.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \
        tests_host/test_reader_tts_setup_mobile.py
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent / "app"
SRC_DIR = HERE.parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")

import tts_core  # noqa: E402
import tts_voice_setup  # noqa: E402

KEY = base64.b64encode(b"id:secret").decode()
HTML = "<html><body><h1>Chapter One</h1><p>First paragraph of text.</p></body></html>"


class FakePlayer:
    def __init__(self, **kwargs):
        self.played = []

    def play(self, path, rate):
        self.played.append(path)

    def pause(self):
        pass

    def resume(self):
        pass

    def stop(self):
        pass

    def set_rate(self, rate):
        pass


def _synth_factory(calls):
    def factory(config, output_dir):
        if not tts_voice_setup._enabled_pool_entries(config):
            return None, tts_core.resolve_tts_setup(config)

        def synth(text, out_path):
            calls.append(text)
            Path(out_path).write_bytes(b"ID3" + text.encode("utf-8"))

        return synth, {"ok": True, "ext": "mp3"}

    return factory


def _tts(tmp_path, *, config=None, status=None, installer=None, present=True):
    from glossarion_mobile.ui.reader.tts_view import ReaderTts

    store = dict(config or {})
    state = {"dialogs": [], "closed": [], "keys": 0, "calls": []}
    tasks = []

    async def run_io(fn, *args):
        return fn(*args)

    def spawn(coro):
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    tts = ReaderTts(
        chapter_html=lambda: HTML, resolve_audio=lambda src: "", mark=lambda text: None, clear_mark=lambda: None,
        post=lambda fn, *a: fn(*a), spawn=spawn, run_io=run_io,
        config_get=lambda k, d=None: store.get(k, d), config_set=store.__setitem__, config_snapshot=lambda: dict(store),
        open_keys=lambda: state.__setitem__("keys", state["keys"] + 1), next_chapter=lambda: None,
        update=lambda *c: None, cache_dir=str(tmp_path), player_factory=FakePlayer,
        synth_factory=_synth_factory(state["calls"]),
        present_dialog=state["dialogs"].append if present else None, dismiss_dialog=state["closed"].append,
        local_status=lambda: dict(status or {"offered": False}), installer=installer)
    return tts, state, store, tasks


async def _until(predicate, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


def test_no_tts_model_shows_the_popup_and_the_inworld_key_starts_reading(tmp_path):
    async def scenario():
        tts, state, store, tasks = _tts(tmp_path)
        await tts.play_pause()
        assert len(state["dialogs"]) == 1 and tts.setup is not None
        setup = tts.setup
        assert setup.model_choice is None                       # phones / no torch: no local voice
        setup.key_field.value = "nope"
        setup.inworld_button.on_click(None)
        assert setup.key_error.visible and tts.setup is setup
        setup.key_field.value = KEY
        setup.inworld_button.on_click(None)
        assert state["closed"] == [setup.dialog] and tts.setup is None
        entry = store["tts_keys"][0]
        assert store["use_tts_keys"] is True and entry["api_key"] == KEY and entry["enabled"] is True
        assert entry["tts_voice"] == "community-5fwhmdpiq45g" and entry["model"] == "inworld-tts-2"
        assert await _until(lambda: tts.player.played)
        assert state["calls"][0] == "Chapter One"
        tts.dispose()
    asyncio.run(scenario())


def test_the_local_voice_is_installed_and_added_when_offered(tmp_path):
    installed = []

    def installer(model_id, progress):
        progress(1, 2)
        installed.append(model_id)

    async def scenario():
        tts, state, store, tasks = _tts(tmp_path, status={"offered": True, "ready": True}, installer=installer)
        await tts.play_pause()
        setup = tts.setup
        assert [o.key for o in setup.model_choice.options] == [m[0] for m in tts_voice_setup.LOCAL_MODELS]
        setup.model_choice.value = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
        setup.local_button.on_click(None)
        assert await _until(lambda: tts.setup is None)
        entry = store["tts_keys"][0]
        assert installed == ["Qwen/Qwen3-TTS-12Hz-0.6B-Base"] and entry["model"] == installed[0]
        assert entry["tts_provider"] == "halgakos_local" and entry["tts_voice"] == "halgakos"
        assert await _until(lambda: tts.player.played)
        tts.dispose()
    asyncio.run(scenario())


def test_a_missing_engine_disables_the_local_choice_with_the_reason(tmp_path):
    async def scenario():
        tts, state, store, tasks = _tts(tmp_path, status={"offered": True, "ready": False, "reason": "pip install x"})
        await tts.play_pause()
        assert tts.setup.local_button.disabled and "pip install x" in tts.setup.local_label.value
        tts.dispose()
    asyncio.run(scenario())


def test_a_downloadable_engine_keeps_the_button_and_shows_the_engine_download(tmp_path):
    seen = []

    def installer(model_id, progress):
        progress(5 * 1024 ** 2, -(40 * 1024 ** 2))     # the speech engine first (a negative total)
        seen.append(tts.setup.local_label.value)
        progress(1, 2)

    async def scenario():
        nonlocal tts
        tts, state, store, tasks = _tts(tmp_path, installer=installer, status={
            "offered": True, "ready": False, "installable": True, "reason": "downloads the speech engine"})
        await tts.play_pause()
        assert not tts.setup.local_button.disabled
        tts.setup.local_button.on_click(None)
        assert await _until(lambda: tts.setup is None)
        assert seen and "speech engine" in seen[0] and "5 of 40 MB" in seen[0]
        tts.dispose()

    tts = None
    asyncio.run(scenario())


def test_not_now_and_the_key_pool_redirect(tmp_path):
    async def scenario():
        tts, state, store, tasks = _tts(tmp_path)
        await tts.play_pause()
        tts.setup.other_button.on_click(None)
        assert state["keys"] == 1 and tts.setup is None
        await tts.play_pause()                                   # still nothing set: shown again
        tts.setup.cancel_button.on_click(None)
        assert tts.setup is None and tts.setup_dismissed
        await tts.play_pause()                                   # "Not now" is remembered
        assert len(state["dialogs"]) == 2
        assert "No text-to-speech provider" in tts.status.value
        tts.dispose()
    asyncio.run(scenario())


def test_a_configured_voice_or_no_dialog_host_never_shows_it(tmp_path):
    async def scenario():
        tts, state, store, tasks = _tts(tmp_path, config={"use_tts_keys": True,
                                                          "tts_keys": [tts_voice_setup.inworld_entry(KEY)]})
        await tts.play_pause()
        assert not state["dialogs"] and await _until(lambda: tts.player.played)
        tts.dispose()
        bare, state2, _store, _tasks = _tts(tmp_path, present=False)
        await bare.play_pause()
        assert bare.setup is None and "No text-to-speech provider" in bare.status.value
        bare.dispose()
    asyncio.run(scenario())


def test_the_reader_screen_passes_a_dialog_host():
    text = (APP_DIR / "glossarion_mobile" / "ui" / "reader" / "reader_view.py").read_text(encoding="utf-8")
    assert "present_dialog=present_dialog, dismiss_dialog=dismiss_dialog" in text
    assert "page.show_dialog(dialog)" in text
