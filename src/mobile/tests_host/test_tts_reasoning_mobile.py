"""Text to Speech Reasoning in the Flet app: its settings section (the desktop keys from the shared schema), the
reader strip's toggle (the same key, kept in step with the settings) and the live synth handing each clip's direction
to the voice. Providers are fakes: no real request is made.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \
        tests_host/test_tts_reasoning_mobile.py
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
import tts_reasoning as tr  # noqa: E402

HTML = "<html><body><p>First paragraph of text.</p><p>Second paragraph of text.</p></body></html>"


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _settings():
    return _load("_glossarion_mobile_settings_for_tts_reasoning", "test_mobile_settings.py")


def _reader_tts():
    return _load("_glossarion_reader_tts_for_tts_reasoning", "test_reader_tts_mobile.py")


@pytest.fixture(autouse=True)
def _fresh():
    tr.clear_cache()
    yield
    tr.clear_cache()


# ---- settings ------------------------------------------------------------------------------------------------

def test_the_settings_section_has_the_shared_keys_and_tiles(tmp_path):
    from glossarion_mobile.ui.settings.model import tile_kind
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess
    from glossarion_mobile.ui.settings.section_page import SectionPage

    st = _settings()

    async def scenario():
        _conn, session = st._fake_session("android")
        schema = SchemaAccess()
        section = schema.section("other.tts_reasoning")
        assert section is not None and section.title == "Text to Speech Reasoning"
        assert section.group == "Reader & Library"
        assert set(tr.KEYS) <= set(section.keys)
        kinds = {key: tile_kind(schema.spec(key)) for key in tr.KEYS}
        assert kinds[tr.ENABLED_KEY] == "switch" and kinds[tr.MODE_KEY] in ("segmented", "dropdown")
        assert kinds[tr.PARAGRAPH_PROMPT_KEY] == "prompt" and kinds[tr.CHAPTER_PROMPT_KEY] == "prompt"
        assert schema.effective_default(tr.ENABLED_KEY) is False   # off by default
        assert schema.effective_default(tr.CHAPTER_PROMPT_KEY) == tr.DEFAULT_CHAPTER_PROMPT
        assert schema.effective_default(tr.PARAGRAPH_PROMPT_KEY) == tr.DEFAULT_PARAGRAPH_PROMPT
        store = st._memory_store(tmp_path, schema=schema)
        ctx = st._ctx(store, schema, session.page)
        screen = SectionPage(st._match("/settings/s/other.tts_reasoning"), ctx)
        body = screen.get_body()
        session.page.views[0].controls.append(body)
        session.page.update()
        assert screen.title == "Text to Speech Reasoning"
        store.set(tr.ENABLED_KEY, True)
        screen._on_config_change(tr.ENABLED_KEY)   # switched on: the rest of the section shows
        assert set(tr.KEYS) <= set(screen.tiles)
        store.set(tr.MODE_KEY, "paragraph")
        assert store.get(tr.ENABLED_KEY) is True and store.get(tr.MODE_KEY) == "paragraph"
        store._saver.close()

    asyncio.run(scenario())


def test_the_settings_section_shows_only_its_switch_while_off(tmp_path):
    """Like the desktop group box: off, only Enable Text to Speech Reasoning shows; on, the mode, model and both
    prompts show too (and hide again when it is switched off)."""
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess
    from glossarion_mobile.ui.settings.section_page import SectionPage

    st = _settings()

    async def scenario():
        _conn, session = st._fake_session("android")
        schema = SchemaAccess()
        store = st._memory_store(tmp_path, schema=schema)
        ctx = st._ctx(store, schema, session.page)
        screen = SectionPage(st._match("/settings/s/other.tts_reasoning"), ctx)
        session.page.views[0].controls.append(screen.get_body())
        session.page.update()

        def shown():
            controls = screen.shown_tile_controls()
            return {key for key, tile in screen.tiles.items() if tile.control in controls}

        assert shown() == {tr.ENABLED_KEY}
        store.set(tr.ENABLED_KEY, True)
        screen._on_config_change(tr.ENABLED_KEY)
        assert set(tr.KEYS) <= shown()
        store.set(tr.ENABLED_KEY, False)
        screen._on_config_change(tr.ENABLED_KEY)
        assert shown() == {tr.ENABLED_KEY}
        store._saver.close()

    asyncio.run(scenario())


def test_the_prompts_link_their_placeholders():
    from glossarion_mobile.services.prompt_placeholders import links_for_setting

    for key, name in ((tr.PARAGRAPH_PROMPT_KEY, "text"), (tr.CHAPTER_PROMPT_KEY, "paragraphs")):
        links = links_for_setting(key, None)
        assert links is not None and name in set(links.names)


# ---- the reader strip toggle ----------------------------------------------------------------------------------

def test_the_strip_toggle_writes_the_shared_key_and_follows_the_settings(tmp_path):
    rt = _reader_tts()
    tts, _state, store, _tasks = rt._tts(tmp_path)
    assert tts.reasoning_button in tts.row.controls
    row = tts.row.controls
    assert row.index(tts.reasoning_button) == row.index(tts.auto_button) + 1
    assert tts.reasoning is False and tts.reasoning_button.selected is False   # off by default
    assert tts.reasoning_button.icon.src == "tts_reasoning.png"
    assert (APP_DIR / "assets" / "tts_reasoning.png").is_file()
    tts.toggle_reasoning()
    assert store[tr.ENABLED_KEY] is True and tts.reasoning_button.selected is True
    store[tr.ENABLED_KEY] = False   # Settings › Text to Speech Reasoning switched it off
    tts.show_strip(True)
    assert tts.reasoning is False and tts.reasoning_button.selected is False
    tts.dispose()


def test_the_strip_toggle_says_when_the_voice_takes_no_direction(tmp_path):
    rt = _reader_tts()
    local = {"use_tts_keys": True,
             "tts_keys": [{"enabled": True, "tts_provider": "halgakos_local", "model": "Qwen3-TTS-Base"}]}
    tts, _state, _store, _tasks = rt._tts(tmp_path, config=local)
    tts.show_strip(True)
    assert tr.skipped_note("Qwen3-TTS-Base") in tts.reasoning_button.tooltip
    tts.dispose()
    tts, _state, _store, _tasks = rt._tts(tmp_path / "kobold", config={
        "use_tts_keys": True, "tts_keys": [{"enabled": True, "model": "koboldpull/Qwen3-TTS-CustomVoice"}]})
    tts.show_strip(True)
    assert tts.reasoning_button.tooltip == tr.TOGGLE_TOOLTIP
    tts.dispose()


def test_switching_while_reading_reads_on_from_the_same_paragraph(tmp_path):
    rt = _reader_tts()
    calls = []

    async def scenario():
        tts, _state, store, tasks = rt._tts(tmp_path, html=HTML, synth_factory=rt._synth_ok(calls))
        await tts.play_pause()
        assert await rt._until(lambda: tts.player.played)
        tts.read.clip_finished()
        assert await rt._until(lambda: len(tts.player.played) == 2)
        tts.toggle_reasoning()
        await asyncio.gather(*tasks)
        assert await rt._until(lambda: len(tts.player.played) == 3)
        assert tts.read.current_number() == 2 and store[tr.ENABLED_KEY] is True
        tts.dispose()

    asyncio.run(scenario())


# ---- the live synth passes directions --------------------------------------------------------------------------

def test_the_live_synth_passes_each_clips_direction(tmp_path, monkeypatch):
    import interactive_images_runner as runner

    spoken = []

    class Client:
        model = "koboldpull/Qwen3-TTS-CustomVoice"
        api_key = ""

        def text_to_speech(self, text, out_path, voice=None, audio_format=None, **kw):
            spoken.append((text, kw.get("instructions")))
            Path(out_path).write_bytes(b"RIFF" + text.encode("utf-8"))
            return out_path

    asked = []

    def fake_send(self, prompt):
        asked.append(prompt)
        return '{"1": "Quiet, tense.", "2": "Relieved."}'

    monkeypatch.setattr(runner, "configure_tts_key_pool", lambda *a, **k: None)
    monkeypatch.setattr(runner, "_default_client_factory", lambda kind, model, config, out: Client())
    monkeypatch.setattr(tr.Reasoner, "send_with_client", fake_send)
    for name in ("TTS_PROVIDER", "TTS_MODEL", "OPENAI_TTS_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    with tts_core._LIVE_LOCK:
        tts_core._LIVE_SYNTH.clear()
    config = {"use_tts_keys": True, tr.ENABLED_KEY: True, "model": "main-model",
              "tts_keys": [{"enabled": True, "tts_provider": "", "model": "koboldpull/Qwen3-TTS-CustomVoice"}]}
    rt = _reader_tts()

    async def scenario():
        tts, _state, _store, _tasks = rt._tts(tmp_path, html=HTML, config=config,
                                              synth_factory=tts_core.make_live_synth)
        await tts.play_pause()
        assert await rt._until(lambda: len(spoken) >= 2, 10)
        tts.dispose()

    asyncio.run(scenario())
    assert len(asked) == 1 and "1. First paragraph of text.\n\n2. Second paragraph of text." in asked[0]
    assert spoken[0] == ("First paragraph of text.", "Quiet, tense.")
    assert spoken[1] == ("Second paragraph of text.", "Relieved.")
    with tts_core._LIVE_LOCK:
        tts_core._LIVE_SYNTH.clear()
