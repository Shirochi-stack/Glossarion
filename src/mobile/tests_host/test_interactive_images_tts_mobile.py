"""Interactive Images "Enable TTS" in the Flet app: the switch + voice + TTS keys button in the main settings (never
the chat response card, the plan card or the progress manager settings), and the Audio / TTS key editor's provider
and voice fields (any voice model: Inworld, OpenAI-compatible / local servers, Gemini, Google Cloud).

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \
        tests_host/test_interactive_images_tts_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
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
pytest.importorskip("interactive_images_core")

import interactive_images_core as core  # noqa: E402

TTS = "interactive_images_tts"


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _gif():
    return _load("_glossarion_ix_gif_for_tts", "test_interactive_images_gif_mobile.py")


def _models():
    return _load("_glossarion_models_keys_for_tts", "test_models_keys.py")


# ---- the main settings -------------------------------------------------------------------------------


def test_enable_tts_is_a_switch_in_the_models_tab_that_defaults_to_off(tmp_path):
    async def scenario():
        screen, ctx, store = _gif()._screen(tmp_path)
        try:
            screen.set_tab("models")
            card = _gif()._find(screen.tabs, "ix-tts-card")
            assert card is not None
            switch = _gif()._find(screen.tabs, f"ix-{TTS}")
            assert switch is not None and switch.value is False
            assert core.settings_from_config({}).tts is False
            screen.set_value(TTS, True)
            assert store.get((TTS,)) is True
            assert core.settings_from_config(store.snapshot()).tts is True
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_the_tts_keys_button_opens_the_tts_key_pool(tmp_path):
    async def scenario():
        screen, ctx, store = _gif()._screen(tmp_path)
        try:
            screen.set_tab("models")
            button = _gif()._find(screen.tabs, "ix-tts-keys")
            assert button is not None and "TTS" in button.content
            button.on_click(None)
            assert ctx.navigated[-1] == ("settings.keys.pool", {"pool": "tts"}, None)
            # right next to the Enable TTS toggle (as in the PySide6 dialog), not on a row of its own
            row = _gif()._find(screen.tabs, "ix-tts-row")
            assert row is not None and row.controls[0] is screen.tts_switch and row.controls[-1] is button
            assert not getattr(row.controls[1], "expand", None)       # the label does not push the button away
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_generate_all_picks_up_a_chapter_left_in_progress(tmp_path):
    from types import SimpleNamespace

    from glossarion_mobile.ui.library.images_tab import TtsPanel

    rows = [SimpleNamespace(key=k, status=s) for k, s in
            (("a", "pending"), ("b", "in_progress"), ("c", "tts_completed"), ("d", "failed"), ("e", "skipped"))]
    panel = SimpleNamespace(view=SimpleNamespace(tts_rows=rows), selected=set())
    assert [r.key for r in TtsPanel.targets(panel, "generate")] == ["a", "b", "d"]


def test_the_voice_is_the_shared_tts_voice_setting(tmp_path):
    from glossarion_mobile.ui.tools.common import schema_tiles

    async def scenario():
        screen, ctx, store = _gif()._screen(tmp_path)
        try:
            tiles, tile_map = schema_tiles(ctx, ("tts_voice",))
            # the card builds its voice tile from the same schema key the Audio output mode uses (one key)
            card = _gif()._find(screen.tabs, "ix-tts-card")
            assert card is not None
            assert len(tiles) == len(tile_map)
            if tiles:
                assert "tts_voice" in tile_map
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_the_toggle_is_not_on_the_response_card_the_plan_card_or_the_progress_settings(tmp_path):
    from glossarion_mobile.ui.chat import mode_options_sheet, plan_images

    assert TTS not in set(plan_images.config_keys())
    for module in (plan_images, mode_options_sheet):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert TTS not in text and "interactive_images_tts" not in text
    images_tab = (APP_DIR / "glossarion_mobile" / "ui" / "library" / "images_tab.py").read_text(encoding="utf-8")
    assert "interactive_images_tts" not in images_tab and "ix-tts-card" not in images_tab
    assert "ix-tts-keys" not in images_tab and "schema_tiles" not in images_tab   # no settings tiles in the tab
    # the desktop quick controls (also the progress manager header) do not carry it either
    gui = (SRC_DIR / "interactive_images_gui.py").read_text(encoding="utf-8")
    start = gui.index("class InteractiveQuickControls")
    assert "interactive_images_tts" not in gui[start:start + 12000].split("\nclass ")[0]


# ---- the Audio / TTS key editor ----------------------------------------------------------------------


def _editor(tmp_path, entry, pool_id):
    m = _models()
    conn, session = m._fake_session("android")
    store = m._store(tmp_path, {})
    ctx = m._settings_ctx(store, session.page)
    from glossarion_mobile.ui.screens.key_editor import KeyEditor

    saved = []
    editor = KeyEditor(ctx, entry=entry, pool_id=pool_id, on_save=lambda e: saved.append(e) or None,
                       new=True).show()
    return editor, saved, (conn, session)


def test_the_tts_pool_key_editor_has_provider_and_voice_fields(tmp_path):
    async def scenario():
        editor, saved, _keep = _editor(tmp_path, {"api_key": "", "model": ""}, "tts")
        assert editor.tts_section is not None
        labels = [o.text for o in editor.tts_provider.options]
        assert labels[0].startswith("Auto") and "Inworld" in labels and any("local" in label for label in labels)
        editor.model_picker.set_value("inworld-tts-2")
        editor.key_field.set_value("QUJD", notify=False)
        editor.tts_provider.value = "Inworld"
        editor.tts_voice.value = "community-5fwhmdpiq45g"
        entry = editor.collect()
        assert entry["tts_provider"] == "inworld" and entry["tts_voice"] == "community-5fwhmdpiq45g"
        assert entry["model"] == "inworld-tts-2"
    asyncio.run(scenario())


def test_a_local_server_entry_needs_no_key_and_clears_unused_fields(tmp_path):
    async def scenario():
        entry = {"api_key": "", "model": "kokoro", "tts_provider": "inworld", "tts_voice": "old"}
        editor, saved, _keep = _editor(tmp_path, entry, "tts")
        editor.tts_provider.value = "OpenAI-compatible / local"
        editor.tts_voice.value = ""
        editor.endpoint_switch.value = True
        editor.endpoint_field.value = "http://localhost:8000/v1/audio/speech"
        out = editor.collect()
        assert out["tts_provider"] == "openai" and "tts_voice" not in out
        assert out["use_individual_endpoint"] is True and out["azure_endpoint"].startswith("http://localhost:8000")
        assert out["api_key"] == ""
    asyncio.run(scenario())


def test_other_pools_have_no_voice_section(tmp_path):
    async def scenario():
        editor, saved, _keep = _editor(tmp_path, {"api_key": "k", "model": "gpt-6"}, "main")
        assert editor.tts_section is None
        out = editor.collect()
        assert "tts_provider" not in out and "tts_voice" not in out
    asyncio.run(scenario())
