"""Interactive Images art requests set up the Image Gen / Edit key pool only, never the Audio / TTS pool.

Owner report 2026-12-21: a reference-image (art) request logged ``[AudioTTS] Key pool ENABLED for audio
output``. ``interactive_images_runner.configure_image_key_pool`` called
``ImageJobMixin._configure_media_output_key_pools`` (both pools); it now calls
``ImageJobMixin._configure_image_key_pool``. The read-aloud path (``configure_tts_key_pool``) and the
desktop image / generative runners (which can make audio) still set up the TTS pool.

Run (repository root)::

    py -3.12 -m pytest -p no:cacheprovider -W ignore tests/test_interactive_images_art_no_tts_pool.py
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import image_job  # noqa: E402
import interactive_images_runner as runner  # noqa: E402

CONFIG = {
    "use_inpainter_keys": True,
    "inpainter_keys": [{"model": "img-model", "api_key": "img-key"}],
    "use_tts_keys": True,
    "tts_keys": [{"model": "tts-1", "api_key": "tts-key"}],
}
ENV = ("USE_INPAINTER_KEYS", "INPAINTER_API_KEYS", "USE_TTS_KEYS", "TTS_API_KEYS")


@pytest.fixture
def client_calls(monkeypatch):
    """A recording ``unified_api_client.UnifiedClient`` (the pool setup imports it inside the function)."""
    calls = []

    class FakeClient:
        @staticmethod
        def set_in_memory_inpainter_keys(keys, **kw):
            calls.append("set_inpainter")

        @staticmethod
        def clear_in_memory_inpainter_keys():
            calls.append("clear_inpainter")

        @staticmethod
        def set_in_memory_tts_keys(keys, **kw):
            calls.append("set_tts")

        @staticmethod
        def clear_in_memory_tts_keys():
            calls.append("clear_tts")

    fake = types.ModuleType("unified_api_client")
    fake.UnifiedClient = FakeClient
    monkeypatch.setitem(sys.modules, "unified_api_client", fake)
    for name in ENV:
        monkeypatch.delenv(name, raising=False)
    return calls


def test_art_request_sets_up_image_pool_only(client_calls, monkeypatch):
    tts_calls = []
    monkeypatch.setattr(image_job, "configure_tts_key_pool", lambda *a, **k: tts_calls.append(a))
    logs = []

    runner.configure_image_key_pool(dict(CONFIG), logs.append)

    assert tts_calls == []
    assert client_calls == ["set_inpainter"]
    assert any("[ImageGenEdit] Key pool ENABLED" in line for line in logs), logs
    assert not any("[AudioTTS]" in line for line in logs), logs
    import os
    assert os.environ.get("USE_INPAINTER_KEYS") == "1"
    assert "USE_TTS_KEYS" not in os.environ


def test_tts_path_still_sets_up_tts_pool(client_calls):
    logs = []

    runner.configure_tts_key_pool(dict(CONFIG), logs.append)

    assert client_calls == ["set_tts"]
    assert any("[AudioTTS] Key pool ENABLED" in line for line in logs), logs
    assert not any("[ImageGenEdit]" in line for line in logs), logs


def test_image_and_generative_runners_still_set_up_both_pools(client_calls):
    """``_process_image_file`` / ``_run_generative_prompt_mode`` can make audio: both pools, as before."""
    logs = []
    owner = types.SimpleNamespace(config=dict(CONFIG), append_log=logs.append)
    owner._configure_image_key_pool = lambda: image_job.ImageJobMixin._configure_image_key_pool(owner)

    image_job.ImageJobMixin._configure_media_output_key_pools(owner)

    assert client_calls == ["set_inpainter", "set_tts"]
    assert any("[ImageGenEdit] Key pool ENABLED" in line for line in logs), logs
    assert any("[AudioTTS] Key pool ENABLED" in line for line in logs), logs
