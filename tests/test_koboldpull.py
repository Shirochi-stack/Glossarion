"""koboldpull/: names, file choice, the question before downloads, the server command and the API client routing.
Nothing here downloads or starts a program (the Hugging Face tree, GitHub release and KoboldCpp are faked)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import koboldpull as kp

TREE = {
    "koboldcpp/tts": [
        {"type": "file", "path": "Kokoro_no_espeak_Q4.gguf", "size": 198_000_000,
         "lfs": {"oid": "", "size": 198_000_000}},
        {"type": "file", "path": "Qwen3-TTS-12Hz-1.7B-Base-q8_0.gguf", "size": 2_459_000_000},
        {"type": "file", "path": "qwen3-tts-tokenizer-q8_0.gguf", "size": 273_000_000},
        {"type": "file", "path": "WavTokenizer-Large-75-Q4_0.gguf", "size": 65_000_000},
        {"type": "file", "path": "OuteTTS-0.3-500M-Q4_0.gguf", "size": 300_000_000},
    ],
    "someone/big-GGUF": [
        {"type": "file", "path": "big-Q4_K_M-00001-of-00002.gguf", "size": 10},
        {"type": "file", "path": "big-Q4_K_M-00002-of-00002.gguf", "size": 20},
        {"type": "file", "path": "big-Q8_0.gguf", "size": 30},
        {"type": "file", "path": "mmproj-Q8_0.gguf", "size": 5},
    ],
}


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(kp, "root_dir", lambda: tmp_path / "koboldcpp")
    monkeypatch.setattr(kp, "_tree", lambda repo: TREE[repo])
    monkeypatch.setattr(kp, "_voice_dir", lambda: "")
    monkeypatch.delenv("KOBOLDPULL_BASE_URL", raising=False)
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    kp._declined.clear()
    kp.set_confirm(None)
    kp._server.update(proc=None, config=None, port=0, log=None)
    yield
    kp.set_confirm(None)


def test_names():
    assert kp.parse_model("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf") == (
        "koboldcpp/tts", "Kokoro_no_espeak_Q4.gguf", "")
    assert kp.parse_model("koboldpull/someone/big-GGUF:Q8_0") == ("someone/big-GGUF", "", "Q8_0")
    assert kp.parse_model("koboldpull/hf.co/a/b/sub/x.gguf")[1] == "sub/x.gguf"
    for bad in ("koboldpull/", "koboldpull/hf.co/a", "koboldpull/hf.co/a/b/../x.gguf", "koboldpull/a/b/readme.md"):
        with pytest.raises(kp.KoboldPullError):
            kp.parse_model(bad)
    assert kp.model_name("koboldcpp/tts", "x.gguf") == "koboldpull/hf.co/koboldcpp/tts/x.gguf"
    assert kp.is_koboldpull("KoboldPull/x") and not kp.is_koboldpull("ollamapull/x")


def test_companions():
    assert kp.companion_for("Qwen3-TTS-12Hz-1.7B-Base-q8_0.gguf")[1] == "qwen3-tts-tokenizer-q8_0.gguf"
    assert kp.companion_for("qwen3-tts-tokenizer-q8_0.gguf") is None
    assert kp.companion_for("OuteTTS-0.3-500M-Q4_0.gguf")[1] == "WavTokenizer-Large-75-Q4_0.gguf"
    assert kp.companion_for("Kokoro_no_espeak_Q4.gguf") is None


def test_plan_picks_files_parts_and_companions():
    need = kp.plan("koboldpull/hf.co/koboldcpp/tts/Qwen3-TTS-12Hz-1.7B-Base-q8_0.gguf", "tts")
    assert [Path(i["target"]).name for i in need["downloads"]] == [
        "Qwen3-TTS-12Hz-1.7B-Base-q8_0.gguf", "qwen3-tts-tokenizer-q8_0.gguf"]
    assert need["companion"][0] == "--ttswavtokenizer"
    split = kp.plan("koboldpull/someone/big-GGUF:Q4_K_M", "image")
    assert [Path(i["target"]).name for i in split["downloads"]] == [
        "big-Q4_K_M-00001-of-00002.gguf", "big-Q4_K_M-00002-of-00002.gguf"]
    assert Path(split["model"]).name == "big-Q4_K_M-00001-of-00002.gguf"
    assert Path(kp.plan("koboldpull/someone/big-GGUF:Q8_0", "image")["model"]).name == "big-Q8_0.gguf"
    with pytest.raises(kp.KoboldPullError):
        kp.plan("koboldpull/someone/big-GGUF:Q2_K", "image")


def test_a_downloaded_model_needs_no_network(monkeypatch):
    target = kp._model_path("koboldcpp/tts", "Kokoro_no_espeak_Q4.gguf")
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    monkeypatch.setattr(kp, "_tree", lambda repo: pytest.fail("no network for a downloaded model"))
    need = kp.plan("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", "tts")
    assert need["downloads"] == [] and need["model"] == str(target)


def test_the_question_names_sizes_and_a_no_stands(monkeypatch):
    asked = []
    kp.set_confirm(lambda title, text: asked.append(text) or False)
    items = [{"label": "KoboldCpp v1 (koboldcpp.exe)", "size": 660_600_000, "source": "GitHub", "target": "a"},
             {"label": "koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", "size": 198_000_000, "source": "Hugging Face",
              "target": "b"}]
    with pytest.raises(kp.KoboldPullCancelled):
        kp._ask(items, "Voice model x")
    assert "859 MB" in asked[0] and "661 MB" in asked[0] and "198 MB" in asked[0] and "Download now?" in asked[0]
    with pytest.raises(kp.KoboldPullCancelled):
        kp._ask(items, "Voice model x")
    assert len(asked) == 1  # not asked again this run


class FakeProc:
    pid = 424242

    def __init__(self, command, **kwargs):
        self.command = command
        self.returncode = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.returncode = -9


def test_ensure_ready_downloads_after_asking_then_starts_and_reuses(monkeypatch, tmp_path):
    import requests

    started, fetched = [], []
    binary = tmp_path / "koboldcpp" / "bin" / "v1" / "koboldcpp.exe"
    monkeypatch.setattr(kp, "asset_name", lambda: "koboldcpp.exe")
    monkeypatch.setattr(kp, "_binary_item", lambda: None if binary.exists() else {
        "label": "KoboldCpp v1 (koboldcpp.exe)", "url": "u", "size": 10, "source": "GitHub",
        "target": str(binary), "sha256": "", "binary": True})

    def fake_download(item, report, should_stop):
        fetched.append(Path(item["target"]).name)
        Path(item["target"]).parent.mkdir(parents=True, exist_ok=True)
        Path(item["target"]).write_bytes(b"x")

    monkeypatch.setattr(kp, "_download", fake_download)
    monkeypatch.setattr(kp.subprocess, "Popen", lambda command, **kw: started.append(command) or FakeProc(command))
    killed = []
    monkeypatch.setattr(kp.subprocess, "run", lambda command, **kw: killed.append(command))
    monkeypatch.setattr(kp.os, "killpg", lambda pid, sig: killed.append(["killpg", pid]), raising=False)
    monkeypatch.setattr(requests, "get", lambda *a, **k: type("R", (), {"ok": True})())
    asked = []
    kp.set_confirm(lambda title, text: asked.append(text) or True)

    url = kp.ensure_ready("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", "tts", progress=lambda m: None)
    assert url.startswith("http://127.0.0.1:") and len(asked) == 1
    assert fetched == ["koboldcpp.exe", "Kokoro_no_espeak_Q4.gguf"]
    command = started[0]
    assert command[0] == str(binary) and "--skiplauncher" in command and "--usecuda" in command
    assert command[command.index("--ttsmodel") + 1].endswith("Kokoro_no_espeak_Q4.gguf") and "--ttsgpu" in command
    # the same model again: no question, no restart
    kp.ensure_ready("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", "tts", progress=lambda m: None)
    assert len(started) == 1 and len(asked) == 1
    # an image model as well: restart with both loaded
    kp.ensure_ready("koboldpull/someone/big-GGUF:Q8_0", "image", progress=lambda m: None)
    assert len(started) == 2 and "--ttsmodel" in started[1] and "--sdmodel" in started[1]
    # the restart ended the first server's whole process tree (its one-file launcher leaves a child otherwise)
    assert killed and ("/T" in killed[0] or killed[0][0] == "killpg")
    kp.stop_server()


def test_phones_use_the_pc_server(monkeypatch):
    monkeypatch.setenv("FLET_PLATFORM", "android")
    with pytest.raises(kp.KoboldPullError, match="KoboldCpp on your PC"):
        kp.ensure_ready("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", "tts")
    monkeypatch.setenv("KOBOLDPULL_BASE_URL", "http://192.168.1.5:5001/")
    assert kp.ensure_ready("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", "tts") == "http://192.168.1.5:5001"


def test_the_flet_app_on_a_computer_starts_koboldcpp_itself(monkeypatch):
    # every Flet run sets the mobile switches; GLOSSARION_PLATFORM says what the device really is
    monkeypatch.setenv("GLOSSARION_MOBILE", "1")
    monkeypatch.setenv("GLOSSARION_NO_PROCESSES", "1")
    monkeypatch.setenv("GLOSSARION_PLATFORM", "desktop")
    assert not kp._phone()
    monkeypatch.setenv("GLOSSARION_PLATFORM", "ios")
    assert kp._phone()


def test_the_api_client_routes_koboldpull_without_a_key():
    from unified_api_client import UnifiedClient

    assert UnifiedClient._model_needs_api_key("koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf") is False


def test_tts_extension_is_wav_for_koboldpull(monkeypatch):
    import tts_core

    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    monkeypatch.setenv("TTS_MODEL", "koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf")
    assert tts_core.preferred_tts_audio_extension({}, None) == "wav"
    entry = {"enabled": True, "model": "koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf", "api_key": ""}
    assert tts_core.preferred_tts_audio_extension({"use_tts_keys": True, "tts_keys": [entry]}, None) == "wav"
