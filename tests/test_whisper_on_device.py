"""Whisper inside the app, for phones: ``whisper_on_device`` over a stand-in for whisper.cpp's binding, and the
``koboldpull/`` entries of Transcription Keys that run on it when no KoboldCpp address is set."""
from __future__ import annotations

import os
import sys
import threading
import types
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
np = pytest.importorskip("numpy")

import koboldpull as kp  # noqa: E402
import runtime_packages  # noqa: E402
import subtitle_settings as ss  # noqa: E402
import transcription_core as tc  # noqa: E402
import whisper_on_device as wod  # noqa: E402


class FakeWhisper(types.SimpleNamespace):
    """The functions of ``_pywhispercpp`` this app calls: two segments, one of them cut inside a character."""

    segments = [(0, 150, "안녕".encode()), (150, 260, b"hello \xea\xb0")]

    def __init__(self):
        super().__init__(__name__="_pywhispercpp", loaded=[], freed=[], runs=[], code=0, callbacks={},
                         whisper_sampling_strategy=types.SimpleNamespace(WHISPER_SAMPLING_GREEDY=0))

    def whisper_log_set(self, callback): self.log = callback
    def whisper_print_system_info(self): return "CPU : NEON = 1 | "
    def whisper_context_default_params(self): return types.SimpleNamespace(use_gpu=True)

    def whisper_init_from_file_with_params(self, path, options):
        self.loaded.append((Path(path).name, options.use_gpu))
        return None if "broken" in path else object()

    def whisper_free(self, context): self.freed.append(context)

    def whisper_full_default_params(self, strategy):
        options = types.SimpleNamespace()
        for name in ("progress", "encoder_begin", "abort", "new_segment"):
            setattr(options, f"set_{name}_callback", lambda call, name=name: self.callbacks.__setitem__(name, call))
        return options

    def whisper_full(self, context, options, samples, count):
        self.runs.append((options, samples, count))
        self.callbacks["progress"](50)
        if "new_segment" in self.callbacks:
            self.callbacks["new_segment"](context, len(self.segments))
        return -6 if self.callbacks["abort"]() or not self.callbacks["encoder_begin"]() else self.code

    def whisper_full_n_segments(self, context): return len(self.segments)
    def whisper_full_get_segment_t0(self, context, number): return self.segments[number][0]
    def whisper_full_get_segment_t1(self, context, number): return self.segments[number][1]
    def whisper_full_get_segment_text(self, context, number): return self.segments[number][2]
    def whisper_full_lang_id(self, context): return 7
    def whisper_lang_str(self, number): return "ko"


@pytest.fixture
def engine(monkeypatch):
    fake = FakeWhisper()
    monkeypatch.setattr(wod, "_loaded", {"path": "", "context": None, "binding": fake})
    return fake


@pytest.fixture
def phone(monkeypatch, tmp_path, engine):
    """A phone with the engine and no KoboldCpp address; every download is recorded."""
    monkeypatch.setenv("FLET_PLATFORM", "android")
    monkeypatch.delenv("KOBOLDPULL_BASE_URL", raising=False)
    monkeypatch.setattr(kp, "root_dir", lambda: tmp_path / "koboldcpp")
    monkeypatch.setattr(wod, "available", runtime_packages.on_phone)
    state = types.SimpleNamespace(engine=engine, asked=[], downloads=[], answer=True)

    def download(item, report, should_stop, **words):
        state.downloads.append((Path(item["target"]).name, words))
        Path(item["target"]).parent.mkdir(parents=True, exist_ok=True)
        Path(item["target"]).write_bytes(b"x")

    monkeypatch.setattr(kp, "_download", download)
    monkeypatch.setattr(kp, "_declined", set())
    kp.set_confirm(lambda title, text: state.asked.append((title, text)) or state.answer)
    yield state
    kp.set_confirm(None)


@pytest.fixture
def speech(tmp_path):
    return sound(tmp_path / "part.wav")


def sound(path, rate=16000, frames=1600):
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(b"\x00\x40" * frames)
    return str(path)


# ---- the engine ---------------------------------------------------------------------------------------------------

def test_answers_like_koboldcpp(engine, speech, tmp_path):
    model = tmp_path / "ggml-small.bin"
    model.write_bytes(b"x")
    data = wod.transcribe(str(model), speech, language="ko", hint="Aoi")
    assert data == {"language": "ko", "segments": [{"start": 0.0, "end": 1.5, "text": "안녕"},
                                                   {"start": 1.5, "end": 2.6, "text": "hello "}]}
    assert [cue.text for cue in tc.parse_response(data, "m")] == ["안녕", "hello"]
    options, samples, count = engine.runs[0]
    assert (options.language, options.initial_prompt, count) == ("ko", "Aoi", 1600)
    assert samples.dtype == np.float32 and samples[0] == 0.5
    wod.transcribe(str(model), speech)
    assert engine.runs[1][0].language == "auto" and engine.loaded == [("ggml-small.bin", False)]   # kept for the next part
    heard = []
    assert wod.transcribe(str(model), speech, heard=heard.append)["segments"] == heard == data["segments"]
    wod.unload()
    wod.unload()
    assert len(engine.freed) == 1
    assert "NEON" in wod.describe()


def test_what_goes_wrong_is_said(engine, speech, tmp_path, monkeypatch):
    broken, model = tmp_path / "broken.bin", tmp_path / "ggml-small.bin"
    for path in (broken, model):
        path.write_bytes(b"x")
    with pytest.raises(wod.WhisperError, match="could not load broken.bin"):
        wod.transcribe(str(broken), speech)
    with pytest.raises(wod.WhisperError, match="16 kHz"):
        wod.transcribe(str(model), sound(tmp_path / "cd.wav", 44100))
    engine.code = 3
    with pytest.raises(wod.WhisperError, match="code 3"):
        wod.transcribe(str(model), speech)
    engine.code = 0
    asked = iter([False, True])
    with pytest.raises(wod.WhisperStopped):
        wod.transcribe(str(model), speech, should_stop=lambda: next(asked, True))
    wod.unload()
    monkeypatch.setattr(wod, "_free_memory", lambda: 100_000_000)
    with pytest.raises(wod.WhisperError, match="Not enough free memory for ggml-small.bin.*smaller Whisper model"):
        wod.transcribe(str(model), speech)
    assert wod.transcribe(str(model), sound(tmp_path / "empty.wav", frames=0))["segments"] == []
    # the app gives its translation model's memory first
    monkeypatch.setattr(wod, "_make_room", [None])
    wod.set_make_room(lambda: monkeypatch.setattr(wod, "_free_memory", lambda: 4_000_000_000))
    assert wod.transcribe(str(model), speech)["language"] == "ko"


# ---- the entries of Transcription Keys ----------------------------------------------------------------------------

def test_an_entry_runs_here_only_on_a_phone_without_an_address(phone, monkeypatch):
    assert kp.on_device()
    config = {}
    assert tc.ensure_local_transcription_entry(config) and config[tc.KEYS][0]["model"] == tc.PHONE_MODEL
    assert ("local", "On this device") in [(value, tc.here(text)) for value, text in tc.BACKENDS]
    assert "whisper-small is free and runs on this device" in tc.here(
        "koboldpull/whisper-large-v3-turbo is free and runs on this computer (no key).")
    question = ss.options_question({}, ss.load({}), True)
    assert question.backends[0] == ("local", "On this device: free (Whisper)")
    lines = []
    tc.configure_key_pool(config, "local", lines.append)
    assert "on this device" in lines[0]
    with pytest.raises(tc.TranscriptionError, match="whisper-small .free, on this device"):
        tc.pick_route("gpt-5.4")
    monkeypatch.setenv("KOBOLDPULL_BASE_URL", "http://192.168.1.10:5001")
    assert not kp.on_device() and tc.local_model() == tc.LOCAL_MODEL and tc.here("on this computer") == "on this computer"
    monkeypatch.delenv("KOBOLDPULL_BASE_URL")
    monkeypatch.setenv("FLET_PLATFORM", "windows")
    assert not kp.on_device() and ss.options_question({}, ss.load({}), True).backends[0][1] == ss.BACKEND_LOCAL


def test_the_model_is_downloaded_after_asking_and_can_be_deleted(phone, speech, monkeypatch):
    phone.answer = False
    with pytest.raises(kp.KoboldPullCancelled, match="Whisper: the download"):
        kp.transcribe_here(tc.PHONE_MODEL, speech)
    title, text = phone.asked[0]
    assert title == "Whisper download" and "ggml-small-q5_1.bin" in text and "KoboldCpp" not in text
    kp._declined.clear()
    phone.answer = True
    for _part in range(2):
        assert kp.transcribe_here(tc.PHONE_MODEL, speech)["language"] == "ko"
    assert phone.downloads == [("ggml-small-q5_1.bin", {"who": "Whisper"})] and len(phone.asked) == 2
    rows = {row["name"]: row for row in kp.stt_models()}
    assert list(rows)[0] == "whisper-tiny" and rows["whisper-small"]["downloaded"]
    assert not rows["whisper-tiny"]["downloaded"]
    # not while a part is being transcribed: refused at once, the model stays loaded and its file stays
    refused, run = [], phone.engine.whisper_full

    def delete():
        try:
            kp.delete_stt_model(tc.PHONE_MODEL)
        except kp.KoboldPullError as exc:
            refused.append(str(exc))

    def whisper_full(*args):
        press = threading.Thread(target=delete, daemon=True)
        press.start()
        press.join(10)
        return run(*args)

    phone.engine.whisper_full = whisper_full
    assert kp.transcribe_here(tc.PHONE_MODEL, speech)["segments"] and len(refused) == 1 and "Stop the run" in refused[0]
    assert not phone.engine.freed and len(phone.downloads) == 1
    assert kp.delete_stt_model(tc.PHONE_MODEL) and phone.engine.freed and not kp.delete_stt_model(tc.PHONE_MODEL)
    monkeypatch.setattr(kp, "plan", lambda model, kind: {"model": "model.gguf", "companion": None, "downloads": []})
    with pytest.raises(kp.KoboldPullError, match="Only Whisper .bin models.*whisper-small"):
        kp.transcribe_here("koboldpull/someone/voxtral-GGUF/model.gguf", speech)


def test_a_request_through_the_pool(phone, speech, monkeypatch):
    pytest.importorskip("tiktoken")
    from unified_api_client import UnifiedClient, UnifiedClientError

    monkeypatch.setattr(kp, "ensure_ready", lambda *a, **k: pytest.fail("no KoboldCpp on a phone"))
    tc.configure_key_pool({}, "local")
    client = UnifiedClient(model="gpt-5.4", api_key="sk-test")
    found = client.transcribe_audio(speech, "ko", glossary_terms="Aoi")
    assert [(cue.start, cue.end, cue.text) for cue in found] == [(0, 1500, "안녕"), (1500, 2600, "hello")]
    options = phone.engine.runs[0][0]
    assert options.language == "ko" and "Aoi" in options.initial_prompt
    kp.transcription_done()
    assert len(phone.engine.freed) == 1   # the translation model may need the memory
    phone.engine.code = 1
    with pytest.raises(UnifiedClientError, match="Whisper failed"):
        client.transcribe_audio(speech)
    monkeypatch.setattr(UnifiedClient, "_should_abort_retry", lambda self: bool(phone.engine.runs[2:]))
    phone.engine.code = 0
    with pytest.raises(UnifiedClientError) as error:
        client.transcribe_audio(speech)
    assert error.value.error_type == "cancelled"
