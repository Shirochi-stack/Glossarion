"""Speech to subtitles: transcription_core (cases shared with Rust), UnifiedClient.transcribe_audio, the Transcription
key pool and KoboldCpp's Whisper (koboldpull kind ``stt``) with its GPU question."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import koboldpull as kp  # noqa: E402
import transcription_core as tc  # noqa: E402
import video_media as vm  # noqa: E402

CASES = json.loads((ROOT / "tests/fixtures/transcription_cases.json").read_text("utf-8"))


def rows(cues):
    return [[cue.start, cue.end, cue.text] for cue in cues]


def cues(found):
    return [tc.Cue(*row) for row in found]


# ---- the shared cases ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", CASES["routes"], ids=lambda c: c["model"] or "empty")
def test_routes(case):
    if "error" in case:
        with pytest.raises(tc.TranscriptionError, match=case["error"]):
            tc.pick_route(case["model"], case.get("endpoint", ""))
        return
    route = tc.pick_route(case["model"], case.get("endpoint", ""))
    assert (route.kind, route.model, route.url, route.max_bytes) == (
        case["kind"], case["sent"], case["url"], case["max_bytes"])


def test_requests_and_prompts():
    for case in CASES["fields"]:
        found = tc.request_fields(tc.pick_route(case["model"]), case["language"], case["hint"])
        assert [list(field) for field in found] == case["fields"]
    for case in CASES["prompts"]:
        assert tc.render_prompt(case["template"], case["language"], case["terms"]) == case["text"]
        assert tc.whisper_hint(case["template"], case["terms"]) == case["hint"]
    names = [f"Name{n:03}" for n in range(200)]
    hint = tc.whisper_hint("{glossary_terms}", names)
    assert len(hint) <= 600 and hint.split(", ") == names[:len(hint.split(", "))]


@pytest.mark.parametrize("name, parse", [("responses", lambda c: tc.parse_response(c["data"], "m")),
                                         ("lines", lambda c: tc.parse_lines(c["text"], "m"))])
def test_answers(name, parse):
    for case in CASES[name]:
        if "error" in case:
            with pytest.raises(tc.TranscriptionError, match=case["error"]):
                parse(case)
        else:
            assert rows(parse(case)) == case["cues"]


def test_merging_splitting_and_srt():
    for case in CASES["merge"]:
        assert rows(tc.merge_parts([(start, end, cues(found)) for start, end, found in case["parts"]])) == case["cues"]
    for case in CASES["split"]:
        assert rows(tc.split_cues(cues([case["cue"]]))) == case["cues"]
    for case in CASES["srt"]:
        assert tc.to_srt(cues(case["cues"])) == case["text"]
    # nothing is lost, the cues stay in order and within the first one's time
    text = "word, " * 90 + "end. " + "漢字" * 70
    pieces = tc.split_cues([tc.Cue(1000, 61000, text)])
    assert "".join("".join(p.text for p in pieces).split()) == "".join(text.split())
    assert pieces[0].start == 1000 and pieces[-1].end == 61000
    assert all(tc.width(p.text) <= tc.MAX_WIDTH and p.end > p.start for p in pieces)
    assert all(a.end == b.start for a, b in zip(pieces, pieces[1:]))


def test_the_srt_goes_through_the_subtitle_translator(tmp_path):
    from subtitle_processor import extract_subtitle_text_segments

    path = tmp_path / "ep01.ja.srt"
    path.write_text(tc.to_srt([tc.Cue(0, 1500, "Hello"), tc.Cue(2000, 4000, "Bye")]), "utf-8")
    assert extract_subtitle_text_segments(str(path)) == ["Hello", "Bye"]


def test_the_local_entry_is_added_once_and_never_reorders():
    for case in CASES["entries"]:
        config = {tc.KEYS: list(case["keys"]), "other": 1}
        assert tc.ensure_local_transcription_entry(config) is case["changed"]
        assert [key["model"] for key in config[tc.KEYS]] == case["models"]
        assert config[tc.KEYS][:len(case["keys"])] == case["keys"]
        assert (tc.TOGGLE in config) is case["changed"]   # a pool the user switched off stays off
        assert len(tc.entries_for(config[tc.KEYS], "local")) == case["local"]
        assert len(tc.entries_for(config[tc.KEYS], "api")) == case["api"]
        assert tc.entries_for(config[tc.KEYS]) == config[tc.KEYS]
        assert tc.ensure_local_transcription_entry(config) is False


def test_part_size_fits_every_enabled_entry():
    entries = [{"model": "groq/whisper-large-v3"}, {"model": "gemini-2.5-flash", "enabled": False}, {"model": "gpt-5.4"}]
    assert tc.max_part_bytes(entries) == 25_000_000
    entries[1]["enabled"] = True
    assert tc.max_part_bytes(entries) == 14_000_000
    assert tc.max_part_bytes([]) == 20_000_000


def test_remembering_the_gpu_answer():
    config = {}
    tc.remember_gpu_answer(config, "cpu")
    assert tc.saved_device(config) == "cpu" and tc.saved_device({}) == "ask"
    tc.remember_gpu_answer(config, "api")
    assert config == {tc.DEVICE_KEY: "cpu", tc.BACKEND_KEY: "api"}
    assert [answer for answer, _text in tc.gpu_answers(692_000_000)] == ["gpu", "cpu", "api"]
    assert "692 MB" in tc.gpu_answers(692_000_000)[0][1]
    assert tc.saved_backend(config) == "api" and tc.saved_backend({}) == tc.saved_backend({tc.BACKEND_KEY: "x"}) == "ask"


def test_the_prompt_profile_is_built_in():
    from prompt_profiles import FALLBACK_PROTECTED_PROFILES

    assert tc.PROFILE_NAME in FALLBACK_PROTECTED_PROFILES
    owner = (ROOT / "src/owner_state.py").read_text("utf-8")
    assert owner.count(f'"{tc.PROFILE_NAME}"') == 3   # protected, default text, always listed
    assert '"Transcription": DEFAULT_TRANSCRIPTION_PROMPT' in (ROOT / "src/app.py").read_text("utf-8-sig")


# ---- requests -----------------------------------------------------------------------------------------------------

class Server:
    """A transcription server: ``answers`` are ``(status, JSON)`` in order, the last one repeated."""

    def __init__(self):
        self.requests, self.answers, self.delay = [], [(200, {"segments": [{"start": 0, "end": 1, "text": "Hi"}]})], 0
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                test.requests.append((self.path, dict(self.headers), body))
                time.sleep(test.delay)
                status, data = test.answers.pop(0) if len(test.answers) > 1 else test.answers[0]
                raw = json.dumps(data).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    found = Server()
    yield found
    found.http.shutdown()
    found.http.server_close()


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "part_000.wav"
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        target.writeframes(b"\0\0" * 1600)
    return str(path)


@pytest.fixture
def client(monkeypatch, tmp_path):
    from unified_api_client import UnifiedClient

    for name in ("USE_TRANSCRIPTION_KEYS", "TRANSCRIPTION_API_KEYS", "USE_MULTI_API_KEYS", "USE_MULTI_KEYS",
                 "GRACEFUL_STOP", "TRANSLATION_CANCELLED", "KOBOLDPULL_BASE_URL", "GROQ_API_URL", "FLET_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SEND_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    made = UnifiedClient(api_key="main-key", model="gpt-5.4", output_dir=str(tmp_path))
    monkeypatch.setattr(UnifiedClient, "_sleep_with_cancel", lambda self, seconds, interval=0.1: True)
    yield made
    UnifiedClient.set_transcription_backend(None)
    UnifiedClient.clear_in_memory_transcription_keys()
    kp.set_stt_device("ask")


def own_server(server, key="sk-1", model="whisper"):
    return {"api_key": key, "model": model, "use_individual_endpoint": True, "azure_endpoint": server.url + "/v1",
            "enabled": True}


def test_a_request_through_the_pool(client, server, audio):
    config = {tc.KEYS: [own_server(server)], tc.TOGGLE: True}
    assert tc.configure_key_pool(config, "api") == "api"
    found = client.transcribe_audio(audio, "ja", "Names: {glossary_terms}", ["Aoi"])
    assert rows(found) == [[0, 1000, "Hi"]]
    path, headers, body = server.requests[0]
    assert path == "/v1/audio/transcriptions" and headers["Authorization"] == "Bearer sk-1"
    for part in (b'name="language"\r\n\r\nja\r\n', b'name="prompt"\r\n\r\nAoi\r\n', b'name="response_format"\r\n\r\nverbose_json',
                 b'name="timestamp_granularities[]"\r\n\r\nsegment', b'filename="part_000.wav"', b"RIFF"):
        assert part in body
    assert b"{glossary_terms}" not in body and b"Names" not in body   # Whisper takes terms, not instructions
    assert client.api_key == "main-key"


def test_errors_retry_rotate_or_stop(client, server, audio):
    from unified_api_client import UnifiedClientError

    tc.configure_key_pool({tc.KEYS: [own_server(server)], tc.TOGGLE: True}, "api")
    good = server.answers[0]
    server.answers = [(500, {"error": "busy"}), (429, {"error": {"message": "slow down"}}), good]
    assert rows(client.transcribe_audio(audio)) == [[0, 1000, "Hi"]] and len(server.requests) == 3
    server.answers = [(401, {"error": {"message": "bad key"}})]
    with pytest.raises(UnifiedClientError, match="HTTP 401: bad key"):
        client.transcribe_audio(audio)
    assert len(server.requests) == 4   # a refused key is not tried again
    server.answers = [(200, {"text": "no times"})]
    with pytest.raises(UnifiedClientError, match="without times"):
        client.transcribe_audio(audio)
    # a rate-limited key rests and the pool's next one takes the part
    server.requests.clear()
    server.answers = [(429, {"error": "limit"}), good]
    tc.configure_key_pool({tc.KEYS: [own_server(server, "sk-1"), own_server(server, "sk-2")], tc.TOGGLE: True}, "api")
    assert rows(client.transcribe_audio(audio)) == [[0, 1000, "Hi"]]
    assert {headers["Authorization"] for _p, headers, _b in server.requests} == {"Bearer sk-1", "Bearer sk-2"}


def keys_of(server):
    return [headers["Authorization"].split()[-1] for _path, headers, _body in server.requests]


def test_the_next_entry_takes_over_after_any_failure(client, server, audio, monkeypatch):
    from unified_api_client import UnifiedClient, UnifiedClientError

    def pool(*keys):
        server.requests.clear()
        tc.configure_key_pool({tc.KEYS: [{**own_server(server, key), "cooldown": 1} for key in keys], tc.TOGGLE: True}, "api")

    good, refused, limited = server.answers[0], (401, {"error": "bad key"}), (429, {"error": "limit"})
    pool("sk-1", "sk-2")
    server.answers = [refused, good]
    assert rows(client.transcribe_audio(audio)) == [[0, 1000, "Hi"]] and keys_of(server) == ["sk-1", "sk-2"]
    # every entry refused: each is tried once and the last error is raised
    pool("sk-1", "sk-2", "sk-3")
    server.answers = [refused, refused, (403, {"error": "no access"})]
    with pytest.raises(UnifiedClientError, match="HTTP 403: no access"):
        client.transcribe_audio(audio)
    assert sorted(keys_of(server)) == ["sk-1", "sk-2", "sk-3"]
    # a rate-limited entry comes back after its rest when no other one works
    monkeypatch.setattr(UnifiedClient, "_sleep_with_cancel", lambda self, wait, interval=0.1: time.sleep(min(wait, 0.2)) or True)
    pool("sk-1", "sk-2")
    server.answers = [limited, refused, good]
    assert rows(client.transcribe_audio(audio)) == [[0, 1000, "Hi"]] and keys_of(server) == ["sk-1", "sk-2", "sk-1"]
    # a refused entry is not a free one: the other's own retries end the request
    monkeypatch.setattr(UnifiedClient, "_get_max_retries", lambda self: 3)
    pool("sk-1", "sk-2")
    server.answers = [refused, limited]
    with pytest.raises(UnifiedClientError, match="HTTP 429"):
        client.transcribe_audio(audio)
    assert keys_of(server) == ["sk-1", "sk-2", "sk-2", "sk-2"]


def test_without_the_pool_the_main_multi_keys_transcribe(client, server, audio, monkeypatch):
    from multi_api_key_manager import APIKeyPool

    pool = APIKeyPool()
    not_for_audio = {**own_server(server, "sk-0"), "disabled_contexts": ["transcription"]}
    pool.load_from_list([{"api_key": "", "model": tc.LOCAL_MODEL}, not_for_audio, {"api_key": "x", "model": "gpt-5.4"},
                         own_server(server, "sk-1"), own_server(server, "sk-2")])
    monkeypatch.setattr(client, "_multi_key_mode", True)
    monkeypatch.setattr(client, "_api_key_pool", pool, raising=False)

    def ask_for_an_api_key(*args, **kwargs):
        raise kp.KoboldPullUseApi("api")

    monkeypatch.setattr(kp, "ensure_ready", ask_for_an_api_key)
    tc.configure_key_pool({tc.KEYS: [{"model": tc.LOCAL_MODEL}], tc.TOGGLE: False}, "local")
    server.answers = [(401, {"error": "bad key"}), server.answers[0]]
    assert rows(client.transcribe_audio(audio)) == [[0, 1000, "Hi"]]
    assert keys_of(server) == ["sk-1", "sk-2"]


def test_force_stop_ends_a_running_request(client, server, audio, monkeypatch):
    from unified_api_client import UnifiedClientError

    tc.configure_key_pool({tc.KEYS: [own_server(server)], tc.TOGGLE: True}, "api")
    server.delay = 5
    threading.Timer(0.5, lambda: monkeypatch.setenv("TRANSLATION_CANCELLED", "1")).start()
    started = time.monotonic()
    with pytest.raises(UnifiedClientError) as error:
        client.transcribe_audio(audio)
    assert error.value.error_type == "cancelled" and time.monotonic() - started < 4


def test_only_the_chosen_side_of_the_pool_is_used(client, server, audio):
    from unified_api_client import UnifiedClient, UnifiedClientError

    config = {tc.KEYS: [], tc.TOGGLE: False}
    assert tc.configure_key_pool(config) == "local"   # the default; the local entry is added
    assert [key.model for key in UnifiedClient._transcription_key_pool.keys] == [tc.LOCAL_MODEL]
    tc.configure_key_pool(config, "api")
    with pytest.raises(UnifiedClientError, match="no enabled API entry"):
        client.transcribe_audio(audio)
    # without the pool the main key is used, and only if its model can transcribe
    config[tc.TOGGLE] = False
    tc.configure_key_pool(config, "api")
    with pytest.raises(UnifiedClientError, match="gpt-5.4 can't transcribe"):
        client.transcribe_audio(audio)


def test_gemini_gets_the_whole_prompt_and_writes_timed_lines(client, audio, monkeypatch):
    from unified_api_client import UnifiedClient, UnifiedClientError

    monkeypatch.setenv("ENABLE_STREAMING", "0")
    sent = []
    answer = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
        {"text": "thinking", "thought": True}, {"text": "[00:00.000 --> 00:02.500] Hello."}]}}]}

    class Response:
        status_code, headers, text = 200, {}, ""

        def json(self):
            return answer

    monkeypatch.setattr(UnifiedClient, "_audio_post",
                        lambda self, url, headers, timeout, name, **body: sent.append((url, headers, body)) or Response())
    tc.configure_key_pool({tc.KEYS: [{"api_key": "AIza-1", "model": "gemini-2.5-flash", "enabled": True}],
                           tc.TOGGLE: True}, "api")
    assert rows(client.transcribe_audio(audio, "ko", glossary_terms="Aoi")) == [[0, 2500, "Hello."]]
    url, headers, body = sent[0]
    assert url.endswith("/models/gemini-2.5-flash:generateContent") and headers["x-goog-api-key"] == "AIza-1"
    audio_part, text_part = body["json"]["contents"][0]["parts"]
    assert audio_part["inlineData"]["mimeType"] == "audio/wav"
    assert text_part["text"] == tc.render_prompt(tc.DEFAULT_PROMPT, "ko", "Aoi")   # nothing but the profile's text
    answer["candidates"][0]["finishReason"] = "MAX_TOKENS"
    with pytest.raises(UnifiedClientError, match="did not finish"):
        client.transcribe_audio(audio)


def test_koboldcpp_and_use_an_api_key_instead(client, server, audio, monkeypatch):
    monkeypatch.setenv("KOBOLDPULL_BASE_URL", server.url)
    config = {tc.KEYS: [own_server(server)], tc.TOGGLE: True}
    tc.configure_key_pool(config, "local")
    assert rows(client.transcribe_audio(audio, "ja")) == [[0, 1000, "Hi"]]
    path, headers, body = server.requests[0]
    assert path == "/v1/audio/transcriptions" and "Authorization" not in headers
    assert b'name="suppress_non_speech"\r\n\r\ntrue' in body
    server.answers = [(200, {"text": "old server"})]
    from unified_api_client import UnifiedClientError
    with pytest.raises(UnifiedClientError, match="1.127"):
        client.transcribe_audio(audio)
    # the GPU question's third answer: this run goes on with the API entries
    server.answers = [(200, {"segments": [{"start": 0, "end": 1, "text": "API"}]})]
    asked = []

    def refuse(*args, **kwargs):
        asked.append(args)
        raise kp.KoboldPullUseApi("api")

    monkeypatch.setattr(kp, "ensure_ready", refuse)
    assert rows(client.transcribe_audio(audio)) == rows(client.transcribe_audio(audio)) == [[0, 1000, "API"]]
    assert len(asked) == 1


# ---- lines in the log while a part is transcribed --------------------------------------------------------------

def tone(path, seconds, quiet=()):
    """A WAV that is loud except for 0.4 seconds from each second in ``quiet``."""
    import array

    samples = array.array("h", [8000, -8000] * (8000 * seconds))
    for at in quiet:
        first = round(at * 16000)
        samples[first:first + 6400] = array.array("h", [0] * 6400)
    with wave.open(str(path), "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        target.writeframes(samples.tobytes())
    return str(path)


def spoken(caplog):
    found = [match.group(1) for record in caplog.records if (match := re.match(r"🎙️ (\[\d+:.*)", record.getMessage()))]
    caplog.clear()
    return found


@pytest.mark.parametrize("case", CASES["pieces"], ids=lambda case: str(case["seconds"]))
def test_pieces(case, tmp_path):
    pieces = vm.wav_pieces(tone(tmp_path / "a.wav", case["seconds"], case["quiet"]))
    assert [[start, end] for start, end, _wav in pieces] == case["pieces"]
    for number, (start, end, sound) in enumerate(pieces):
        (tmp_path / f"{number}.wav").write_bytes(sound)
        assert vm.wav_seconds(str(tmp_path / f"{number}.wav")) == pytest.approx(end - start)


@pytest.mark.parametrize("case", CASES["live"], ids=lambda case: str(case["shown"])[:30])
def test_live_lines(case):
    lines = tc.LiveLines()
    shown = [rows(lines.feed(text, last=number == len(case["texts"]) - 1)) for number, text in enumerate(case["texts"])]
    assert shown == case["shown"]


def test_koboldcpp_gets_short_pieces_and_every_line_is_shown(client, server, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("KOBOLDPULL_BASE_URL", server.url)
    monkeypatch.setenv("ENABLE_STREAMING", "1")
    monkeypatch.setenv("ALLOW_BATCH_STREAM_LOGS", "1")
    tc.configure_key_pool({tc.KEYS: [], tc.TOGGLE: True}, "local")
    path = tone(tmp_path / "part_002.wav", 100, [45])
    server.answers = [(200, {"language": "ja", "segments": [{"start": 1, "end": 2, "text": "one"}]}),
                      (200, {"segments": [{"start": 3, "end": 999, "text": "two"}]})]
    found = client.transcribe_audio(path, start=3600)
    assert rows(found) == [[1000, 2000, "one"], [48200, 100000, "two"]]
    assert spoken(caplog) == ["[1:00:01] one", "[1:00:48] two"]
    first, second = [body for _path, _headers, body in server.requests]
    assert b'name="language"' not in first and b'name="language"\r\n\r\nja\r\n' in second   # one language for the part
    # turned off for a batch run: the whole part at once, nothing shown
    monkeypatch.setenv("ALLOW_BATCH_STREAM_LOGS", "0")
    server.requests.clear()
    client.transcribe_audio(path)
    assert len(server.requests) == 1 and not spoken(caplog)


def test_gemini_lines_are_shown_while_it_writes(client, audio, monkeypatch, caplog):
    import requests
    from unified_api_client import UnifiedClientError

    def chunk(text, **more):
        return b"data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}, **more}]}).encode()

    whole = [chunk("[00:00.000 --> 00:02.500] Hel"), b"", chunk("lo.\n[00:03.000 --> 00:04.000] Two"),
             chunk(" words\n", finishReason="STOP")]
    answers, sent = [whole[:1], whole, whole[:-1] + [chunk("", finishReason="MAX_TOKENS")]], []

    class Response:
        status_code, headers, text = 200, {}, ""

        def __init__(self, lines):
            self.iter_lines = lambda: iter(lines)

        def json(self):
            return json.loads(self._content)

    monkeypatch.setattr(requests.Session, "post",
                        lambda self, url, **more: sent.append((url, more["stream"])) or Response(answers.pop(0)))
    monkeypatch.setenv("ENABLE_STREAMING", "1")
    monkeypatch.setenv("ALLOW_BATCH_STREAM_LOGS", "1")
    tc.configure_key_pool({tc.KEYS: [{"api_key": "AIza-1", "model": "gemini-2.5-flash", "enabled": True}],
                           tc.TOGGLE: True}, "api")
    # the first answer breaks off: sent again
    assert rows(client.transcribe_audio(audio, start=60)) == [[0, 2500, "Hello."], [3000, 4000, "Two words"]]
    assert spoken(caplog) == ["[0:01:00] Hello.", "[0:01:03] Two words"]
    assert len(sent) == 2 and sent[0][0].endswith(":streamGenerateContent?alt=sse") and sent[0][1]
    with pytest.raises(UnifiedClientError, match="did not finish the transcription .MAX_TOKENS"):
        client.transcribe_audio(audio)


# ---- KoboldCpp ----------------------------------------------------------------------------------------------------

@pytest.fixture
def kobold(monkeypatch, tmp_path):
    """No KoboldCpp installed, an NVIDIA card, every download recorded."""
    import subprocess

    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    monkeypatch.delenv("KOBOLDPULL_BASE_URL", raising=False)
    monkeypatch.setenv("GLOSSARION_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(kp, "root_dir", lambda: tmp_path / "koboldcpp")
    monkeypatch.setattr(kp, "_nvidia", lambda: True)
    monkeypatch.setattr(kp, "gpu_name", lambda: "GeForce RTX 5090")
    monkeypatch.setattr(kp, "asset_name", lambda cuda=None: "nocuda.exe" if cuda is False else "cuda.exe")
    state = {"downloads": [], "commands": [], "asked": []}

    def item(name="", oldest=()):
        if kp.installed_binary(name, oldest) is not None:
            return None
        return {"label": name, "url": "u", "size": 692_000_000, "source": "GitHub", "sha256": "", "binary": True,
                "target": str(tmp_path / "koboldcpp" / "bin" / "v1.127" / (name or kp.asset_name()))}

    def download(entry, report, should_stop):
        state["downloads"].append(Path(entry["target"]).name)
        Path(entry["target"]).parent.mkdir(parents=True, exist_ok=True)
        Path(entry["target"]).write_bytes(b"x")

    monkeypatch.setattr(kp, "_binary_item", item)
    monkeypatch.setattr(kp, "_download", download)

    def start(binary, config, report, should_stop):
        state["commands"].append(kp._command(binary, config, 1))
        kp._server.update(proc=type("P", (), {"poll": lambda self: None, "pid": 1})(), config=config, port=1,
                          binary=str(binary))

    monkeypatch.setattr(kp, "_start", start)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("nothing starts here"))
    monkeypatch.setattr(kp, "_server", {"proc": None, "config": None, "port": 0, "log": None, "binary": None})
    kp.set_confirm(lambda title, text: state["asked"].append(text) or True)
    kp.set_stt_device("ask")
    yield state
    kp.set_confirm(None)
    kp.set_gpu_question(None)
    kp.set_stt_device("ask")


def test_whisper_names_are_pinned_files():
    assert kp.parse_model("koboldpull/whisper-large-v3-turbo") == (kp.STT_REPO, "ggml-large-v3-turbo-q5_0.bin", "")
    assert kp.parse_model("koboldpull/Whisper-Tiny")[1] == "ggml-tiny-q5_1.bin"
    assert kp.parse_model("koboldpull/someone/whisper-ja/ggml-ja.bin") == ("someone/whisper-ja", "ggml-ja.bin", "")
    assert all(len(digest) == 64 and size > 1e6 for _file, size, digest in kp.STT_MODELS.values())
    for model in (tc.LOCAL_MODEL, "koboldpull/someone/whisper-ja/ggml-ja.bin"):   # never served as another kind
        for kind in ("tts", "image"):
            with pytest.raises(kp.KoboldPullError, match="only transcribes audio"):
                kp.ensure_ready(model, kind)


def test_gpu_question_answers(kobold):
    questions = []

    def answer_with(value):
        kp.set_gpu_question(lambda gpu, size: questions.append((gpu, size)) or value)

    answer_with("")
    for _part in range(3):   # closing the dialog stops every waiting part, without asking again
        with pytest.raises(kp.KoboldPullCancelled):
            kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    assert len(questions) == 1
    kp.set_stt_device("ask")   # the next run
    answer_with("api")
    with pytest.raises(kp.KoboldPullUseApi):
        kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    with pytest.raises(kp.KoboldPullUseApi):   # the rest of the run is not asked again
        kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    assert questions == [("GeForce RTX 5090", 692_000_000)] * 2 and kobold["downloads"] == []
    kp.set_stt_device("ask")   # the next run
    answer_with("cpu")
    kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    assert kobold["downloads"] == ["nocuda.exe", "ggml-large-v3-turbo-q5_0.bin"]
    command = kobold["commands"][0]
    assert command[command.index("--transcribemodel") + 1].endswith("ggml-large-v3-turbo-q5_0.bin")
    kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    assert len(kobold["commands"]) == 1 and len(questions) == 3
    kp.set_stt_device("gpu")   # the saved setting: no question
    kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    assert kobold["downloads"][-1] == "cuda.exe" and len(kobold["commands"]) == 2 and len(questions) == 3
    kp.set_stt_device("ask")   # installed now: used without a question
    kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    assert len(kobold["commands"]) == 2 and len(questions) == 3


def test_an_older_koboldcpp_is_not_enough_and_only_whisper_bins_work(kobold, tmp_path, monkeypatch):
    old = tmp_path / "koboldcpp" / "bin" / "v1.126.2" / "cuda.exe"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x")
    assert kp.installed_binary() == old
    kp.ensure_ready(tc.LOCAL_MODEL, "stt")   # no question callback (command line): the GPU build
    assert kobold["downloads"][0] == "cuda.exe" and "v1.127" in kobold["commands"][0][0]
    monkeypatch.setattr(kp, "plan", lambda model, kind: {"model": "m.gguf", "companion": None, "downloads": []})
    with pytest.raises(kp.KoboldPullError, match="Whisper .bin"):
        kp.ensure_ready("koboldpull/someone/voxtral-GGUF:Q4", "stt")


def test_a_computer_without_nvidia_is_not_asked(kobold, monkeypatch):
    monkeypatch.setattr(kp, "_nvidia", lambda: False)
    kp.set_gpu_question(lambda *a: pytest.fail("no GPU, no question"))
    kp.ensure_ready(tc.LOCAL_MODEL, "stt")
    assert kobold["downloads"][0] == "nocuda.exe"


def test_waiting_for_koboldcpp_can_be_stopped():
    with kp.transcription_turn():
        with pytest.raises(kp.KoboldPullCancelled):
            with kp.transcription_turn(lambda: True):
                pass


# ---- PySide6 ------------------------------------------------------------------------------------------------------

@pytest.fixture
def qt():
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    made = []
    yield app, made
    for widget in made:
        widget.close()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.fixture
def window(qt, tmp_path):
    from PySide6.QtWidgets import QWidget

    made = QWidget()
    made.config = {}
    made.config_file_path = str(tmp_path / "config.json")
    made.save_config = lambda show_message=False: None
    qt[1].append(made)
    return made


def test_the_pool_view_on_desktop(qt, window):
    import multi_api_key_manager as mkm

    dialog = mkm.MultiAPIKeyDialog(window, window, preview_pool="transcription")
    qt[1].insert(0, dialog)
    assert [key["model"] for key in window.config[tc.KEYS]] == [tc.LOCAL_MODEL]
    assert dialog.use_transcription_keys_checkbox.isChecked() and window.config[tc.TOGGLE]
    assert dialog._dedicated_widget("transcription", "tree").topLevelItemCount() == 1
    combo = dialog.transcription_device_combo
    assert combo.currentData() == "ask"
    combo.setCurrentIndex(combo.findData("cpu"))
    assert window.config[tc.DEVICE_KEY] == "cpu"
    combo = dialog.transcription_backend_combo   # undoes "Don't ask again" on "Use an API key instead"
    assert combo.currentData() == "ask" and tc.BACKEND_KEY not in window.config
    for backend in ("api", "local", "ask"):
        combo.setCurrentIndex(combo.findData(backend))
        assert window.config[tc.BACKEND_KEY] == backend


def test_only_opening_the_pool_or_turning_it_on_adds_the_local_entry(qt, window, monkeypatch):
    """The full manager builds every pool's section; that alone changes nothing."""
    import multi_api_key_manager as mkm

    monkeypatch.setattr(mkm, "animate_icon", lambda *args: None)   # it would outlive the dialog
    window.config.update({tc.KEYS: [], tc.TOGGLE: False})
    dialog = mkm.MultiAPIKeyDialog(window, window)
    qt[1].insert(0, dialog)
    dialog._ensure_key_pool_section("transcription")
    assert dialog._dedicated_widget("transcription", "tree") is not None
    assert window.config[tc.KEYS] == [] and window.config[tc.TOGGLE] is False
    dialog.use_transcription_keys_checkbox.setChecked(True)
    assert [key["model"] for key in window.config[tc.KEYS]] == [tc.LOCAL_MODEL] and window.config[tc.TOGGLE] is True
    assert dialog._dedicated_widget("transcription", "tree").topLevelItemCount() == 1


def test_the_key_test_sends_nothing_for_transcription(qt, window, monkeypatch):
    import key_pool_service
    import multi_api_key_manager as mkm

    window.config.update({tc.KEYS: [{"api_key": "gsk", "model": "groq/whisper-large-v3"},
                                    {"api_key": "", "model": tc.LOCAL_MODEL}], tc.TOGGLE: True})
    before = json.dumps(window.config[tc.KEYS])
    dialog = mkm.MultiAPIKeyDialog(window, window, preview_pool="transcription")
    qt[1].insert(0, dialog)
    shown = []
    monkeypatch.setattr(mkm.QMessageBox, "information", lambda _parent, _title, text: shown.append(text))
    monkeypatch.setattr(dialog, "_dedicated_test_single_key", lambda *args: pytest.fail("no request"))
    monkeypatch.setattr(mkm.QTimer, "singleShot", lambda *args: pytest.fail("no request"))
    dialog._dedicated_widget("transcription", "tree").topLevelItem(0).setSelected(True)
    dialog._dedicated_test_selected("transcription")
    dialog._dedicated_test_all("transcription")
    assert shown == [key_pool_service.UNTESTABLE_POOLS["transcription"]] * 2
    assert json.dumps(window.config[tc.KEYS]) == before


@pytest.mark.parametrize("button, remember, kept", [(0, False, {}), (1, True, {tc.DEVICE_KEY: "cpu"}),
                                                    (2, True, {tc.BACKEND_KEY: "api"}), (None, True, {})])
def test_the_gpu_dialog_on_desktop(qt, button, remember, kept):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

    import hf_search_dialog as hsd

    _app, made = qt
    window = QWidget()
    window.config, saved = {}, []
    window.save_config = lambda show_message=False: saved.append(dict(window.config))
    made.append(window)
    seen = []

    def click():
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        seen.append((box.windowTitle(), box.text()))
        box.checkBox().setChecked(remember)
        texts = [text for _answer, text in tc.gpu_answers(692_000_000)]
        chosen = {b.text(): b for b in box.buttons()}
        chosen[texts[button]].click() if button is not None else box.reject()

    QTimer.singleShot(50, click)
    answer = hsd.ask_transcription_gpu(window, "GeForce RTX 5090", 692_000_000)
    assert answer == (tc.GPU_ANSWERS[button][0] if button is not None else "")
    assert seen == [(tc.GPU_TITLE, tc.GPU_TEXT.format(gpu="GeForce RTX 5090"))]
    assert window.config == kept and len(saved) == bool(kept)


# ---- real KoboldCpp -----------------------------------------------------------------------------------------------

@pytest.mark.skipif(not os.environ.get("GLOSSARION_WHISPER_WAV"), reason="set GLOSSARION_WHISPER_WAV to a speech WAV")
def test_real_whisper(client):
    """The app's own path: KoboldCpp and whisper-tiny are downloaded (or found) and transcribe a real recording."""
    config = {tc.KEYS: [{"api_key": "", "model": "koboldpull/whisper-tiny", "enabled": True}], tc.TOGGLE: True,
              tc.DEVICE_KEY: "cpu"}
    tc.configure_key_pool(config, "local")
    try:
        found = client.transcribe_audio(os.environ["GLOSSARION_WHISPER_WAV"], "en")
    finally:
        kp.stop_server()
    print(tc.to_srt(tc.split_cues(tc.merge_parts([(0, None, found)]))))
    assert found and found[0].text
