"""Rotating API keys send the thinking level set in Settings, and the log names the model of the thread's own key.

User report (v9.15.34, 2026-12-22): with rotating keys and the thinking level on xhigh, the log showed "API call in
progress (model=gemini-helium)" with "(thinking level: xhigh)" on some threads and "(thinking level: high)" on others.
Two causes: gemini-helium was missing from the levels table, so its keys were lowered to high, and the log line printed
the client's shared ``model`` (the key another thread took last) next to the level of the thread's own model.

The calls run the way a batch translation sends them (``send_with_interrupt`` threads on one client, the real key pool,
the real google-genai SDK) against a mock Gemini server on 127.0.0.1 that records every request body."""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gemini_policy  # noqa: E402
import unified_api_client as uac  # noqa: E402

pytest.importorskip("google.genai")

FAKE_KEYS = ["AIzaFAKE-rotation-key-%02d-000000000000000" % n for n in range(1, 5)]
IN_PROGRESS = re.compile(r"\[(?P<thread>[^\]]+)\] API call in progress \(model=(?P<model>[^)]+)\) "
                         r"\(thinking level: (?P<level>\w+)(?P<note>, [^)]*)?\)")


class MockGemini(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/token":                   # a Google Cloud service account (Vertex AI)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            return self.answer(json.dumps({"access_token": "mock-token", "expires_in": 3600, "token_type": "Bearer"}).encode())
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path.endswith("/v1/messages"):
            return self.answer_claude(body)
        model = re.search(r"/models/([^:/?]+):", self.path).group(1)
        with self.server.lock:
            self.server.seen.append({
                "model": model, "key": self.headers.get("x-goog-api-key"),
                "thinking": (body.get("generationConfig") or {}).get("thinkingConfig")})
        answer = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Translated text."}]},
                                  "finishReason": "STOP", "index": 0}],
                  "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "totalTokenCount": 8},
                  "modelVersion": model}
        stream = "streamGenerateContent" in self.path
        data = (b"data: " + json.dumps(answer).encode() + b"\r\n\r\n") if stream else json.dumps(answer).encode()
        self.answer(data, "text/event-stream" if stream else "application/json")

    def answer(self, data, content_type="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def answer_claude(self, body):
        with self.server.lock:
            self.server.seen.append({
                "model": body["model"], "key": self.headers.get("x-api-key"),
                "thinking": (body.get("thinking") or {}).get("type"),
                "effort": (body.get("output_config") or {}).get("effort")})
        data = json.dumps({"type": "message", "role": "assistant", "stop_reason": "end_turn",
                           "content": [{"type": "text", "text": "Translated text."}],
                           "usage": {"input_tokens": 5, "output_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def gemini_server(monkeypatch, tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockGemini)
    server.lock, server.seen, server.log = threading.Lock(), [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    for name in ("USE_GEMINI_OPENAI_ENDPOINT", "USE_CUSTOM_OPENAI_ENDPOINT", "ENABLE_STREAMING", "SEND_INTERVAL_SECONDS",
                 "THREAD_SUBMISSION_DELAY_SECONDS", "GLOSSARION_HTTP_LOG", "RETRY_TIMEOUT"):
        monkeypatch.setenv(name, "0")
    for name in ("TRANSLATION_CANCELLED", "GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED", "THINKING_BUDGET", "MULTI_API_KEYS",
                 "SEND_INTERVAL_MAX_SECONDS", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("USE_MULTI_API_KEYS", "1")
    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    monkeypatch.setenv("ENABLE_GEMINI_THINKING", "1")
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", "xhigh")          # the setting of the report
    # a fresh install: no levels table polled from Google's docs yet
    monkeypatch.setenv("GLOSSARION_MODEL_CATALOG_CACHE", str(tmp_path / "model_catalog_cache.json"))
    monkeypatch.setattr(gemini_policy, "_POLLED_THINKING_LEVELS", {})
    monkeypatch.setattr(uac, "print", lambda *args, **kwargs: server.log.append(" ".join(map(str, args))))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(uac, "_payloads_dir", lambda: str(tmp_path / "Payloads"))
    # the pool and the stop state are shared by every client of the process
    for name in ("_api_key_pool", "_in_memory_multi_keys", "_rate_limit_cache", "_force_rotation", "_rotation_frequency"):
        monkeypatch.setattr(uac.UnifiedClient, name, getattr(uac.UnifiedClient, name, None), raising=False)
    uac.UnifiedClient._api_key_pool = None
    uac.UnifiedClient._global_cancelled = False
    yield server
    server.shutdown()
    server.server_close()


def key(number, model, **extra):
    return {"api_key": FAKE_KEYS[number], "model": model, "enabled": True, "cooldown": 1, **extra}


def translate_batch(monkeypatch, keys, tmp_path):
    """One request per key at the same time: every thread has taken its key before the first one logs and sends."""
    from TransateKRtoEN import send_with_interrupt
    uac.UnifiedClient.set_in_memory_multi_keys(keys, force_rotation=True, rotation_frequency=1)
    client = uac.UnifiedClient(FAKE_KEYS[0], keys[0]["model"], str(tmp_path))
    everyone_has_a_key = threading.Barrier(len(keys))
    monkeypatch.setattr(client, "_apply_api_call_stagger", lambda: everyone_has_a_key.wait(30))
    failures = []

    def one(number):
        try:
            send_with_interrupt([{"role": "system", "content": "Translate to English."},
                                 {"role": "user", "content": f"Chapter {number}"}],
                                client, 0.3, 4000, lambda: False, chunk_timeout=60)
        except Exception as exc:
            failures.append(exc)

    threads = [threading.Thread(target=one, args=(number,)) for number in range(len(keys))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(90)
    assert not failures, failures
    return client


def wire_level(thinking):
    """google-genai writes thinkingLevel or thinking_level, depending on its version; the API reads both."""
    thinking = thinking or {}
    return str(thinking.get("thinkingLevel") or thinking.get("thinking_level")).lower()


def sent_levels(server):
    return sorted((request["model"], request["key"], wire_level(request["thinking"]))
                  for request in server.seen)


def logged_notes(server):
    """What every request's line says after the level it sends ("" when that is the level that is set)."""
    return sorted((match["model"], match["note"] or "") for match in IN_PROGRESS.finditer("\n".join(server.log)))


def logged(server):
    return sorted((match["model"], match["level"]) for match in IN_PROGRESS.finditer("\n".join(server.log)))


def test_every_rotating_gemini_helium_key_sends_the_level_set_in_settings(gemini_server, monkeypatch, tmp_path):
    translate_batch(monkeypatch, [key(n, "gemini-helium") for n in range(3)], tmp_path)
    assert sent_levels(gemini_server) == [("gemini-helium", FAKE_KEYS[n], "xhigh") for n in range(3)]
    assert logged(gemini_server) == [("gemini-helium", "xhigh")] * 3


def test_a_pool_of_different_models_sends_the_level_and_logs_each_threads_own_model(
        gemini_server, monkeypatch, tmp_path):
    """The report's mix: threads of the pool's other keys were logged under the model another thread took last."""
    models = ["gemini-helium", "gemini-4-hydrogen", "gemini-helium", "gemini-4-neon"]
    translate_batch(monkeypatch, [key(n, model) for n, model in enumerate(models)], tmp_path)
    assert sent_levels(gemini_server) == sorted((model, FAKE_KEYS[n], "xhigh") for n, model in enumerate(models))
    assert logged(gemini_server) == sorted((model, "xhigh") for model in models)


def test_a_model_without_xhigh_is_logged_as_itself(gemini_server, monkeypatch, tmp_path):
    """gemini-4-argon stops at high (Google's table); its requests say so under its own name."""
    translate_batch(monkeypatch, [key(0, "gemini-helium"), key(1, "gemini-4-argon")], tmp_path)
    expected = [("gemini-4-argon", "high"), ("gemini-helium", "xhigh")]
    assert [(model, level) for model, _key, level in sent_levels(gemini_server)] == expected
    assert logged(gemini_server) == expected


def test_every_request_line_names_the_level_it_was_lowered_from(gemini_server, monkeypatch, tmp_path):
    """Owner request: the once-per-session warning is long gone when a user looks at the log, so each request says
    it. A model that takes the level says nothing more."""
    monkeypatch.setattr(uac.UnifiedClient, "_gemini_level_alert_xhigh_gemini-4-argon", False, raising=False)
    translate_batch(monkeypatch, [key(0, "gemini-4-argon"), key(1, "gemini-helium"), key(2, "gemini-4-argon")], tmp_path)
    assert logged_notes(gemini_server) == [
        ("gemini-4-argon", ", lowered from xhigh"), ("gemini-4-argon", ", lowered from xhigh"), ("gemini-helium", "")]
    assert sum("(thinking level: high, lowered from xhigh)" in line and "Thinking Status" in line
               for line in gemini_server.log) == 2
    # the warning that explains it stays
    assert any("gemini-4-argon does not support thinking_level=xhigh; using high" in line for line in gemini_server.log)


@pytest.mark.parametrize("model, level, on, sent, note", [
    ("gemini-4-neon", "minimal", "1", "low", ", raised from minimal"),
    ("gemini-4-neon", "xhigh", "1", "xhigh", ""),
    ("gemini-4-neon", "high", "0", "low", ", raised from off"),
    ("gemini-4-neon", "minimal", "0", "low", ", raised from minimal"),
])
def test_the_request_line_says_when_the_level_was_raised(
        gemini_server, monkeypatch, tmp_path, model, level, on, sent, note):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", level)
    monkeypatch.setenv("ENABLE_GEMINI_THINKING", on)
    translate_batch(monkeypatch, [key(0, model)], tmp_path)
    assert [entry[2] for entry in sent_levels(gemini_server)] == [sent]
    assert logged(gemini_server) == [(model, sent)] and logged_notes(gemini_server) == [(model, note)]


def test_a_model_the_levels_table_does_not_have_is_sent_the_level_that_is_set(gemini_server, monkeypatch, tmp_path):
    """The next gemini-helium: a new id is not in the table yet, and its levels are not guessed."""
    models = ["gemini-5-krypton", "gemini-lithium", "gemini-4-carbon"]
    translate_batch(monkeypatch, [key(n, model) for n, model in enumerate(models)], tmp_path)
    expected = [("gemini-4-carbon", "high"), ("gemini-5-krypton", "xhigh"), ("gemini-lithium", "xhigh")]
    assert [(model, level) for model, _key, level in sent_levels(gemini_server)] == expected


def test_another_threads_image_model_does_not_drop_the_thinking_level(gemini_server, monkeypatch, tmp_path):
    """Whether a model takes thinking settings was read from the shared model too: with an image model taken last,
    the other keys' requests went out without any level."""
    uac.UnifiedClient.set_in_memory_multi_keys([key(0, "gemini-helium")])
    client = uac.UnifiedClient(FAKE_KEYS[0], "gemini-helium", str(tmp_path))
    client._ensure_thread_client()
    client.model = "gemini-3.1-flash-image"      # what another thread's key assignment does
    assert client._get_active_request_model() == "gemini-helium"
    assert client._supports_thinking()


def test_a_level_set_on_one_key_wins_for_that_key_only(gemini_server, monkeypatch, tmp_path):
    """The Multi API Key Manager's custom request parameters of a key."""
    translate_batch(monkeypatch, [
        key(0, "gemini-helium", request_parameters={"thinking_config": {"thinking_level": "low"}}),
        key(1, "gemini-helium")], tmp_path)
    assert sent_levels(gemini_server) == [("gemini-helium", FAKE_KEYS[0], "low"), ("gemini-helium", FAKE_KEYS[1], "xhigh")]
    assert logged(gemini_server) == [("gemini-helium", "low"), ("gemini-helium", "xhigh")]
    assert logged_notes(gemini_server) == [("gemini-helium", "")] * 2     # the key's own level was not lowered


@pytest.mark.parametrize("prefix, force_native", [("", "0"), ("eh/", "1")], ids=["anthropic", "forced-native"])
def test_rotating_claude_keys_send_the_effort_of_the_threads_own_model(
        gemini_server, monkeypatch, tmp_path, prefix, force_native):
    """Claude requests chose adaptive or budget thinking, and the key, from the shared client: the ones of the
    key another thread took last."""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{gemini_server.server_address[1]}")
    monkeypatch.setenv("FORCE_NATIVE_ANTHROPIC", force_native)
    monkeypatch.setenv("ENABLE_ANTHROPIC_THINKING", "1")
    monkeypatch.setenv("ANTHROPIC_FORCE_ADAPTIVE", "0")
    monkeypatch.setenv("ANTHROPIC_EFFORT", "xhigh")
    monkeypatch.setenv("ANTHROPIC_THINKING_BUDGET", "2000")
    models = ["claude-opus-4-7", "claude-sonnet-4-5", "claude-opus-4-7", "claude-haiku-4-5"]
    translate_batch(monkeypatch, [key(n, prefix + model) for n, model in enumerate(models)], tmp_path)
    expected = [(FAKE_KEYS[n], model) + (("adaptive", "xhigh") if "opus" in model else ("enabled", None))
                for n, model in enumerate(models)]
    assert sorted((r["key"], r["model"], r["thinking"], r["effort"]) for r in gemini_server.seen) == expected


# ---- the other routes that log a level or effort per request


@pytest.mark.parametrize("configured, sent, note", [
    ("xhigh", "high", ", lowered from xhigh"), ("max", "xhigh", ", lowered from max"),
    ("minimal", "LOW", ", raised from minimal"), ("off", "low", ", raised from off"),
    ("xhigh", "XHIGH", ""), ("off", "none", ""), ("heavy", "max", ""), ("", "high", ""),
    ("deep", "high", ", instead of deep"),
])
def test_effort_change_note(configured, sent, note):
    from reasoning_compatibility import effort_change_note
    assert effort_change_note(configured, sent) == note


@pytest.mark.parametrize("model, env, label", [
    ("vertex/gemini-4-argon", {}, " (thinking level: high, lowered from xhigh)"),
    ("vertex/gemini-4-neon", {}, " (thinking level: xhigh)"),
    ("authgrok/grok-4.5", {"GPT_EFFORT": "xhigh"}, " (reasoning_effort: high, lowered from xhigh)"),
    ("authgrok/grok-4.5", {"GPT_EFFORT": "high"}, " (reasoning_effort: high)"),
    ("authgrok/grok-4.5", {"ENABLE_GPT_THINKING": "0"}, " (reasoning_effort: low, raised from off)"),
    ("authgpt/gpt-6-luna", {"GPT_EFFORT": "none"}, " (reasoning_effort: low, raised from none)"),
    ("authgpt/gpt-6-luna", {"GPT_EFFORT": "xhigh"}, " (reasoning_effort: xhigh)"),
    ("gpt-6-luna", {"GPT_EFFORT": "none"}, " (effort: low, raised from none)"),
    ("gpt-6-luna", {"ENABLE_GPT_THINKING": "0"}, " (effort: low, raised from off)"),
    ("gpt-5.2", {"GPT_EFFORT": "none"}, " (effort: none)"),
    ("gpt-5.2", {"ENABLE_GPT_THINKING": "0"}, ""),
    ("or/openai/gpt-6-luna", {"GPT_EFFORT": "none"}, " (effort: low, raised from none)"),
    ("or/google/gemini-4-neon", {"GPT_EFFORT": "xhigh"}, " (effort: xhigh)"),
    ("claude-opus-4-7", {"ANTHROPIC_EFFORT": "xhigh"}, " (extended thinking: adaptive, effort=xhigh)"),
])
def test_the_other_routes_request_label(gemini_server, monkeypatch, tmp_path, model, env, label):
    monkeypatch.setenv("USE_MULTI_API_KEYS", "0")
    for name, value in {"ENABLE_GPT_THINKING": "1", "ENABLE_ANTHROPIC_THINKING": "1", "ANTHROPIC_FORCE_ADAPTIVE": "0",
                        "OPENROUTER_USE_REASONING_TOKENS": "0", **env}.items():
        monkeypatch.setenv(name, value)
    client = object.__new__(uac.UnifiedClient)
    monkeypatch.setattr(client, "_get_active_request_model", lambda: model, raising=False)
    monkeypatch.setattr(client, "_log_once", lambda message: None, raising=False)
    assert client._get_thinking_status_label() == label


@pytest.mark.parametrize("model, line_end", [
    ("gemini-4-argon", "(thinking level: HIGH, lowered from xhigh)"), ("gemini-4-neon", "(thinking level: XHIGH)")])
def test_an_authgem_vertex_request_line_names_the_level_it_was_lowered_from(gemini_server, monkeypatch, model, line_end):
    import authgem_auth
    body = authgem_auth._build_gemini_request_body([{"role": "user", "content": "Hi"}], model=model)
    monkeypatch.setattr(authgem_auth, "_is_externally_stopped", lambda: True)     # stops before anything is sent
    log = []
    with pytest.raises(RuntimeError, match="cancelled"):
        authgem_auth._stream_gemini_common("http://127.0.0.1:1", body, {}, 5, log.append)
    assert [line for line in log if "API call in progress" in line][0].endswith(line_end)
