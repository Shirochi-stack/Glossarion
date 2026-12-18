"""Native Gemini (google-genai) calls and Stop, and the image_config fallback of _send_gemini.

* A force / immediate stop (``hard_cancel_all``) cuts a native Gemini call that is blocked waiting for the server,
  streaming or not, within about a second: google-genai's own httpx client was never in any registry the hard
  cancel closes, and the stream it did register is a generator that cannot be closed from another thread while the
  worker is inside it. A graceful stop still lets the call finish.
* "Aspect ratio is not enabled for this model" leaves out only the aspect ratio and keeps image output on.

The server is a local socket that accepts the request and never answers until told to (no real network).
"""
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

genai = pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

import unified_api_client as api  # noqa: E402
import stop_control  # noqa: E402

CUT_WITHIN = 1.5  # seconds


class HangingServer:
    """Accepts HTTP requests and holds them until ``answer()``; records when the client hangs up."""

    def __init__(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(8)
        self.port = self.listener.getsockname()[1]
        self.requests = []
        self.got_request = threading.Event()
        self.client_hung_up = threading.Event()
        self._answer = threading.Event()
        self._reply = b""
        self._closing = False
        self._conns = []
        threading.Thread(target=self._accept, daemon=True).start()

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.port}"

    def answer(self, reply: bytes):
        self._reply = reply
        self._answer.set()

    def _accept(self):
        while not self._closing:
            try:
                conn, _ = self.listener.accept()
            except OSError:
                return
            self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        data = b""
        while b"\r\n\r\n" not in data:
            chunk = conn.recv(65536)
            if not chunk:
                return
            data += chunk
        head, body = data.split(b"\r\n\r\n", 1)
        length = 0
        for line in head.split(b"\r\n"):
            if line.lower().startswith(b"content-length:"):
                length = int(line.split(b":", 1)[1])
        while len(body) < length:
            chunk = conn.recv(65536)
            if not chunk:
                return
            body += chunk
        self.requests.append((head.split(b"\r\n", 1)[0].decode(), json.loads(body or b"{}")))
        self.got_request.set()
        conn.settimeout(0.05)
        while not self._answer.is_set():
            try:
                if conn.recv(1) == b"":
                    self.client_hung_up.set()
                    return
            except socket.timeout:
                continue
            except OSError:
                self.client_hung_up.set()
                return
        try:
            conn.sendall(self._reply)
        except OSError:
            pass

    def close(self):
        self._closing = True
        self._answer.set()
        for conn in self._conns:
            try:
                conn.close()
            except OSError:
                pass
        self.listener.close()


def sse_reply(text):
    event = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}]}
    body = f"data: {json.dumps(event)}\r\n\r\n".encode()
    return (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)


@pytest.fixture
def server():
    srv = HangingServer()
    yield srv
    srv.close()


@pytest.fixture
def clean_stop(monkeypatch):
    """No stop flag before the test and none after it (hard_cancel_all sets the class-wide one)."""
    for name in ("TRANSLATION_CANCELLED", "GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED", "WAIT_FOR_CHUNKS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(api, "_api_watchdog_reset", lambda *a, **kw: None)
    # stop_control's own imports: a stub translation module (graceful: no queued sends; immediate: a stop flag)
    stub = ModuleType("TransateKRtoEN")
    stub.cancel_queued_translation_sends = lambda: 0
    stub.set_stop_flag = lambda value: None
    monkeypatch.setitem(sys.modules, "TransateKRtoEN", stub)
    monkeypatch.setattr(stop_control, "kill_helper_subprocesses", lambda *a, **kw: None)
    api.set_stop_flag(False)
    api.UnifiedClient.set_global_cancellation(False)
    yield
    api.set_stop_flag(False)
    api.UnifiedClient.set_global_cancellation(False)
    for name in ("TRANSLATION_CANCELLED", "GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED", "WAIT_FOR_CHUNKS"):
        os.environ.pop(name, None)


def genai_client(base_url):
    """A Developer API client like new_gemini_api_client's, pointed at the local server and tracked the same way."""
    options = types.HttpOptions(base_url=base_url, api_version="v1beta")
    return api.track_genai_client(genai.Client(api_key="test-key", http_options=options))


def run_in_thread(fn):
    outcome = {}

    def target():
        try:
            outcome["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, outcome


def stream_text(client):
    stream = client.models.generate_content_stream(model="gemini-4-neon", contents="hi")
    return "".join(chunk.text or "" for chunk in stream)


def generate_text(client):
    return client.models.generate_content(model="gemini-4-neon", contents="hi").text


def force_stop():
    cleanup = stop_control.request_stop(graceful=True, wait_for_chunks=True, force=True,
                                        set_stop_requested=lambda: None, log=lambda *a: None)
    cleanup.join(5)


@pytest.mark.parametrize("call", [stream_text, generate_text], ids=["streaming", "non-streaming"])
def test_force_stop_cuts_a_native_call_waiting_for_the_server(server, clean_stop, call):
    client = genai_client(server.base_url)
    thread, outcome = run_in_thread(lambda: call(client))
    assert server.got_request.wait(5)
    time.sleep(0.2)
    assert thread.is_alive()  # really blocked on the server

    started = time.monotonic()
    force_stop()
    thread.join(CUT_WITHIN)
    assert not thread.is_alive(), "the force stop left the native Gemini call blocked"
    assert time.monotonic() - started < CUT_WITHIN
    assert "error" in outcome and "result" not in outcome
    assert server.client_hung_up.wait(1)


def test_hard_cancel_all_cuts_it_and_the_client_still_works_afterwards(server, clean_stop):
    client = genai_client(server.base_url)
    thread, outcome = run_in_thread(lambda: stream_text(client))
    assert server.got_request.wait(5)
    api.hard_cancel_all()
    thread.join(CUT_WITHIN)
    assert not thread.is_alive() and "error" in outcome

    # the next run reuses the cached SDK client: the cut emptied its pool, it did not close it
    api.UnifiedClient.set_global_cancellation(False)
    second = HangingServer()
    try:
        second.answer(sse_reply("again"))
        client2 = client
        client2._api_client._http_options.base_url = second.base_url + "/"
        assert stream_text(client2) == "again"
    finally:
        second.close()


def test_graceful_stop_lets_the_call_finish(server, clean_stop):
    client = genai_client(server.base_url)
    thread, outcome = run_in_thread(lambda: stream_text(client))
    assert server.got_request.wait(5)
    assert stop_control.request_stop(graceful=True, wait_for_chunks=True, set_stop_requested=lambda: None,
                                     log=lambda *a: None) is None
    thread.join(CUT_WITHIN)
    assert thread.is_alive(), "a graceful stop must wait for the call in flight"
    server.answer(sse_reply("finished"))
    thread.join(5)
    assert outcome == {"result": "finished"}
    assert not server.client_hung_up.is_set()


def test_send_gemini_streaming_is_cancelled_not_retried(server, clean_stop, monkeypatch, tmp_path):
    """Through _send_gemini (the Interactive Images / translation path): the cut is a cancellation."""
    monkeypatch.setenv("ENABLE_STREAMING", "1")
    client = api.UnifiedClient("AIzaTestKey", "gemini-4-neon", str(tmp_path))
    monkeypatch.setattr(client, "_get_max_retries", lambda: 3)
    gem = genai_client(server.base_url)

    def send():
        tls = client._get_thread_local_client()
        tls.gemini_client = gem
        return client._send_gemini([{"role": "user", "content": "hi"}], 0.3, 512, "response_1")

    thread, outcome = run_in_thread(send)
    assert server.got_request.wait(10)
    force_stop()
    thread.join(CUT_WITHIN)
    assert not thread.is_alive()
    error = outcome.get("error")
    assert isinstance(error, api.UnifiedClientError) and error.error_type == "cancelled"
    assert len(server.requests) == 1  # not sent again


# ---------------------------------------------------------------- image_config fallback

@pytest.mark.parametrize("message, expected", [
    ("400 INVALID_ARGUMENT. {'error': {'code': 400, 'message': 'Aspect ratio is not enabled for this model'}}",
     ("aspect_ratio",)),
    ("Image size is not supported for this model", ("image_size",)),
    ("imageConfig.imageSize: 4K resolution is not available for this model", ("image_size",)),
    ("image_config is not supported by this model", ("aspect_ratio", "image_size")),
    ("response_modalities IMAGE is not supported for this model", ()),
    ("Aspect ratio must be one of 1:1, 3:2", ()),
])
def test_rejected_image_options(message, expected):
    assert api.UnifiedClient._gemini_rejected_image_options(message.lower()) == expected


@pytest.mark.parametrize("message, expected", [
    ("response_modalities IMAGE is not supported for this model", True),
    ("Image output is not enabled for this model", True),
    ("Aspect ratio is not enabled for this model", False),
    ("Image size is not supported for this model", False),
])
def test_rejects_image_output(message, expected):
    assert api.UnifiedClient._gemini_rejects_image_output(message.lower()) is expected


class FakeAPIError(Exception):
    pass


class FakeModels:
    """generate_content(_stream) that rejects image_config fields the way the API does."""

    def __init__(self, reject):
        self.reject = reject  # field name -> error text
        self.configs = []

    def _check(self, config):
        self.configs.append(config)
        image_config = getattr(config, "image_config", None)
        for field, message in self.reject.items():
            if field == "response_modalities" and config.response_modalities:
                raise FakeAPIError(message)
            if image_config is not None and getattr(image_config, field, None):
                raise FakeAPIError(message)
        part = types.Part(inline_data=types.Blob(mime_type="image/png", data=b"\x89PNG fake"))
        return types.GenerateContentResponse(candidates=[types.Candidate(
            content=types.Content(role="model", parts=[part]), finish_reason="STOP")])

    def generate_content_stream(self, model, contents, config):
        yield self._check(config)

    def generate_content(self, model, contents, config):
        return self._check(config)


def image_send(monkeypatch, tmp_path, reject, streaming=True, max_retries=1):
    """One attempt allowed: dropping a rejected image_config field is a corrected request, not a retry."""
    monkeypatch.setenv("ENABLE_STREAMING", "1" if streaming else "0")
    client = api.UnifiedClient("AIzaTestKey", "gemini-4-neon", str(tmp_path))
    monkeypatch.setattr(client, "_get_max_retries", lambda: max_retries)
    monkeypatch.setattr(client, "_is_stop_requested", lambda: False)
    monkeypatch.setattr(client, "_image_output_mode_enabled", lambda: True)
    monkeypatch.setattr(client, "_get_image_output_aspect_ratio", lambda default="auto": "3:2")
    monkeypatch.setattr(client, "_get_image_output_resolution", lambda default="1K": "1K")
    models = FakeModels(reject)
    client._get_thread_local_client().gemini_client = SimpleNamespace(models=models)
    response = client._send_gemini([{"role": "user", "content": "draw her"}], 0.3, 1024, "Character_art.png")
    return response, models.configs


@pytest.mark.parametrize("streaming", [True, False], ids=["streaming", "non-streaming"])
def test_aspect_ratio_rejection_keeps_image_output_on(monkeypatch, tmp_path, streaming):
    response, configs = image_send(
        monkeypatch, tmp_path, {"aspect_ratio": "400 INVALID_ARGUMENT. Aspect ratio is not enabled for this model"},
        streaming)
    assert len(configs) == 2
    first, retry = configs
    assert first.image_config.aspect_ratio == "3:2"
    assert retry.response_modalities == ["IMAGE", "TEXT"]  # image output still on
    assert retry.image_config.aspect_ratio is None
    assert retry.image_config.image_size == "1K"  # the resolution is kept
    assert response.finish_reason != "error"


def test_size_rejected_after_aspect_ratio_drops_each_on_its_own(monkeypatch, tmp_path):
    response, configs = image_send(monkeypatch, tmp_path, {
        "aspect_ratio": "Aspect ratio is not enabled for this model",
        "image_size": "Image size is not enabled for this model",
    })
    assert len(configs) == 3
    assert configs[1].image_config.aspect_ratio is None and configs[1].image_config.image_size == "1K"
    assert configs[2].image_config is None  # nothing left to send
    assert configs[2].response_modalities == ["IMAGE", "TEXT"]
    assert response.finish_reason != "error"


def test_a_model_without_image_output_still_falls_back_to_text(monkeypatch, tmp_path):
    response, configs = image_send(monkeypatch, tmp_path, {
        "response_modalities": "response_modalities IMAGE is not supported for this model"}, max_retries=2)
    assert len(configs) == 2
    assert configs[0].response_modalities == ["IMAGE", "TEXT"]
    assert not configs[1].response_modalities and configs[1].image_config is None
