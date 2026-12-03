"""Custom image endpoints receive every reference image (OpenAI Images API shape).

A real ``http.server`` on 127.0.0.1 records what reaches it. The requests go through the real
``UnifiedClient.send`` (custom prefix route ``localimg/`` and a custom OpenAI base URL) and, for the
official-OpenAI check, ``_send_openai_images_api`` with ``requests.post`` recorded.

* no reference -> ``/images/generations`` (JSON);
* one reference -> ``/images/edits`` with one ``image`` file, whatever the model is named;
* several -> ``/images/edits`` with repeated ``image[]`` files (OpenAI's documented field);
* a server without ``/images/edits`` (404/405) -> ``/images/generations`` and a warning with the count;
* a server that rejects several images -> one image, and a warning with the count;
* the forced aspect ratio / resolution become ``size`` (an explicit ``OPENAI_IMAGE_SIZE`` wins);
* the ``/images/edits`` endpoint type of the prefix table sends the same multipart request;
* official OpenAI keeps its old behavior (first image only, model-name rule, no size from the ratio);
* Interactive Images' reference limit is not the official model's for a custom-route alias;
* the custom OpenAI endpoint's Endpoint Type (OPENAI_CUSTOM_ENDPOINT_TYPE, Other Settings): an images type sends
  the same multipart / JSON images requests, /chat/completions (the default) keeps today's chat request; the
  setting is saved, exported to the run environment, and its dropdown is the prefix routes' one with the
  Halgakos arrow.

Python 3.10 compatible. Run:
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests/test_custom_image_references.py
"""
import base64
import email
import email.policy
import http.server
import json
import os
import sys
import threading
from io import BytesIO
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

from unified_api_client import UnifiedClient  # noqa: E402

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")

ENV_NAMES = (
    "CUSTOM_OPENAI_PREFIX_ROUTES", "OPENAI_IMAGE_SIZE", "IMAGE_OUTPUT_ASPECT_RATIO", "IMAGE_OUTPUT_RESOLUTION",
    "USE_CUSTOM_OPENAI_ENDPOINT", "OPENAI_CUSTOM_BASE_URL", "CUSTOM_IMAGE_EDIT_BASE_URL",
    "OPENAI_IMAGE_EDIT_BASE_URL", "USE_CUSTOM_IMAGE_EDIT_ENDPOINT", "ENABLE_IMAGE_OUTPUT_MODE",
    "USE_INPAINTER_KEYS", "INPAINTER_API_KEYS", "USE_MULTI_API_KEYS", "USE_MULTI_KEYS", "OPENAI_IMAGE_N",
    "OPENAI_IMAGE_QUALITY", "RETRY_TIMEOUT", "CHUNK_TIMEOUT", "ENABLE_HTTP_TUNING", "MAX_RETRIES",
)


def _parse_multipart(content_type, body):
    """``{field: [(filename, bytes or text)]}`` of a multipart/form-data body (stdlib ``email``)."""
    message = email.message_from_bytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body, policy=email.policy.HTTP)
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True)
        value = payload if filename else payload.decode("utf-8")
        fields.setdefault(name, []).append((filename, value))
    return fields


class FakeImageServer:
    """An OpenAI Images API server on 127.0.0.1. ``edits``: 'ok', '404', '405', 'one_image_only' or
    'size_rejected'."""

    def __init__(self, edits="ok"):
        self.edits = edits
        self.requests = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, status, payload):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                content_type = self.headers.get("Content-Type", "")
                record = {"path": self.path, "content_type": content_type,
                          "auth": self.headers.get("Authorization", "")}
                if content_type.startswith("multipart/form-data"):
                    fields = _parse_multipart(content_type, body)
                    record["fields"] = {k: [v for _f, v in vals] for k, vals in fields.items()
                                        if not any(f for f, _v in vals)}
                    record["files"] = {k: [f for f, _v in vals] for k, vals in fields.items()
                                       if any(f for f, _v in vals)}
                else:
                    record["json"] = json.loads(body or b"{}")
                owner.requests.append(record)
                if self.path.endswith("/images/edits"):
                    if owner.edits in ("404", "405"):
                        return self._reply(int(owner.edits), {"error": {"message": "Not Found"}})
                    if owner.edits == "one_image_only" and sum(len(v) for v in record["files"].values()) > 1:
                        return self._reply(400, {"error": {"message": "only one image is supported"}})
                    if owner.edits == "size_rejected":
                        return self._reply(400, {"error": {"message": "Invalid size: sides must be 64-2048"}})
                elif self.path.endswith("/chat/completions"):
                    return self._reply(200, {
                        "id": "chat-1", "object": "chat.completion", "created": 1,
                        "model": (record.get("json") or {}).get("model", ""),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "chat reply"},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}})
                elif not self.path.endswith("/images/generations"):
                    return self._reply(404, {"error": {"message": "Not Found"}})
                self._reply(200, {"created": 1, "data": [{"b64_json": PNG_B64}]})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SEND_INTERVAL_SECONDS", "0")
    monkeypatch.setenv("THREAD_SUBMISSION_DELAY_SECONDS", "0")
    monkeypatch.setenv("USE_MULTI_API_KEYS", "0")
    monkeypatch.setenv("USE_MULTI_KEYS", "0")
    monkeypatch.setenv("MAX_RETRIES", "1")
    for attr in ("_in_memory_inpainter_keys", "_inpainter_key_pool"):
        if hasattr(UnifiedClient, attr):
            monkeypatch.setattr(UnifiedClient, attr, None)
    monkeypatch.chdir(tmp_path)


def _route(monkeypatch, base, endpoint_type="/images/generations", prefix="localimg/"):
    monkeypatch.setenv("CUSTOM_OPENAI_PREFIX_ROUTES", json.dumps(
        [{"prefix": prefix, "routing": base, "endpoint_type": endpoint_type}]))


def _messages(count, prompt="Image 1: Lilith. Draw Lilith at the gate."):
    content = [{"type": "text", "text": prompt}]
    for _ in range(count):
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}})
    return [{"role": "system", "content": "You draw book illustrations."}, {"role": "user", "content": content}]


def _image_client(model, tmp_path, aspect=None, resolution=None):
    """The client Interactive Images builds (``interactive_images_runner._default_client_factory``)."""
    client = UnifiedClient(model=model, api_key="any-key", output_dir=str(tmp_path))
    client._force_image_output_mode = True
    client._suppress_custom_image_edit_endpoint = True
    client._forced_image_output_resolution = resolution
    client._forced_image_output_aspect_ratio = aspect
    return client


def _send(client, messages):
    result = client.send(messages, temperature=0.3, max_tokens=1024, context="interactive_images_image")
    return result[0] if isinstance(result, tuple) else result


def _output(capsys, caplog):
    """What the client printed (its ``print`` goes to the console or, once hooked, to the module logger)."""
    return capsys.readouterr().out + " | " + caplog.text


def _image_files(record):
    return {name: len(files) for name, files in (record.get("files") or {}).items()}


def test_no_reference_uses_generations(monkeypatch, tmp_path):
    with FakeImageServer() as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path)
        _send(client, _messages(0))
    assert [r["path"] for r in server.requests] == ["/v1/images/generations"]
    assert server.requests[0]["json"]["model"] == "qwen-image-2.1"
    assert "Image 1: Lilith" in server.requests[0]["json"]["prompt"]


def test_one_reference_uses_edits_whatever_the_model_name(monkeypatch, tmp_path):
    with FakeImageServer() as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path)
        _send(client, _messages(1))
    assert [r["path"] for r in server.requests] == ["/v1/images/edits"]
    record = server.requests[0]
    assert _image_files(record) == {"image": 1}
    assert record["fields"]["model"] == ["qwen-image-2.1"]
    assert record["fields"]["prompt"][0].startswith("Image 1: Lilith")


def test_several_references_are_all_sent_as_image_array(monkeypatch, tmp_path, capsys, caplog):
    with FakeImageServer() as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/gpt-image-local", tmp_path)
        _send(client, _messages(3))
    assert [r["path"] for r in server.requests] == ["/v1/images/edits"]
    assert _image_files(server.requests[0]) == {"image[]": 3}
    assert "not used" not in _output(capsys, caplog)


@pytest.mark.parametrize("status", ["404", "405"])
def test_server_without_edits_falls_back_to_generations_with_a_warning(monkeypatch, tmp_path, capsys, caplog, status):
    with FakeImageServer(edits=status) as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path)
        _send(client, _messages(2))
        _send(client, _messages(2))
    paths = [r["path"] for r in server.requests]
    # the second request goes straight to /images/generations: the missing endpoint is remembered
    assert paths == ["/v1/images/edits", "/v1/images/generations", "/v1/images/generations"]
    out = _output(capsys, caplog)
    assert "2 reference image(s) were not used" in out


def test_server_rejecting_several_images_gets_one_with_a_warning(monkeypatch, tmp_path, capsys, caplog):
    with FakeImageServer(edits="one_image_only") as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path)
        _send(client, _messages(3))
    assert [r["path"] for r in server.requests] == ["/v1/images/edits", "/v1/images/edits"]
    assert _image_files(server.requests[0]) == {"image[]": 3}
    assert _image_files(server.requests[1]) == {"image": 1}
    assert "2 reference image(s) were not used" in _output(capsys, caplog)


@pytest.mark.parametrize("aspect,resolution,expected", [
    ("3:4", "1K", "880x1184"),
    ("16:9", "1K", "1360x768"),
    ("1:1", "2K", "2048x2048"),
])
def test_size_from_forced_aspect_ratio_and_resolution(monkeypatch, tmp_path, aspect, resolution, expected):
    with FakeImageServer() as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path, aspect=aspect, resolution=resolution)
        _send(client, _messages(0))
        _send(client, _messages(1))
    assert server.requests[0]["json"]["size"] == expected
    assert server.requests[1]["fields"]["size"] == [expected]


def test_explicit_openai_image_size_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_IMAGE_SIZE", "512x512")
    with FakeImageServer() as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path, aspect="16:9", resolution="1K")
        _send(client, _messages(1))
    assert server.requests[0]["fields"]["size"] == ["512x512"]


def test_images_edits_endpoint_type_sends_multipart_not_chat_json(monkeypatch, tmp_path):
    with FakeImageServer() as server:
        _route(monkeypatch, server.base, endpoint_type="/images/edits")
        client = _image_client("localimg/qwen-image-2.1", tmp_path)
        _send(client, _messages(2))
        _send(client, _messages(0))
    assert [r["path"] for r in server.requests] == ["/v1/images/edits", "/v1/images/generations"]
    assert _image_files(server.requests[0]) == {"image[]": 2}
    assert "messages" not in server.requests[1]["json"]


def test_images_edits_endpoint_type_is_listed_and_normalized():
    from run_env import RunEnvMixin

    assert "/images/edits" in UnifiedClient._CUSTOM_PREFIX_ENDPOINT_TYPES
    assert "/images/edits" in RunEnvMixin._CUSTOM_PREFIX_ENDPOINT_TYPES
    for normalize in (UnifiedClient._normalize_custom_prefix_endpoint_type,
                      RunEnvMixin._normalize_custom_prefix_endpoint_type):
        assert normalize("openai_image_edits") == "/images/edits"
        assert normalize("{base_url}/images/edits") == "/images/edits"
        assert normalize("/images/edits") == "/images/edits"


def test_custom_openai_base_url_sends_every_reference(monkeypatch, tmp_path):
    with FakeImageServer() as server:
        monkeypatch.setenv("USE_CUSTOM_OPENAI_ENDPOINT", "1")
        monkeypatch.setenv("OPENAI_CUSTOM_BASE_URL", server.base)
        client = _image_client("gpt-image-1", tmp_path, aspect="3:4", resolution="1K")
        client._send_openai_images_api(_messages(2), server.base, "test")
    assert [r["path"] for r in server.requests] == ["/v1/images/edits"]
    assert _image_files(server.requests[0]) == {"image[]": 2}
    assert server.requests[0]["fields"]["size"] == ["880x1184"]


def test_official_openai_is_unchanged(monkeypatch, tmp_path):
    import requests

    posted = []

    class Response:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"data": [{"b64_json": PNG_B64}]}

    def fake_post(url, **kwargs):
        files = kwargs.get("files")
        posted.append({"url": url, "files": [f[0] for f in files] if isinstance(files, list)
                       else sorted(files or {}), "json": kwargs.get("json"), "data": kwargs.get("data"),
                       "timeout": kwargs.get("timeout")})
        return Response()

    monkeypatch.setattr(requests, "post", fake_post)
    official = "https://api.openai.com/v1"
    client = _image_client("gpt-image-1", tmp_path, aspect="16:9", resolution="1K")
    client._send_openai_images_api(_messages(3), official, "test")
    client._send_openai_images_api(_messages(0), official, "test")
    # a model the old rule does not send to /images/edits still goes to /images/generations with its image dropped
    other = _image_client("qwen-image", tmp_path, aspect="16:9", resolution="1K")
    other._send_openai_images_api(_messages(1), official, "test")
    assert [p["url"] for p in posted] == [official + "/images/edits", official + "/images/generations",
                                          official + "/images/generations"]
    assert posted[0]["files"] == ["image"] and posted[0]["data"]["size"] == "auto"
    assert posted[0]["timeout"] == 300 and posted[1]["timeout"] == 180
    assert posted[1]["json"]["size"] == "auto"
    assert "size" not in posted[2]["json"]


def test_reference_limit_of_a_custom_route_alias_is_not_the_official_models(monkeypatch):
    import interactive_images_core as core

    assert core.reference_limit("gpt-image-1") == 1
    assert core.effective_reference_count("localimg/gpt-image-local", 4) == 1
    _route(monkeypatch, "http://127.0.0.1:9/v1")
    assert core.reference_limit("localimg/gpt-image-local") is None
    assert core.effective_reference_count("localimg/gpt-image-local", 4) == 4
    assert core.reference_limit("gpt-image-1") == 1
    assert core.reference_note("localimg/gpt-image-local") == ("", "")


# --------------------------------------------------------------------------- the custom OpenAI endpoint's Endpoint Type

def _custom_base(monkeypatch, base, endpoint_type=None):
    monkeypatch.setenv("USE_CUSTOM_OPENAI_ENDPOINT", "1")
    monkeypatch.setenv("OPENAI_CUSTOM_BASE_URL", base)
    if endpoint_type is None:
        monkeypatch.delenv("OPENAI_CUSTOM_ENDPOINT_TYPE", raising=False)
    else:
        monkeypatch.setenv("OPENAI_CUSTOM_ENDPOINT_TYPE", endpoint_type)


@pytest.mark.parametrize("endpoint_type", ["/images/edits", "/images/generations", "openai_image_edits"])
@pytest.mark.parametrize("model", ["gpt-image-local", "qwen-image-2.1"])
def test_custom_base_url_endpoint_type_sends_the_images_request(monkeypatch, tmp_path, endpoint_type, model):
    with FakeImageServer() as server:
        _custom_base(monkeypatch, server.base, endpoint_type)
        client = _image_client(model, tmp_path, aspect="16:9", resolution="1K")
        _send(client, _messages(2))
        _send(client, _messages(0))
    assert [r["path"] for r in server.requests] == ["/v1/images/edits", "/v1/images/generations"]
    assert _image_files(server.requests[0]) == {"image[]": 2}
    assert server.requests[0]["fields"]["size"] == ["1360x768"]
    assert server.requests[1]["json"]["size"] == "1360x768"
    assert "messages" not in server.requests[1]["json"]


@pytest.mark.parametrize("endpoint_type", [None, "", "/chat/completions"])
def test_custom_base_url_chat_endpoint_type_keeps_todays_chat_request(monkeypatch, tmp_path, endpoint_type):
    monkeypatch.setenv("ENABLE_STREAMING", "0")
    monkeypatch.setenv("USE_STREAMING", "0")
    with FakeImageServer() as server:
        _custom_base(monkeypatch, server.base, endpoint_type)
        client = UnifiedClient(model="gpt-4o-mini", api_key="any-key", output_dir=str(tmp_path))
        _send(client, [{"role": "user", "content": "Hello"}])
    assert [r["path"] for r in server.requests] == ["/v1/chat/completions"]
    assert server.requests[0]["json"]["messages"][-1]["content"] == "Hello"


def test_custom_base_url_endpoint_type_is_ignored_while_the_custom_endpoint_is_off(monkeypatch):
    monkeypatch.setenv("USE_CUSTOM_OPENAI_ENDPOINT", "0")
    monkeypatch.setenv("OPENAI_CUSTOM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("OPENAI_CUSTOM_ENDPOINT_TYPE", "/images/edits")
    client = UnifiedClient(model="gpt-4o-mini", api_key="any-key")
    assert client._custom_openai_base_endpoint_type() == "/chat/completions"
    monkeypatch.setenv("USE_CUSTOM_OPENAI_ENDPOINT", "1")
    assert client._custom_openai_base_endpoint_type() == "/images/edits"


def test_endpoint_type_setting_is_saved_and_exported(tmp_path, monkeypatch):
    import types

    import app_paths
    import settings_schema
    from headless_owner import HeadlessOwner
    from run_env import RunEnvMixin

    # the setting: config key, owner var, env var, default = today's chat requests
    spec = settings_schema.spec("openai_endpoint_type")
    assert spec.default == "/chat/completions"
    assert spec.var_names == ("openai_endpoint_type_var",)
    assert set(settings_schema.env_names("openai_endpoint_type")) == {"OPENAI_CUSTOM_ENDPOINT_TYPE"}
    # the Other Settings dropdown offers the custom prefix routes' choices
    assert tuple(settings_schema.CHOICES_OVERRIDES["openai_endpoint_type"]) == RunEnvMixin._CUSTOM_PREFIX_ENDPOINT_TYPES
    assert tuple(settings_schema.choice_values("openai_endpoint_type")) == RunEnvMixin._CUSTOM_PREFIX_ENDPOINT_TYPES
    assert RunEnvMixin._CUSTOM_PREFIX_ENDPOINT_TYPES == UnifiedClient._CUSTOM_PREFIX_ENDPOINT_TYPES

    monkeypatch.setattr(app_paths, "CONFIG_FILE", str(tmp_path / "config.json"))
    host = types.SimpleNamespace(log=lambda _m: None)
    saved = dict(os.environ)
    try:
        default_owner = HeadlessOwner({}, host=host)
        assert default_owner.openai_endpoint_type_var == "/chat/completions"
        owner = HeadlessOwner({"openai_endpoint_type": "openai_image_edits"}, host=host)
        env = owner._get_environment_variables(str(tmp_path / "book.epub"), owner.api_key_entry.text())
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert env["OPENAI_CUSTOM_ENDPOINT_TYPE"] == "/images/edits"


@pytest.fixture
def qt_app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app
    # Linux CI segfaults at exit when widgets outlive the QApplication: delete what the test made
    for widget in QApplication.topLevelWidgets():
        widget.close()
        widget.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_endpoint_type_dropdown_is_the_prefix_route_dropdown_with_the_halgakos_arrow(qt_app):
    from types import SimpleNamespace

    from PySide6.QtWidgets import QComboBox

    import other_settings
    from qt_widget_helpers import fill_endpoint_type_combo
    from run_env import RunEnvMixin

    options = RunEnvMixin._CUSTOM_PREFIX_ENDPOINT_TYPES
    normalize = RunEnvMixin._normalize_custom_prefix_endpoint_type
    combo = fill_endpoint_type_combo(QComboBox(), "openai_image_edits", options, normalize)
    assert [combo.itemText(i) for i in range(combo.count())] == list(options)
    assert combo.isEditable() and combo.currentText() == "/images/edits"
    custom = fill_endpoint_type_combo(QComboBox(), "/v2/my-path", options, normalize)
    assert custom.currentText() == "/v2/my-path"
    # Other Settings' dropdown look (the Halgakos icon as the arrow, as on its other dropdowns)
    other_settings._add_combobox_arrow(SimpleNamespace(), combo)
    assert "Halgakos.ico" in combo.styleSheet() and "::down-arrow" in combo.styleSheet()
    # the section builds it from the shared helper and the prefix routes' choices, with that arrow
    source = (SRC / "other_settings.py").read_text(encoding="utf-8")
    block = source[source.index("self.openai_endpoint_type_combo = fill_endpoint_type_combo("):]
    block = block[:block.index("section_v.addWidget(openai_type_row)")]
    assert "self._CUSTOM_PREFIX_ENDPOINT_TYPES" in block
    assert "self._add_combobox_arrow(self.openai_endpoint_type_combo)" in block
    assert "self._disable_combobox_mousewheel(self.openai_endpoint_type_combo)" in block
    for widget in (combo, custom):
        widget.deleteLater()


# --------------------------------------------------------------------------- review follow-ups

@pytest.mark.parametrize("aspect,resolution,expected", [
    ("16:9", "2K", "2048x1152"),
    ("1:1", "4K", "2048x2048"),
    ("9:16", "4K", "1152x2048"),
    ("21:9", "4K", "2048x880"),
])
def test_size_from_large_resolution_tiers_stays_within_2048(monkeypatch, tmp_path, aspect, resolution, expected):
    with FakeImageServer() as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path, aspect=aspect, resolution=resolution)
        _send(client, _messages(3))
    assert [r["path"] for r in server.requests] == ["/v1/images/edits"]
    assert server.requests[0]["fields"]["size"] == [expected]
    width, height = (int(side) for side in expected.split("x"))
    assert 64 <= width <= 2048 and 64 <= height <= 2048


def test_a_size_error_is_not_taken_for_several_images_rejected(monkeypatch, tmp_path, capsys, caplog):
    assert UnifiedClient._is_image_size_error(400, "Invalid size 4096x4096: sides must be 64-2048")
    assert not UnifiedClient._is_image_size_error(400, "only one image is supported")
    assert not UnifiedClient._is_image_size_error(413, "payload size too large")
    assert not UnifiedClient._is_image_size_error(400, "total file size too large")
    monkeypatch.setenv("OPENAI_IMAGE_SIZE", "4096x4096")
    with FakeImageServer(edits="size_rejected") as server:
        _route(monkeypatch, server.base)
        client = _image_client("localimg/qwen-image-2.1", tmp_path)
        try:
            _send(client, _messages(3))
        except Exception:
            pass
    # one request with all three images, no retry with one image and no "not used" warning
    assert [r["path"] for r in server.requests] == ["/v1/images/edits"]
    assert _image_files(server.requests[0]) == {"image[]": 3}
    assert "not used" not in _output(capsys, caplog)


def _record_requests_post(monkeypatch):
    import requests

    posted = []

    class Response:
        status_code = 200
        text = ""

        @staticmethod
        def json():
            return {"data": [{"b64_json": PNG_B64}]}

    def fake_post(url, **kwargs):
        files = kwargs.get("files")
        posted.append({"url": url, "files": [f[0] for f in files] if isinstance(files, list)
                       else sorted(files or {}), "json": kwargs.get("json"), "data": kwargs.get("data"),
                       "timeout": kwargs.get("timeout")})
        return Response()

    monkeypatch.setattr(requests, "post", fake_post)
    return posted


@pytest.mark.parametrize("endpoint_type", ["/images/generations", "/images/edits"])
def test_prefix_route_to_official_openai_keeps_the_official_rules(monkeypatch, tmp_path, endpoint_type):
    import interactive_images_core as core

    posted = _record_requests_post(monkeypatch)
    official = "https://api.openai.com/v1"
    _route(monkeypatch, official, endpoint_type=endpoint_type, prefix="oai/")
    assert not UnifiedClient._model_uses_custom_image_endpoint("oai/gpt-image-1")
    assert core.reference_limit("oai/gpt-image-1") == 1
    _send(_image_client("oai/gpt-image-1", tmp_path, aspect="16:9", resolution="1K"), _messages(3))
    _send(_image_client("oai/dall-e-3", tmp_path, aspect="16:9", resolution="1K"), _messages(2))
    assert [p["url"] for p in posted] == [official + "/images/edits", official + "/images/generations"]
    assert posted[0]["files"] == ["image"] and posted[0]["data"]["size"] == "auto"
    assert posted[0]["timeout"] == 300 and posted[1]["timeout"] == 180
    assert posted[1]["json"]["size"] == "1024x1024"


def test_custom_image_edit_endpoint_keeps_the_official_rules(monkeypatch, tmp_path):
    with FakeImageServer() as server:
        monkeypatch.setenv("CUSTOM_IMAGE_EDIT_BASE_URL", server.base)
        monkeypatch.setenv("USE_CUSTOM_IMAGE_EDIT_ENDPOINT", "1")
        client = _image_client("gpt-image-1", tmp_path, aspect="16:9", resolution="1K")
        client._suppress_custom_image_edit_endpoint = False  # manga image edit, not Interactive Images
        _send(client, _messages(2))
    # the first image only, the single "image" field, no size from the aspect ratio (as before)
    assert [r["path"] for r in server.requests] == ["/v1/images/edits"]
    assert _image_files(server.requests[0]) == {"image": 1}
    assert server.requests[0]["fields"]["size"] == ["auto"]


@pytest.mark.parametrize("base", ["https://my.openai.azure.com", "https://my.cognitiveservices.azure.com"])
def test_azure_custom_base_url_keeps_its_own_path(monkeypatch, tmp_path, base):
    assert UnifiedClient._is_official_openai_images_base(base)
    _custom_base(monkeypatch, base, "/images/edits")
    client = UnifiedClient(model="gpt-4o-mini", api_key="any-key", output_dir=str(tmp_path))
    calls = []

    def endpoint_type_path(*args, **kwargs):
        raise AssertionError("an Azure base URL must not take the Endpoint Type path")

    def compatible(**kwargs):
        calls.append(kwargs["base_url"])
        return "compatible"

    monkeypatch.setattr(client, "_send_by_custom_endpoint_type", endpoint_type_path)
    monkeypatch.setattr(client, "_send_openai_compatible", compatible)
    assert client._send_openai([{"role": "user", "content": "Hello"}], 0.3, 100, None, "test") == "compatible"
    assert calls == [base]
