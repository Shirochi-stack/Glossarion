"""Thinking off on the Gemini routes that send native requests: Vertex AI and AuthGem Vertex send what the Gemini API
route sends for the same model.

Bug (2026-12-22): with thinking turned off, a vertex/ request to Gemini 3 and later still carried the stored thinking
level, and its log line said "(thinking level: high, raised from off)". AuthGem Vertex sent ``minimal`` to Flash models
that do not take it, and budget 0 to Gemini 2.5 Pro, which cannot turn thinking off.

The requests run through the real client and the real google-genai SDK against the mock server of
``test_multikey_thinking_level.py`` on 127.0.0.1, which records every request body."""
import json
import re

import pytest

from test_multikey_thinking_level import FAKE_KEYS, gemini_server, wire_level  # noqa: F401  (fixture)
import unified_api_client as uac

MESSAGES = [{"role": "user", "content": "Chapter 1"}]
#: what thinking off sends: (model, level, budget)
OFF = [
    ("gemini-4-neon", "low", None),
    ("gemini-4-carbon", "low", None),
    ("gemini-helium", "low", None),
    ("gemini-3-pro-preview", "low", None),
    ("gemini-3-flash-preview", "minimal", None),
    ("gemini-3.8-flash", "low", None),              # a Flash model without minimal
    ("gemini-5-krypton-flash", "minimal", None),    # not in the levels table yet
    ("gemini-2.5-flash", None, 0),
    ("gemini-2.5-pro", None, 128),                  # cannot turn thinking off
]


@pytest.fixture
def service_account(gemini_server, monkeypatch, tmp_path):  # noqa: F811
    """A Google Cloud service account whose tokens and Vertex endpoint are the mock server."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    base = f"http://127.0.0.1:{gemini_server.server_address[1]}"
    pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode("ascii")
    path = tmp_path / "service-account.json"
    path.write_text(json.dumps({
        "type": "service_account", "project_id": "demo-project", "private_key_id": "1", "private_key": pem,
        "client_email": "test@demo-project.iam.gserviceaccount.com", "client_id": "1", "token_uri": base + "/token",
    }), encoding="utf-8")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(path))
    monkeypatch.setenv("GOOGLE_VERTEX_BASE_URL", base + "/")
    monkeypatch.setenv("VERTEX_AI_LOCATION", "us-central1")
    monkeypatch.setenv("USE_MULTI_API_KEYS", "0")
    return str(path)


def thinking_off(monkeypatch, level="high", how="toggle"):
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", level)
    if how == "toggle":
        monkeypatch.setenv("ENABLE_GEMINI_THINKING", "0")
    else:                                            # a thinking budget of 0
        monkeypatch.setenv("ENABLE_GEMINI_THINKING", "1")
        monkeypatch.setenv("THINKING_BUDGET", "0")


def sent(server):
    """``(model, level, budget)`` of the last request, and the lines that say it is on its way."""
    request = server.seen[-1]
    thinking = request["thinking"] or {}
    level = wire_level(thinking)
    budget = thinking.get("thinkingBudget", thinking.get("thinking_budget"))
    lines = [line for line in server.log if "API call in progress" in line]
    return (request["model"], None if level == "none" else level, budget), lines


def send(model, credentials, out):
    client = uac.UnifiedClient(credentials, model, str(out))
    if model.startswith("vertex/"):
        return client._send_vertex_model_garden(MESSAGES, temperature=0.3, max_tokens=4000)
    return client.send(MESSAGES, temperature=0.3, max_tokens=4000)


@pytest.mark.parametrize("model, level, budget", OFF)
@pytest.mark.parametrize("route", ["", "vertex/"], ids=["native", "vertex"])
def test_thinking_off_is_the_same_on_vertex_and_the_gemini_api(
        gemini_server, service_account, monkeypatch, tmp_path, route, model, level, budget):  # noqa: F811
    thinking_off(monkeypatch)
    send(route + model, service_account if route else FAKE_KEYS[0], tmp_path)
    request, lines = sent(gemini_server)
    assert request == (model, level, budget)
    label = f"(thinking level: {level}, raised from off)" if level else (
        "(thinking disabled)" if budget == 0 else f"(thinking budget: {budget})")
    assert lines and lines[-1].endswith(label), lines


@pytest.mark.parametrize("model, stored, how, level", [
    # a task that asks for the least thinking (book title, QA scanner) stores minimal while thinking is off
    ("gemini-helium", "minimal", "toggle", "minimal"),
    ("gemini-4-neon", "minimal", "toggle", "low"),
])
@pytest.mark.parametrize("route", ["", "vertex/"], ids=["native", "vertex"])
def test_the_other_ways_to_turn_thinking_off(
        gemini_server, service_account, monkeypatch, tmp_path, route, model, stored, how, level):  # noqa: F811
    thinking_off(monkeypatch, stored, how)
    send(route + model, service_account if route else FAKE_KEYS[0], tmp_path)
    assert sent(gemini_server)[0] == (model, level, None)


#: thinking on at level high with a budget of 0: (model, level, budget)
BUDGET_ZERO = [
    ("gemini-3.1-flash-lite", "high", None),
    ("gemini-3-flash-preview", "high", None),
    ("gemini-4-neon", "high", None),
    ("gemini-5-krypton-flash", "high", None),
    ("gemini-helium", "high", None),
    ("gemini-flash-latest", "high", None),          # no version number: a level
    ("gemini-2.5-flash", None, 0),
    ("gemini-2.5-pro", None, 128),
]


@pytest.mark.parametrize("model, level, budget", BUDGET_ZERO)
@pytest.mark.parametrize("route", ["", "vertex/"], ids=["native", "vertex"])
def test_a_budget_of_0_only_turns_thinking_off_for_the_models_that_use_a_budget(
        gemini_server, service_account, monkeypatch, tmp_path, route, model, level, budget):  # noqa: F811
    """Bug (2026-12-30): thinking on at level high with budget 0 was sent to Gemini 3.1 Flash-Lite as minimal, and the
    log said "(thinking level: minimal, raised from off)"."""
    thinking_off(monkeypatch, how="budget")
    send(route + model, service_account if route else FAKE_KEYS[0], tmp_path)
    request, lines = sent(gemini_server)
    assert request == (model, level, budget)
    assert "raised from off" not in lines[-1]
    if level:
        assert lines[-1].endswith("(thinking level: high)"), lines


@pytest.mark.parametrize("model, stored, level", [
    ("gemini-4-neon", "xhigh", "xhigh"), ("gemini-4-argon", "xhigh", "high"), ("gemini-3-pro-preview", "low", "low")])
def test_thinking_on_still_sends_the_stored_level_on_vertex(
        gemini_server, service_account, monkeypatch, tmp_path, model, stored, level):  # noqa: F811
    monkeypatch.setenv("GEMINI_THINKING_LEVEL", stored)
    send("vertex/" + model, service_account, tmp_path)
    assert sent(gemini_server)[0] == (model, level, None)


@pytest.mark.parametrize("how, model, level, budget",
                         [("toggle", *row) for row in OFF] + [("budget", *row) for row in BUDGET_ZERO])
def test_thinking_off_on_authgem_vertex(
        gemini_server, service_account, monkeypatch, tmp_path, how, model, level, budget):  # noqa: F811
    """authgem-vertex/ (and authgem-key/) build one body; it goes to the mock's streaming endpoint."""
    import authgem_auth
    monkeypatch.setattr(authgem_auth, "detect_gcp_project", lambda *args, **kwargs: "demo-project")
    real, base = authgem_auth._stream_gemini_common, f"http://127.0.0.1:{gemini_server.server_address[1]}"
    monkeypatch.setattr(authgem_auth, "_stream_gemini_common", lambda url, *args, **kwargs: real(
        re.sub(r"^https://[^/]+", base, url), *args, **kwargs))
    thinking_off(monkeypatch, how=how)
    log = []
    answer = authgem_auth.send_chat_completion_vertex("token", MESSAGES, model=model, log_fn=log.append)
    assert answer["content"] == "Translated text."
    assert sent(gemini_server)[0] == (model, level, budget)
    thoughts = (gemini_server.seen[-1]["thinking"] or {}).get("includeThoughts")
    assert bool(thoughts) == (how == "budget" and level is not None)
    if level and how == "toggle":
        assert any(line.endswith(f"(thinking level: {level.upper()}, raised from off)") for line in log), log
