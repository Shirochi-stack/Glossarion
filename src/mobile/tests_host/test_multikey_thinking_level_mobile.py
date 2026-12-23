"""Host tests: a mobile run with rotating API keys sends the thinking level set in Settings on every key.

The desktop report (rotating keys, gemini-helium, thinking level xhigh; the log mixed xhigh and high) on mobile's own
path: the app's config store -> the job's ``HeadlessOwner`` -> the run's environment and key pool -> the shared API
client, against the desktop test's mock Gemini server (``tests/test_multikey_thinking_level.py``)."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = MOBILE_DIR.parents[1]
for entry in (str(MOBILE_DIR / "app"), str(MOBILE_DIR.parent), str(REPO_DIR / "tests")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

pytest.importorskip("google.genai")

from test_gemini_thinking_off_routes import service_account  # noqa: E402,F401  (fixture)
from test_multikey_thinking_level import (  # noqa: E402,F401  (the fixture runs here too)
    gemini_server,
    key,
    logged,
    logged_notes,
    sent_levels,
    translate_batch,
)


def _run_config(keys):
    return {"model": keys[0]["model"], "api_key": keys[0]["api_key"], "enable_gemini_thinking": True,
            "thinking_level": "xhigh", "use_multi_api_keys": True, "multi_api_keys": keys,
            "force_key_rotation": True, "rotation_frequency": 1}


def _mobile_run(models, monkeypatch, tmp_path):
    import app_paths
    from headless_owner import HeadlessOwner

    keys = [key(number, model) for number, model in enumerate(models)]
    monkeypatch.setattr(app_paths, "CONFIG_FILE", str(tmp_path / "config.json"))
    owner = HeadlessOwner(_run_config(keys), host=types.SimpleNamespace(log=lambda _message: None))
    env = owner._get_environment_variables(str(tmp_path / "book.epub"), owner.api_key_entry.text())
    assert (env["GEMINI_THINKING_LEVEL"], env["USE_MULTI_API_KEYS"]) == ("xhigh", "1")
    for name in ("GEMINI_THINKING_LEVEL", "ENABLE_GEMINI_THINKING", "THINKING_BUDGET", "USE_MULTI_API_KEYS"):
        monkeypatch.setenv(name, str(env[name]))
    translate_batch(monkeypatch, owner.config["multi_api_keys"], tmp_path)
    return keys


def test_a_mobile_run_sends_the_configured_level_on_every_rotating_key(gemini_server, monkeypatch, tmp_path):
    models = ["gemini-helium", "gemini-4-hydrogen", "gemini-helium"]
    keys = _mobile_run(models, monkeypatch, tmp_path)
    assert sent_levels(gemini_server) == sorted((model, keys[n]["api_key"], "xhigh") for n, model in enumerate(models))
    assert logged(gemini_server) == sorted((model, "xhigh") for model in models)


def test_a_mobile_runs_log_names_the_level_a_request_was_lowered_from(gemini_server, monkeypatch, tmp_path):
    _mobile_run(["gemini-4-argon", "gemini-helium", "gemini-4-argon"], monkeypatch, tmp_path)
    assert logged(gemini_server) == [("gemini-4-argon", "high")] * 2 + [("gemini-helium", "xhigh")]
    assert logged_notes(gemini_server) == [("gemini-4-argon", ", lowered from xhigh")] * 2 + [("gemini-helium", "")]


def test_the_effort_list_offers_and_shows_xhigh_for_gemini_helium():
    """The composer's Effort list read the same table: it showed High for a stored xhigh and offered no Extra high."""
    from glossarion_mobile.services.thinking_effort import effort_control

    stored = {"enable_gemini_thinking": True, "thinking_level": "xhigh", "thinking_budget": -1}
    control = effort_control("gemini-helium", stored.get)
    assert control.value == "xhigh"
    assert [choice.value for choice in control.choices] == ["off", "minimal", "low", "medium", "high", "xhigh"]


def test_a_mobile_run_sends_xhigh_to_a_model_the_table_does_not_have(gemini_server, monkeypatch, tmp_path):
    for name, value in (("GEMINI_THINKING_LEVEL", "xhigh"), ("ENABLE_GEMINI_THINKING", "1")):
        monkeypatch.setenv(name, value)
    models = ["gemini-5-krypton", "gemini-lithium", "gemini-4-carbon"]
    translate_batch(monkeypatch, [key(number, model) for number, model in enumerate(models)], tmp_path)
    assert [(model, level) for model, _key, level in sent_levels(gemini_server)] == [
        ("gemini-4-carbon", "high"), ("gemini-5-krypton", "xhigh"), ("gemini-lithium", "xhigh")]


@pytest.mark.parametrize("model", ["gemini-5-krypton", "authgem/gemini-lithium", "gemini-4-boron-pro"])
def test_the_effort_list_offers_every_level_for_a_model_the_table_does_not_have(model, monkeypatch):
    import gemini_policy
    from glossarion_mobile.services.thinking_effort import effort_control

    monkeypatch.setattr(gemini_policy, "_POLLED_THINKING_LEVELS", {})
    stored = {"enable_gemini_thinking": True, "thinking_level": "xhigh", "thinking_budget": -1}
    control = effort_control(model, stored.get)
    assert control.value == "xhigh"
    assert [choice.value for choice in control.choices] == ["off", "minimal", "low", "medium", "high", "xhigh"]
    # once the catalog poll read its row, the list is the model's own
    monkeypatch.setattr(gemini_policy, "_POLLED_THINKING_LEVELS", {model.rsplit("/", 1)[-1]: ("low", "high")})
    control = effort_control(model, stored.get)
    assert (control.value, [choice.value for choice in control.choices]) == ("high", ["off", "low", "high"])


@pytest.mark.parametrize("model, level", [("gemini-4-neon", "low"), ("gemini-3-flash-preview", "minimal")])
def test_thinking_off_in_the_app_reaches_a_vertex_request(gemini_server, service_account, monkeypatch, tmp_path, model, level):
    """Off in the Effort list, with xhigh still stored: vertex/ requests went out with xhigh."""
    import app_paths
    from glossarion_mobile.services.thinking_effort import effort_control
    from headless_owner import HeadlessOwner
    from test_gemini_thinking_off_routes import send, sent

    config = {"model": "vertex/" + model, "api_key": service_account, "thinking_level": "xhigh", "thinking_budget": -1}
    off = next(c for c in effort_control("vertex/" + model, {**config, "enable_gemini_thinking": True}.get).choices
               if c.value == "off")
    config.update(off.writes)
    assert config["enable_gemini_thinking"] is False
    monkeypatch.setattr(app_paths, "CONFIG_FILE", str(tmp_path / "config.json"))
    owner = HeadlessOwner(config, host=types.SimpleNamespace(log=lambda _message: None))
    env = owner._get_environment_variables(str(tmp_path / "book.epub"), owner.api_key_entry.text())
    for name in ("GEMINI_THINKING_LEVEL", "ENABLE_GEMINI_THINKING", "THINKING_BUDGET"):
        monkeypatch.setenv(name, str(env[name]))
    assert env["GEMINI_THINKING_LEVEL"] == "xhigh"
    send("vertex/" + model, service_account, tmp_path)
    request, lines = sent(gemini_server)
    assert request == (model, level, None)
    assert lines[-1].endswith(f"(thinking level: {level}, raised from off)")
