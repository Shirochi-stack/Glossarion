# -*- coding: utf-8 -*-
"""Surnames entry type off for new users (owner 2026-12-13).

Owner: "for new users remove the surname active entry type, and update the balanced / minimal / glossary
refinement to not mention it. do not change anything for current users, so any ai prompt placeholder still
stays in the code, and previous configurations do not change. You can add AI prompt placeholders if necessary
that get conditionally auto removed depending on a surname entry type being present or not."

* A fresh config (no config.json, or Reset Settings to Defaults; desktop and mobile) starts with the Surnames
  entry type listed but not active (``extract_glossary_from_epub.fresh_custom_entry_types``).
* An existing config is never changed: one without ``custom_entry_types`` keeps running on the built-in types
  (Surnames active), one with them keeps its own.
* The built-in Refinement system prompt says ``- {surname_tracking_instruction}`` where it had the Character &
  Surname rule inline; the placeholder expands to that rule word for word while an enabled Surnames type exists
  and its line is removed otherwise. A saved prompt with the inline rule is sent as it is.

Run (repository root)::

    py -3.12 -m pytest -p no:cacheprovider -W ignore -q tests/test_surnames_off_for_new_users.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
MOBILE_APP = SRC / "mobile" / "app"
for _path in (SRC, MOBILE_APP):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import extract_glossary_from_epub as eg  # noqa: E402
import glossary_refinement as gr  # noqa: E402

#: The Character & Surname line of the built-in Refinement system prompt until 2026-12-13 (1264 characters).
OLD_SURNAME_LINE = (
    "- Strictly follow a Character & Surname Tracking and Resolution process. If a Surnames entry type exists, "
    "check EVERY character against the surname entries. Actively cross-reference raw_name, translated_name, "
    "descriptions, family membership, and relationship clues to resolve each character's surname; a pre-existing "
    "full name is NOT required when the provided glossary's evidence establishes the connection. For EVERY resolved "
    "match, you MUST combine surname and given name into ONE canonical full-name character entry, replacing the "
    "given-name-only entry and merging duplicate character entries for that person. Leaving a resolved character "
    "with only a given name is an error. Preserve shared surname entries; they do NOT replace the required "
    "full-name character entry. Never append a surname twice or include titles, nicknames, or aliases. Use the "
    "source-language full name in raw_name and its target-language equivalent in translated_name, respecting each "
    "language's name order. Keep unresolved names unchanged; never guess a surname. Splitting a character's full "
    "name into separate given-name and surname entries is allowed ONLY when no Surnames type exists. Before "
    "returning the glossary, verify that no resolved character remains in a given-name-only entry."
)
NEW_SURNAME_LINE = "- {surname_tracking_instruction}"
#: sha256 of the built-in Refinement system prompt before (origin/main 21e30ea9) and after this change. A
#: deliberate change of the built-in text must update these (built-in prompt texts are the owner's call).
OLD_DEFAULT_SHA256 = "2f99658109d87c5189a3ff56c34b8a12a884589b003de97768a49abc0b650094"
#: 2026-12-17 (owner): the gender/consistency line and "- {relations_linking_instruction}" were added after the
#: "Do not invent" rule (tests/test_refinement_relations_linking.py); the 12-13 digests are taken without them.
LINES_2026_12_17 = ("- In the description column, fix pronouns that contradict a character's gender column and "
                    "translate the same name or term the same way everywhere.\n- {relations_linking_instruction}\n")
NEW_DEFAULT_SHA256 = "94447eeea380f1592c16e74a34db1e4e6b4203167ba7d5e72c0630715802470a"
CURRENT_DEFAULT_SHA256 = "e7e37b4015ee7a22e434cd85ed316a89b2b41ee1c714ae6a18ec4e6fd707978a"
COLUMNS = ["type", "raw_name", "translated_name", "gender"]
LEGACY_TYPES = {
    "character": {"enabled": True, "has_gender": True},
    "term": {"enabled": True, "has_gender": False},
    "surnames": {"enabled": True, "has_gender": False},
    "titles": {"enabled": True, "has_gender": True},
    "locations": {"enabled": True, "has_gender": False},
    "nicknames": {"enabled": True, "has_gender": True},
}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def old_default_prompt():
    """The built-in Refinement system prompt as it was: the new one with the inline rule back."""
    assert gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT.count(NEW_SURNAME_LINE + "\n") == 1
    return gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT.replace(NEW_SURNAME_LINE, OLD_SURNAME_LINE)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for key, sub in (("GLOSSARION_APP_DIR", "app"), ("GLOSSARION_LIBRARY_DIR", "lib"),
                     ("OUTPUT_DIRECTORY", "out")):
        path = tmp_path / sub
        path.mkdir()
        monkeypatch.setenv(key, str(path))
    for key in ("GLOSSARY_CUSTOM_ENTRY_TYPES", "GLOSSARY_PLACEHOLDER_TEXTS"):
        monkeypatch.delenv(key, raising=False)
    yield


def render(prompt, entry_types=None):
    return gr._render_prompt_placeholders(prompt, COLUMNS, "character", 1, 1, ["character"],
                                          entry_types=entry_types)


# =============================================================================================
# the built-in Refinement prompt
# =============================================================================================

def test_only_the_surname_line_of_the_default_refinement_prompt_changed():
    assert len(OLD_SURNAME_LINE) == 1264 and len(NEW_SURNAME_LINE) == 32
    assert OLD_SURNAME_LINE == "- " + gr._SURNAME_TRACKING_INSTRUCTION_TEXT
    # Pinned: the old built-in prompt (recorded from origin/main 21e30ea9) and the new one.
    assert digest(old_default_prompt().replace(LINES_2026_12_17, "")) == OLD_DEFAULT_SHA256
    assert digest(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT.replace(LINES_2026_12_17, "")) == NEW_DEFAULT_SHA256
    assert digest(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT) == CURRENT_DEFAULT_SHA256
    assert "urname" not in gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT.replace(NEW_SURNAME_LINE, "")


@pytest.mark.parametrize("entry_types", [None, {}, LEGACY_TYPES, {"character": {}, "surname": {"enabled": True}}],
                         ids=["unset-env", "empty", "legacy-defaults", "singular-name"])
def test_with_an_enabled_surnames_type_the_request_is_the_old_one(entry_types):
    assert render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, entry_types) == render(old_default_prompt(),
                                                                                       entry_types)
    assert OLD_SURNAME_LINE + "\n" in render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, entry_types)


def test_the_env_entry_types_decide_when_none_are_given(monkeypatch):
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(LEGACY_TYPES))
    assert OLD_SURNAME_LINE in render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT)
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(eg.fresh_custom_entry_types()))
    assert "{surname_tracking_instruction}" not in render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT)
    assert "Surname" not in render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT)


def test_the_run_entry_types_decide_the_request(monkeypatch):
    # refine_glossary_entries passes its own entry types (custom_entry_types_fn) to _build_messages; they win
    # over the environment's
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(LEGACY_TYPES))
    off = gr._build_messages(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, "", "character", "x", COLUMNS,
                             entry_types=eg.fresh_custom_entry_types())
    assert "urname" not in off[0]["content"]
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(eg.fresh_custom_entry_types()))
    on = gr._build_messages(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, "", "character", "x", COLUMNS,
                            entry_types=LEGACY_TYPES)
    assert OLD_SURNAME_LINE in on[0]["content"]


@pytest.mark.parametrize("entry_types", [
    {name: cfg for name, cfg in LEGACY_TYPES.items() if name != "surnames"},
    dict(LEGACY_TYPES, surnames={"enabled": False, "has_gender": False}),
], ids=["no-surnames-type", "surnames-off"])
def test_without_an_enabled_surnames_type_the_line_is_removed(entry_types):
    rendered = render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, entry_types)
    assert rendered == render(old_default_prompt(), LEGACY_TYPES).replace(OLD_SURNAME_LINE + "\n", "")
    assert "surname" not in rendered.lower() and "\n- \n" not in rendered


def test_double_braces_and_a_custom_prompt():
    prompt = "Rules:\n- {{surname_tracking_instruction}}\n  - {surname_tracking_instruction}\nEnd"
    assert render(prompt, {"character": {}}) == "Rules:\nEnd"
    on = render(prompt, LEGACY_TYPES)
    assert on.count(gr._SURNAME_TRACKING_INSTRUCTION_TEXT) == 2 and "{" not in on


def test_a_saved_prompt_with_the_inline_rule_is_sent_unchanged():
    saved = old_default_prompt()
    assert render(saved, {"character": {}}) == render(saved, LEGACY_TYPES)
    assert OLD_SURNAME_LINE in render(saved, {"character": {}})


def test_the_placeholder_text_can_be_edited(monkeypatch):
    names = [item["name"] for item in eg.editable_placeholders()]
    # 2026-12-17: {relations_linking_instruction} follows it
    assert names[-2:] == ["surname_tracking_instruction", "relations_linking_instruction"]
    item = eg.editable_placeholders()[-2]
    assert item["default"] == gr._SURNAME_TRACKING_INSTRUCTION_TEXT and "Surnames" in item["note"]
    monkeypatch.setenv("GLOSSARY_PLACEHOLDER_TEXTS", json.dumps({"surname_tracking_instruction": "MY RULE"}))
    assert "- MY RULE\n" in render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, LEGACY_TYPES)
    assert "MY RULE" not in render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, {"character": {}})
    monkeypatch.setenv("GLOSSARY_PLACEHOLDER_TEXTS", json.dumps({"surname_tracking_instruction": ""}))
    empty = render(gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT, LEGACY_TYPES)
    assert "surname_tracking" not in empty and "\n- \n" not in empty


def test_placeholder_value_for_the_hover_and_the_mobile_sheet():
    assert "surname_tracking_instruction" in gr.REFINEMENT_PROMPT_PLACEHOLDERS
    assert gr.refinement_placeholder_value("surname_tracking_instruction",
                                           entry_types=LEGACY_TYPES) == gr._SURNAME_TRACKING_INSTRUCTION_TEXT
    off = gr.refinement_placeholder_value("surname_tracking_instruction", entry_types=eg.fresh_custom_entry_types())
    assert off["active"] is False and "Surnames" in off["inactive"]
    edited = gr.refinement_placeholder_value("surname_tracking_instruction", entry_types=LEGACY_TYPES,
                                             placeholder_texts={"surname_tracking_instruction": "draft"})
    assert edited == "draft"


def test_mobile_refinement_links_show_it():
    from glossarion_mobile.services.prompt_placeholders import glossary_refinement_links

    links = glossary_refinement_links({"custom_entry_types": LEGACY_TYPES})
    assert "surname_tracking_instruction" in set(links.names())
    assert links.value("surname_tracking_instruction", "") == gr._SURNAME_TRACKING_INSTRUCTION_TEXT
    fresh = glossary_refinement_links({"custom_entry_types": eg.fresh_custom_entry_types()})
    assert fresh.value("surname_tracking_instruction", "")["active"] is False


# =============================================================================================
# fresh configs vs existing ones
# =============================================================================================

def test_fresh_entry_types_are_the_defaults_with_surnames_off():
    fresh = eg.fresh_custom_entry_types()
    assert list(fresh) == list(eg.DEFAULT_CUSTOM_ENTRY_TYPES)
    assert fresh["surnames"] == {"enabled": False, "has_gender": False}
    assert {k: v for k, v in fresh.items() if k != "surnames"} == {
        k: v for k, v in eg.DEFAULT_CUSTOM_ENTRY_TYPES.items() if k != "surnames"}
    assert eg.DEFAULT_CUSTOM_ENTRY_TYPES == LEGACY_TYPES  # what a config without custom_entry_types runs on
    fresh["character"]["enabled"] = False
    assert eg.fresh_custom_entry_types()["character"]["enabled"] is True  # copies


def _owner(tmp_path, monkeypatch, config):
    import app_paths
    from headless_owner import HeadlessOwner

    monkeypatch.setattr(app_paths, "CONFIG_FILE", str(tmp_path / "config.json"))
    monkeypatch.setattr(app_paths, "__file__", str(tmp_path / "app_paths.py"))
    saved = dict(os.environ)
    try:
        return HeadlessOwner(config, host=types.SimpleNamespace(log=lambda _m: None))
    finally:
        os.environ.clear()
        os.environ.update(saved)


def test_desktop_startup_fresh_config_has_surnames_off(tmp_path, monkeypatch):
    owner = _owner(tmp_path, monkeypatch, {})  # no config.json
    assert owner.custom_entry_types == eg.fresh_custom_entry_types()
    assert owner.config["custom_entry_types"] == eg.fresh_custom_entry_types()  # the startup save_config
    enabled = [name for name, cfg in owner.config["custom_entry_types"].items() if cfg.get("enabled", True)]
    assert "surnames" not in enabled and enabled == ["character", "term", "titles", "locations", "nicknames"]


def test_desktop_startup_existing_config_is_untouched(tmp_path, monkeypatch):
    # an existing config without custom_entry_types: the built-in types, Surnames active, as before
    old = _owner(tmp_path, monkeypatch, {"model": "gpt-x"})
    assert old.custom_entry_types == LEGACY_TYPES
    # an existing config with its own types keeps them exactly
    mine = {"character": {"enabled": True, "has_gender": True}, "surnames": {"enabled": True, "has_gender": False},
            "skills": {"enabled": False, "has_gender": False}}
    kept = _owner(tmp_path, monkeypatch, {"model": "gpt-x", "custom_entry_types": copy.deepcopy(mine)})
    assert kept.custom_entry_types == mine and kept.config["custom_entry_types"] == mine
    # an empty config while config.json exists (unreadable and protected): not fresh
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert _owner(tmp_path, monkeypatch, {}).custom_entry_types == LEGACY_TYPES


def test_desktop_reset_writes_the_fresh_entry_types():
    settings = (SRC / "other_settings.py").read_text(encoding="utf-8-sig")
    start = settings.index("    def _reset_config_to_defaults():")
    reset = settings[start:settings.index("reset_btn = QPushButton", start)]
    mark = reset.index("keys_to_preserve['custom_entry_types'] = fresh_custom_entry_types()")
    assert mark < reset.index("_atomic_json_write(config_path, keys_to_preserve)")


class FakeStore:
    """The mobile config store calls setting_writes makes (has / get / set_many / seed)."""

    def __init__(self, data=None):
        self.data = dict(data or {})
        self.seeded, self.written = {}, {}

    def has(self, key):
        return key in self.data

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set_many(self, values):
        self.data.update(values)
        self.written.update(values)
        return list(values)

    def seed(self, values):
        self.data.update(values)
        self.seeded.update(values)
        return list(values)


def test_mobile_fresh_config_and_reset_get_the_fresh_entry_types():
    from glossarion_mobile.state.setting_writes import apply_fresh_entry_types

    fresh = FakeStore()
    assert apply_fresh_entry_types(fresh) == ["custom_entry_types"]
    assert fresh.seeded == {"custom_entry_types": eg.fresh_custom_entry_types()} and not fresh.written
    reset = FakeStore({"model": "m"})
    assert apply_fresh_entry_types(reset, reset=True) == ["custom_entry_types"]
    assert reset.written == {"custom_entry_types": eg.fresh_custom_entry_types()}
    mine = {"character": {"enabled": True}}
    held = FakeStore({"custom_entry_types": mine})
    assert apply_fresh_entry_types(held) == [] and held.data["custom_entry_types"] == mine
    assert apply_fresh_entry_types(None) == []


def test_mobile_calls_it_only_for_a_fresh_config_and_the_reset():
    integration = (MOBILE_APP / "glossarion_mobile" / "ui" / "settings" / "integration.py").read_text(
        encoding="utf-8")
    assert "if fresh:  # the Surnames entry type starts off" in integration
    assert "apply_fresh_entry_types(self.store)" in integration
    danger = (MOBILE_APP / "glossarion_mobile" / "ui" / "screens" / "danger_zone.py").read_text(encoding="utf-8")
    assert "apply_fresh_entry_types(store, reset=True)" in danger
# Owner 2026-12-13, after the first change: "i literally clicked reset to default on all my prompt. it still uses
# the old surname prompts. i even removed surname as an active entry type" -- the "Surname of ..." character rows
# came from {name_split_example} / {description_name_split_example}, so they now follow a Surnames type as well.
NAME_SPLIT_TYPES = {"character": {"enabled": True, "has_gender": True}, "term": {"enabled": True, "has_gender": False}}


@pytest.mark.parametrize("surnames", [True, False, None], ids=["on", "off", "absent"])
@pytest.mark.parametrize("description", [True, False], ids=["description", "no_description"])
def test_name_split_examples_follow_the_surnames_type(monkeypatch, surnames, description):
    types_ = dict(NAME_SPLIT_TYPES)
    if surnames is not None:
        types_["surnames"] = {"enabled": surnames, "has_gender": False}
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(types_))
    for prompt in (eg.DEFAULT_GLOSSARY_PROMPT, eg.DEFAULT_AUTO_GLOSSARY_PROMPT):
        out = eg._apply_description_rule_placeholders(prompt, description_active=description)
        assert "name_split_example}" not in out
        assert "\n- \n" not in out and not out.rstrip().endswith("\n-")
        if surnames:
            split = eg._DESCRIPTION_NAME_SPLIT_EXAMPLE_TEXT if description else eg._NAME_SPLIT_EXAMPLE_TEXT
            if ("{description_name_split_example}" if description else "{name_split_example}") in prompt:
                assert split in out
        else:
            assert "surname" not in out.lower()


def test_name_split_examples_inactive_on_hover_without_surnames(monkeypatch):
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(NAME_SPLIT_TYPES))
    for mode in ("balanced", "minimal"):
        assert not eg._preview_active("name_split_example", mode)
        assert not eg._preview_active("description_name_split_example", mode)
    notes = {e["name"]: e["note"] for e in eg.editable_placeholders()}
    assert "Surnames entry type" in notes["name_split_example"]
    assert "Surnames entry type" in notes["description_name_split_example"]
