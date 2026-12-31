"""Glossary refinement: the gender/consistency rule, {relations_linking_instruction} and the relations column.

Owner 2026-12-17: "The relations tracker should link to nicknames and titles for a specific character ... do it with
the refinement prompt ... a new AI prompt placeholder used when the relations tracker toggle is enabled. No
migration logic ... the user has to click Reset to default" and "The refinement prompt has to fix gender references
in the description column ... as a regular line (not a placeholder) ... inconsistent translations in the description
column; that should be fixed too."
"""

import json
from types import SimpleNamespace

import pytest

import extract_glossary_from_epub as eg
import glossary_refinement as refinement
import relations_tracking

GENDER_LINE = ("- In the description column, fix pronouns that contradict a character's gender column and translate "
               "the same name or term the same way everywhere.")
LINKING_TEXT = ("Entries that the descriptions show are the same character (nicknames, titles, aliases, codenames, "
                "identical clones) get a note in the `{field}` column naming the main entry, written as "
                "`main raw_name: Nickname` (or Title, Alias, Codename, Clone), so they are linked.")
#: The built-in Refinement system prompt before 2026-12-17 (what a user who saved it still has).
OLD_DEFAULT = refinement.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT.replace(
    GENDER_LINE + "\n- {relations_linking_instruction}\n", "")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ("GLOSSARY_ENABLE_RELATIONS_TRACKER", "GLOSSARY_RELATIONS_FIELD", "GLOSSARY_PLACEHOLDER_TEXTS",
                "GLOSSARY_RELATIONS_HISTORY_MODE"):
        monkeypatch.delenv(key, raising=False)


def _tracker_on(monkeypatch, field=None):
    monkeypatch.setenv("GLOSSARY_ENABLE_RELATIONS_TRACKER", "1")
    if field:
        monkeypatch.setenv("GLOSSARY_RELATIONS_FIELD", field)


def _render(prompt):
    return refinement._render_prompt_placeholders(prompt, ["type", "raw_name", "translated_name"], "character",
                                                  entry_types={"character": {"enabled": True}})


# ---- the prompt text --------------------------------------------------------------------------------------------

def test_default_prompt_has_the_gender_line_and_the_linking_placeholder_line():
    prompt = refinement.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT
    assert prompt.count(GENDER_LINE + "\n- {relations_linking_instruction}\n") == 1
    # right after the "Do not invent" rule (fixing a pronoun to match the gender column invents nothing)
    assert "content.\n" + GENDER_LINE in prompt
    assert refinement._RELATIONS_LINKING_INSTRUCTION_TEXT == LINKING_TEXT
    assert (len(OLD_DEFAULT), len(prompt), len(LINKING_TEXT)) == (1379, 1560, 266)


def test_linking_line_is_removed_with_the_tracker_off(monkeypatch):
    rendered = _render(refinement.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT)
    assert "relations_linking_instruction" not in rendered and "same character" not in rendered
    assert GENDER_LINE in rendered  # a regular line: always sent
    assert GENDER_LINE + "\n- If two entries conflict" in rendered


def test_linking_line_names_the_relations_column_with_the_tracker_on(monkeypatch):
    _tracker_on(monkeypatch, "links")
    rendered = _render(refinement.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT)
    assert GENDER_LINE + "\n- " + LINKING_TEXT.replace("{field}", "links") + "\n- If two" in rendered


def test_no_migration_an_old_saved_default_is_sent_as_it_is(monkeypatch):
    _tracker_on(monkeypatch)
    assert not refinement._is_legacy_default_refinement_prompt(OLD_DEFAULT)
    rendered = _render(OLD_DEFAULT)
    assert GENDER_LINE not in rendered and "same character" not in rendered


# ---- the placeholder: conditions, editable text, hover value ----------------------------------------------------

def test_placeholder_is_refinement_only_and_locked_to_the_tracker():
    assert "relations_linking_instruction" in eg.REFINEMENT_ONLY_PLACEHOLDERS
    assert "relations_linking_instruction" in refinement.REFINEMENT_PROMPT_PLACEHOLDERS
    assert eg.placeholder_conditions("relations_linking_instruction", {}) == ["relations"]
    assert eg.placeholder_conditions("relations_linking_instruction",
                                     {"relations_linking_instruction": []}) == ["relations"]
    item = next(i for i in eg.editable_placeholders() if i["name"] == "relations_linking_instruction")
    assert item["default"] == LINKING_TEXT and item["locked"] == ["relations"]
    assert item["note"] == ("Glossary Refinement prompts: active when the Relations Tracker is on (Minimal: and its "
                            "Include Relations Column); its line is removed otherwise. An empty text removes the "
                            "line. Token: {field} (the relations column name).")


def test_stored_text_and_conditions_are_used(monkeypatch):
    _tracker_on(monkeypatch)
    monkeypatch.setenv("GLOSSARY_PLACEHOLDER_TEXTS", json.dumps({"relations_linking_instruction": "Link in {field}."}))
    assert refinement.relations_linking_instruction_text() == "Link in relations."
    unsaved = {"relations_linking_instruction": "",
               eg.PLACEHOLDER_CONDITIONS_KEY: {"relations_linking_instruction": []}}
    assert refinement.relations_linking_instruction_text(unsaved) == ""
    assert _render("- A.\n- {relations_linking_instruction}\n- B.") == "- A.\n- Link in relations.\n- B."
    monkeypatch.setenv("GLOSSARY_PLACEHOLDER_TEXTS", json.dumps({"relations_linking_instruction": ""}))
    assert _render("- A.\n- {relations_linking_instruction}\n- B.") == "- A.\n- B."


def test_hover_value_follows_the_live_settings():
    on = {"GLOSSARY_ENABLE_RELATIONS_TRACKER": True, "GLOSSARY_RELATIONS_FIELD": "links"}
    assert refinement.refinement_placeholder_value("relations_linking_instruction", placeholder_texts={},
                                                   settings=on) == LINKING_TEXT.replace("{field}", "links")
    off = refinement.refinement_placeholder_value("relations_linking_instruction", placeholder_texts={},
                                                  settings={"GLOSSARY_ENABLE_RELATIONS_TRACKER": "0"})
    assert off["active"] is False and "Relations Tracker is off" in off["inactive"]


# ---- the relations column reaches the request and comes back into the tracker ----------------------------------

def _seed_tracker(path):
    tracker = relations_tracking.empty_tracker()
    # chapter 3: on 김민지's row, 김민수 is her younger brother -> she is his Older Sister
    relations_tracking.record_relations(tracker, [
        {"raw_name": "김민지", "translated_name": "Kim Min-ji", "relations": "김민수: Older Sister"},
        {"raw_name": "김민수", "translated_name": "Kim Min-su"}], field="relations",
        chapter_index=2, chapter_num=3, chapter_file="ch003.xhtml")
    # chapter 7: the title "검후" is described
    relations_tracking.record_relations(tracker, [
        {"type": "character", "raw_name": "검후", "translated_name": "Sword Empress",
         "description": "Kim Min-ji's title"}], field="relations",
        chapter_index=6, chapter_num=7, chapter_file="ch007.xhtml")
    with relations_tracking.tracker_guard(path):
        relations_tracking.write_tracker(path, tracker)


def test_refinement_sends_the_tracker_relations_and_records_the_links_it_adds(monkeypatch, tmp_path):
    _tracker_on(monkeypatch)
    for key, value in (("GLOSSARY_REFINEMENT_TYPE_MODE", "all"), ("GLOSSARY_REFINEMENT_CHUNKING_MODE", "all"),
                       ("GLOSSARY_CUSTOM_FIELDS", json.dumps(["description", "relations"])),
                       ("GLOSSARY_REFINEMENT_SKIP_DEDUPE", "1"), ("BATCH_TRANSLATION", "0"),
                       ("GLOSSARY_REFINEMENT_USER_PROMPT", "")):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GLOSSARY_REFINEMENT_SYSTEM_PROMPT", "Refine {fields}.\n- {relations_linking_instruction}")
    glossary_path = tmp_path / "glossary.csv"
    tracker_path = relations_tracking.tracker_path_for_glossary(str(glossary_path))
    _seed_tracker(tracker_path)
    entries = [
        {"type": "character", "raw_name": "김민지", "translated_name": "Kim Min-ji", "gender": "female",
         "description": "A swordswoman"},
        {"type": "character", "raw_name": "김민수", "translated_name": "Kim Min-su", "gender": "male",
         "description": "Her brother"},
        {"type": "character", "raw_name": "검후", "translated_name": "Sword Empress", "gender": "female",
         "description": "Kim Min-ji's title"},
    ]
    requests = []

    def send(messages, *args, **kwargs):
        requests.append(messages)
        rows = [dict(row) for row in entries]
        rows[0]["relations"] = "김민수: Older Sister"  # already known: not recorded again
        rows[2]["relations"] = "김민지: Title"  # the link refinement adds
        return json.dumps(rows), "stop", None

    refined = refinement.refine_glossary_entries(
        [dict(e) for e in entries], client=SimpleNamespace(model="m"), temp=0, mtoks=1000,
        check_stop=lambda: False, chapter_splitter=SimpleNamespace(count_tokens=len), available_tokens=100000,
        chunk_timeout=5, parse_response_fn=json.loads, dedupe_fn=lambda rows: rows,
        custom_entry_types_fn=lambda: {"character": {"enabled": True, "has_gender": True}}, send_fn=send,
        progress_file=str(tmp_path / "progress.json"), output_path=str(glossary_path), log=lambda _m: None,
        options=refinement.RefinementRunOptions(run_when_disabled=True))

    (messages,) = requests
    assert "Refine Columns:\ntype, raw_name, translated_name, gender, description, relations." in (
        messages[0]["content"])
    assert LINKING_TEXT.replace("{field}", "relations") in messages[0]["content"]
    payload = messages[-1]["content"].splitlines()
    assert payload[0] == "character,김민지,Kim Min-ji,female,A swordswoman,김민수: Older Sister"
    assert payload[1] == "character,김민수,Kim Min-su,male,Her brother,"
    assert payload[2] == "character,검후,Sword Empress,female,Kim Min-ji's title,"
    # the column is never saved in the glossary file
    assert all("relations" not in row for row in refined)

    tracker = relations_tracking.load_tracker(tracker_path)
    link = tracker["entries"][relations_tracking.tracker_key("김민지")]["relations"][
        relations_tracking.tracker_key("검후")]
    assert [(o["label"], o["chapter_num"]) for o in link["occurrences"]] == [("Title", 7)]
    sister = tracker["entries"][relations_tracking.tracker_key("김민수")]["relations"][
        relations_tracking.tracker_key("김민지")]
    assert len(sister["occurrences"]) == 1
    # translation from chapter 7 on shows the link on 김민지's row
    assert relations_tracking.relations_at(tracker, "김민지", 7)[0]["target_raw"] == "검후"


def test_tracker_off_leaves_the_tracker_alone(monkeypatch, tmp_path):
    glossary_path = tmp_path / "glossary.csv"
    assert refinement._refinement_relations_field(str(glossary_path)) == ""
    _tracker_on(monkeypatch)
    assert refinement._refinement_relations_field(str(glossary_path)) == "relations"
    assert refinement._refinement_relations_field(None) == ""
