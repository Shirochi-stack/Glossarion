"""Description tracker (Glossary Refinement settings, off by default): the descriptions dedup, merges and refinement
drop are kept in ``<book>_description_tracker.json``; refinement sends them as an extra ``previous_descriptions``
column (data only) and the model's echo of it never reaches the glossary.

Owner 2026-12-20: "Our deduplication always deletes previous description columns associated with a character ...
add an optional toggle in our glossary refinement setting to attach previous descriptions as an extra column ...
Off by default ... a type dropdown like glossary compliance ... Set to characters by default."
"""

import json
import os
from types import SimpleNamespace

import pytest

import description_tracking as dt

ENV = (dt.ENV_ENABLE, dt.ENV_MODE, dt.ENV_CUSTOM_TYPES, dt.ENV_MAX, "GLOSSARY_CUSTOM_ENTRY_TYPES")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in ENV:
        monkeypatch.delenv(key, raising=False)


def _on(monkeypatch, mode=None, custom=None):
    monkeypatch.setenv(dt.ENV_ENABLE, "1")
    if mode:
        monkeypatch.setenv(dt.ENV_MODE, mode)
    if custom is not None:
        monkeypatch.setenv(dt.ENV_CUSTOM_TYPES, custom)


def _char(raw, description, kind="character", translated=None):
    return {"type": kind, "raw_name": raw, "translated_name": translated or f"T-{raw}", "gender": "female",
            "description": description}


# ---- settings and files ----------------------------------------------------------------------------------------

def test_defaults_off_characters():
    assert dt.tracking_enabled() is False
    assert dt.selected_mode() == ("characters", [])
    assert dt.tracking_enabled({"glossary_description_tracker": True}) is True
    assert dt.selected_mode({"glossary_description_tracker_mode": "custom",
                             "glossary_description_tracker_custom_types": ["Terms", "items"]}) == (
        "custom", ["terms", "items"])


def test_path_rule_and_sidecar_name(tmp_path):
    book = tmp_path / "Book"
    assert dt.tracker_path_for_glossary(str(book / "Book_glossary.csv")) == str(book / "Book_description_tracker.json")
    assert dt.tracker_path_for_glossary(str(book / "Book_glossary.json")) == str(book / "Book_description_tracker.json")
    assert dt.tracker_path_for_glossary(str(tmp_path / "glossary.csv")) == str(tmp_path / "description_tracker.json")
    assert dt.tracker_path_for_glossary("") == ""
    assert dt.is_tracker_file("x/Book_description_tracker.json") and dt.is_tracker_file("description_tracker.json")
    assert not dt.is_tracker_file("Book_glossary.json")


def test_type_selected_characters_all_custom(monkeypatch):
    # Characters = the types with "Include gender field" on (the defaults: character, titles, nicknames)
    assert dt.type_selected("character") and dt.type_selected("titles") and dt.type_selected("nicknames")
    assert not dt.type_selected("terms") and not dt.type_selected("locations")
    # a custom type with the gender field on counts as a character
    types = {"character": {"enabled": True, "has_gender": True}, "monster": {"enabled": True, "has_gender": True},
             "terms": {"enabled": True, "has_gender": False}}
    assert dt.type_selected("monster", entry_types=types) and not dt.type_selected("terms", entry_types=types)
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(types))
    assert dt.type_selected("monster")
    monkeypatch.setenv(dt.ENV_MODE, "all")
    assert dt.type_selected("terms")
    monkeypatch.setenv(dt.ENV_MODE, "custom")
    monkeypatch.setenv(dt.ENV_CUSTOM_TYPES, "terms")
    assert dt.type_selected("terms") and not dt.type_selected("character")


def test_corrupt_or_missing_file_is_empty(tmp_path):
    path = tmp_path / "Book_description_tracker.json"
    assert dt.load_tracker(str(path)) == dt.empty_tracker()
    path.write_text("{not json", encoding="utf-8")
    assert dt.load_tracker(str(path)) == dt.empty_tracker()
    path.write_text(json.dumps({"entries": []}), encoding="utf-8")
    assert dt.load_tracker(str(path)) == dt.empty_tracker()


# ---- recording -------------------------------------------------------------------------------------------------

def test_record_previous_dedupes_caps_and_never_keeps_the_current():
    tracker = dt.empty_tracker()
    entry = _char("민지", "Now a knight")
    assert dt.record_previous(tracker, entry, "A girl", source="dedup", chapter=3)
    assert not dt.record_previous(tracker, entry, "  a   GIRL ", source="dedup")    # same text
    assert not dt.record_previous(tracker, entry, "now a knight", source="dedup")  # the current one
    assert not dt.record_previous(tracker, entry, "", source="dedup")
    slot = tracker["entries"]["민지"]
    assert slot["previous"][0]["text"] == "A girl" and slot["previous"][0]["chapter"] == 3
    assert slot["previous"][0]["source"] == "dedup" and slot["raw_name"] == "민지"
    for index in range(dt.MAX_PREVIOUS + 3):
        dt.record_previous(tracker, entry, f"text {index}", source="merge")
    texts = dt.previous_descriptions(tracker, "민지")
    assert len(texts) == dt.MAX_PREVIOUS and texts[-1] == f"text {dt.MAX_PREVIOUS + 2}"
    assert "A girl" not in texts   # the oldest went first
    # a description that came back is no longer "previous"
    back = dict(entry, description=texts[0])
    assert dt.forget_current(tracker, back)
    assert texts[0] not in dt.previous_descriptions(tracker, "민지")
    assert dt.previous_descriptions(tracker, " 민지 ", current=texts[1]) == texts[2:]


def test_record_replaced_off_writes_nothing(tmp_path):
    glossary = tmp_path / "Book_glossary.csv"
    before = [_char("민지", "Old")]
    after = [_char("민지", "New")]
    assert dt.record_replaced(str(glossary), before, after, source="dedup") == 0
    assert not os.path.exists(dt.tracker_path_for_glossary(str(glossary)))


def test_record_replaced_changed_and_dropped_entries(monkeypatch, tmp_path):
    _on(monkeypatch)
    glossary = str(tmp_path / "Book_glossary.csv")
    before = [_char("민지", "Old"), _char("민지님", "Her honorific form"), _char("검", "A sword", kind="terms"),
              _char("수", "Same")]
    after = [_char("민지", "New"), _char("검", "A blade", kind="terms"), _char("수", "Same")]
    log = [{"pass": 1, "action": "dropped", "kept": "민지", "dropped": "민지님"}]
    assert dt.record_replaced(glossary, before, after, source="dedup", dedup_log=log) == 2
    tracker = dt.load_tracker(dt.tracker_path_for_glossary(glossary))
    assert dt.previous_descriptions(tracker, "민지") == ["Old", "Her honorific form"]
    assert dt.previous_descriptions(tracker, "검") == []      # terms is not a character type
    assert dt.previous_descriptions(tracker, "수") == []
    # a kept gender variant (two rows of one name) is not "previous"
    variants = [_char("하나", "As a boy"), _char("하나", "As a girl")]
    assert dt.record_replaced(glossary, variants, variants, source="dedup") == 0


def test_skip_duplicate_entries_records_the_losing_description(monkeypatch, tmp_path):
    import extract_glossary_from_epub as eg
    _on(monkeypatch)
    glossary = str(tmp_path / "Book_glossary.csv")
    entries = [_char("김민지", "Short"), _char("김민지", "A much longer description of the swordswoman")]
    result = eg.skip_duplicate_entries([dict(e) for e in entries], glossary_path=glossary)
    assert len(result) == 1
    kept = result[0]["description"]
    lost = ({"Short", "A much longer description of the swordswoman"} - {kept}).pop()
    tracker = dt.load_tracker(dt.tracker_path_for_glossary(glossary))
    assert dt.previous_descriptions(tracker, "김민지") == [lost]
    # a dry run and a call without a path keep nothing
    other = str(tmp_path / "Other_glossary.csv")
    eg.skip_duplicate_entries([dict(e) for e in entries], dry_run=True, glossary_path=other)
    eg.skip_duplicate_entries([dict(e) for e in entries])
    assert not os.path.exists(dt.tracker_path_for_glossary(other))


def test_merge_csv_entries_records_the_replaced_row(monkeypatch, tmp_path):
    import GlossaryManager as GM
    _on(monkeypatch)
    monkeypatch.setattr(GM, "is_stop_requested", lambda: False)
    glossary = str(tmp_path / "glossary.csv")
    header = "type,raw_name,translated_name,gender,description"
    new = [header, "character,민지,Min-ji,female,A knight now"]
    existing = "\n".join([header, "character,민지,Minji,female,A village girl", "character,수,Su,male,A boy"])
    merged = GM._merge_csv_entries(new, existing, False, "korean", record_path=glossary)
    assert any("A boy" in line for line in merged) and not any("A village girl" in line for line in merged)
    tracker = dt.load_tracker(dt.tracker_path_for_glossary(glossary))
    assert dt.previous_descriptions(tracker, "민지") == ["A village girl"]
    # without a record path nothing is kept
    os.remove(dt.tracker_path_for_glossary(glossary))
    GM._merge_csv_entries(new, existing, False, "korean")
    assert not os.path.exists(dt.tracker_path_for_glossary(glossary))
    # a one-chapter merge notes its chapter (a run over several chapters notes none)
    GM._merge_csv_entries(new, existing, False, "korean", record_path=glossary,
                          chapter=GM._single_chapter_number([{"actual_chapter_num": 7}]))
    tracker = dt.load_tracker(dt.tracker_path_for_glossary(glossary))
    assert tracker["entries"]["민지"]["previous"][0]["chapter"] == 7
    assert GM._single_chapter_number([{"num": 3}, {"num": 4}]) is None
    assert GM._single_chapter_number([{"chapter_index": 4}]) == 5
    assert GM._single_chapter_number([]) is None and GM._single_chapter_number(["text"]) is None


def test_a_replaced_entry_under_another_raw_name_hands_on_its_description(monkeypatch, tmp_path):
    # dedup_log "replaced": the existing row a preferred duplicate replaced, when the kept raw name differs
    _on(monkeypatch)
    glossary = str(tmp_path / "Book_glossary.csv")
    before = [_char("민지", "A village girl"), _char("김민지", "A knight now")]
    after = [_char("김민지", "A knight now")]
    log = [{"pass": 1, "action": "replaced", "kept": "김민지", "dropped": "김민지", "replaced": "민지"}]
    assert dt.record_replaced(glossary, before, after, source="dedup", dedup_log=log, chapter=2) == 1
    tracker = dt.load_tracker(dt.tracker_path_for_glossary(glossary))
    assert dt.previous_descriptions(tracker, "김민지") == ["A village girl"]
    assert tracker["entries"]["김민지"]["previous"][0]["chapter"] == 2


def test_skip_duplicate_entries_reads_the_given_settings_and_chapter(tmp_path):
    # the Flet editor runs Remove Duplicates without the job's os.environ: the settings come from its config
    import extract_glossary_from_epub as eg
    glossary = str(tmp_path / "Book_glossary.csv")
    entries = [_char("김민지", "Short"), _char("김민지", "A much longer description of the swordswoman")]
    eg.skip_duplicate_entries([dict(e) for e in entries], glossary_path=glossary)
    assert not os.path.exists(dt.tracker_path_for_glossary(glossary))   # env off, no settings
    eg.skip_duplicate_entries([dict(e) for e in entries], glossary_path=glossary, chapter=9,
                              description_settings={"glossary_description_tracker": True})
    tracker = dt.load_tracker(dt.tracker_path_for_glossary(glossary))
    assert len(dt.previous_descriptions(tracker, "김민지")) == 1
    assert tracker["entries"]["김민지"]["previous"][0]["chapter"] == 9


# ---- sidecar exclusions ----------------------------------------------------------------------------------------

def test_sidecar_is_never_a_glossary(tmp_path):
    import glossary_paths
    import unified_glossary
    import TransateKRtoEN
    import translation_pipeline

    assert glossary_paths.is_description_tracker_file("Book_description_tracker.json")
    assert glossary_paths.glossary_book_base_from_output("Book_description_tracker.json") == "Book"
    assert dt.TRACKER_SUFFIX in unified_glossary._SKIP_FILE_SUFFIXES
    assert TransateKRtoEN._is_description_tracker_file("x/Book_description_tracker.json")
    assert translation_pipeline._is_description_tracker_file("Book_description_tracker.json")
    assert not TransateKRtoEN._is_description_tracker_file("Book_glossary.csv")


def test_copy_helper_also_copies_the_description_tracker(tmp_path):
    import TransateKRtoEN

    src_dir, out = tmp_path / "Glossary" / "Book", tmp_path / "out"
    src_dir.mkdir(parents=True)
    out.mkdir()
    source = src_dir / "Book_glossary.csv"
    source.write_text("type,raw_name\n", encoding="utf-8")
    (src_dir / "Book_description_tracker.json").write_text('{"entries": {}}', encoding="utf-8")
    TransateKRtoEN._copy_relations_tracker_with_glossary(str(source), str(out / "glossary.csv"))
    assert (out / "description_tracker.json").is_file()


# ---- refinement: the extra column ------------------------------------------------------------------------------

def _refine(monkeypatch, tmp_path, entries, reply_rows, send_log):
    for key, value in (("GLOSSARY_REFINEMENT_TYPE_MODE", "all"), ("GLOSSARY_REFINEMENT_CHUNKING_MODE", "all"),
                       ("GLOSSARY_CUSTOM_FIELDS", json.dumps(["description"])),
                       ("GLOSSARY_REFINEMENT_SKIP_DEDUPE", "1"), ("BATCH_TRANSLATION", "0"),
                       ("GLOSSARY_REFINEMENT_USER_PROMPT", ""), ("GLOSSARY_ENABLE_RELATIONS_TRACKER", "0")):
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GLOSSARY_REFINEMENT_SYSTEM_PROMPT", "Refine {fields}.")
    import glossary_refinement as refinement

    def send(messages, *args, **kwargs):
        send_log.append(messages)
        return json.dumps(reply_rows), "stop", None

    return refinement.refine_glossary_entries(
        [dict(e) for e in entries], client=SimpleNamespace(model="m"), temp=0, mtoks=1000,
        check_stop=lambda: False, chapter_splitter=SimpleNamespace(count_tokens=len), available_tokens=100000,
        chunk_timeout=5, parse_response_fn=json.loads, dedupe_fn=lambda rows: rows,
        custom_entry_types_fn=lambda: {"character": {"enabled": True, "has_gender": True},
                                       "terms": {"enabled": True, "has_gender": False}},
        send_fn=send, progress_file=str(tmp_path / "progress.json"), output_path=str(tmp_path / "glossary.csv"),
        log=lambda _m: None, options=refinement.RefinementRunOptions(run_when_disabled=True))


def test_refinement_sends_previous_descriptions_and_strips_the_echo(monkeypatch, tmp_path):
    _on(monkeypatch)
    glossary = str(tmp_path / "glossary.csv")
    tracker_path = dt.tracker_path_for_glossary(glossary)
    tracker = dt.empty_tracker()
    dt.record_previous(tracker, _char("민지", "A knight"), "A village girl", source="dedup")
    dt.record_previous(tracker, _char("검", "A blade", kind="terms"), "A sword", source="dedup")
    with dt.tracker_guard(tracker_path):
        dt.write_tracker(tracker_path, tracker)
    entries = [_char("민지", "A knight"), _char("검", "A blade", kind="terms")]
    echo = [dict(e, previous_descriptions="echoed") for e in entries]
    echo[0]["description"] = "A knight of the order"
    requests = []
    refined = _refine(monkeypatch, tmp_path, entries, echo, requests)
    (messages,) = requests
    assert "previous_descriptions" in messages[0]["content"]
    payload = messages[-1]["content"]
    assert "A village girl" in payload
    assert "A sword" not in payload   # terms is not a selected type: its cell is empty
    assert all("previous_descriptions" not in row for row in refined)
    # the rewrite is kept: "A knight" is now an earlier description
    assert dt.previous_descriptions(dt.load_tracker(tracker_path), "민지") == ["A village girl", "A knight"]


def test_max_previous_setting_and_newest():
    assert dt.CONFIG_MAX == "glossary_description_tracker_max" and dt.ENV_MAX == "GLOSSARY_DESCRIPTION_TRACKER_MAX"
    assert dt.max_previous() == 3 == dt.DEFAULT_MAX
    assert dt.max_previous({"glossary_description_tracker_max": -1}) == -1
    assert dt.max_previous({"glossary_description_tracker_max": -5}) == -1
    assert dt.max_previous({"GLOSSARY_DESCRIPTION_TRACKER_MAX": "0"}) == 0
    assert dt.max_previous({"glossary_description_tracker_max": "x"}) == 3
    five = ["a", "b", "c", "d", "e"]
    assert dt.newest(five, 3) == ["c", "d", "e"]
    assert dt.newest(five, -1) == five and dt.newest(five, 0) == [] and dt.newest(five, 9) == five


def _seed_five(glossary):
    tracker_path = dt.tracker_path_for_glossary(glossary)
    tracker = dt.empty_tracker()
    for text in ("one", "two", "three", "four", "five"):
        dt.record_previous(tracker, _char("민지", "A knight"), text, source="dedup")
    with dt.tracker_guard(tracker_path):
        dt.write_tracker(tracker_path, tracker)
    return tracker_path


@pytest.mark.parametrize("limit, cell", [
    (None, "three | four | five"),
    ("3", "three | four | five"),
    ("-1", "one | two | three | four | five"),
    ("0", None),
])
def test_refinement_gets_the_newest_max_previous_descriptions(monkeypatch, tmp_path, limit, cell):
    import glossary_refinement as refinement

    _on(monkeypatch)
    if limit is not None:
        monkeypatch.setenv(dt.ENV_MAX, limit)
    glossary = str(tmp_path / "glossary.csv")
    tracker_path = _seed_five(glossary)
    if cell is None:
        # 0 = none: no column at all
        assert refinement._refinement_description_field(glossary) == ""
    else:
        assert refinement._refinement_description_field(glossary) == dt.FIELD
        (row,) = refinement._with_previous_descriptions([_char("민지", "A knight")], glossary)
        assert row[dt.FIELD] == cell
    # the tracker file keeps all five whatever the setting
    assert len(dt.previous_descriptions(dt.load_tracker(tracker_path), "민지")) == 5


def test_refinement_without_the_tracker_sends_no_column(monkeypatch, tmp_path):
    requests = []
    entries = [_char("민지", "A knight")]
    _refine(monkeypatch, tmp_path, entries, entries, requests)
    assert "previous_descriptions" not in requests[0][0]["content"]
    import glossary_refinement as refinement
    assert refinement._refinement_description_field(str(tmp_path / "glossary.csv")) == ""
