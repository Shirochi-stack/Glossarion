# -*- coding: utf-8 -*-
"""Same-character links: several glossary entries that are ONE character (금 박사 = Dr. Geum, 금바리 = Geum Ba-ri,
초상현상 H-1124 = a designation).

The tracker records ``entries[MAIN].relations[ALIAS]["same_character"] = True``; refinement sets it for alias labels;
both diagrams draw and edit it; Interactive Images folds a group into its main name (one profile, one sheet).
"""
import json
import os
import pathlib
import sys

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import relations_tracking as rt  # noqa: E402

MAIN, BARI, H = "금 박사", "금바리", "초상현상 H-1124"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in (rt.ENV_ENABLE, rt.ENV_HISTORY_MODE, rt.ENV_FIELD, rt.ENV_MINIMAL):
        monkeypatch.delenv(key, raising=False)


def _chapter(tracker, number, rows):
    rt.record_relations(tracker, rows, field="relations", chapter_index=number - 1, chapter_num=number,
                        chapter_file=f"c{number}.xhtml")


def _book_tracker():
    tracker = rt.empty_tracker()
    _chapter(tracker, 1, [{"raw_name": BARI, "translated_name": "Geum Ba-ri", "relations": "연구원: Coworker"},
                          {"raw_name": "연구원", "translated_name": "Researcher"}])
    _chapter(tracker, 3, [{"raw_name": MAIN, "translated_name": "Dr. Geum", "relations": "연구원: Boss"},
                          {"raw_name": H, "translated_name": "Paranormal Phenomenon H-1124"}])
    return tracker


def _flag(tracker, main, alias):
    rel = ((tracker["entries"].get(rt.tracker_key(main)) or {}).get("relations") or {}).get(rt.tracker_key(alias))
    return None if rel is None else rel.get("same_character")


# ---- the tracker ------------------------------------------------------------------------------------------------

def test_set_same_character_writes_the_fixed_format_and_groups():
    tracker = _book_tracker()
    assert rt.same_character_groups(tracker) == {}  # an old tracker: no groups
    assert rt.main_of(tracker, BARI) == rt.tracker_key(BARI)
    assert rt.set_same_character(tracker, MAIN, BARI)["changed"]
    assert rt.set_same_character(tracker, MAIN, H, alias_translated="Paranormal Phenomenon H-1124")["changed"]
    assert not rt.set_same_character(tracker, MAIN, BARI)["changed"]  # already linked
    assert _flag(tracker, MAIN, BARI) is True and _flag(tracker, MAIN, H) is True
    # a relation that exists only for the flag: no occurrences
    assert tracker["entries"][rt.tracker_key(MAIN)]["relations"][rt.tracker_key(H)]["occurrences"] == []
    groups = rt.same_character_groups(tracker)
    # aliases by first chapter (금바리 at chapter 1; the designation was never recorded at a chapter)
    assert groups == {rt.tracker_key(MAIN): [rt.tracker_key(BARI), rt.tracker_key(H)]}
    for name in (MAIN, BARI, H):
        assert rt.main_of(tracker, name) == rt.tracker_key(MAIN)
    assert rt.same_character_main(tracker, BARI, MAIN) == rt.tracker_key(MAIN)
    assert rt.same_character_main(tracker, BARI, H) is None
    # it survives normalisation, the write and a reload
    normalized = rt.normalize_tracker(json.loads(json.dumps(tracker, ensure_ascii=False)))
    assert rt.same_character_groups(normalized) == groups


def test_unlink_removes_the_flag_and_a_flag_only_relation():
    tracker = _book_tracker()
    rt.set_same_character(tracker, MAIN, H)
    rt.set_same_character(tracker, MAIN, BARI)
    assert rt.set_same_character(tracker, H, MAIN, on=False)["changed"]  # either order unlinks the pair
    assert rt.tracker_key(H) not in tracker["entries"][rt.tracker_key(MAIN)]["relations"]
    assert rt.same_character_groups(tracker) == {rt.tracker_key(MAIN): [rt.tracker_key(BARI)]}
    assert not rt.set_same_character(tracker, MAIN, H, on=False)["changed"]


def test_unlinking_keeps_recorded_occurrences_and_relinking_the_other_way_flips_the_main():
    tracker = _book_tracker()
    rt.add_relation(tracker, MAIN, BARI, "Nickname", chapter=3)
    rt.set_same_character(tracker, MAIN, BARI)
    rt.set_same_character(tracker, BARI, MAIN)  # 금바리 is the main name now: one flag only
    assert _flag(tracker, BARI, MAIN) is True and _flag(tracker, MAIN, BARI) is None
    assert rt.relation_labels(tracker, MAIN, BARI)[0] == "Nickname"  # the recorded label stays
    rt.set_same_character(tracker, MAIN, BARI, on=False)
    assert rt.same_character_groups(tracker) == {}
    assert rt.relation_labels(tracker, MAIN, BARI)[0] == "Nickname"


def test_deleting_the_last_label_keeps_the_link():
    tracker = _book_tracker()
    rt.add_relation(tracker, MAIN, BARI, "Nickname", chapter=3)
    rt.set_same_character(tracker, MAIN, BARI)
    rt.delete_history_entry(tracker, MAIN, BARI, "Nickname", 3, 3)
    assert _flag(tracker, MAIN, BARI) is True
    rt.add_relation(tracker, MAIN, BARI, "Alias", chapter=3)
    rt.set_relation_label(tracker, MAIN, BARI, "", old_label="Alias")
    assert _flag(tracker, MAIN, BARI) is True
    # deleting the whole relation (it asks first in both apps) unlinks too
    rt.delete_relation(tracker, MAIN, BARI)
    assert rt.same_character_groups(tracker) == {}


def test_linking_lifts_an_ignored_pair_so_a_sync_keeps_it():
    tracker = _book_tracker()
    rt.add_relation(tracker, MAIN, BARI, "Rival", chapter=3)
    rt.delete_relation(tracker, MAIN, BARI)
    rt.set_same_character(tracker, MAIN, BARI)
    rt.sync_tracker_with_glossary(tracker, [{"raw_name": MAIN}, {"raw_name": BARI}, {"raw_name": "연구원"}])
    assert _flag(tracker, MAIN, BARI) is True


def test_groups_main_rules_several_roots_and_a_cycle():
    tracker = rt.empty_tracker()
    _chapter(tracker, 1, [{"raw_name": "A", "relations": "X: Friend"}, {"raw_name": "X"}])
    _chapter(tracker, 2, [{"raw_name": "C", "relations": "X: Friend"}, {"raw_name": "B", "relations": "X: Friend"}])
    # B is an alias of both A and C: two roots with one alias each -> the earliest first chapter (A, chapter 1)
    rt.set_same_character(tracker, "A", "B")
    rt.set_same_character(tracker, "C", "B")
    assert rt.same_character_groups(tracker) == {
        rt.tracker_key("A"): [rt.tracker_key("B"), rt.tracker_key("C")]}
    # a cycle written by hand (the helper never writes one): the most aliases wins
    cycle = {"entries": {k: {"raw_name": k, "relations": {}} for k in ("p", "q", "r")}}
    cycle["entries"]["p"]["relations"]["q"] = {"same_character": True, "occurrences": []}
    cycle["entries"]["q"]["relations"]["r"] = {"same_character": True, "occurrences": []}
    cycle["entries"]["r"]["relations"]["p"] = {"same_character": True, "occurrences": []}
    cycle["entries"]["r"]["relations"]["s"] = {"same_character": True}  # no occurrences key at all
    assert rt.same_character_groups(cycle) == {"r": ["p", "q", "s"]}
    assert rt.main_of(cycle, "q") == "r"
    # a false flag is no link; a bare cycle: every name has one alias, no chapters -> the smallest key
    cycle["entries"]["r"]["relations"]["s"]["same_character"] = False
    assert rt.same_character_groups(cycle) == {"p": ["q", "r"]}


def test_build_graph_marks_and_always_draws_same_character_edges():
    tracker = _book_tracker()
    rt.set_same_character(tracker, MAIN, H)
    entries = [{"raw_name": n, "translated_name": t} for n, t in
               ((MAIN, "Dr. Geum"), (BARI, "Geum Ba-ri"), (H, "Paranormal Phenomenon H-1124"), ("연구원", "Researcher"))]
    for chapter in (None, 1):
        graph = rt.build_graph(tracker, entries, chapter)
        same = [e for e in graph["edges"] if e["same_character"]]
        assert len(same) == 1 and same[0]["main"] == rt.tracker_key(MAIN)
        assert {same[0]["a"], same[0]["b"]} == {rt.tracker_key(MAIN), rt.tracker_key(H)}
        assert all(e["same_character"] is False for e in graph["edges"] if e is not same[0])
        assert rt.edge_label_text(same[0]) == "same character"
        lines = rt.edge_description_lines(same[0], lambda k: {rt.tracker_key(MAIN): "Dr. Geum"}.get(k, k))
        assert lines[0] == f"{rt.tracker_key(H)} is another name of Dr. Geum"
    # the laid-out picture gets the line too
    assert rt.filter_graph(graph)["edges"][0].get("same_character") is not None


# ---- refinement -------------------------------------------------------------------------------------------------

def test_refinement_alias_labels_set_the_flag():
    assert rt.SAME_CHARACTER_LABELS == ("Nickname", "Title", "Alias", "Designation", "Other name", "Same character",
                                       "Codename", "Clone")
    assert all(rt.is_same_character_label(label.upper()) for label in rt.SAME_CHARACTER_LABELS)
    assert not rt.is_same_character_label("Older Sister")
    tracker = _book_tracker()
    rows = [{"raw_name": BARI, "translated_name": "Geum Ba-ri", "relations": f"{MAIN}: Other Name"},
            {"raw_name": H, "translated_name": "Paranormal Phenomenon H-1124", "relations": f"{MAIN}: designation"},
            {"raw_name": "연구원", "translated_name": "Researcher", "relations": f"{BARI}: Older Sister"},
            {"raw_name": MAIN, "translated_name": "Dr. Geum"}]
    stats = rt.record_refinement_links(tracker, rows, field="relations")
    assert stats["same_character"] == 2
    assert rt.same_character_groups(tracker) == {rt.tracker_key(MAIN): [rt.tracker_key(BARI), rt.tracker_key(H)]}
    assert _flag(tracker, BARI, "연구원") is None  # an ordinary relation is not a link
    # a pair the tracker already had is left alone (an unlink by hand is not undone by the next refinement)
    rt.set_same_character(tracker, MAIN, BARI, on=False)
    again = rt.record_refinement_links(tracker, [{"raw_name": BARI, "relations": f"{MAIN}: Nickname"}],
                                       field="relations")
    assert again["same_character"] == 0 and _flag(tracker, MAIN, BARI) is None


def test_refinement_links_a_pair_the_chapters_recorded_under_another_label():
    """Owner 2026-12-31: "Director Geum" stayed a second entry beside "Dr. Geum" ("Alternate Self")."""
    tracker = _book_tracker()
    rt.add_relation(tracker, MAIN, "금 이사관", "Alternate Self", chapter=3)
    row = {"raw_name": "금 이사관", "translated_name": "Director Geum", "relations": f"{MAIN}: Codename"}
    assert rt.record_refinement_links(tracker, [dict(row)], field="relations")["same_character"] == 1
    assert _flag(tracker, MAIN, "금 이사관") is True
    labels = [o["label"] for o in tracker["entries"][rt.tracker_key(MAIN)]["relations"][rt.tracker_key("금 이사관")][
        "occurrences"]]
    assert labels == ["Alternate Self"]                       # what the chapters recorded stays
    # an ordinary label links nothing; an unlink by hand is remembered, whichever way round the row says it
    rt.set_same_character(tracker, MAIN, "금 이사관", on=False)
    assert rt.same_character_groups(tracker) == {}
    for again in (row, {"raw_name": MAIN, "relations": "금 이사관: Clone"}, dict(row, relations=f"{MAIN}: Rival")):
        rt.record_refinement_links(tracker, [dict(again)], field="relations")
        assert rt.same_character_groups(tracker) == {}
    # linking by hand again works, once
    assert rt.set_same_character(tracker, MAIN, "금 이사관")["changed"]
    assert not rt.set_same_character(tracker, MAIN, "금 이사관")["changed"]


def _shared_tracker(tmp_path, name="[1] 책"):
    """A book folder with a glossary.csv copy, and its own glossary with the tracker in Glossary/<book>/."""
    copy = tmp_path / name / "glossary.csv"
    own = tmp_path / "Glossary" / name / f"{name}_glossary.csv"
    text = "type,raw_name,translated_name,gender,description\n" + "".join(
        f"{e['type']},{e['raw_name']},{e['translated_name']},{e.get('gender', '')},{e.get('description', '')}\n"
        for e in ENTRIES)
    for path in (copy, own):
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    rt.edit_tracker(rt.tracker_path_for_glossary(str(own)), lambda t: t.update(_linked_tracker()))
    return str(copy), str(own)


def test_the_output_copy_uses_the_tracker_of_the_books_own_glossary(tmp_path):
    """Owner 2026-12-31: with No glossary the diagram opened the output folder's copy and was empty."""
    import interactive_images_core as core
    copy, own = _shared_tracker(tmp_path)
    assert rt.tracked_glossary_path(copy) == own and rt.tracked_glossary_path(own) == own
    merged = core.load_glossary_entries(os.path.dirname(copy), copy, config={rt.CONFIG_ENABLE: True})
    assert [e["translated_name"] for e in merged] == ["Dr. Geum", "Researcher Park"]
    # a tracker beside the copy wins; another book's is never taken
    other = tmp_path / "[2] 책" / "glossary.csv"
    other.parent.mkdir()
    other.write_text("type,raw_name\n", encoding="utf-8")
    assert rt.tracked_glossary_path(str(other)) == str(other)
    rt.edit_tracker(rt.tracker_path_for_glossary(copy), lambda t: t.update(_linked_tracker()))
    assert rt.tracked_glossary_path(copy) == copy
    assert rt.tracked_glossary_path("") == ""


def test_pick_list_keeps_the_other_names_under_the_main_one():
    import interactive_images_core as core
    merged = core.merge_same_character_entries(ENTRIES, _linked_tracker())
    assert core.pick_pool_names(merged) == ["Dr. Geum", "Researcher Park"]
    assert core.pick_links(merged) == {
        "Dr. Geum": [("Geum Ba-ri", "character"), ("Paranormal Phenomenon H-1124", "term")]}
    assert core.pick_links(ENTRIES) == {}
    # an earlier pick or card of another name belongs to the main one
    settings = core.settings_from_config({})
    refs = {"picked": ["Geum Ba-ri"], "characters": {"Geum Ba-ri": ["references/a.png"]}}
    assert core.selected_reference_characters(merged, settings, refs) == ["Dr. Geum"]
    assert ("Geum Ba-ri", "(same character as Dr. Geum)") in core.reference_card_rows(merged, settings, refs,
                                                                                    ["Dr. Geum"])


# ---- Interactive Images -----------------------------------------------------------------------------------------

ENTRIES = [
    {"type": "character", "raw_name": BARI, "translated_name": "Geum Ba-ri", "gender": "male",
     "description": "Dr. Geum's name before he joined the Foundation."},
    {"type": "character", "raw_name": MAIN, "translated_name": "Dr. Geum", "gender": "male",
     "description": "A researcher with a white lab coat."},
    {"type": "term", "raw_name": H, "translated_name": "Paranormal Phenomenon H-1124",
     "description": "The Foundation's designation for Dr. Geum."},
    {"type": "character", "raw_name": "연구원", "translated_name": "Researcher Park", "gender": "female"},
]


def _linked_tracker():
    tracker = _book_tracker()
    rt.set_same_character(tracker, MAIN, BARI)
    rt.set_same_character(tracker, MAIN, H)
    return tracker


def test_merge_folds_a_group_into_its_main_entry():
    import interactive_images_core as core
    merged = core.merge_same_character_entries(ENTRIES, _linked_tracker())
    assert [e["translated_name"] for e in merged] == ["Dr. Geum", "Researcher Park"]
    assert ENTRIES[1].get("aliases") is None  # the glossary rows given are not changed
    main = merged[0]
    assert main["aliases"] == ["Geum Ba-ri", BARI, "Paranormal Phenomenon H-1124", H]
    assert [e["raw_name"] for e in main[core.SAME_CHARACTER_ENTRIES]] == [BARI, H]
    assert core.character_names(merged) == ["Dr. Geum", "Researcher Park"]
    name_map = core.glossary_name_map(merged)
    assert name_map["Geum Ba-ri"] == name_map["Paranormal Phenomenon H-1124"] == name_map[MAIN] == "Dr. Geum"
    assert set(core.character_spellings(merged, "Dr. Geum")) >= {"Dr. Geum", "Geum Ba-ri",
                                                                 "Paranormal Phenomenon H-1124"}
    # no tracker, or one without links: the entries as they are
    assert core.merge_same_character_entries(ENTRIES, None) == ENTRIES
    assert core.merge_same_character_entries(ENTRIES, _book_tracker()) == ENTRIES


def test_profile_request_has_every_name_passages_and_entries():
    import interactive_images_core as core
    merged = core.merge_same_character_entries(ENTRIES, _linked_tracker())
    settings = core.settings_from_config({})
    text = core.character_entry_text(merged, "Dr. Geum", settings)
    assert "A researcher with a white lab coat." in text
    assert "Dr. Geum's name before he joined the Foundation." in text
    assert "The Foundation's designation for Dr. Geum." in text
    assert core.character_entry_text(merged, "Researcher Park", settings) == core.character_entry_text(
        ENTRIES, "Researcher Park", settings)
    chapters = ["<p>Geum Ba-ri wore a grey hoodie.</p><p>Nothing here.</p>",
                "<p>Paranormal Phenomenon H-1124 has black hair.</p><p>Dr. Geum smiled.</p>"]
    found = core.find_passages(chapters, {"Dr. Geum": core.character_pattern(merged, "Dr. Geum")}, 5)
    assert found["Dr. Geum"] == ["Geum Ba-ri wore a grey hoodie.", "Paranormal Phenomenon H-1124 has black hair.",
                                 "Dr. Geum smiled."]
    # a scene naming an alias resolves to the main's sheet and profile
    assert core.match_name("Geum Ba-ri", core.glossary_name_map(merged)) == "Dr. Geum"
    lines = core.relevant_glossary_entries_text(merged, ["Dr. Geum"], "", settings).splitlines()
    assert len(lines) == 3


def test_load_glossary_entries_merges_only_with_the_tracker_on(tmp_path, monkeypatch):
    import interactive_images_core as core
    glossary = tmp_path / "glossary.csv"
    glossary.write_text("type,raw_name,translated_name,gender,description\n" + "".join(
        f"{e['type']},{e['raw_name']},{e['translated_name']},{e.get('gender', '')},{e.get('description', '')}\n"
        for e in ENTRIES), encoding="utf-8")
    tracker_path = rt.tracker_path_for_glossary(str(glossary))
    assert os.path.basename(tracker_path) == "relations_tracker.json"
    plain = core.load_glossary_entries(str(tmp_path), str(glossary))
    assert len(plain) == 4
    rt.edit_tracker(tracker_path, lambda t: (t.update(_linked_tracker())))
    # off (the default): exactly as before
    assert core.load_glossary_entries(str(tmp_path), str(glossary)) == plain
    assert core.load_glossary_entries(str(tmp_path), str(glossary),
                                      config={rt.CONFIG_ENABLE: False}) == plain
    merged = core.load_glossary_entries(str(tmp_path), str(glossary), config={rt.CONFIG_ENABLE: True})
    assert [e["translated_name"] for e in merged] == ["Dr. Geum", "Researcher Park"]
    monkeypatch.setenv(rt.ENV_ENABLE, "1")
    assert len(core.load_glossary_entries(str(tmp_path), str(glossary))) == 2
    # the pick list and the reference characters show the main name only
    settings = core.settings_from_config({"interactive_images_reference_mode": "all"})
    assert core.filtered_glossary_characters(merged, settings) == ["Dr. Geum", "Researcher Park"]
