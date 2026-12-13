"""A Gender cell edited in the Glossary Editor sticks on a name the gender tracker follows.

Owner 2026-12-13: "i just went to my glossary editor and changed the gender from Male to
Female, but it got forcibly auto updated back [...] i am guessing it is because of the gender
tracker, in that case our editor has to be updated accordingly to update all entries."

Cause: the editor shows (and Save keeps, and translation uses) the tracker's result for a
tracked raw name, so a typed Male -> Female was replaced by the tracker's Male on Save / reload.
The edit is now the name's tracker decision (``glossary_document.apply_gender_edit``) on every
row of that name. Driven through the shared cell edit the desktop "Edit Gender" dialog and the
mobile editor both use (``apply_entry_edit`` / ``GlossaryDocument.edit_cell``), saved and reloaded.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import glossary_document as gd  # noqa: E402
import gender_tracking  # noqa: E402

HEADER = "Glossary Columns: translated_name, raw_name, gender, description\n"


def _tracker_entry(raw, translated, genders):
    occurrences = [
        {"raw_name": raw, "gender": gender, "chapter_index": i, "chapter_num": i + 1,
         "chapter_file": f"ch{i + 1:03d}.html", "source_path": "", "translated_name": translated}
        for i, gender in enumerate(genders)
    ]
    return {"raw_name": raw, "translated_name": translated, "decision": "auto",
            "genders": {g: {"first_seen_chapter": 1, "first_seen_file": "ch001.html"} for g in set(genders)},
            "occurrences": occurrences, "changes": []}


@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.delenv("GLOSSARY_SKIP_GENDER_TRACKING", raising=False)
    folder = tmp_path / "Book"
    folder.mkdir()
    glossary = folder / "Book_glossary.csv"
    glossary.write_text(
        HEADER
        + "=== CHARACTER ===\n"
        + "* Luna (루나) [Male]: the knight\n"
        + "* Harin (하린) [Female]: the mage\n"
        + "=== TITLES ===\n"
        + "* Luna (루나) [Male]: the knight's title row\n",
        encoding="utf-8",
    )
    tracker = {"source_path": "", "glossary_path": str(glossary), "entries": {
        gender_tracking.tracker_key("루나"): _tracker_entry("루나", "Luna", ["male", "male", "male"]),
        gender_tracking.tracker_key("하린"): _tracker_entry("하린", "Harin", ["female"]),
    }}
    tracker_path = Path(gender_tracking.tracker_path_for_glossary(str(glossary)))
    tracker_path.write_text(json.dumps(tracker, ensure_ascii=False), encoding="utf-8")
    return glossary, tracker_path


def _rows(doc, raw):
    return [(i, e) for i, e in enumerate(doc.current_glossary_data) if e.get("raw_name") == raw]


def _label(doc, entry):
    return doc.gender_status(entry)["label"]


def test_edited_gender_survives_save_and_reload(book):
    glossary, tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    (ref, luna), _title = _rows(doc, "루나")
    assert _label(doc, luna) == "Male"

    stored, _ref = doc.edit_cell(ref, "gender", "Female")
    assert stored == "Female"
    # every row of that name and the editor's display follow the edit at once
    assert [e["gender"] for _i, e in _rows(doc, "루나")] == ["Female", "Female"]
    assert all(_label(doc, e) == "Female" for _i, e in _rows(doc, "루나"))

    doc.save()
    tracker = json.loads(tracker_path.read_text(encoding="utf-8"))
    assert tracker["entries"][gender_tracking.tracker_key("루나")]["decision"] == "female"
    assert "[Female]" in glossary.read_text(encoding="utf-8")
    assert "[Male]" not in glossary.read_text(encoding="utf-8")

    reopened = gd.GlossaryDocument({})
    reopened.load(str(glossary))
    for _i, entry in _rows(reopened, "루나"):
        assert entry["gender"] == "Female"
        assert _label(reopened, entry) == "Female"
    # the translator resolves the tracked name to the edit, whatever later chapters observe
    item = reopened.current_gender_tracker_data["entries"][gender_tracking.tracker_key("루나")]
    assert gender_tracking.effective_gender(item, "Female", 2) == "female"


def test_next_extraction_run_keeps_the_edit(book):
    glossary, tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    (ref, _luna), _title = _rows(doc, "루나")
    doc.edit_cell(ref, "gender", "Female")
    doc.save()

    import extract_glossary_from_epub as pipeline
    pipeline.update_gender_tracker(
        [{"type": "character", "raw_name": "루나", "translated_name": "Luna", "gender": "Male"}],
        str(glossary), chapter_index=7, chapter_num=8, chapter_file="ch008.html")
    pipeline.update_gender_tracker(
        [{"type": "character", "raw_name": "루나", "translated_name": "Luna", "gender": "Female"}],
        str(glossary), chapter_index=8, chapter_num=9, chapter_file="ch009.html")
    # a later Male / Female conflict folds the extractor's variants to the edit too
    resolved, _collapsed = pipeline.resolve_glossary_gender_variants(
        [{"type": "character", "raw_name": "루나", "translated_name": "Luna", "gender": "Male"},
         {"type": "character", "raw_name": "루나", "translated_name": "Luna", "gender": "Female"}],
        output_path=str(glossary))
    assert [e["gender"].lower() for e in resolved] == ["female"]
    tracker = json.loads(tracker_path.read_text(encoding="utf-8"))
    assert tracker["entries"][gender_tracking.tracker_key("루나")]["decision"] == "female"

    reopened = gd.GlossaryDocument({})
    reopened.load(str(glossary))
    assert all(_label(reopened, e) == "Female" for _i, e in _rows(reopened, "루나"))


def test_untracked_or_non_binary_edits_are_left_as_typed(book):
    glossary, tracker_path = book
    before = tracker_path.read_text(encoding="utf-8")
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    (ref, _harin), = _rows(doc, "하린")
    doc.edit_cell(ref, "gender", "Unknown")
    assert doc._pending_gender_decisions == {}
    assert doc.current_glossary_data[int(ref)]["gender"] == "Unknown"

    # a name with no tracker entry: a plain cell edit, nothing recorded
    doc.current_glossary_data.append({"type": "character", "raw_name": "새봄", "translated_name": "Saebom",
                                      "gender": "Male", "description": ""})
    doc.edit_cell(len(doc.current_glossary_data) - 1, "gender", "Female")
    assert doc._pending_gender_decisions == {}
    assert doc.current_glossary_data[-1]["gender"] == "Female"
    assert tracker_path.read_text(encoding="utf-8") == before


def test_undo_restores_the_tracker_decision(book):
    glossary, _tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    (ref, _luna), _title = _rows(doc, "루나")
    doc.edit_cell(ref, "gender", "Female")
    doc.undo()
    assert [e["gender"] for _i, e in _rows(doc, "루나")] == ["Male", "Male"]
    assert all(_label(doc, e) == "Male" for _i, e in _rows(doc, "루나"))

def test_unchanged_gender_confirm_keeps_automatic_tracking(book):
    glossary, tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    (ref, _luna), _title = _rows(doc, "루나")
    doc.edit_cell(ref, "gender", "Male")  # the Edit Gender dialog confirmed with no change
    assert doc._pending_gender_decisions == {}
    doc.save()
    tracker = json.loads(tracker_path.read_text(encoding="utf-8"))
    assert tracker["entries"][gender_tracking.tracker_key("루나")]["decision"] == "auto"
