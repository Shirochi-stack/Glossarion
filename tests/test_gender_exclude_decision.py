"""The "Exclude Gender Column" decision of Resolve Tracked Gender.

Owner: "update this to include 'Exclude Gender Column' to the options". A name that is not one
character with one gender (a title such as "Senior Researcher" used for several people) gets an
empty gender column, and the gender tracker never assigns it a gender again: not in the editor,
not on Save, not when the extractor runs again, not when the glossary is compressed for a
chapter's prompt. The tracker keeps the occurrences, so the decision can be changed back.
Stored in the tracker as ``"decision": "exclude"``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gender_tracking as gt  # noqa: E402
import glossary_document as gd  # noqa: E402
from glossary_compressor import compress_glossary  # noqa: E402

RAW = "선임연구원"
TRANSLATED = "Senior Researcher"
HEADER = "Glossary Columns: translated_name, raw_name, gender, description\n"


def _entry(genders, decision="auto", raw=RAW, translated=TRANSLATED):
    occurrences = [
        {"raw_name": raw, "gender": gender, "chapter_index": i, "chapter_num": i + 1,
         "chapter_file": f"ch{i + 1:03d}.html", "source_path": "", "translated_name": translated}
        for i, gender in enumerate(genders)
    ]
    return {"raw_name": raw, "translated_name": translated, "decision": decision,
            "genders": {g: {"first_seen_chapter": 1, "first_seen_file": "ch001.html"} for g in set(genders)},
            "occurrences": occurrences, "changes": []}


def _tracker(genders, decision="auto"):
    return {"version": 2, "entries": {gt.tracker_key(RAW): _entry(genders, decision)}}


def _write_tracker(glossary_path, tracker):
    path = Path(gt.tracker_path_for_glossary(str(glossary_path)))
    path.write_text(json.dumps(tracker, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# gender_tracking: the decision itself
# ---------------------------------------------------------------------------

def test_exclude_is_a_valid_decision_and_means_no_gender():
    entry = _entry(["male", "female", "male"], decision="exclude")
    assert "exclude" in gt.VALID_DECISIONS and gt.EXCLUDE_DECISION == "exclude"
    assert gt.normalized_decision(entry) == "exclude"
    assert gt.normalized_decision(dict(entry, decision="Exclude")) == "exclude"
    assert gt.gender_excluded(entry) and not gt.gender_excluded(_entry(["male"]))
    assert gt.resolved_storage_gender(entry, "Male") == ""
    # no fallback to the stored gender, whichever chapter or storage mode asks
    for chapter_ref in (None, 1, 2, {"chapter_num": 3}, {"use_storage_gender": True}):
        assert gt.effective_gender(entry, "Male", chapter_ref, 0, "none") == ""
    assert gt.effective_gender(entry, "Male", 2, 0, "male") == ""
    # the history is kept: Auto would still pick the majority
    assert gt.automatic_storage_gender(entry) == "male"
    assert gt.gender_counts(entry) == {"male": 2, "female": 1}


def test_editor_status_of_an_excluded_name():
    status = gt.editor_gender_status(_entry(["male", "female", "male"], decision="exclude"), "Male", 0, "none")
    assert status["label"] == ""
    assert status["excluded"] and status["conflict"] and not status["unresolved"]
    assert status["storage_gender"] == ""
    assert gd.can_resolve_gender(status)
    # a name excluded without a conflict can still be changed back
    plain = gt.editor_gender_status(_entry(["male"], decision="exclude"), "Male", 0, "none")
    assert plain["label"] == "" and not plain["conflict"] and gd.can_resolve_gender(plain)
    # the other decisions are unchanged
    auto = gt.editor_gender_status(_entry(["male", "female", "male"]), "Male", 0, "none")
    assert auto["unresolved"] and not auto["excluded"] and auto["label"] == "Male / Female"
    assert not gd.can_resolve_gender(gt.editor_gender_status(_entry(["male"]), "Male", 0, "none"))


def test_collapse_leaves_one_row_without_gender():
    tracker = _tracker(["male", "female", "male"], decision="exclude")
    rows = [
        {"type": "character", "raw_name": RAW, "translated_name": TRANSLATED, "gender": "Male", "description": ""},
        {"type": "character", "raw_name": RAW, "translated_name": TRANSLATED, "gender": "Female",
         "description": "a title"},
        {"type": "character", "raw_name": "루나", "translated_name": "Luna", "gender": "Female"},
    ]
    result, collapsed = gt.collapse_tracked_gender_variants(rows, tracker)
    assert collapsed == 1
    assert [(r["raw_name"], r["gender"]) for r in result] == [(RAW, ""), ("루나", "Female")]
    assert result[0]["description"] == "a title"
    # without a conflict in the tracker the gender is still dropped
    single, collapsed = gt.collapse_tracked_gender_variants(rows[:1], _tracker(["male"], decision="exclude"))
    assert collapsed == 0 and single[0]["gender"] == ""


def test_set_tracker_gender_exclude_for_every_chapter_only():
    tracker = _tracker(["male", "female"])
    assert gt.set_tracker_gender(tracker, RAW, "exclude")
    item = gt.tracker_entry_for_raw(tracker, RAW)
    assert item["decision"] == "exclude" and len(item["occurrences"]) == 2
    # not a chapter's gender
    assert not gt.set_tracker_gender(tracker, RAW, "exclude", 3)
    # a hand-set chapter gender shows again: the decision goes back to Auto
    assert gt.set_tracker_gender(tracker, RAW, "female", 3, chapter_file="ch003.html")
    assert item["decision"] == "auto"
    assert gt.set_tracker_gender(tracker, RAW, "exclude")
    assert gt.set_tracker_gender(tracker, RAW, "auto") and item["decision"] == "auto"


# ---------------------------------------------------------------------------
# glossary_compressor: the per-chapter glossary in translation prompts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("glossary_format", ["token", "legacy", "json"])
def test_compression_emits_no_gender_for_an_excluded_name(tmp_path, monkeypatch, glossary_format):
    monkeypatch.setenv("GLOSSARY_GENDER_NOISE_THRESHOLD", "0")
    monkeypatch.setenv("GLOSSARY_GENDER_TRACKING_BIAS", "none")
    glossary_path = tmp_path / "Book_glossary.csv"
    _write_tracker(glossary_path, _tracker(["male", "male", "female"], decision="exclude"))
    for chapter_ref in ({"chapter_num": 1}, {"chapter_num": 3}, {"use_storage_gender": True}):
        if glossary_format == "token":
            content = (
                "Glossary Columns: raw_name, translated_name, gender, description\n\n"
                f"=== CHARACTERS ===\n* {RAW} = {TRANSLATED} [male]: a title\n"
                f"* {RAW} = {TRANSLATED} [female]: a title"
            )
            result = compress_glossary(content, RAW, glossary_format="csv", glossary_path=str(glossary_path),
                                       chapter_ref=chapter_ref)
            entries = [line for line in result.splitlines() if line.startswith("* ")]
            assert entries == [f"* {RAW} = {TRANSLATED}: a title"], result
        elif glossary_format == "legacy":
            content = (f"type,raw_name,translated_name,gender\ncharacter,{RAW},{TRANSLATED},male\n"
                       f"character,{RAW},{TRANSLATED},female")
            result = compress_glossary(content, RAW, glossary_format="csv", glossary_path=str(glossary_path),
                                       chapter_ref=chapter_ref)
            assert result.splitlines()[1:] == [f"character,{RAW},{TRANSLATED},"], result
        else:
            content = [{"type": "character", "raw_name": RAW, "translated_name": TRANSLATED, "gender": "male"},
                       {"type": "character", "raw_name": RAW, "translated_name": TRANSLATED, "gender": "female"}]
            result = compress_glossary(content, RAW, glossary_format="json", glossary_path=str(glossary_path),
                                       chapter_ref=chapter_ref)
            assert [r["gender"] for r in result] == [""], result


# ---------------------------------------------------------------------------
# glossary_document: the editor (desktop and Flet) - resolve, save, reload, undo, cell edit
# ---------------------------------------------------------------------------

@pytest.fixture
def book(tmp_path, monkeypatch):
    monkeypatch.delenv("GLOSSARY_SKIP_GENDER_TRACKING", raising=False)
    folder = tmp_path / "Book"
    folder.mkdir()
    glossary = folder / "Book_glossary.csv"
    glossary.write_text(
        HEADER
        + "=== CHARACTER ===\n"
        + f"* {TRANSLATED} ({RAW}) [Male]: a title several people hold\n"
        + "* Harin (하린) [Female]: the mage\n",
        encoding="utf-8",
    )
    tracker = {"source_path": "", "glossary_path": str(glossary), "entries": {
        gt.tracker_key(RAW): _entry(["male", "female", "male"]),
        gt.tracker_key("하린"): _entry(["female"], raw="하린", translated="Harin"),
    }}
    return glossary, _write_tracker(glossary, tracker)


def _row(doc, raw=RAW):
    (found,) = [(i, e) for i, e in enumerate(doc.current_glossary_data) if e.get("raw_name") == raw]
    return found


def _decision(tracker_path, raw=RAW):
    return json.loads(tracker_path.read_text(encoding="utf-8"))["entries"][gt.tracker_key(raw)]


def test_resolve_exclude_saves_an_empty_gender_and_keeps_the_history(book):
    glossary, tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    ref, entry = _row(doc)
    assert doc.gender_status(entry)["unresolved"]

    assert doc.resolve_gender(ref, "exclude")
    assert entry["gender"] == ""
    status = doc.gender_status(entry)
    assert status["label"] == "" and status["excluded"] and not status["unresolved"]
    assert gd.can_resolve_gender(status)
    assert doc._pending_gender_decisions == {RAW: "exclude"}

    doc.save()
    saved = _decision(tracker_path)
    assert saved["decision"] == "exclude" and len(saved["occurrences"]) == 3
    text = glossary.read_text(encoding="utf-8")
    line = next(line for line in text.splitlines() if RAW in line)
    assert "[Male]" not in line and "[Female]" not in line, line
    assert "[Female]" in next(line for line in text.splitlines() if "하린" in line)

    reopened = gd.GlossaryDocument({})
    reopened.load(str(glossary))
    _ref, entry = _row(reopened)
    assert entry["gender"] == "" and reopened.gender_status(entry)["label"] == ""
    tracker_entry = gd.tracker_entry_for_entry(entry, reopened.current_gender_tracker_data)
    assert gd.current_gender_decision(tracker_entry) == "exclude"
    # the dialog still shows the tracking history
    summary = gd.gender_resolution_summary(tracker_entry, entry["gender"], 0, "none")
    assert summary["total"] == 3 and summary["genders"]["male"]["count"] == 2
    assert summary["calculated_auto_gender"] == "male"


def test_extraction_after_exclude_never_brings_a_gender_back(book):
    glossary, tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    ref, _entry_row = _row(doc)
    doc.resolve_gender(ref, "exclude")
    doc.save()

    import extract_glossary_from_epub as pipeline
    pipeline.update_gender_tracker(
        [{"type": "character", "raw_name": RAW, "translated_name": TRANSLATED, "gender": "Female"}],
        str(glossary), chapter_index=8, chapter_num=9, chapter_file="ch009.html")
    saved = _decision(tracker_path)
    assert saved["decision"] == "exclude" and len(saved["occurrences"]) == 4  # history recorded
    resolved, _collapsed = pipeline.resolve_glossary_gender_variants(
        [{"type": "character", "raw_name": RAW, "translated_name": TRANSLATED, "gender": "Female"},
         {"type": "character", "raw_name": RAW, "translated_name": TRANSLATED, "gender": ""}],
        output_path=str(glossary))
    assert [e["gender"] for e in resolved] == [""]


def test_typing_a_gender_overrides_exclude(book):
    glossary, tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    ref, entry = _row(doc)
    doc.resolve_gender(ref, "exclude")
    doc.edit_cell(ref, "gender", "Female")
    assert entry["gender"] == "Female" and doc.gender_status(entry)["label"] == "Female"
    assert doc._pending_gender_decisions == {RAW: "female"}
    doc.save()
    assert _decision(tracker_path)["decision"] == "female"
    line = next(line for line in glossary.read_text(encoding="utf-8").splitlines() if RAW in line)
    assert "[female]" in line.lower(), line


def test_undo_and_switching_back_to_auto(book):
    glossary, tracker_path = book
    doc = gd.GlossaryDocument({})
    doc.load(str(glossary))
    ref, _entry_row = _row(doc)
    doc.resolve_gender(ref, "exclude")
    doc.undo()
    _ref, entry = _row(doc)
    assert entry["gender"] == "Male" and doc.gender_status(entry)["unresolved"]

    doc.resolve_gender(ref, "exclude")
    doc.save()
    reopened = gd.GlossaryDocument({})
    reopened.load(str(glossary))
    ref, entry = _row(reopened)
    assert reopened.resolve_gender(ref, "auto")  # still reachable once excluded
    assert entry["gender"] == "Male"
    reopened.save()
    assert _decision(tracker_path)["decision"] == "auto"


# ---------------------------------------------------------------------------
# the other readers of the tracker
# ---------------------------------------------------------------------------

def test_relations_and_illustration_readers_see_no_gender():
    import interactive_images_core
    import relations_tracking

    tracker = _tracker(["male", "female", "male"], decision="exclude")
    history = relations_tracking.gender_history(tracker, RAW, None, glossary_gender="Male")
    assert history["current"] == "" and history["decision"] == "exclude"
    assert relations_tracking.gender_at(tracker, RAW, 2, "Male") == ""
    assert relations_tracking.gender_history_text(history) == "Gender column excluded (all chapters)"
    entry = gt.tracker_entry_for_raw(tracker, RAW)
    assert interactive_images_core.tracker_gender(entry, 2) == ("", True)
    assert interactive_images_core.confident_gender(["Male"], [entry], 2) == ""


def test_desktop_row_of_an_excluded_name():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QTreeWidgetItem

    from GlossaryManager_GUI import _apply_editor_gender_presentation

    _app = QApplication.instance() or QApplication([])
    item = QTreeWidgetItem(["1", TRANSLATED, RAW, "Male"])
    status = gt.editor_gender_status(_entry(["male", "female", "male"], decision="exclude"), "", 0, "none")
    _apply_editor_gender_presentation(item, status, 3)
    assert item.text(3) == ""
    assert "Gender column excluded" in item.toolTip(3)
    assert item.background(1).style() == Qt.NoBrush  # no unresolved pink
    del item
