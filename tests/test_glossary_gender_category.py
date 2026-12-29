"""A name moved out of a gendered category loses the tracked gender, and an emptied gender stays empty.

A user swapped the glossary file for one with corrected categories (character -> ability). The
Glossary Editor still showed the old gender, read from the gender tracker by raw name only, and
emptying the cell did nothing because only Male / Female was recorded as a decision.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gender_tracking  # noqa: E402
import glossary_compressor  # noqa: E402
import glossary_document as gd  # noqa: E402

RAW, OTHER = "루나", "하린"
TYPES = {"character": {"enabled": True, "has_gender": True},
         "ability": {"enabled": True, "has_gender": False}}


def _seen(raw, translated, *genders):
    return {"raw_name": raw, "translated_name": translated, "decision": "auto", "genders": {}, "changes": [],
            "occurrences": [{"raw_name": raw, "translated_name": translated, "gender": g, "chapter_index": n,
                             "chapter_num": n + 1, "chapter_file": f"ch{n + 1}.html"}
                            for n, g in enumerate(genders)]}


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.delenv("GLOSSARY_SKIP_GENDER_TRACKING", raising=False)
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(TYPES))


def _book(tmp_path, text, name="Book_glossary.csv", genders=("male", "male")):
    glossary = tmp_path / name
    glossary.write_text(text, encoding="utf-8")
    tracker = Path(gender_tracking.tracker_path_for_glossary(str(glossary)))
    tracker.write_text(json.dumps({"entries": {
        gender_tracking.tracker_key(RAW): _seen(RAW, "Moonlight", *genders),
        gender_tracking.tracker_key(OTHER): _seen(OTHER, "Harin", "female"),
    }}, ensure_ascii=False), encoding="utf-8")
    return glossary, tracker


def _csv(kind, gender=""):
    return ("type,raw_name,translated_name,gender,description\n"
            f"{kind},{RAW},Moonlight,{gender},glows\ncharacter,{OTHER},Harin,Female,a mage\n")


def _open(glossary):
    doc = gd.GlossaryDocument({"custom_entry_types": TYPES})
    doc.load(str(glossary))
    return doc


def _shown(doc, raw=RAW):
    column = list(doc.glossary_column_fields).index("gender") + 1
    names = list(doc.glossary_column_fields).index("raw_name") + 1
    return [row.text(column) for row in doc.rows() if row.text(names) == raw]


@pytest.mark.parametrize("kind", ["ability", "skill"])  # configured without gender / not configured
@pytest.mark.parametrize("genders", [("male", "male"), ("male", "female")])
def test_a_moved_entry_shows_no_tracked_gender(tmp_path, kind, genders):
    doc = _open(_book(tmp_path, _csv(kind), genders=genders)[0])
    assert _shown(doc) == [""]
    assert doc.gender_status(doc.current_glossary_data[0]) is None
    assert _shown(doc, OTHER) == ["Female"]


def test_a_gender_left_on_a_moved_entry_can_be_emptied(tmp_path):
    glossary, tracker = _book(tmp_path, _csv("ability", "Male"))
    before = json.loads(tracker.read_text(encoding="utf-8"))["entries"]
    doc = _open(glossary)
    assert _shown(doc) == ["Male"]
    doc.edit_cell(0, "gender", "")
    assert doc._pending_gender_decisions == {}
    doc.save()
    assert _shown(_open(glossary)) == [""]
    assert json.loads(tracker.read_text(encoding="utf-8"))["entries"] == before


def test_changing_the_category_in_the_editor_drops_the_tracked_gender(tmp_path):
    doc = _open(_book(tmp_path, _csv("character"))[0])
    assert _shown(doc) == ["Male"]
    doc.edit_cell(0, "type", "ability")
    assert _shown(doc) == [""]


@pytest.mark.parametrize("stored", ["Male", ""])
def test_an_emptied_character_gender_stays_empty(tmp_path, stored):
    glossary, tracker = _book(tmp_path, _csv("character", stored))
    doc = _open(glossary)
    doc.edit_cell(0, "gender", "")
    assert _shown(doc) == [""]
    doc.save()
    reopened = _open(glossary)
    assert _shown(reopened) == [""] and _shown(reopened, OTHER) == ["Female"]
    entry = json.loads(tracker.read_text(encoding="utf-8"))["entries"][gender_tracking.tracker_key(RAW)]
    assert entry["decision"] == "exclude"
    # it can be changed back
    assert gd.can_resolve_gender(reopened.gender_status(reopened.current_glossary_data[0]))
    reopened.edit_cell(0, "gender", "Male")
    reopened.save()
    assert _shown(_open(glossary)) == ["Male"]


def test_emptying_one_row_leaves_the_other_categories_alone(tmp_path):
    text = _csv("character", "Male") + f"ability,{RAW},Moonlight,Female,a skill of the same name\n"
    doc = _open(_book(tmp_path, text)[0])
    doc.edit_cell(0, "gender", "")
    assert [e["gender"] for e in doc.current_glossary_data if e["raw_name"] == RAW] == ["", "Female"]


# ── What a translation request is sent ──────────────────────────────

def _sent(tmp_path, content, name):
    glossary, _tracker = _book(tmp_path, content if isinstance(content, str) else json.dumps(content), name)
    return glossary_compressor.compress_glossary(
        content, f"{RAW} {OTHER}", glossary_format="json" if name.endswith("json") else "auto",
        glossary_path=str(glossary))


def _rows(kind, gender=""):
    return [{"type": kind, "raw_name": RAW, "translated_name": "Moonlight", "gender": gender},
            {"type": "character", "raw_name": OTHER, "translated_name": "Harin", "gender": ""}]


@pytest.mark.parametrize("shape", ["list", "entries", "dict"])
def test_json_requests_add_a_gender_to_characters_only(tmp_path, shape):
    rows = _rows("ability")
    keyed = {row["raw_name"]: row for row in rows}
    content = {"list": rows, "entries": {"entries": keyed}, "dict": keyed}[shape]
    sent = _sent(tmp_path, content, "Book_glossary.json")
    sent = json.loads(sent) if isinstance(sent, str) else sent
    sent = {"list": lambda: sent, "entries": lambda: list(sent["entries"].values()),
            "dict": lambda: list(sent.values())}[shape]()
    assert {row["raw_name"]: row["gender"] for row in sent} == {RAW: "", OTHER: "Female"}


@pytest.mark.parametrize("section", ["ABILITY", "CHARACTER ABILITIES"])
def test_token_requests_add_a_gender_to_characters_only(tmp_path, section):
    text = ("Glossary Columns: translated_name, raw_name, gender, description\n"
            f"=== CHARACTERS ===\n* Harin ({OTHER}): a mage\n=== {section} ===\n* Moonlight ({RAW}): glows\n")
    sent = _sent(tmp_path, text, "Book_glossary.csv")
    assert f"* Harin ({OTHER}) [Female]: a mage" in sent
    assert f"* Moonlight ({RAW}): glows" in sent


def test_csv_requests_do_not_replace_the_gender_of_other_categories(tmp_path):
    sent = _sent(tmp_path, _csv("ability", "Female"), "Book_glossary.csv")
    assert f"ability,{RAW},Moonlight,Female,glows" in sent
