"""What the glossary deduplication keeps, for both apps.

``rust/engine/crates/glossarion-core/tests/fixtures/glossary_dedup.json`` holds invented glossaries with
the expected results. This file checks the Python side against it, ``glossary_dedup_fixture.rs`` the Rust
side. After an intended change of the rules:

    python tests/test_glossary_dedup_parity.py --write

and read the diff of the fixture before committing it.
"""

import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

import pytest

# the app installs both; without them it falls back to slower, slightly different comparisons
pytest.importorskip("rapidfuzz")
pytest.importorskip("jellyfish")

import extract_glossary_from_epub as extractor
import unified_glossary
from gender_tracking import display_gender

FIXTURE = os.path.join(
    ROOT, "rust", "engine", "crates", "glossarion-core", "tests", "fixtures", "glossary_dedup.json"
)

COLUMNS = ("type", "raw_name", "translated_name", "gender", "description")

# config key (what Rust reads) -> the variable the Python pipeline reads, and its default
SETTINGS = {
    "glossary_fuzzy_threshold": ("GLOSSARY_FUZZY_THRESHOLD", "0.9"),
    "glossary_duplicate_algorithm": ("GLOSSARY_DUPLICATE_ALGORITHM", "auto"),
    "glossary_partial_ratio_weight": ("GLOSSARY_PARTIAL_RATIO_WEIGHT", "0.45"),
    "glossary_partial_ratio_gender_only": ("GLOSSARY_PARTIAL_RATIO_GENDER_ONLY", "0"),
    "glossary_skip_identical_entries": ("GLOSSARY_SKIP_IDENTICAL_ENTRIES", "1"),
    "glossary_disable_honorifics_filter": ("GLOSSARY_DISABLE_HONORIFICS_FILTER", "0"),
    "glossary_alias_aware_name_matching": ("GLOSSARY_ALIAS_AWARE_NAME_MATCHING", "0"),
    "glossary_alias_aware_gender_only": ("GLOSSARY_ALIAS_AWARE_GENDER_ONLY", "1"),
    "glossary_skip_gender_tracking": ("GLOSSARY_SKIP_GENDER_TRACKING", "0"),
    "glossary_cjk_script_filter": ("GLOSSARY_CJK_SCRIPT_FILTER", "0"),
    "custom_glossary_fields": ("GLOSSARY_CUSTOM_FIELDS", '["description"]'),
    "custom_entry_types": ("GLOSSARY_CUSTOM_ENTRY_TYPES", "{}"),
}


def _load():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


def _environment(config):
    out = {
        "GLOSSARY_USE_ADVANCED_DETECTION": "1", "GLOSSARY_DEDUPE_TRANSLATIONS": "1",
        "GLOSSARY_TRACK_HISTORY": "0", "GLOSSARY_TARGET_LANGUAGE": "English",
    }
    out.update(SETTINGS.values())
    for key, value in (config or {}).items():
        if isinstance(value, bool):
            value = "1" if value else "0"
        out[SETTINGS[key][0]] = value if isinstance(value, str) else json.dumps(value)
    return out


def _entry(row):
    entry = {name: value for name, value in zip(COLUMNS, row) if value}
    entry.update(row[len(COLUMNS)] if len(row) > len(COLUMNS) else {})
    return entry


def _row(entry):
    row = [entry.get(name) or "" for name in COLUMNS]
    row[3] = display_gender(row[3])  # as the glossary file has it
    extra = {
        key: value for key, value in sorted(entry.items())
        if key not in COLUMNS and not key.startswith("_") and value
    }
    return row + ([extra] if extra else [])


def run_deduplicate(case):
    """One pass over ``entries``, or one after every chapter's entries were added (``chapters``)."""
    tracker = {"version": 2, "entries": case["tracker"]} if case.get("tracker") else None
    glossary = []
    for chapter in case.get("chapters") or [case["entries"]]:
        glossary = extractor.skip_duplicate_entries(
            glossary + [_entry(row) for row in chapter], gender_tracker=copy.deepcopy(tracker)
        )
    return [_row(entry) for entry in glossary]


def run_unified(case):
    merged = unified_glossary._incremental_merge(
        [_entry(row) for row in case["book"]], [_entry(row) for row in case["existing"]]
    )
    return [_row(entry) for entry in merged]


RUNNERS = {"deduplicate": run_deduplicate, "unified": run_unified}


@pytest.mark.parametrize(
    "kind,case",
    [
        pytest.param(kind, case, id=f"{kind}-{case['name']}")
        for kind, cases in _load().items() if kind in RUNNERS
        for case in cases
    ] if os.path.exists(FIXTURE) else [],
)
def test_fixture(kind, case, monkeypatch):
    for name, value in _environment(case.get("settings")).items():
        monkeypatch.setenv(name, value)
    assert RUNNERS[kind](case) == case["expected"]


def _kept(rows, config=None, monkeypatch=None):
    for name, value in _environment(config).items():
        monkeypatch.setenv(name, value)
    entries = [_entry(["character", raw, translated]) for raw, translated in rows]
    return [entry["raw_name"] for entry in extractor.skip_duplicate_entries(entries)]


@pytest.mark.parametrize("fillers", [0, 12])
def test_short_chinese_names_that_extend_each_other_stay_apart(fillers, monkeypatch):
    """Both comparison paths: the plain loop, and the pre-check used with more than ten names."""
    filler = [(chr(0x4E10 + 7 * i) + chr(0x5B00 + 11 * i), f"Filler {i}") for i in range(fillers)]
    aggressive = {"glossary_duplicate_algorithm": "aggressive", "glossary_fuzzy_threshold": 0.8}
    names = filler + [("乔治", "George"), ("乔治娜", "Georgina")]
    assert _kept(names, aggressive, monkeypatch)[-2:] == ["乔治", "乔治娜"]


def test_the_short_name_rule_is_for_chinese_names_only(monkeypatch):
    config = {"glossary_fuzzy_threshold": 0.8}
    # two characters: the longer name is not kept apart in a glossary with a real share of kana
    japanese = [("さくらのみや", "Sakuranomiya"), ("ひなたのおか", "Hinatanooka"), ("乔治", "George"), ("乔治娜", "Georgina")]
    assert _kept(japanese, config, monkeypatch)[-1] == "乔治"
    # the other scripts are compared as before
    assert _kept([("아린", "Arin"), ("아린이", "Arini")], config, monkeypatch) == ["아린"]


if __name__ == "__main__" and "--write" in sys.argv:
    data = _load()
    for kind, runner in RUNNERS.items():
        for case in data[kind]:
            os.environ.update(_environment(case.get("settings")))
            case["expected"] = runner(case)
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("{\n")
        for k, (kind, cases) in enumerate(data.items()):
            handle.write(f' {json.dumps(kind)}: [\n')
            for c, case in enumerate(cases):
                # a row a line: the file stays short and its diffs readable
                body = json.dumps(case, ensure_ascii=False)
                handle.write("  " + body + ("," if c + 1 < len(cases) else "") + "\n")
            handle.write(" ]" + ("," if k + 1 < len(data) else "") + "\n")
        handle.write("}\n")
