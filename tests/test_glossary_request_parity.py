"""What a request's glossary compression sends, for both apps.

``rust/engine/crates/glossarion-core/tests/fixtures/glossary_request.json`` holds invented texts and
glossaries with the expected results. This file checks the Python side against it,
``glossary_request_fixture.rs`` the Rust side. After an intended change of the rules:

    python tests/test_glossary_request_parity.py --write

and read the diff of the fixture before committing it.
"""

import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

import pytest

import glossary_compressor
from glossary_matching import (
    GlossaryNameIndex, MatchConfig, ScopedMatcher, parse_strict_scope, prepare_source_text,
)
from glossary_translit import is_transliterated

FIXTURE = os.path.join(
    ROOT, "rust", "engine", "crates", "glossarion-core", "tests", "fixtures", "glossary_request.json"
)

# config key (what Rust reads) -> the variable the Python pipeline reads
SETTINGS = {
    "compress_glossary_strict_matching_mode": "COMPRESS_GLOSSARY_STRICT_MATCHING_MODE",
    "compress_glossary_strict_matching_custom_types": "COMPRESS_GLOSSARY_STRICT_MATCHING_CUSTOM_TYPES",
    "compress_glossary_consider_translated_column": "COMPRESS_GLOSSARY_CONSIDER_TRANSLATED_COLUMN",
    "unified_glossary_exclude_gender_entries": "UNIFIED_GLOSSARY_EXCLUDE_GENDER_ENTRIES",
    "auto_glossary_mode": "AUTO_GLOSSARY_MODE",
}


def _load():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


def _settings(config):
    out = {"GLOSSARY_MATCH_ENGINE": "new", "GLOSSARY_GENDER_NOISE_THRESHOLD": "10"}
    for key, value in (config or {}).items():
        if key == "compress_glossary_precise_matching":
            out["GLOSSARY_MATCH_ENGINE"] = "new" if value else "legacy"
        elif isinstance(value, bool):
            out[SETTINGS[key]] = "1" if value else "0"
        else:
            out[SETTINGS[key]] = value if isinstance(value, str) else json.dumps(value)
    return out


def run_match(case):
    cfg = MatchConfig(hangul_spaced=not case.get("ocr", False))
    matcher = ScopedMatcher(
        prepare_source_text(case["text"], cfg), cfg,
        parse_strict_scope(case.get("scope", "all"), case.get("scope_types", [])),
        GlossaryNameIndex([case["term"]] + case.get("names", [])),
    )
    result = matcher.match(
        case["term"], case.get("is_name", False), case.get("type", ""), case.get("translated", "")
    )
    return {"matched": result.matched, "rule": result.rule, "reject_reason": result.reject_reason}


def _files(folder, piece):
    """The piece's glossary path, with its reviewed overrides and gender tracker beside it."""
    path = os.path.join(folder, piece.get("file", "glossary.csv"))
    if "allowlist" in piece:
        with open(os.path.splitext(path)[0] + "_match_allowlist.json", "w", encoding="utf-8") as out:
            json.dump(piece["allowlist"], out, ensure_ascii=False)
    if "tracker" in piece:
        with open(glossary_compressor._gender_tracker_path_for_glossary(path), "w", encoding="utf-8") as out:
            json.dump({"version": 2, "entries": piece["tracker"]}, out, ensure_ascii=False)
    return path


def run_compress(case):
    settings = _settings(case.get("settings"))
    if case.get("ocr"):
        settings.update(glossary_compressor.OCR_SOURCE_MATCH_SETTINGS)
    stats = {}
    with tempfile.TemporaryDirectory() as folder:
        text = glossary_compressor.compress_glossary(
            case["glossary"], case["source"],
            glossary_path=_files(folder, case),
            chapter_ref=case.get("chapter"),
            settings=settings,
            exclude_raw_names=frozenset(case.get("exclude", [])),
            keep_all=case.get("keep_all", False),
            translated_text=case.get("translated_text"),
            stats=stats,
        )
    return {"text": text, "excluded_applied": stats["excluded_applied"]}


def run_merge(case):
    with tempfile.TemporaryDirectory() as folder:
        pieces = case["pieces"]
        texts = glossary_compressor.drop_covered_names(
            [piece["text"] for piece in pieces], case["source"],
            glossary_paths=[_files(folder, piece) for piece in pieces],
            settings=_settings(case.get("settings")),
        )
    return {
        "text": glossary_compressor.merge_glossary_texts(
            texts, extra_header_columns=case.get("extra_columns", ())
        )
    }


def run_transliteration(case):
    return {"verdict": is_transliterated(case["part"], case["translated"], tuple(case.get("siblings", [])))}


RUNNERS = {
    "match": run_match,
    "transliteration": run_transliteration,
    "compress": run_compress,
    "merge": run_merge,
}


@pytest.mark.parametrize(
    "kind,case",
    [
        pytest.param(kind, case, id=f"{kind}-{case['name']}")
        for kind, cases in _load().items() if kind in RUNNERS
        for case in cases
    ],
)
def test_fixture(kind, case, monkeypatch):
    for name in ("CURRENT_CHAPTER_NUM", "CURRENT_CHAPTER_FILE", "GLOSSARY_GENDER_TRACKING_BIAS",
                 "GLOSSARY_SKIP_GENDER_TRACKING", "GLOSSARY_CUSTOM_ENTRY_TYPES"):
        monkeypatch.delenv(name, raising=False)
    assert RUNNERS[kind](case) == case["expected"]


if __name__ == "__main__" and "--write" in sys.argv:
    data = _load()
    for kind, runner in RUNNERS.items():
        for case in data[kind]:
            case["expected"] = runner(case)
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1)
        handle.write("\n")