"""Stops, chunk versions, unified glossary writes and the short "What" titles in the glossary diff history.

* a run a stop flag ended is one version (``kind: "stop"``): the glossary when it started -> what it left
  behind, named "<source> – stopped <where> (graceful stop)", once per run, nothing read with tracking off;
* every chunk of a run is its own version (``chunk``), numbered by its request, also out of order;
* each unified glossary write is a named file version ("Unified · merge from <book>");
* the version lists' titles say every fact once ("Dedup · Extraction batch 3/12 (4 files, parallel)"), the
  What filter matches them and the full context.

No network: the model calls are stubbed. See tests/test_glossary_dedup_history.py for dedup passes.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
TESTS = Path(__file__).resolve().parent
for folder in (SRC, TESTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import glossary_history as gh  # noqa: E402

ON = {gh.SETTING: True}
HEADER = "type,raw_name,translated_name\n"
START = HEADER + "character,Alice,Alys\n"
LATER = HEADER + "character,Alice,Alicia\nterm,Mana,Manna\n"


@pytest.fixture
def tracking_on(tmp_path, monkeypatch):
    """A saved config.json with tracking on, found the way a run without a config dict finds it."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps(ON), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(config))
    monkeypatch.delenv("GRACEFUL_STOP", raising=False)
    return config


def _rows(path, kind=None):
    return [r for r in gh.versions(str(path)) if kind is None or r.get("kind") == kind]


# ---------------------------------------------------------------------------------------------- titles
@pytest.mark.parametrize(("kind", "operation", "context", "title"), [
    ("dedup", "dedup_extraction", "Glossary extraction – batch 1/3 dedup (4 HTML files, parallel requests)",
     "Dedup · Extraction batch 1/3 (4 files, parallel)"),
    ("dedup", "dedup_refinement", "Glossary refinement – character chunk 2/3 (40 entries)",
     "Dedup · Refinement character chunk 2/3 (40 entries)"),
    ("dedup", "dedup_refinement", "Glossary refinement – final merge dedup (character, term)",
     "Dedup · Refinement final merge (character, term)"),
    ("dedup", "dedup_minimal", "Minimal glossary pass – merge dedup (12 pass entries into 30 existing)",
     "Dedup · Minimal pass merge (12 into 30)"),
    ("dedup", "dedup_auto_glossary", "Translation auto-glossary (Minimal) – chunk 5/12 (9 entries, parallel)",
     "Dedup · Auto-glossary chunk 5/12 (9 entries, parallel)"),
    ("dedup", "dedup_unified", "Unified glossary [ko_en] – merge dedup from Book A (3 entries)",
     "Dedup · Unified [ko_en] merge from Book A (3 entries)"),
    ("stop", "stop_extraction", "Glossary extraction – stopped after batch 3/10 (graceful stop)",
     "Stop · Extraction after batch 3/10 (graceful)"),
    ("stop", "stop_refinement", "Glossary refinement – stopped (stop)", "Stop · Refinement"),
    (None, "unified", "merge from Book A", "Unified · merge from Book A"),
    (None, "refinement", "", "Glossary refinement"),
])
def test_titles_say_every_fact_once(kind, operation, context, title):
    row = {"operation": operation, "context": context, **({"kind": kind} if kind else {})}
    assert gh.version_title(row) == title
    assert "dedup" not in title.lower().replace("dedup ·", "")  # the tag says it once
    assert gh.version_details(row).endswith(context or gh.operation_label(operation))  # nothing lost


def test_filters_and_the_what_filter():
    chunk = {"operation": "dedup_refinement", "kind": "dedup", "chunk": "2/3",
             "context": "Glossary refinement – character chunk 2/3 (40 entries)"}
    stop = {"operation": "stop_extraction", "kind": "stop",
            "context": "Glossary extraction – stopped after batch 3/10 (graceful stop)"}
    unified = {"operation": "unified", "context": "merge from Book A"}
    for row in (chunk, stop, unified):
        row["label"], row["full_label"] = gh.version_title(row), gh.version_details(row)
    assert [gh.in_filter(r, "Dedup: chunks only") for r in (chunk, stop, unified)] == [True, False, False]
    assert [gh.in_filter(r, "Hide chunk versions") for r in (chunk, stop, unified)] == [False, True, True]
    assert [gh.in_filter(r, "Stops: all") for r in (chunk, stop, unified)] == [False, True, False]
    assert [gh.in_filter(r, "Unified: all") for r in (chunk, stop, unified)] == [False, False, True]
    assert [gh.in_filter(r, "File versions only") for r in (chunk, stop, unified)] == [False, False, True]
    assert gh.what_matches(chunk, "chunk 2/3") and gh.what_matches(chunk, "REFINEMENT character")
    assert not gh.what_matches(stop, "chunk") and gh.what_matches(stop, "graceful stop")  # full context too
    assert gh.what_matches(unified, "book a") and gh.what_matches(unified, "")
    assert all(f"Stop: {s}" in gh.OPERATION_FILTERS for s in ("Extraction", "Refinement", "Unified"))


# ---------------------------------------------------------------------------------------------- RunStop
def test_a_stop_is_the_run_start_to_what_it_left_once(tmp_path):
    path = tmp_path / "book.csv"
    path.write_text(START, encoding="utf-8")
    gh.catch_up(str(path), ON)
    run = gh.RunStop(str(path), "stop_extraction", "Glossary extraction", ON)
    assert run.tracking
    path.write_text(LATER, encoding="utf-8")
    run.where = "after batch 3/10"
    threads = [threading.Thread(target=run.record, kwargs={"reason": "graceful stop"}) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stops = _rows(path, "stop")
    assert len(stops) == 1  # once per run, whoever sees the flag
    row = stops[0]
    assert row["context"] == "Glossary extraction – stopped after batch 3/10 (graceful stop)"
    assert row["label"] == "Stop · Extraction after batch 3/10 (graceful)"
    assert (row["added"], row["modified"], row["entries_before"], row["entries"]) == (1, 1, 1, 2)
    result = gh.compare(str(path), row["id"])
    assert result["pass_kind"] == "stop" and result["older"] is None
    labels = {r["id"]: r["full_label"] for r in gh.versions(str(path))}
    assert gh.comparison_title(result, labels, row["id"]).startswith("The glossary when the run started → at the stop")
    with pytest.raises(ValueError, match="stop"):
        gh.restore(str(path), row["id"], ON)
    # stops are not file versions: the file chain and "never twice" ignore them
    assert gh.record(str(path), "extraction", ON)["operation"] == "extraction"


def test_tracking_off_a_stop_reads_and_records_nothing(tmp_path, monkeypatch):
    path = tmp_path / "book.csv"
    path.write_text(START, encoding="utf-8")
    monkeypatch.setattr(gh, "_parse_entries", lambda *_a, **_k: pytest.fail("read with tracking off"))
    run = gh.RunStop(str(path), "stop_extraction", "Glossary extraction", {gh.SETTING: False})
    assert not run.tracking and run.record() is None
    assert gh.record_stop(str(path), [], [], {gh.SETTING: False}, operation="stop_refinement", source="x") is None
    assert not (tmp_path / "Backups").exists()


def test_extraction_main_records_the_stop_it_returned_on(tmp_path, tracking_on, monkeypatch):
    import extract_glossary_from_epub as eg
    out = tmp_path / "Book_glossary.json"
    csv_path = tmp_path / "Book_glossary.csv"
    csv_path.write_text(START, encoding="utf-8")

    def fake_main(log_callback=None, stop_callback=None):
        eg._extraction_run_stop = gh.RunStop(gh.glossary_file_for(str(out)), "stop_extraction", "Glossary extraction")
        eg._extraction_run_stop.where = "after batch 2/4"
        csv_path.write_text(LATER, encoding="utf-8")  # what the batches saved before the stop

    monkeypatch.setenv("GRACEFUL_STOP", "1")
    eg._records_stopped_extraction(fake_main)()
    row = _rows(csv_path, "stop")[0]
    assert row["context"] == "Glossary extraction – stopped after batch 2/4 (graceful stop)" and row["added"] == 1
    assert eg._extraction_run_stop is None
    monkeypatch.delenv("GRACEFUL_STOP")
    eg._records_stopped_extraction(fake_main)()  # no stop flag: no stop version
    assert len(_rows(csv_path, "stop")) == 1
    main_text = (SRC / "extract_glossary_from_epub.py").read_text(encoding="utf-8")
    assert "@_records_stopped_extraction\ndef main(" in main_text.replace("\r\n", "\n")


def test_refinement_stop_records_the_types_it_finished(monkeypatch, tmp_path, tracking_on):
    import csv
    import io
    from glossary_refinement import RefinementRunOptions, refine_glossary_entries
    from test_glossary_dedup_history import _Splitter
    for key, value in {"GLOSSARY_REFINEMENT_ENABLED": "1", "GLOSSARY_REFINEMENT_TYPE_MODE": "all",
                       "GLOSSARY_REFINEMENT_SKIP_DEDUPE": "0", "GLOSSARY_REFINEMENT_USER_PROMPT": "",
                       "GLOSSARY_CUSTOM_FIELDS": "[]", "BATCH_TRANSLATION": "0"}.items():
        monkeypatch.setenv(key, value)
    entries = [{"type": t, "raw_name": f"{t}-{n}", "translated_name": f"{t} {n}"}
               for t in ("character", "term") for n in range(2)]
    sent = []

    def send(messages, *_args, **_kwargs):
        sent.append(1)
        rows = [row for row in csv.reader(io.StringIO(messages[-1]["content"])) if len(row) >= 3 and row[0] != "type"]
        return "\n".join(",".join([r[0], r[1], r[2] + " (refined)"]) for r in rows), "stop", None

    def parse(payload):
        return [dict(zip(("type", "raw_name", "translated_name"), row))
                for row in csv.reader(io.StringIO(payload)) if len(row) >= 3 and row[0] != "type"]

    glossary = tmp_path / "Book_glossary.csv"
    refine_glossary_entries(
        entries, client=None, temp=0.1, mtoks=4096, check_stop=lambda: bool(sent), chapter_splitter=_Splitter(),
        available_tokens=100000, chunk_timeout=None, parse_response_fn=parse, dedupe_fn=lambda v: list(v),
        custom_entry_types_fn=lambda: {"character": {"enabled": True}, "term": {"enabled": True}},
        send_fn=send, progress_file=str(tmp_path / "progress.json"), output_path=str(glossary), log=lambda _m: None,
        options=RefinementRunOptions(chunking_mode="separate", force=True))
    stop = _rows(glossary, "stop")[0]
    assert stop["operation"] == "stop_refinement"
    assert stop["context"] == "Glossary refinement – stopped with 1 of 2 entry types done (character) (stop)"
    assert stop["modified"] == 2  # the character entries it refined before the stop
    chunks = [r for r in _rows(glossary, "dedup") if r.get("chunk")]
    assert [r["context"] for r in chunks] == ["Glossary refinement – character chunk 1/1 (2 entries)"]
    assert chunks[0]["modified"] == 2


def test_minimal_pass_stop_records_what_it_merged(tmp_path, tracking_on, monkeypatch):
    import extract_glossary_from_epub as eg
    out = tmp_path / "Book_glossary.json"
    monkeypatch.setattr(eg, "_add_minimal_pass_enabled", lambda: True)
    monkeypatch.setattr(eg, "_minimal_pass_already_ran", lambda _c: False)
    monkeypatch.setattr(eg, "_run_minimal_glossary_pass", lambda *a, **k: [
        {"type": "term", "raw_name": "Mana", "translated_name": "Manna"}])
    existing = [{"type": "character", "raw_name": "Alice", "translated_name": "Alys"}]
    merged = eg.seed_glossary_with_minimal_pass([], str(tmp_path), str(out), existing=existing,
                                                check_stop=lambda: True)
    assert {e["raw_name"] for e in merged} == {"Alice", "Mana"}
    stop = _rows(gh.glossary_file_for(str(out)), "stop")[0]
    assert stop["context"] == "Minimal glossary pass – stopped with 1 entries found (stop)"
    assert (stop["entries_before"], stop["entries"], stop["added"]) == (1, 2, 1)


def test_auto_glossary_chunks_are_versions_by_request_number_and_a_stop_too(tmp_path, tracking_on, monkeypatch):
    import GlossaryManager as gm
    monkeypatch.setattr(gm, "is_stop_requested", lambda: False)
    out = str(tmp_path)
    # chunks finish out of order: each keeps its request's number
    gm._incremental_update_glossary(out, 2, ["character,Bob,Bobby"], True, "korean", "all", total_chunks=3,
                                    mode="parallel")
    gm._incremental_update_glossary(out, 1, ["character,Alice,Alys", "term,Mana,Manna"], True, "korean", "all",
                                    total_chunks=3, mode="parallel")
    rows = _rows(tmp_path / "glossary.csv", "dedup")
    assert [r["chunk"] for r in rows] == ["1/3", "2/3"]
    assert [r["label"] for r in rows] == ["Dedup · Auto-glossary chunk 1/3 (2 entries, parallel)",
                                          "Dedup · Auto-glossary chunk 2/3 (1 entries, parallel)"]
    assert (rows[0]["entries_before"], rows[0]["added"]) == (1, 2)  # Bob was there already
    # the Minimal pass's chunks go to the book glossary
    book = tmp_path / "Book_glossary.csv"
    with gm.dedup_history_target(str(book), "dedup_minimal", "Minimal glossary pass"):
        gm._incremental_update_glossary(str(tmp_path / "pass"), 1, ["term,Ki,Ki"], True, "korean", "all",
                                        total_chunks=1, mode="sequential")
    assert _rows(book, "dedup")[0]["label"] == "Dedup · Minimal pass chunk 1/1 (1 entries, sequential)"

    # a stopped generation: the auto-glossary at the start -> what it left behind
    (tmp_path / "glossary.csv").write_text(START, encoding="utf-8")
    stopped = {"flag": False}

    def fake_save(output_dir, *_args, **_kwargs):
        (Path(output_dir) / "glossary.csv").write_text(LATER, encoding="utf-8")
        stopped["flag"] = True
        return {}

    monkeypatch.setattr(gm, "is_stop_requested", lambda: stopped["flag"])
    gm._records_stopped_generation(fake_save)(out, [], "")
    stop = _rows(tmp_path / "glossary.csv", "stop")[0]
    assert stop["operation"] == "stop_auto_glossary" and stop["added"] == 1 and stop["modified"] == 1
    assert stop["label"] == "Stop · Auto-glossary"


def test_tracking_off_chunks_read_nothing(tmp_path, monkeypatch):
    import GlossaryManager as gm
    config = tmp_path / "config.json"
    config.write_text(json.dumps({gh.SETTING: False}), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(config))
    monkeypatch.setattr(gm, "is_stop_requested", lambda: False)
    monkeypatch.setattr(gm, "_csv_text_entries", lambda *_a: pytest.fail("parsed with tracking off"))
    gm._incremental_update_glossary(str(tmp_path), 1, ["character,Bob,Bobby"], True, "korean", "all", total_chunks=1)
    assert not (tmp_path / "Backups").exists()


def test_tall_image_chunks_are_versions_too(tmp_path, monkeypatch, tracking_on):
    import image_translator
    monkeypatch.setenv("SINGLE_API_IMAGE_CHUNKS", "0")
    monkeypatch.setattr(image_translator, "split_tall_image_for_glossary",
                        lambda *_a, **_k: ((10, 3000), [(0, 1500), (1500, 3000)], ["a", "b"]))
    answers = {"a": [{"type": "character", "raw_name": "Alice", "translated_name": "Alys"}],
               "b": [{"type": "term", "raw_name": "Mana", "translated_name": "Manna"}]}
    image_translator.send_image_glossary_request(
        lambda _messages, b64: json.dumps(answers[b64]), [{"role": "user", "content": "x"}],
        str(tmp_path / "page1.png"), "", log=lambda _m: None, history_path=str(tmp_path / "images_glossary.json"))
    rows = _rows(tmp_path / "images_glossary.csv", "dedup")
    assert [r.get("chunk", "") for r in rows] == ["", "2/2", "1/2"]  # the merge, then each chunk (newest first)
    assert rows[1]["label"] == "Dedup · Image glossary page1.png chunk 2/2 (1 entries)"
    assert (rows[1]["entries_before"], rows[1]["added"]) == (1, 1)


def test_image_manga_vision_and_single_pass_stops(tmp_path, tracking_on, monkeypatch):
    import translation_pipeline as tp
    import manga_runner
    import image_translator
    # image glossary: the run's tracker is for <folder>_glossary
    (tmp_path / "Pics_glossary.csv").write_text(START, encoding="utf-8")
    run = tp._image_glossary_run_stop(str(tmp_path), "Pics")
    assert run.path == str(tmp_path / "Pics_glossary.csv") and run.operation == "stop_image_glossary"
    (tmp_path / "Pics_glossary.csv").write_text(LATER, encoding="utf-8")
    assert run.record("after image 3/9")["context"] == "Image glossary – stopped after image 3/9 (stop)"
    text = (SRC / "translation_pipeline.py").read_text(encoding="utf-8")
    assert "run_stop = _image_glossary_run_stop(output_dir, folder_name)" in text

    # manga: the wrapped method records when the stop flag is set
    manga_json = tmp_path / "Manga_glossary.json"
    (tmp_path / "Manga_glossary.csv").write_text(START, encoding="utf-8")
    stop_flag = threading.Event()

    def generate(self, ocr_pages):
        (tmp_path / "Manga_glossary.csv").write_text(LATER, encoding="utf-8")
        stop_flag.set()
        return None

    owner = types.SimpleNamespace(_manga_glossary_output_json_path=lambda: str(manga_json), stop_flag=stop_flag)
    manga_runner._records_stopped_manga_glossary(generate)(owner, [{}, {}])
    assert _rows(tmp_path / "Manga_glossary.csv", "stop")[0]["label"] == \
        "Stop · Manga while generating from 2 page(s)"
    assert getattr(manga_runner.MangaRunMixin._generate_manga_glossary_from_ocr_pages, "__wrapped__", None)

    # Vision OCR: one tracker per translator and glossary
    class Translator:
        _vision_ocr_glossary_file_lock = threading.RLock()
    translator = Translator()
    vision = str(tmp_path / "Vision_glossary.json")
    first = image_translator.ImageTranslator._vision_glossary_run_stop_for(translator, vision)
    assert image_translator.ImageTranslator._vision_glossary_run_stop_for(translator, vision) is first
    assert first.operation == "stop_vision_ocr"

    # Single Pass: the translation's wrapper records the tracker its first chapter made
    import TransateKRtoEN as tk
    sp_json = tmp_path / "SP_glossary.json"
    (tmp_path / "SP_glossary.csv").write_text(START, encoding="utf-8")

    def fake_main(log_callback=None, stop_callback=None):
        tk._single_pass_run_stop = gh.RunStop(gh.glossary_file_for(str(sp_json)), "stop_single_pass",
                                              "Single Pass glossary")
        tk._single_pass_run_stop.where = "after chapter 4"
        (tmp_path / "SP_glossary.csv").write_text(LATER, encoding="utf-8")

    tk._records_stopped_single_pass(fake_main)(stop_callback=lambda: True)
    assert _rows(tmp_path / "SP_glossary.csv", "stop")[0]["label"] == "Stop · Single Pass after chapter 4"


def test_unified_writes_are_named_versions_and_a_stop_is_recorded(tmp_path, tracking_on, monkeypatch):
    import unified_glossary as ug
    target_json = tmp_path / "unified" / "ko_en" / "glossary_unified.json"
    entries = [{"type": "character", "raw_name": "Alice", "translated_name": "Alys"}]
    ug._write(entries, str(target_json), "merge from Book A")
    ug._write(entries + [{"type": "term", "raw_name": "Mana", "translated_name": "Manna"}], str(target_json),
              "merge from Book B")
    csv_path = gh.glossary_file_for(str(target_json))
    rows = [r for r in _rows(csv_path) if r["operation"] == "unified"]
    assert [r["label"] for r in rows] == ["Unified · merge from Book B", "Unified · merge from Book A"]
    assert rows[0]["added"] == 1
    assert all(gh.in_filter(r, "Unified: all") for r in rows)
    # an outside edit before the next write stays its own version
    Path(csv_path).write_text(HEADER + "character,Alice,Ally\n", encoding="utf-8")
    ug._write(entries, str(target_json), "full rebuild (2 books)")
    assert [r["operation"] for r in _rows(csv_path)][:2] == ["unified", "outside"]
    # a stopped merge: before -> what the file holds now
    ug._record_unified_stop("ko_en", csv_path, [], "during the merge from Book C")
    stop = _rows(csv_path, "stop")[0]
    assert stop["label"] == "Stop · Unified [ko_en] during the merge from Book C"
    assert ug._book_name(str(tmp_path / "Glossary" / "My Book" / "My Book_glossary.csv")) == "My Book"


def test_unified_changed_books_merge_one_version_per_book_first_book_wins(tmp_path, tracking_on, monkeypatch):
    import unified_glossary as ug
    monkeypatch.setattr(ug, "_run_dedupe", lambda kind, first, second=None, log=print:
                        ug._incremental_merge(first, second) if kind == "merge" else list(first))
    written = []
    monkeypatch.setattr(ug, "_write", lambda entries, path, context="": written.append((context, list(entries))))
    monkeypatch.setattr(ug, "load_entries", lambda _p: [])
    books = [(str(tmp_path / "A" / "A_glossary.csv"), [{"type": "character", "raw_name": "Kim", "translated_name": "A"}]),
             (str(tmp_path / "B" / "B_glossary.csv"), [{"type": "character", "raw_name": "Kim", "translated_name": "B"}])]
    merged, existing = [], []
    for path, entries in reversed(books):  # what _rebuild_locked's changed-books branch does per book
        merged = ug._recorded_dedupe("merge", entries, merged, str(tmp_path / "u.csv"), print,
                                     f"Unified glossary [k] – merge dedup from {ug._book_name(path)}")
    assert merged[0]["translated_name"] == "A"  # the first book still wins
    text = (SRC / "unified_glossary.py").read_text(encoding="utf-8")
    assert 'for path, entries in reversed(books):' in text and '_write(merged, g_json, f"merge from {book}")' in text
