"""Deduplication passes in the glossary diff history (glossary_history.record_dedup / run_dedup).

Every in-memory dedup pass (extraction batches, refinement types, the minimal pass merge, the translation's
auto-glossary, the Glossary Editor's Remove Duplicates, the unified glossary...) is one version with its
operation and the caller's context; its diff is before -> after of that pass. No network: the model calls
are stubbed.

Run (repository root)::

    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \\
        tests/test_glossary_dedup_history.py
"""
from __future__ import annotations

import copy
import json
import os
import sys
import threading
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
TESTS = Path(__file__).resolve().parent
for folder in (SRC, TESTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import glossary_history as gh  # noqa: E402

ON = {gh.SETTING: True}
CSV = "type,raw_name,translated_name,gender\ncharacter,Alice,Alice,female\n"
BEFORE = [
    {"type": "character", "raw_name": "Alice", "translated_name": "Alice"},
    {"type": "character", "raw_name": "Alice", "translated_name": "Alicia"},
    {"type": "term", "raw_name": "Mana", "translated_name": "Mana"},
]
AFTER = [BEFORE[0], BEFORE[2]]


@pytest.fixture
def tracking_on(tmp_path, monkeypatch):
    """A saved config.json with tracking on, found the way a run without a config dict finds it."""
    config = tmp_path / "config.json"
    config.write_text(json.dumps(ON), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(config))
    return config


def _history(path):
    return gh.versions(str(path))


def _dedup_rows(root: Path):
    """Every deduplication version recorded anywhere under ``root``: (glossary file name, row)."""
    rows = []
    for index in root.rglob("index.json"):
        file_name = index.parent.name
        rows += [(file_name, row) for row in json.loads(index.read_text(encoding="utf-8")) if row.get("kind") == "dedup"]
    return rows


# ---------------------------------------------------------------------------------------------- core API
def test_a_dedup_pass_is_a_version_with_its_context_and_its_own_diff(tmp_path):
    path = tmp_path / "book.csv"
    path.write_text(CSV, encoding="utf-8")
    assert gh.catch_up(str(path), ON)["operation"] == "baseline"
    row = gh.record_dedup(str(path), BEFORE, AFTER, ON, operation="dedup_refinement",
                          context="Glossary refinement – character entries dedup (3/3 chunks)")
    assert row["kind"] == "dedup" and row["removed"] == 1 and row["entries"] == 2 and row["entries_before"] == 3
    newest = _history(path)[0]
    # one line, every fact once; the full context stays in full_label (tooltips, the comparison header)
    assert newest["label"] == "Dedup · Refinement character entries (3/3 chunks)"
    assert newest["full_label"] == ("Dedup: Refinement · "
                                    "Glossary refinement – character entries dedup (3/3 chunks)")
    assert newest["operation_label"] == "Dedup: Refinement"
    # its diff is before -> after of the pass, not the file version before it
    result = gh.compare(str(path), newest["id"])
    assert result["dedup_before"] is True and result["older"] is None
    assert [(c["kind"], c["raw"], c["translated"]) for c in result["changes"]] == [("removed", "Alice", "Alicia")]
    assert any(line["kind"] == "removed" and "Alicia" in line["text"] for line in result["lines"])
    labels = {r["id"]: r["full_label"] for r in _history(path)}
    assert gh.comparison_title(result, labels, newest["id"]).startswith("Before → after the deduplication pass")
    # a pass that changed nothing is recorded too (every instance)
    assert gh.record_dedup(str(path), AFTER, AFTER, ON, operation="dedup_extraction", context="batch 2/2")["removed"] == 0


def test_dedup_versions_leave_the_file_version_chain_alone(tmp_path):
    path = tmp_path / "book.csv"
    path.write_text(CSV, encoding="utf-8")
    gh.record_dedup(str(path), BEFORE, AFTER, ON, operation="dedup_extraction", context="batch 1/3")
    # only dedup passes so far: the first file version is still the baseline
    assert gh.catch_up(str(path), ON)["operation"] == "baseline"
    gh.record_dedup(str(path), BEFORE, AFTER, ON, operation="dedup_extraction", context="batch 2/3")
    # the same file is never stored twice, whatever passes came in between
    assert gh.record(str(path), "extraction", ON) is None
    path.write_text(CSV + "term,Mana,Mana,\n", encoding="utf-8")
    second = gh.record(str(path), "refinement", ON)
    assert second["operation"] == "refinement" and second["added"] == 1 and second["removed"] == 0
    rows = _history(path)
    file_rows = [r for r in rows if not gh.is_dedup(r)]
    assert [r["operation"] for r in file_rows] == ["refinement", "baseline"]
    # a file version compares with the file version before it, never with a dedup pass
    assert gh.compare(str(path), second["id"])["older"] == file_rows[1]["id"]
    with pytest.raises(ValueError, match="deduplication pass"):
        gh.restore(str(path), rows[1]["id"], ON)


def test_labels_and_filter_groups_tell_the_sources_apart():
    for op in ("dedup_extraction", "dedup_refinement", "dedup_minimal", "dedup_auto_glossary", "dedup_single_pass",
               "dedup_image_glossary", "dedup_vision_ocr", "dedup_manga", "dedup_editor", "dedup_unified"):
        label = gh.operation_label(op)
        assert label.startswith("Dedup: ") and gh.OPERATION_FILTERS[label] == (op,)
        assert op in gh.OPERATION_FILTERS["Dedup: all"]
        assert op not in gh.OPERATION_FILTERS["File versions only"]
    assert gh.OPERATION_FILTERS["Glossary refinement"] == ("refinement",)
    assert gh.OPERATION_FILTERS["Minimal glossary pass"] == ("minimal_pass",)
    assert gh.version_title({"operation": "extraction"}) == "Glossary extraction"


def test_parallel_passes_lose_nothing_and_never_collide(tmp_path, monkeypatch):
    path = tmp_path / "book.csv"
    path.write_text(CSV, encoding="utf-8")
    monkeypatch.setattr(gh.time, "time", lambda: 1_700_000_000.123)  # every pass in the same millisecond
    threads, per_thread = 8, 12
    start = threading.Barrier(threads)

    def worker(n):
        start.wait()
        for i in range(per_thread):
            assert gh.record_dedup(str(path), BEFORE, AFTER, ON, operation="dedup_refinement",
                                   context=f"chunk {n}.{i}") is not None

    pool = [threading.Thread(target=worker, args=(n,)) for n in range(threads)]
    for thread in pool:
        thread.start()
    for thread in pool:
        thread.join()
    rows = _history(path)
    ids = [r["id"] for r in rows]
    assert len(rows) == threads * per_thread and len(set(ids)) == len(ids)
    assert {r["context"] for r in rows} == {f"chunk {n}.{i}" for n in range(threads) for i in range(per_thread)}
    folder = Path(gh.history_dir(str(path)))
    assert all((folder / f"{version_id}.json.gz").is_file() for version_id in ids)
    assert not list(folder.glob("*.tmp"))


def test_tracking_off_records_and_copies_nothing(tmp_path, monkeypatch):
    path = tmp_path / "book.csv"
    path.write_text(CSV, encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "missing_config.json"))
    import app_paths
    monkeypatch.setattr(app_paths, "config_file_path", lambda: str(tmp_path / "no_config.json"))
    monkeypatch.setattr(copy, "deepcopy", lambda *_a, **_k: pytest.fail("copied with tracking off"))
    assert gh.dedup_snapshot(str(path), BEFORE) is None
    assert gh.record_dedup(str(path), BEFORE, AFTER, operation="dedup_extraction") is None
    assert gh.record_dedup(str(path), BEFORE, AFTER, {gh.SETTING: False}, operation="dedup_extraction") is None
    calls = []
    assert gh.run_dedup(lambda e: calls.append(e) or AFTER, BEFORE, str(path), operation="dedup_refinement") == AFTER
    assert calls == [BEFORE]
    assert not os.path.exists(gh.history_dir(str(path)))


def test_the_saved_config_turns_it_on_for_runs_without_a_config(tmp_path, tracking_on):
    path = tmp_path / "book.csv"
    assert gh.dedup_tracking(str(path))
    after = gh.run_dedup(lambda e: e[:1], BEFORE, str(path), operation="dedup_extraction", context="batch 1/1")
    assert after == BEFORE[:1]
    assert [r["context"] for r in _history(path)] == ["batch 1/1"]


def test_never_raises_into_the_caller(tmp_path):
    assert gh.record_dedup(str(tmp_path / "g.csv"), BEFORE, object(), ON, operation="dedup_extraction") is None
    assert gh.record_dedup("", BEFORE, AFTER, ON) is None


def test_the_limit_keeps_file_versions_and_dedup_passes_apart(tmp_path):
    path = tmp_path / "book.csv"
    config = {gh.SETTING: True, gh.MAX_SETTING: 2}
    for n in range(3):
        path.write_text(CSV + f"term,T{n},T{n},\n", encoding="utf-8")
        gh.record(str(path), "editor_save", config)
    for n in range(5):
        gh.record_dedup(str(path), BEFORE, AFTER, config, operation="dedup_extraction", context=f"batch {n}")
    rows = _history(path)
    assert [r["context"] for r in rows if gh.is_dedup(r)] == ["batch 4", "batch 3"]
    assert len([r for r in rows if not gh.is_dedup(r)]) == 2


def test_glossary_file_for_picks_the_file_the_editor_opens(tmp_path):
    json_path = tmp_path / "Book_glossary.json"
    assert gh.glossary_file_for(str(json_path)) == str(tmp_path / "Book_glossary.csv")  # nothing written yet
    assert gh.glossary_file_for(str(json_path), prefer_csv=False) == str(json_path)
    json_path.write_text("[]", encoding="utf-8")
    assert gh.glossary_file_for(str(json_path)) == str(json_path)  # only the JSON exists
    (tmp_path / "Book_glossary.csv").write_text(CSV, encoding="utf-8")
    assert gh.glossary_file_for(str(json_path)) == str(tmp_path / "Book_glossary.csv")
    assert gh.glossary_file_for(str(tmp_path / "glossary.csv")) == str(tmp_path / "glossary.csv")


# ---------------------------------------------------------------------------------------------- hooked sources
def test_skip_duplicate_entries_records_the_pass_it_is_given(tmp_path, tracking_on):
    import extract_glossary_from_epub as eg
    output = tmp_path / "Book_glossary.json"
    result = eg.skip_duplicate_entries([dict(e) for e in BEFORE], glossary_path=str(output),
                                       history_operation="dedup_extraction", history_context="batch 1/1 dedup")
    assert len(result) < len(BEFORE)
    # recorded for the CSV the run saves beside the JSON (the file the Glossary Editor opens)
    rows = _history(tmp_path / "Book_glossary.csv")
    assert [(r["operation"], r["context"], r["entries_before"]) for r in rows] == [
        ("dedup_extraction", "batch 1/1 dedup", 3)]
    # a call without history_operation records nothing
    eg.skip_duplicate_entries([dict(e) for e in BEFORE], glossary_path=str(output))
    assert len(_history(tmp_path / "Book_glossary.csv")) == 1


class _Splitter:
    @staticmethod
    def count_tokens(text):
        return len(str(text or ""))

    @staticmethod
    def split_chapter(text, available_tokens, filename=None):
        return [(text, 1, 1)]


def test_refinement_records_each_parallel_type_dedup_and_the_final_merge(monkeypatch, tmp_path, tracking_on):
    import csv
    import io
    from glossary_refinement import RefinementRunOptions, refine_glossary_entries
    for key, value in {"GLOSSARY_REFINEMENT_ENABLED": "1", "GLOSSARY_REFINEMENT_TYPE_MODE": "all",
                       "GLOSSARY_REFINEMENT_SKIP_DEDUPE": "0", "GLOSSARY_REFINEMENT_USER_PROMPT": "",
                       "GLOSSARY_CUSTOM_FIELDS": "[]", "BATCH_TRANSLATION": "1", "BATCH_SIZE": "4"}.items():
        monkeypatch.setenv(key, value)
    entries = [{"type": t, "raw_name": f"{t}-{n}", "translated_name": f"{t} {n}"}
               for t in ("character", "term") for n in range(2)]
    threads = set()

    def send(messages, *_args, **_kwargs):
        threads.add(threading.get_ident())
        payload = messages[-1]["content"]
        rows = [row for row in csv.reader(io.StringIO(payload)) if len(row) >= 3 and row[0] != "type"]
        return payload + "\n" + ",".join(rows[0][:3]), "stop", None  # the model repeats one entry

    def parse(payload):
        return [dict(zip(("type", "raw_name", "translated_name"), row))
                for row in csv.reader(io.StringIO(payload)) if len(row) >= 3 and row[0] != "type"]

    def dedupe(values):
        seen, kept = set(), []
        for entry in values:
            if entry["raw_name"] not in seen:
                seen.add(entry["raw_name"])
                kept.append(entry)
        return kept

    glossary = tmp_path / "Book_glossary.csv"
    result = refine_glossary_entries(
        entries, client=None, temp=0.1, mtoks=4096, check_stop=lambda: False, chapter_splitter=_Splitter(),
        available_tokens=100000, chunk_timeout=None, parse_response_fn=parse, dedupe_fn=dedupe,
        custom_entry_types_fn=lambda: {"character": {"enabled": True}, "term": {"enabled": True}},
        send_fn=send, progress_file=str(tmp_path / "progress.json"), output_path=str(glossary), log=lambda _m: None,
        options=RefinementRunOptions(chunking_mode="separate", force=True))
    assert sorted(e["raw_name"] for e in result) == sorted(e["raw_name"] for e in entries)
    rows = _history(glossary)
    assert {r["operation"] for r in rows} == {"dedup_refinement"}
    contexts = sorted(r["context"] for r in rows)
    # each chunk is its own version (its input rows -> what the model returned), then each type's dedup
    # and the final cross-type merge
    assert contexts == ["Glossary refinement – character chunk 1/1 (2 entries)",
                        "Glossary refinement – character entries dedup (1 chunk(s) of 2 entries)",
                        "Glossary refinement – final merge dedup (character, term)",
                        "Glossary refinement – term chunk 1/1 (2 entries)",
                        "Glossary refinement – term entries dedup (1 chunk(s) of 2 entries)"]
    assert sorted(r.get("chunk", "") for r in rows) == ["", "", "", "1/1", "1/1"]
    assert "Dedup · Refinement character chunk 1/1 (2 entries)" in {r["label"] for r in rows}
    type_pass = next(r for r in rows if r["context"].startswith("Glossary refinement – character entries"))
    assert (type_pass["entries_before"], type_pass["entries"], type_pass["removed"]) == (3, 2, 1)


def test_auto_glossary_dedup_is_recorded_for_its_glossary_csv(tmp_path, tracking_on, monkeypatch):
    import GlossaryManager as gm
    monkeypatch.setattr(gm, "is_stop_requested", lambda: False)
    lines = ["type,raw_name,translated_name", "character,Alice,Alys", "character,Alice,Alicia", "term,Mana,Manna"]
    out = gm._deduplicate_glossary_with_fuzzy(lines, 0.9, history=gm._dedup_history_for(str(tmp_path), "dedup (single request)"))
    assert len(out) == 3
    rows = _history(tmp_path / "glossary.csv")
    assert [(r["operation"], r["context"]) for r in rows] == [
        ("dedup_auto_glossary", "Translation auto-glossary (Minimal) – dedup (single request)")]
    with gm.dedup_history_target(str(tmp_path / "Book_glossary.csv"), "dedup_minimal", "Minimal glossary pass"):
        assert gm._dedup_history_for(str(tmp_path / "minimal_pass"), "x") == (
            str(tmp_path / "Book_glossary.csv"), "dedup_minimal", "Minimal glossary pass – x")
    assert gm._dedup_history_for(str(tmp_path), "x")[1] == "dedup_auto_glossary"


def test_editor_remove_duplicates_is_recorded(tmp_path, tracking_on):
    import glossary_document
    path = tmp_path / "Book_glossary.csv"
    path.write_text(CSV, encoding="utf-8")
    result = glossary_document.remove_duplicate_entries([dict(e) for e in BEFORE], str(path), None, False)
    assert len(result) < len(BEFORE)
    rows = _history(path)
    assert [(r["operation"], r["context"]) for r in rows] == [("dedup_editor", "Glossary Editor – Remove Duplicates")]


def test_unified_glossary_merge_is_recorded(tmp_path, tracking_on):
    import unified_glossary
    target = tmp_path / "unified.csv"
    merged = unified_glossary._recorded_dedupe("merge", [dict(BEFORE[1])], [dict(BEFORE[0]), dict(BEFORE[2])],
                                               str(target), lambda _m: None, "Unified glossary [ko] – merge dedup")
    assert len(merged) == 2
    row = _history(target)[0]
    assert (row["operation"], row["context"], row["entries_before"]) == (
        "dedup_unified", "Unified glossary [ko] – merge dedup", 3)


def test_tall_image_chunk_merge_is_recorded(tmp_path, monkeypatch, tracking_on):
    import image_translator
    monkeypatch.setenv("SINGLE_API_IMAGE_CHUNKS", "0")
    monkeypatch.setattr(image_translator, "split_tall_image_for_glossary",
                        lambda *_a, **_k: ((10, 3000), [(0, 1500), (1500, 3000)], ["a", "b"]))
    answer = json.dumps([{"type": "character", "raw_name": "Alice", "translated_name": "Alys"}])
    response = image_translator.send_image_glossary_request(
        lambda _messages, _b64: answer, [{"role": "user", "content": "x"}], str(tmp_path / "page1.png"), "",
        log=lambda _m: None, history_path=str(tmp_path / "images_glossary.json"))
    assert len(json.loads(response)) == 1
    row = _history(tmp_path / "images_glossary.csv")[0]
    assert (row["operation"], row["context"]) == ("dedup_image_glossary",
                                                  "Image glossary – page1.png chunk merge dedup (2 chunks)")


@pytest.mark.parametrize(("module", "operation"), [
    ("TransateKRtoEN.py", "dedup_single_pass"), ("translation_pipeline.py", "dedup_image_glossary"),
    ("image_translator.py", "dedup_vision_ocr"), ("manga_runner.py", "dedup_manga"),
])
def test_the_other_runs_pass_their_operation(module, operation):
    """Single Pass, the image glossary, Vision OCR and manga hand skip_duplicate_entries their operation and
    a context (the recording itself is test_skip_duplicate_entries_records_the_pass_it_is_given)."""
    text = (SRC / module).read_text(encoding="utf-8")
    assert f'history_operation="{operation}"' in text


# ---------------------------------------------------------------------------------------------- desktop window
def test_desktop_window_shows_passes_stops_chunks_and_filters_what(tmp_path, monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLineEdit, QWidget
    import types
    import GlossaryManager_GUI
    import glossary_history_dialog as ghd

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ghd, "_save_config", lambda gm: None)
    path = tmp_path / "book.csv"
    path.write_text(CSV, encoding="utf-8")
    gh.catch_up(str(path), ON)
    gh.record_dedup(str(path), BEFORE[:1], BEFORE[:2], ON, operation="dedup_refinement",
                    context="Glossary refinement – character chunk 2/3 (40 entries)", chunk="2/3")
    gh.record_stop(str(path), BEFORE[:1], BEFORE, ON, operation="stop_extraction", source="Glossary extraction",
                   where="after batch 3/10", reason="graceful stop")
    gh.record_dedup(str(path), BEFORE, AFTER, ON, operation="dedup_extraction",
                    context="Glossary extraction – batch 2/5 dedup (parallel requests)")
    owner = QWidget()
    gm = types.SimpleNamespace(config=dict(ON), editor_file_entry=QLineEdit(str(path)), logs=[])
    gm.append_log = gm.logs.append
    gm._create_styled_checkbox = types.MethodType(GlossaryManager_GUI.GlossaryManagerMixin._create_styled_checkbox, gm)
    dialog = ghd.GlossaryHistoryDialog(gm, owner, str(path))
    try:
        def whats():
            return [dialog.version_tree.topLevelItem(i).text(1) for i in range(dialog.version_tree.topLevelItemCount())]

        newest = dialog.version_tree.topLevelItem(0)
        # one line, every fact once; the tooltip and the header keep the whole context
        assert whats() == ["Dedup · Extraction batch 2/5 (parallel)", "Stop · Extraction after batch 3/10 (graceful)",
                           "Dedup · Refinement character chunk 2/3 (40 entries)", "Tracking started"]
        assert "Glossary extraction – batch 2/5 dedup (parallel requests)" in newest.toolTip(1)
        assert "3 → 2 entries in this pass" in newest.toolTip(1)
        assert dialog.compare_label.text().startswith("Before → after the deduplication pass")
        assert "Glossary extraction – batch 2/5 dedup (parallel requests)" in dialog.compare_label.text()
        assert not dialog.restore_btn.isEnabled()  # not a saved file
        assert dialog.entry_tree.topLevelItemCount() == 1 and dialog.entry_tree.topLevelItem(0).text(3) == "Alicia"
        # the stop: the glossary when the run started -> what it left behind; not restorable either
        dialog.version_tree.clearSelection()
        dialog.version_tree.topLevelItem(1).setSelected(True)
        assert dialog.compare_label.text().startswith("The glossary when the run started → at the stop")
        assert not dialog.restore_btn.isEnabled() and dialog.entry_tree.topLevelItemCount() == 2
        # the What filter: live, every word, together with the kind filter
        dialog.what_filter.setText("chunk 2/3")
        assert whats() == ["Dedup · Refinement character chunk 2/3 (40 entries)"]
        dialog.what_filter.setText("STOP graceful")
        assert whats() == ["Stop · Extraction after batch 3/10 (graceful)"]
        dialog.what_filter.setText("parallel requests")  # the full context matches too
        assert whats() == ["Dedup · Extraction batch 2/5 (parallel)"]
        dialog.what_filter.setText("extraction")
        dialog.operation_combo.setCurrentText("Stops: all")
        assert whats() == ["Stop · Extraction after batch 3/10 (graceful)"]
        dialog.what_filter.clear()
        dialog.operation_combo.setCurrentText("Dedup: chunks only")
        assert whats() == ["Dedup · Refinement character chunk 2/3 (40 entries)"]
        dialog.operation_combo.setCurrentText("Hide chunk versions")
        assert len(whats()) == 3 and not any("chunk" in what for what in whats())
        dialog.operation_combo.setCurrentText("File versions only")
        assert whats() == ["Tracking started"] and dialog.restore_btn.isEnabled()
        dialog.operation_combo.setCurrentText("Dedup: Extraction")
        assert dialog.version_tree.topLevelItemCount() == 1
    finally:
        dialog.close()
        dialog.deleteLater()
        owner.deleteLater()
        app.processEvents()
