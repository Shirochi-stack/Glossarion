"""Ignore QA failure / Unignore (Progress Manager, 2026-12-17).

An ignored QA failure keeps ``status: "qa_failed"`` and every QA field and adds
``qa_ignored: true``. While the flag is set the chapter shows pink as
"QA Failed (ignored)", counts as completed, and translation / QA-failure retries
skip it. Unignore drops only the flag; a passing QA scan, a new translation of
the chapter or Remove QA Failed Mark end the ignore.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")  # never log requests into src/

import progress_actions as pa  # noqa: E402
import progress_core as pc  # noqa: E402

ISSUE = "korean_text_found_12_chars"
PREVIEW = {ISSUE: "남은 한국어 문장"}


def _qa_failed(num, output_file, **extra):
    entry = {
        "actual_num": num,
        "content_hash": f"hash-{num}",
        "output_file": output_file,
        "status": "qa_failed",
        "last_updated": 1.0,
        "qa_issues": True,
        "qa_timestamp": 1.0,
        "qa_issues_found": [ISSUE],
        "qa_issue_previews": dict(PREVIEW),
        "duplicate_confidence": 0,
    }
    entry.update(extra)
    return entry


def _progress():
    return {
        "chapters": {
            "1": _qa_failed(1, "response_001.html"),
            "2": _qa_failed(2, "response_002.html"),
            "3": {"actual_num": 3, "content_hash": "hash-3", "output_file": "response_003.html",
                  "status": "completed", "last_updated": 1.0},
            "4": {"actual_num": 4, "content_hash": "hash-4", "output_file": "response_004.html",
                  "status": "failed", "last_updated": 1.0},
        },
        "chapter_chunks": {},
        "version": "2.1",
    }


def _rows(prog, keys):
    return [
        {"progress_key": key, "output_file": prog["chapters"][key]["output_file"],
         "status": prog["chapters"][key]["status"], "num": int(key)}
        for key in keys
    ]


def _write(tmp_path, prog):
    path = tmp_path / "translation_progress.json"
    path.write_text(json.dumps(prog), encoding="utf-8")
    return path


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# progress_core: flag, display status, vocabulary, counts
# ---------------------------------------------------------------------------


def test_flag_counts_only_on_a_qa_failed_entry():
    assert pc.progress_entry_is_qa_ignored(_qa_failed(1, "a.html", qa_ignored=True))
    assert not pc.progress_entry_is_qa_ignored(_qa_failed(1, "a.html"))
    # a stale flag on a passing chapter is not an ignored QA failure
    assert not pc.progress_entry_is_qa_ignored({"status": "completed", "qa_ignored": True})
    assert not pc.progress_entry_is_qa_ignored(None)


def test_vocabulary_is_pink_and_counts_as_completed():
    icon, label, colour = pc.STATUS_VOCAB["qa_ignored"]
    assert label == "QA Failed (ignored)"
    assert colour == "#f9a8d4"
    assert pc.progress_status_color("qa_ignored") == "#f9a8d4"
    assert "qa_ignored" in pc.STATUS_GROUPS["completed"]
    assert "qa_ignored" not in pc.STATUS_GROUPS["failed"]


def test_display_status_and_row_keep_the_qa_message():
    owner = pc.ProgressOwner({})
    entry = _qa_failed(1, "response_001.html", qa_ignored=True)
    info = {"num": 1, "status": "qa_failed", "output_file": "response_001.html",
            "original_filename": "001.xhtml", "opf_position": 0, "info": entry}
    assert owner._progress_display_status(info, {}) == "qa_ignored"
    text, status = owner._progress_list_display_text(info, {}, 20, 25)
    assert status == "qa_ignored"
    assert "🙈 QA Failed (ignored)" in text
    assert ISSUE in text and PREVIEW[ISSUE] in text
    plain = dict(info, info=_qa_failed(1, "response_001.html"))
    assert owner._progress_display_status(plain, {}) == "qa_failed"

    row = pc.present_row(owner, info, {"prog": {"chapters": {"1": entry}}})
    assert row.status == "qa_ignored" and row.color == "#f9a8d4"
    assert row.label == "QA Failed (ignored)"
    assert row.qa_issues and ISSUE in row.qa_issues[0]


def test_statistics_count_an_ignored_failure_as_completed():
    owner = pc.ProgressOwner({})
    rows = [
        {"num": 1, "status": "qa_failed", "output_file": "a.html", "info": _qa_failed(1, "a.html", qa_ignored=True)},
        {"num": 2, "status": "qa_failed", "output_file": "b.html", "info": _qa_failed(2, "b.html")},
        {"num": 3, "status": "completed", "output_file": "c.html", "info": {"status": "completed"}},
    ]
    stats = owner._progress_statistics({"chapter_display_info": rows, "prog": {}})
    total, _chunks, completed, _merged, _in_progress, _pending, _missing, failed, _skipped, _mode = stats
    assert (total, completed, failed) == (3, 2, 1)
    initial = owner._progress_initial_statistics({}, rows, [], data={"prog": {}})
    assert (initial[2], initial[7]) == (2, 1)
    # the pink "QA ignored" legend item: its own count, still inside Completed
    assert pc.STATUS_GROUPS["qa_ignored"] == ("qa_ignored",)
    assert pc.progress_qa_ignored_count(owner, rows, {"prog": {}}) == 1
    summary = pc.compute_stats(owner, {"chapter_display_info": rows, "prog": {}})
    assert (summary.completed, summary.qa_ignored, summary.failed) == (2, 1, 1)


# ---------------------------------------------------------------------------
# progress_actions: Ignore QA failure / Unignore on a multi-row selection
# ---------------------------------------------------------------------------


def test_plan_takes_only_qualifying_rows():
    prog = _progress()
    rows = _rows(prog, ["1", "2", "3", "4"])
    assert [r["progress_key"] for r in pa.plan_qa_ignore(prog, rows, True)] == ["1", "2"]
    assert pa.plan_qa_ignore(prog, rows, False) == []
    prog["chapters"]["1"]["qa_ignored"] = True
    assert [r["progress_key"] for r in pa.plan_qa_ignore(prog, rows, True)] == ["2"]
    assert [r["progress_key"] for r in pa.plan_qa_ignore(prog, rows, False)] == ["1"]
    chunk_row = dict(rows[1], is_chunk_progress=True)
    assert pa.plan_qa_ignore(prog, [chunk_row], True) == []


def test_ignore_then_unignore_round_trips_exactly(tmp_path):
    prog = _progress()
    path = _write(tmp_path, prog)
    before = copy.deepcopy(prog)
    rows = _rows(prog, ["1", "2", "3", "4"])

    result = pa.set_qa_ignored(str(path), rows, True)
    assert result["changed"] == 2
    after = _read(path)
    for key in ("1", "2"):
        entry = after["chapters"][key]
        assert entry["qa_ignored"] is True
        assert entry["status"] == "qa_failed"
        assert entry["qa_issues_found"] == [ISSUE]
        assert entry["qa_issue_previews"] == PREVIEW
    # the other statuses in the selection are untouched
    assert after["chapters"]["3"] == before["chapters"]["3"]
    assert after["chapters"]["4"] == before["chapters"]["4"]
    assert "Ignored the QA failure of 2 chapter(s)" in pa.qa_ignore_message(result, True)

    result = pa.set_qa_ignored(str(path), _rows(after, ["1"]), False)
    assert result["changed"] == 1
    restored = _read(path)
    expected = copy.deepcopy(before["chapters"]["1"])
    got = dict(restored["chapters"]["1"])
    got.pop("last_updated")
    expected.pop("last_updated")
    assert got == expected
    assert restored["chapters"]["2"]["qa_ignored"] is True


def test_ignore_reaches_every_entry_of_the_same_output(tmp_path):
    prog = _progress()
    prog["chapters"]["special_1"] = _qa_failed(1, "response_001.html")
    path = _write(tmp_path, prog)
    pa.set_qa_ignored(str(path), _rows(prog, ["1"]), True)
    after = _read(path)
    assert after["chapters"]["1"]["qa_ignored"] and after["chapters"]["special_1"]["qa_ignored"]


def test_remove_qa_failed_mark_also_ends_the_ignore(tmp_path):
    prog = _progress()
    prog["chapters"]["1"]["qa_ignored"] = True
    path = _write(tmp_path, prog)
    targets = pa.plan_remove_qa_marks(prog, _rows(prog, ["1"]))
    pa.remove_qa_marks(str(path), str(tmp_path), targets)
    entry = _read(path)["chapters"]["1"]
    assert entry["status"] == "completed" and "qa_ignored" not in entry


def test_row_actions_offer_ignore_and_unignore_only_when_they_apply(tmp_path):
    prog = _progress()
    prog["chapters"]["2"]["qa_ignored"] = True
    owner = pc.ProgressOwner({})
    data = {"prog": prog, "output_dir": str(tmp_path)}
    rows = _rows(prog, ["1", "2", "3"])
    assert "ignore_qa" in pa.row_actions(owner, data, rows[0])
    assert "unignore_qa" not in pa.row_actions(owner, data, rows[0])
    assert "unignore_qa" in pa.row_actions(owner, data, rows[1])
    actions = pa.row_actions(owner, data, rows[2])
    assert "ignore_qa" not in actions and "unignore_qa" not in actions
    both = pa.row_actions(owner, data, rows[2], rows)
    assert "ignore_qa" in both and "unignore_qa" in both


# ---------------------------------------------------------------------------
# Translation run, QA retry pass and QA scanner
# ---------------------------------------------------------------------------


def test_translation_skips_an_ignored_chapter_while_its_output_exists(tmp_path):
    from TransateKRtoEN import ProgressManager

    progress = ProgressManager(str(tmp_path))
    (tmp_path / "response_001.html").write_text("<p>done</p>", encoding="utf-8")
    key = progress._get_chapter_key(1, output_file=None, chapter_obj=None, content_hash="hash-1")
    progress.prog["chapters"] = {key: _qa_failed(1, "response_001.html", qa_ignored=True)}
    needs, message, found = progress.check_chapter_status(0, 1, "hash-1", str(tmp_path))
    assert (needs, found) == (False, "response_001.html")
    assert "ignored" in message

    progress.prog["chapters"][key].pop("qa_ignored")
    needs, _message, _found = progress.check_chapter_status(0, 1, "hash-1", str(tmp_path))
    assert needs is True

    # without its output there is nothing to keep: translated again
    progress.prog["chapters"][key]["qa_ignored"] = True
    (tmp_path / "response_001.html").unlink()
    needs, _message, _found = progress.check_chapter_status(0, 1, "hash-1", str(tmp_path))
    assert needs is True


def test_a_new_translation_of_the_chapter_drops_the_ignore(tmp_path):
    from TransateKRtoEN import ProgressManager

    progress = ProgressManager(str(tmp_path))
    progress.prog["chapters"] = {"hash-1": _qa_failed(1, "response_001.html", qa_ignored=True)}
    progress.update(0, 1, "hash-1", "response_001.html", status="completed")
    entry = next(iter(progress.prog["chapters"].values()))
    assert entry["status"] == "completed" and "qa_ignored" not in entry


def test_qa_retry_pass_leaves_ignored_chapters_out(tmp_path):
    from translation_pipeline import TranslationPipelineMixin

    out = tmp_path / "out"
    out.mkdir()
    prog = _progress()
    prog["chapters"]["1"]["qa_ignored"] = True
    (out / "translation_progress.json").write_text(json.dumps(prog), encoding="utf-8")
    owner = TranslationPipelineMixin.__new__(TranslationPipelineMixin)
    owner._resolve_translation_output_dir = lambda _path: str(out)
    failures = TranslationPipelineMixin._collect_translation_qa_failures(owner, [str(tmp_path / "book.epub")])
    keys = sorted(f["progress_key"] for f in failures)
    assert keys == ["2", "4"]


def test_qa_scan_keeps_the_ignore_while_failing_and_clears_it_when_passing(tmp_path):
    from scan_html_folder import update_new_format_progress

    prog = {"chapters": {"1": _qa_failed(1, "response_001.html", qa_ignored=True)}}
    faulty = [{"filename": "response_001.html", "chapter_num": 1, "issues": [ISSUE],
               "qa_issue_previews": dict(PREVIEW)}]
    update_new_format_progress(prog, faulty, [], lambda _m: None, str(tmp_path))
    entry = prog["chapters"]["1"]
    assert entry["status"] == "qa_failed" and entry["qa_ignored"] is True

    resolved = [{"filename": "response_001.html", "chapter_num": 1}]
    update_new_format_progress(prog, [], resolved, lambda _m: None, str(tmp_path))
    entry = prog["chapters"]["1"]
    assert entry["status"] == "completed" and "qa_ignored" not in entry


# ---------------------------------------------------------------------------
# PySide6 Progress Manager: the pink "QA ignored" legend item
# ---------------------------------------------------------------------------


def test_pyside6_legend_shows_and_cycles_the_ignored_rows(tmp_path):
    pytest.importorskip("PySide6")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from parity import progress_legacy as pl
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    source, _out, config = pl.epub_workspace(tmp_path)
    module = pl.current_rg()
    host = pl.make_host(module, dict(config))
    data = pl.open_progress_manager(host, source)
    container, dialog = data["container"], data["dialog"]
    try:
        def legend():
            return next(label for label in container.findChildren(QLabel)
                        if label.text().startswith("🙈 QA ignored:"))

        completed = next(label for label in container.findChildren(QLabel)
                         if label.text().startswith("✅ Completed:"))
        before = completed.text()
        assert not legend().isVisibleTo(container)  # hidden at 0, like Merged / Pending

        assert pl.context_action(module, data, "🙈 Ignore QA failure", lambda info: info.get("num") == 2)
        pl.pump(until=lambda: legend().isVisibleTo(container), timeout=5.0)
        assert legend().text() == "🙈 QA ignored: 1 | "
        assert "#f9a8d4" in legend().styleSheet()
        # still counted as Completed (one more than before)
        assert completed.text() == before.replace(before.split(": ")[1].split(" ")[0],
                                                  str(int(before.split(": ")[1].split(" ")[0]) + 1))

        listbox = data["listbox"]
        listbox.setCurrentRow(0)
        legend().mousePressEvent(None)  # clicking the legend item jumps to the next ignored row
        assert listbox.currentItem().data(Qt.UserRole + 2) == "qa_ignored"
    finally:
        pl.stop_live_refresh(data)
        dialog.hide()
        dialog.deleteLater()
        host.deleteLater()
        pl.pump(20, timeout=0.1)