"""Glossary change history (glossary_history): versions, entry and line diffs, filters, restore, hooks."""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import glossary_history as gh  # noqa: E402

ON = {gh.SETTING: True}

CSV_A = "type,raw_name,translated_name,gender\ncharacter,김철수,Kim Cheolsu,male\nterm,마나,Mana,\n"
CSV_B = ("type,raw_name,translated_name,gender\ncharacter,김철수,Kim Chulsoo,male\n"
         "character,이영희,Lee Younghee,female\n")


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="")


def test_off_by_default_records_nothing(tmp_path):
    path = tmp_path / "g.csv"
    _write(path, CSV_A)
    assert gh.record(str(path), "editor_save", {}) is None
    assert gh.catch_up(str(path), {}) is None
    assert not os.path.exists(gh.history_dir(str(path)))


def test_versions_and_entry_diff(tmp_path):
    path = tmp_path / "g.csv"
    _write(path, CSV_A)
    first = gh.set_enabled(dict(ON), True, str(path))
    assert first["operation"] == "baseline" and first["added"] == 2
    assert gh.record(str(path), "editor_save", ON) is None  # unchanged: not stored twice
    _write(path, CSV_B)
    second = gh.record(str(path), "editor_save", ON)
    assert (second["added"], second["removed"], second["modified"]) == (1, 1, 1)
    rows = gh.versions(str(path))
    assert [r["id"] for r in rows] == [second["id"], first["id"]]  # newest first
    assert rows[0]["label"] == "Saved in the Glossary Editor"

    result = gh.compare(str(path), second["id"])
    by_kind = {c["kind"]: c for c in result["changes"]}
    modified = by_kind["modified"]
    assert modified["raw"] == "김철수" and modified["old_translated"] == "Kim Cheolsu"
    assert ("translated_name", "Kim Cheolsu", "Kim Chulsoo") in modified["fields"]
    assert by_kind["removed"]["raw"] == "마나" and by_kind["added"]["type"] == "character"

    kinds = [row["kind"] for row in result["lines"]]
    assert kinds[0] == "hunk" and "added" in kinds and "removed" in kinds
    added = [row for row in result["lines"] if row["kind"] == "added"]
    assert added[0]["new"] == 2 and added[0]["old"] is None


def test_filters(tmp_path):
    old = [{"type": "character", "raw_name": "A", "translated_name": "Ay"},
           {"type": "term", "raw_name": "B", "translated_name": "Bee"}]
    new = [{"type": "character", "raw_name": "A", "translated_name": "Aye", "gender": "female"},
           {"type": "term", "raw_name": "C", "translated_name": "Sea"}]
    changes = gh.diff_entries(old, new)
    assert gh.change_counts(changes) == {"added": 1, "removed": 1, "modified": 1}
    assert [c["raw"] for c in gh.filter_changes(changes, kinds=["added", "removed"])] == ["B", "C"]
    assert [c["raw"] for c in gh.filter_changes(changes, types_=["Character"])] == ["A"]
    assert [c["raw"] for c in gh.filter_changes(changes, query="sea")] == ["C"]
    assert [c["raw"] for c in gh.filter_changes(changes, query="ay")] == ["A"]  # old value matches too
    assert [c["raw"] for c in gh.filter_changes(changes, field="gender")] == ["A"]
    assert gh.entry_types(changes) == ["character", "term"]
    assert "gender" in gh.changed_fields(changes)
    text = gh.changes_as_text(changes)
    assert "~ [character] A: Ay -> Aye" in text and "gender:  -> female" in text


def test_repeated_names_and_dict_glossaries():
    changes = gh.diff_entries([{"raw_name": "X"}, {"raw_name": "X", "translated_name": "1"}],
                              [{"raw_name": "X"}])
    assert [(c["kind"], c["key"]) for c in changes] == [("removed", "X #2")]
    changes = gh.diff_entries({"entries": {"A": "a"}}, {"entries": {"A": "b", "C": "c"}})
    assert sorted(c["kind"] for c in changes) == ["added", "modified"]


def test_limit_restore_and_clear(tmp_path):
    path = tmp_path / "g.json"
    config = {gh.SETTING: True, gh.MAX_SETTING: 2}
    for n in range(4):
        _write(path, f'[{{"raw_name": "A", "translated_name": "v{n}"}}]')
        gh.record(str(path), "editor_save", config)
    rows = gh.versions(str(path))
    assert len(rows) == 2 and len(list(Path(gh.history_dir(str(path))).glob("*.json.gz"))) == 2
    oldest = rows[-1]
    _write(path, '[{"raw_name": "A", "translated_name": "edited elsewhere"}]')
    restored = gh.restore(str(path), oldest["id"], config)
    assert restored["operation"] == "restore_version" and restored["note"] == oldest["id"]
    assert '"v2"' in path.read_text(encoding="utf-8")
    labels = [r["operation"] for r in gh.versions(str(path))]
    assert labels[:2] == ["restore_version", "outside"]  # the edit made elsewhere was kept first
    gh.clear(str(path))
    assert gh.versions(str(path)) == []


def test_compare_with_the_current_file(tmp_path):
    path = tmp_path / "g.csv"
    _write(path, CSV_A)
    gh.catch_up(str(path), ON)
    _write(path, CSV_B)
    result = gh.compare(str(path), "current")
    assert gh.change_counts(result["changes"]) == {"added": 1, "removed": 1, "modified": 1}


def test_editor_saves_and_backups_feed_the_history(tmp_path):
    import glossary_document
    import glossary_files

    path = tmp_path / "book_glossary.csv"
    _write(path, CSV_A)
    config = {gh.SETTING: True, "glossary_auto_backup": True}
    doc = types.SimpleNamespace()
    glossary_document.reparse_glossary_file(doc, str(path), config)
    # a change made outside the editor is recorded before the editor's own backup
    _write(path, CSV_B)
    glossary_files.create_glossary_backup(str(path), doc.current_glossary_data, "before_save", config=config,
                                          append_log=lambda *_: None)
    assert [r["operation"] for r in gh.versions(str(path))] == ["baseline"]
    doc.current_glossary_data[0]["translated_name"] = "Kim C."
    assert glossary_document.save_document(doc, str(path), config)
    rows = gh.versions(str(path))
    assert rows[0]["operation"] == "editor_save" and rows[0]["modified"] >= 1


def test_extraction_is_recorded_even_without_auto_backups(tmp_path):
    import glossary_document

    path = tmp_path / "book_glossary.csv"
    _write(path, CSV_A)
    glossary_document.backup_extracted_glossary(str(tmp_path / "book_glossary.json"), complete=True,
                                                config={gh.SETTING: True, "glossary_auto_backup": False},
                                                append_log=lambda *_: None)
    assert [r["operation"] for r in gh.versions(str(path))] == ["extraction"]


@pytest.mark.parametrize("bad", ["", None])
def test_record_never_raises(bad):
    assert gh.record(bad, "editor_save", ON) is None


# ------------------------------------------------------------------------------------------ desktop window
@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _gm(path, config):
    from PySide6.QtWidgets import QLineEdit
    import GlossaryManager_GUI

    gm = types.SimpleNamespace(config=config, editor_file_entry=QLineEdit(str(path)), logs=[])
    gm.append_log = gm.logs.append
    gm._create_styled_checkbox = types.MethodType(GlossaryManager_GUI.GlossaryManagerMixin._create_styled_checkbox,
                                                  gm)
    return gm


def test_desktop_window_lists_versions_filters_and_restores(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QHBoxLayout, QMessageBox, QWidget
    import glossary_history_dialog as ghd

    monkeypatch.setattr(ghd, "_save_config", lambda gm: None)
    path = tmp_path / "g.csv"
    config = {gh.SETTING: False}
    _write(path, CSV_A)
    owner = QWidget()
    gm = _gm(path, config)
    bar = QHBoxLayout(owner)
    reloads = []
    ghd.add_editor_controls(gm, owner, bar, lambda: reloads.append(1))
    toggle = gm._diff_tracking_boxes[0]
    toggle.setChecked(True)  # turning it on records the open glossary as the baseline
    assert config[gh.SETTING] is True and [r["operation"] for r in gh.versions(str(path))] == ["baseline"]
    _write(path, CSV_B)
    gh.record(str(path), "editor_save", config)

    dialog = ghd.GlossaryHistoryDialog(gm, owner, str(path), lambda: reloads.append(1))
    try:
        assert dialog.version_tree.topLevelItemCount() == 2
        assert "tracking on" in dialog.version_count.text()
        assert dialog.entry_tree.topLevelItemCount() == 3  # +1 -1 ~1 against the baseline
        assert "12361f" not in dialog.file_view.toHtml()  # the file diff waits for its tab
        dialog.wrap_box.setChecked(True)
        assert dialog.entry_tree.wordWrap() and config[ghd.WRAP_SETTING] is True
        dialog.wrap_box.setChecked(False)
        dialog.tabs.setCurrentIndex(1)
        assert "+ Added (1)" in dialog.kind_buttons["added"].text()
        dialog.kind_buttons["modified"].setChecked(False)
        dialog.kind_buttons["removed"].setChecked(False)
        assert [dialog.entry_tree.topLevelItem(i).text(2) for i in range(dialog.entry_tree.topLevelItemCount())] \
            == ["이영희"]
        dialog.kind_buttons["modified"].setChecked(True)
        dialog.search.setText("chulsoo")
        dialog._search_timer.timeout.emit()  # the search runs after a pause in typing
        assert dialog.entry_tree.topLevelItemCount() == 1
        assert "Kim Cheolsu" in dialog.entry_tree.topLevelItem(0).text(3)
        assert "#12361f" in dialog.file_view.toHtml() or "12361f" in dialog.file_view.toHtml()
        dialog.operation_combo.setCurrentText("Extractions")
        assert dialog.version_tree.topLevelItemCount() == 0
        dialog.operation_combo.setCurrentText("All changes")

        # restore the baseline: the file goes back, the editor reloads, the history grows
        baseline = dialog.version_tree.topLevelItem(1)
        dialog.version_tree.clearSelection()
        baseline.setSelected(True)
        monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
        dialog._restore()
        assert path.read_text(encoding="utf-8") == CSV_A and reloads
        assert gh.versions(str(path))[0]["operation"] == "restore_version"

        gm._glossary_history_dialog = dialog
        dialog.show()
        toggle.setChecked(False)  # the open window follows the toolbar toggle
        assert config[gh.SETTING] is False and "tracking off" in dialog.version_count.text()
        assert toggle._checkmark_label.isHidden()
    finally:
        dialog.close()
        dialog.deleteLater()
        owner.deleteLater()
        qapp.processEvents()