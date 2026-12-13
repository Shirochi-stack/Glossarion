# -*- coding: utf-8 -*-
"""Editable placeholder conditions (owner 2026-12-13: "i was referring to having conditional placeholder prompt
configuration here", the Placeholder Text dialog; asked for both editable conditions and the live status).

A placeholder is active while all of its conditions hold. They are stored with the texts in
glossary_placeholder_texts (GLOSSARY_PLACEHOLDER_TEXTS) under "@conditions"; with none stored every prompt is
as before (tests/test_glossary_placeholder_texts.py pins those)."""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import extract_glossary_from_epub as eg  # noqa: E402

NO_SURNAMES = {
    "character": {"enabled": True, "has_gender": True},
    "term": {"enabled": True, "has_gender": False},
    "surnames": {"enabled": False, "has_gender": False},
}
WITH_SURNAMES = copy.deepcopy(NO_SURNAMES)
WITH_SURNAMES["surnames"]["enabled"] = True


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for key in list(os.environ):
        if key.startswith("GLOSSARY_"):
            monkeypatch.delenv(key, raising=False)
    for key, sub in (("GLOSSARION_APP_DIR", "app"), ("GLOSSARION_LIBRARY_DIR", "lib"), ("OUTPUT_DIRECTORY", "out")):
        (tmp_path / sub).mkdir()
        monkeypatch.setenv(key, str(tmp_path / sub))


def _env(monkeypatch, *, types=NO_SURNAMES, fields=(), conditions=None, texts=None, **extra):
    monkeypatch.setenv("GLOSSARY_CUSTOM_ENTRY_TYPES", json.dumps(types))
    monkeypatch.setenv("GLOSSARY_CUSTOM_FIELDS", json.dumps(list(fields)))
    data = dict(texts or {})
    if conditions is not None:
        data[eg.PLACEHOLDER_CONDITIONS_KEY] = conditions
    monkeypatch.setenv(eg.PLACEHOLDER_TEXTS_ENV, json.dumps(data, ensure_ascii=False))
    for key, value in extra.items():
        monkeypatch.setenv(key, value)


def _balanced(monkeypatch, prompt):
    monkeypatch.setenv("GLOSSARY_SYSTEM_PROMPT", prompt)
    return eg.build_prompt("")[0]


def _minimal(prompt):
    import GlossaryManager
    return GlossaryManager.build_minimal_system_prompt(prompt, "", *GlossaryManager.minimal_prompt_limits())


def test_built_in_conditions_are_the_old_rules():
    assert eg.placeholder_conditions("name_split_example", {}) == ["!description", "entry_type:surnames"]
    assert eg.placeholder_conditions("description_name_split_example", {}) == ["description", "entry_type:surnames"]
    assert eg.placeholder_conditions("example", {}) == ["!description"]
    assert eg.placeholder_conditions("gender_instruction", {}) == ["gender_types"]
    assert eg.placeholder_conditions("subject_tracking_instruction", {}) == ["gender_context"]
    assert eg.placeholder_conditions("surname_tracking_instruction", {}) == ["entry_type:surnames"]
    # the notes say the same as before the conditions were editable
    notes = {item["name"]: item["note"] for item in eg.editable_placeholders()}
    assert notes["name_split_example"] == (
        "Active when the description column is off (Balanced/Full: no 'description' in Custom Fields; Minimal: "
        "Include Description Column off) and an enabled Surnames entry type exists; its line is removed otherwise. "
        "An empty text removes the line. No tokens.")
    assert notes["surname_tracking_instruction"] == (
        "Glossary Refinement prompts: active when an enabled Surnames entry type exists; its line is removed "
        "otherwise. An empty text removes the line. No tokens.")


def test_stored_conditions_are_cleaned_and_the_relations_one_is_kept():
    raw = {eg.PLACEHOLDER_CONDITIONS_KEY: {
        "name_split_example": ["!description", "bogus", "entry_type:", "!entry_type: surnames", "!description"],
        "not_a_placeholder": ["description"],
        "relations_instruction": ["description"],
    }}
    stored = eg.stored_placeholder_conditions(raw)
    assert stored == {"name_split_example": ["!description", "!entry_type:surnames"],
                      "relations_instruction": ["description"]}
    assert eg.placeholder_conditions("relations_instruction", stored) == ["relations", "description"]
    assert eg.placeholder_conditions("name_split_example", {"name_split_example": []}) == []


def test_name_split_line_follows_edited_conditions(monkeypatch):
    prompt = "Rules:\n- {example}\n- {name_split_example}\nEnd"
    _env(monkeypatch)
    assert "Do NOT create a single combined" not in _balanced(monkeypatch, prompt)
    # the user drops the Surnames condition: the split example is back without a Surnames type
    _env(monkeypatch, conditions={"name_split_example": ["!description"]})
    assert "Do NOT create a single combined" in _balanced(monkeypatch, prompt)
    # no condition at all: active even with the description column on, where it was always removed
    _env(monkeypatch, fields=["description"], conditions={"name_split_example": []})
    built = _balanced(monkeypatch, prompt)
    assert "Do NOT create a single combined" in built and "{name_split_example}" not in built
    assert "{example}" not in built and "term,간편헤" not in built  # {example} keeps its own rule


def test_negated_entry_type_and_gender_context_conditions(monkeypatch):
    prompt = "A\n- {example}\nB"
    conditions = {"example": ["!entry_type:surnames"]}
    _env(monkeypatch, types=NO_SURNAMES, conditions=conditions)
    assert "term,간편헤" in _balanced(monkeypatch, prompt)
    _env(monkeypatch, types=WITH_SURNAMES, conditions=conditions)
    built = _balanced(monkeypatch, prompt)
    assert "term,간편헤" not in built and built.startswith("A\nB")
    _env(monkeypatch, conditions={"example": ["gender_context"]}, GLOSSARY_INCLUDE_GENDER_CONTEXT="0")
    assert "term,간편헤" not in _balanced(monkeypatch, prompt)
    _env(monkeypatch, conditions={"example": ["gender_context"]}, GLOSSARY_INCLUDE_GENDER_CONTEXT="1")
    assert "term,간편헤" in _balanced(monkeypatch, prompt)


def test_inline_and_gender_placeholders_follow_conditions(monkeypatch):
    prompt = "Write descriptions{description_in_language}.\n{gender_instruction}\nEnd"
    _env(monkeypatch, fields=["description"], conditions={"description_in_language": ["!entry_type:term"],
                                                          "gender_instruction": ["entry_type:surnames"]})
    built = _balanced(monkeypatch, prompt)
    assert "Write descriptions.\n" in built  # emptied inline, the sentence stays
    assert "The gender column applies only to" not in built
    _env(monkeypatch, fields=["description"], types=WITH_SURNAMES,
         conditions={"gender_instruction": ["entry_type:surnames"]})
    assert "The gender column applies only to character entries" in _balanced(monkeypatch, prompt)


def test_minimal_uses_its_own_description_toggle(monkeypatch):
    prompt = "Rules:\n- {name_split_example}\nEnd"
    _env(monkeypatch, conditions={"name_split_example": ["!description"]}, GLOSSARY_INCLUDE_DESCRIPTION="0")
    assert "Do NOT create a single combined" in _minimal(prompt)[0]
    _env(monkeypatch, conditions={"name_split_example": ["!description"]}, GLOSSARY_INCLUDE_DESCRIPTION="1")
    assert "Do NOT create a single combined" not in _minimal(prompt)[0]


def test_minimal_relations_condition_drops_instruction_and_column(monkeypatch):
    prompt = "Rules:\n{fields}\n- {relations_instruction}\nEnd"
    on = dict(GLOSSARY_ENABLE_RELATIONS_TRACKER="1", GLOSSARY_MINIMAL_INCLUDE_RELATIONS="1")
    _env(monkeypatch, **on)
    system, sink = _minimal(prompt)
    assert "{relations_instruction}" not in system and sink is not None
    _env(monkeypatch, conditions={"relations_instruction": ["gender_context"]},
         GLOSSARY_INCLUDE_GENDER_CONTEXT="0", **on)
    system, sink = _minimal(prompt)
    assert "{relations_instruction}" not in system and "relations" not in system.lower() and sink is None


def test_refinement_surname_tracking_follows_conditions(monkeypatch):
    import glossary_refinement
    _env(monkeypatch)
    assert glossary_refinement.surname_tracking_instruction_text(NO_SURNAMES) == ""
    _env(monkeypatch, conditions={"surname_tracking_instruction": []})
    assert glossary_refinement.surname_tracking_instruction_text(NO_SURNAMES)
    # the editor's unsaved texts and conditions
    unsaved = {"surname_tracking_instruction": "Track them.",
               eg.PLACEHOLDER_CONDITIONS_KEY: {"surname_tracking_instruction": ["!entry_type:surnames"]}}
    assert glossary_refinement.surname_tracking_instruction_text(NO_SURNAMES, unsaved) == "Track them."
    assert glossary_refinement.surname_tracking_instruction_text(WITH_SURNAMES, unsaved) == ""


def test_condition_status_names_what_is_missing():
    settings = {"GLOSSARY_CUSTOM_ENTRY_TYPES": NO_SURNAMES, "GLOSSARY_CUSTOM_FIELDS": [],
                "GLOSSARY_INCLUDE_DESCRIPTION": True}
    active, unmet = eg.placeholder_condition_status("name_split_example", mode="balanced", settings=settings)
    assert not active and unmet == ["entry_type:surnames"]
    active, unmet = eg.placeholder_condition_status("name_split_example", mode="minimal", settings=settings)
    assert unmet == ["!description", "entry_type:surnames"]
    assert eg.describe_placeholder_condition("entry_type:surnames", label=True) == "Surnames entry type is enabled"
    assert eg.describe_placeholder_condition("!entry_type:surnames") == "no enabled Surnames entry type exists"
    assert eg.placeholder_condition_status("name_split_example", settings=settings, conditions=[]) == (True, [])


# ── the dialog ───────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def gui(monkeypatch):
    from PySide6.QtWidgets import QApplication, QMainWindow, QWidget
    app = QApplication.instance() or QApplication([])
    from GlossaryManager_GUI import GlossaryManagerMixin
    import review_dialog
    monkeypatch.setattr(review_dialog, "confirm_prompt_profile_action", lambda *args: True)

    class Harness(GlossaryManagerMixin, QMainWindow):
        def __init__(self):
            super().__init__()
            self.config = {"custom_entry_types": copy.deepcopy(NO_SURNAMES), "custom_glossary_fields": []}
            self._screen = QApplication.primaryScreen().geometry()
            self.dialog = self

        def save_config(self, show_message=False):
            return True

        def append_log(self, text):
            pass

    window = Harness()
    window.pages = []
    for name in ("_setup_manual_glossary_tab", "_setup_auto_glossary_tab"):
        page = QWidget()
        getattr(window, name)(page)
        window.pages.append(page)
    yield window
    dialog = getattr(window, "_placeholder_text_dialog", None)
    if dialog is not None:
        try:
            dialog.hide()
            dialog.deleteLater()
        except RuntimeError:
            pass
    window.deleteLater()
    app.processEvents()


def _row_widgets(dialog):
    rows = dialog.placeholder_condition_rows
    return [rows.itemAt(i).widget() for i in range(rows.count())]


def test_dialog_edits_saves_and_resets_conditions(gui):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QComboBox, QPushButton
    dialog = gui._open_placeholder_text_dialog()
    combo = dialog.placeholder_combo
    combo.setCurrentIndex(combo.findData("name_split_example"))
    assert dialog.placeholder_conditions_now() == ["!description", "entry_type:surnames"]
    rows = _row_widgets(dialog)
    assert [row.findChild(QComboBox).currentText() for row in rows] == [
        "Description column is off", "Surnames entry type is enabled"]
    assert "Surnames entry type is enabled" in dialog.placeholder_live_status.text()
    assert combo.itemData(combo.currentIndex(), Qt.ForegroundRole).name() == "#808080"  # greyed: inactive

    rows[1].findChild(QPushButton).click()  # remove the Surnames condition
    assert dialog.placeholder_conditions_now() == ["!description"]
    assert "(unsaved changes)" in dialog.placeholder_status.text()
    assert "Minimal: active" in dialog.placeholder_live_status.text()  # Include Description Column is off
    assert "Surnames" not in dialog.placeholder_note.text()
    dialog.placeholder_buttons["save"].click()
    stored = gui.config["glossary_placeholder_texts"]
    assert stored == {"@conditions": {"name_split_example": ["!description"]}}
    assert json.loads(os.environ[eg.PLACEHOLDER_TEXTS_ENV]) == stored
    assert combo.itemData(combo.currentIndex(), Qt.ForegroundRole).name() == "#ffffff"

    dialog.placeholder_add_condition_button.click()  # never the opposite of one already there
    added = dialog.placeholder_conditions_now()
    assert len(added) == 2 and "description" not in added
    _row_widgets(dialog)[0].findChild(QComboBox).setCurrentIndex(
        _row_widgets(dialog)[0].findChild(QComboBox).findData("gender_context"))
    assert dialog.placeholder_conditions_now()[0] == "gender_context"

    dialog.placeholder_buttons["reset"].click()
    assert dialog.placeholder_conditions_now() == ["!description", "entry_type:surnames"]
    assert gui.config["glossary_placeholder_texts"] == {}


def test_relations_condition_is_locked_and_texts_keep_conditions(gui):
    from PySide6.QtWidgets import QComboBox, QPushButton
    gui.config["glossary_placeholder_texts"] = {
        "example": "My example", "@conditions": {"example": ["gender_context"]}}
    dialog = gui._open_placeholder_text_dialog()
    combo = dialog.placeholder_combo
    combo.setCurrentIndex(combo.findData("relations_instruction"))
    (row,) = _row_widgets(dialog)
    assert not row.findChild(QComboBox).isEnabled() and row.findChild(QPushButton) is None
    # saving another placeholder's text keeps the stored conditions
    combo.setCurrentIndex(combo.findData("description_example"))
    dialog.placeholder_editor.setPlainText("Described example")
    dialog.placeholder_buttons["save"].click()
    assert gui.config["glossary_placeholder_texts"] == {
        "example": "My example", "description_example": "Described example",
        "@conditions": {"example": ["gender_context"]}}
    assert gui._stored_placeholder_texts() == {"example": "My example", "description_example": "Described example"}
    dialog.placeholder_buttons["reset_all"].click()
    assert gui.config["glossary_placeholder_texts"] == {}


def test_refinement_line_has_the_placeholder_text_menu(gui):
    """Owner 2026-12-14: "my refinement prompt here is lacking the edit placeholder prompt menu, also its context
    menu text uses a blue font instead of white"."""
    from PySide6.QtWidgets import QLineEdit, QWidget
    page = QWidget()
    gui._setup_glossary_refinement_tab(page)
    (line,) = [w for w in page.findChildren(QLineEdit) if "{surname_tracking_instruction}" in w.text()]
    menu = gui._placeholder_line_menu(line)
    try:
        texts = [a.text().replace("&", "") for a in menu.actions() if not a.isSeparator()]
        assert texts[-1] == "Edit placeholder text…"
        assert "QMenu::item { color: white; }" in menu.styleSheet()
        menu.actions()[-1].trigger()
        assert gui._placeholder_text_dialog.windowTitle() == "Placeholder Text"
    finally:
        menu.deleteLater()
        page.deleteLater()