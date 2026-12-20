"""Desktop: the Glossary Refinement tab's "Description tracker" toggle with its Characters / All / Custom entry-types
row (off and Characters by default, saved by Save All Settings), and the Interactive Images card's "Not a visible
thing" comment."""

import ast
import inspect
import sys
import textwrap
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QComboBox, QDialog, QPushButton  # noqa: E402

from test_prompt_profile_renaming import gui, qapp, saved  # noqa: E402,F401
import GlossaryManager_GUI as glossary_manager  # noqa: E402
import interactive_images_core as core  # noqa: E402


def _open_tab(gui):
    tab = QDialog(gui)
    gui._setup_glossary_refinement_tab(tab)
    return tab


def _save_callback(gui, tab, monkeypatch):
    manager_method = ast.parse(textwrap.dedent(inspect.getsource(glossary_manager.GlossaryManagerMixin.glossary_manager)))
    callback = next(node for node in ast.walk(manager_method)
                    if isinstance(node, ast.FunctionDef) and node.name == 'save_glossary_settings')
    namespace = dict(vars(glossary_manager), self=gui, dialog=tab)
    exec(compile(ast.Module(body=[callback], type_ignores=[]), '<save_glossary_settings>', 'exec'), namespace)
    monkeypatch.setitem(sys.modules, 'translator_gui', SimpleNamespace(CONFIG_FILE=str(gui.path)))
    return namespace['save_glossary_settings']


def test_the_toggle_and_its_entry_types_row_default_off_characters_and_save(gui, monkeypatch):
    tab = _open_tab(gui)
    try:
        checkbox = gui.glossary_description_tracker_checkbox
        row = gui.glossary_description_tracker_types_row
        assert checkbox.text() == "Description tracker" and not checkbox.isChecked()
        assert "previous_descriptions" in checkbox.toolTip()
        combo = row.findChild(QComboBox)
        assert [combo.itemText(i) for i in range(combo.count())] == ["Characters", "All", "Custom"]
        assert combo.currentText() == "Characters"
        configure = next(b for b in row.findChildren(QPushButton) if b.text() == "Configure…")
        assert not configure.isVisibleTo(row)            # Custom types only for Custom
        assert not row.isEnabled()                       # greyed while the toggle is off
        # usable while refinement itself is off (the tracker also feeds Interactive Images)
        assert not gui.glossary_refinement_enabled_checkbox.isChecked()
        checkbox.setChecked(True)
        assert row.isEnabled() and checkbox.isEnabled()
        combo.setCurrentIndex(2)
        assert configure.isVisibleTo(row)
        gui.glossary_description_tracker_custom_types_var = ['terms']
        _save_callback(gui, tab, monkeypatch)()
        stored = saved(gui)
        assert stored['glossary_description_tracker'] is True
        assert stored['glossary_description_tracker_mode'] == 'custom'
        assert stored['glossary_description_tracker_custom_types'] == ['terms']
    finally:
        tab.deleteLater()


def test_max_previous_descriptions_sits_under_the_toggle_greyed_with_it_and_saves(gui, monkeypatch):
    from PySide6.QtWidgets import QSpinBox

    gui.config['glossary_description_tracker_max'] = 5
    tab = _open_tab(gui)
    try:
        spin = gui.glossary_description_tracker_max_spinbox
        assert type(spin) is QSpinBox and spin.styleSheet() == ""     # the plain native spin box
        assert (spin.minimum(), spin.value()) == (-1, 5)
        assert "-1 = all. Default 3." in spin.toolTip()
        row = tab.findChild(type(spin.parentWidget()), 'glossary_description_tracker_max_row')
        assert row is spin.parentWidget()
        # right under the toggle + entry-types row, in the same column
        layout = tab.layout()
        widgets = [layout.itemAt(i).widget() for i in range(layout.count())]
        tracker_row = gui.glossary_description_tracker_checkbox.parentWidget()
        assert widgets.index(row) == widgets.index(tracker_row) + 1
        # greyed while the tracker is off, like the entry types
        assert not row.isEnabled()
        gui.glossary_description_tracker_checkbox.setChecked(True)
        assert row.isEnabled()
        spin.setValue(-1)
        _save_callback(gui, tab, monkeypatch)()
        assert saved(gui)['glossary_description_tracker_max'] == -1
        spin.setValue(0)
        _save_callback(gui, tab, monkeypatch)()
        assert saved(gui)['glossary_description_tracker_max'] == 0
    finally:
        tab.deleteLater()


def test_the_glossary_settings_sheet_has_no_spinbox_rule():
    source = inspect.getsource(glossary_manager.GlossaryManagerMixin.glossary_manager)
    sheet = source.split('global_stylesheet = """', 1)[1].split('"""', 1)[0]
    assert "QSpinBox" not in sheet and "QDoubleSpinBox" not in sheet


def test_the_not_visible_card_shows_the_comment(tmp_path):
    import os

    os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
    from test_interactive_images_characters_gui import _app, _editor  # noqa: F401
    from test_interactive_images_characters import CONFIG  # noqa: F401

    book = tmp_path / 'book'
    book.mkdir()
    (book / 'glossary.csv').write_text('type,raw_name,translated_name,gender,description\n'
                                       'character,mira_raw,Mira,Female,a young mage\n'
                                       'item,lantern_raw,Lantern,,a clan name\n', encoding='utf-8')
    refs = core.empty_references()
    core.set_not_visible(refs, 'Lantern', True, 'The name of a clan.')
    core.save_references(str(book), refs)
    _owner, editor = _editor(book, interactive_images_reference_mode='all')
    try:
        card = editor._cards.get('Lantern')
        assert card is not None
        assert card.not_visible.isVisibleTo(editor) or not card.not_visible.isHidden()
        assert card.not_visible_comment.text() == 'The name of a clan.'
        assert not card.not_visible_comment.isHidden()
        assert 'The name of a clan.' in card.not_visible.toolTip()
        assert not card.not_visible_comment.isHidden()
        editor.clear_not_visible('Lantern')
        card = editor._cards.get('Lantern')
        if card is not None:
            assert card.not_visible_comment.isHidden()
    finally:
        editor.deleteLater()
