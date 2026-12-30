"""Interactive Images menu (desktop): the Auto Expand Profiles toggle and its entry-types dropdown, the Object art
prompt tab, Ctrl / Shift selection of several cards with one Generate profile / Generate art for all of them, and the
Save button that shows its feedback before the store."""
import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
pytest.importorskip("PySide6")

import interactive_images_core as core  # noqa: E402
from test_interactive_images_characters import book  # noqa: E402,F401
from test_interactive_images_characters_gui import (  # noqa: E402,F401
    _app, _editor, _names, _owner, delete_widgets_after_test)


def _click(card, modifiers):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    point = QPointF(6, 6)
    event = QMouseEvent(QEvent.MouseButtonRelease, point, point, Qt.LeftButton, Qt.NoButton, modifiers)
    card.mouseReleaseEvent(event)


def test_the_toggle_and_the_entry_types_dropdown_are_on_for_characters_by_default_and_saved(book):
    from PySide6.QtWidgets import QComboBox

    _owner_, editor = _editor(book)
    try:
        assert editor.auto_expand_cb.text() == "Auto Expand Profiles" and editor.auto_expand_cb.isChecked()
        combo = editor.auto_expand_types_row.findChild(QComboBox)
        assert [combo.itemText(i) for i in range(combo.count())] == ["Characters", "All", "Custom"]
        assert combo.currentText() == "Characters" and "Halgakos.ico" in combo.styleSheet()   # the house dropdown
        scope = editor.scope_config()
        assert scope['interactive_images_auto_expand'] is True and scope['interactive_images_auto_expand_mode'] == 'characters'
        combo.setCurrentIndex(2)   # Custom
        editor.auto_expand_cb.setChecked(False)
        scope = editor.scope_config()
        assert scope['interactive_images_auto_expand'] is False and scope['interactive_images_auto_expand_mode'] == 'custom'
        assert not editor.auto_expand_types_row.isEnabled()
        # the entry-types row of the character list is a different row with its own keys
        assert scope['interactive_images_reference_mode'] == 'characters'
    finally:
        editor.deleteLater()


def test_ctrl_and_shift_click_select_cards_and_the_generate_buttons_act_on_all_of_them(book, monkeypatch):
    from PySide6.QtCore import Qt

    import interactive_images_gui as ixg

    _owner_, editor = _editor(book)
    try:
        names = _names(editor)
        assert len(names) >= 3
        cards = [editor._cards[name] for name in names]
        started = []
        monkeypatch.setattr(ixg, '_ask', lambda *_a: True)
        monkeypatch.setattr(editor, '_start', lambda *args, **kwargs: started.append((args, kwargs)) or True)
        _click(cards[0], Qt.ControlModifier)
        assert editor.selected_names() == [names[0]] and cards[0].profile_btn.text().startswith('Generate profile')
        assert cards[0].profile_btn.text() == 'Generate profile'          # one ticked: its own label
        _click(cards[2], Qt.ShiftModifier)                                  # the range from the anchor
        assert editor.selected_names() == names[:3]
        assert cards[1].profile_btn.text() == 'Generate profile (3)' and cards[1].art_btn.text() == 'Generate art (3)'
        assert editor.regenerate_art_btn.text() == 'Regenerate art (3)' and '3 selected' in editor.selection_label.text()
        assert cards[0].property('selected') is True
        _click(cards[1], Qt.ControlModifier)                                # untick one
        assert editor.selected_names() == [names[0], names[2]]
        assert cards[1].profile_btn.text() == 'Generate profile' and not cards[1].property('selected')
        # a plain click still folds the card and keeps the selection
        _click(cards[3] if len(cards) > 3 else cards[1], Qt.NoModifier)
        assert editor.selected_names() == [names[0], names[2]]
        # Generate art on a ticked card: both ticked cards in one job, one request each
        cards[2].art_btn.click()
        assert started == [((names[:3:2], True, ('art',)), {})]
        started.clear()
        cards[0].profile_btn.click()
        assert started == [((names[:3:2], True, ('profile',)), {})]
        # a card that is not ticked works on its own
        started.clear()
        cards[1].art_btn.click()
        assert started == [(([names[1]], True, ('art',)), {})]
        editor.clear_selection()
        assert editor.selected_names() == [] and not editor.regenerate_art_btn.isEnabled()
        assert cards[0].art_btn.text() == 'Generate art'
    finally:
        editor.deleteLater()


def test_regenerating_selected_profiles_asks_once_for_the_ones_that_are_your_own_text(book, monkeypatch):
    from PySide6.QtCore import Qt

    import interactive_images_gui as ixg

    _owner_, editor = _editor(book)
    try:
        names = _names(editor)
        core.set_profile(editor.refs, names[0], 'my own text', 'edited')
        asked, started = [], []
        monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: asked.append(text) or False)
        monkeypatch.setattr(editor, '_start', lambda *args, **kwargs: started.append(args) or True)
        _click(editor._cards[names[0]], Qt.ControlModifier)
        _click(editor._cards[names[1]], Qt.ControlModifier)
        editor._cards[names[1]].profile_btn.click()
        assert len(asked) == 1 and names[0] in asked[0] and not started          # No: nothing runs
        monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: True)
        editor._cards[names[1]].profile_btn.click()
        assert started == [(names[:2], True, ('profile',))]
    finally:
        editor.deleteLater()


def test_the_object_prompt_tabs_are_editors_of_the_profile(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner(book)
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))
    try:
        assert 'object_reference' in dialog.editors and dialog._tab_labels['object_reference'] == "Object art"
        assert 'object_profile' in dialog.editors and dialog._tab_labels['object_profile'] == "Object profile"
        tabs = [dialog.prompt_tabs.tabText(i) for i in range(dialog.prompt_tabs.count())]
        assert "Object art" in tabs and tabs.index("Object art") == list(dialog.editors).index('object_reference')
        # the Object profile tab sits next to the Character profile one
        assert tabs.index("Object profile") == tabs.index("Character profile") + 1
        assert tabs.index("Object profile") == list(dialog.editors).index('object_profile')
        assert dialog.editors['object_reference'].toPlainText() == core.builtin_profile_texts(1)['object_reference']
        assert dialog.editors['object_profile'].toPlainText() == core.builtin_profile_texts(1)['object_profile']
        dialog.editors['object_reference'].setPlainText('ZQ {character_name}')
        dialog.editors['object_profile'].setPlainText('ZP {character_name} {passages}')
        config = dialog.run_config()
        assert config['interactive_images_object_reference_prompt'] == 'ZQ {character_name}'
        assert config['interactive_images_object_profile_prompt'] == 'ZP {character_name} {passages}'
        dialog.editors['object_profile'].setPlainText('changed')
        dialog.prompt_tabs.setCurrentIndex(tabs.index("Object profile"))
        dialog._confirm = lambda parent, title, text: True      # (the real one is a modal dialog)
        dialog.reset_prompt()
        assert dialog.editors['object_profile'].toPlainText() == core.builtin_profile_texts(1)['object_profile']
    finally:
        dialog.deleteLater()


def test_a_card_marked_not_a_visible_thing_says_so_and_ask_again_clears_the_mark(book):
    _owner_, editor = _editor(book)
    try:
        name = _names(editor)[0]
        card = editor._cards[name]
        assert not card.not_visible.isVisibleTo(card) and not card.ask_again_btn.isVisibleTo(card)
        # the profile's type: the first card is a character (Other shows as the mark below instead)
        assert card.kind.text() == "Character" and card.kind.isVisibleTo(card)
        core.set_not_visible(editor.refs, name)
        editor.save()
        editor._render()
        card = editor._cards[name]
        assert not card.kind.isVisibleTo(card)
        assert card.not_visible.text() == "Not a visible thing" and card.not_visible.isVisibleTo(card)
        assert card.ask_again_btn.isVisibleTo(card) and card.ask_again_btn.text() == core.NOT_VISIBLE_CLEAR_LABEL
        card.ask_again_btn.click()
        assert not core.is_not_visible(editor.refs, name)
        assert not core.is_not_visible(core.load_references(editor.output_dir), name)      # stored at once
        card = editor._cards[name]
        assert not card.not_visible.isVisibleTo(card) and not card.ask_again_btn.isVisibleTo(card)
        assert editor.clear_not_visible(name) is False                                     # nothing marked: nothing to do
    finally:
        editor.deleteLater()


def test_save_shows_its_feedback_before_anything_is_stored_and_writes_the_config_once(book):
    from PySide6.QtTest import QTest

    import interactive_images_gui as ixg

    _app()
    owner = _owner(book)
    writes = []
    owner.save_config = lambda show_message=False: writes.append(1) or True
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))
    try:
        dialog.references.auto_expand_cb.setChecked(False)
        dialog.save_btn.click()
        assert dialog.save_btn.text() == "💾 Saved!"                  # at once, in the click
        assert writes == [] and 'interactive_images_auto_expand' not in owner.config   # nothing stored yet
        QTest.qWait(50)                                               # the next turn: the store
        assert len(writes) == 1                                       # one write of the config file, not two
        assert owner.config['interactive_images_auto_expand'] is False
        assert owner.config['interactive_images_auto_expand_mode'] == 'characters'
        assert any('Saved the Interactive Images settings' in line for line in owner.logs)
        # a failed write takes the green flash back and says so
        warned = []
        owner.save_config = lambda show_message=False: False
        import PySide6.QtWidgets as widgets
        original = widgets.QMessageBox.warning
        ixg.QMessageBox.warning = staticmethod(lambda *args, **kwargs: warned.append(args[1]))
        try:
            dialog.save_btn.click()
            QTest.qWait(50)
        finally:
            ixg.QMessageBox.warning = original
        assert warned == ["Save Failed"] and dialog.save_btn.text() == "💾 Save"
    finally:
        dialog.deleteLater()
