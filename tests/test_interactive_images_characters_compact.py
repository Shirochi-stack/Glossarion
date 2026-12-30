"""Interactive Images, the Characters page on a big book (owner 2026-12-18, 1198 glossary entries, 235 picked):
the cards are folded rows (first picture, name, gender, glossary line, profile state, Narrator, Generate buttons)
whose profile editor, pictures and other buttons are built the first time a card is unfolded; a pick that drops one
name keeps the other cards; the folded pictures are read off the GUI thread. Pick characters shows each entry's
glossary gender and filters by it."""
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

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
from test_interactive_images_characters import CONFIG, _png, book  # noqa: E402,F401
from test_interactive_images_characters_gui import _app, _editor, _owner, delete_widgets_after_test  # noqa: E402,F401


def _wait_for(condition, seconds=10):
    from PySide6.QtTest import QTest

    waited = 0
    while not condition() and waited < seconds * 1000:
        QTest.qWait(20)
        waited += 20
    return condition()


def _big_book(book, count=240, picked=None):
    """A glossary of ``count`` characters (every third with no gender), the first ``picked`` of them picked."""
    rows = ['type,raw_name,translated_name,gender,description']
    names = []
    for i in range(count):
        name = f'Person{i:03d}'
        names.append(name)
        rows.append(f'character,raw{i},{name},{("Male", "Female", "")[i % 3]},description of {name}')
    (book / 'glossary.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    if picked:
        refs = core.load_references(str(book))
        core.set_picked_characters(refs, names[:picked])
        core.save_references(str(book), refs)
    return names


# ---- core: the glossary gender ---------------------------------------------------------------------------------

def test_the_glossary_gender_of_a_name():
    entries = [
        {'type': 'character', 'raw_name': '미라', 'translated_name': 'Mira', 'gender': 'female'},
        {'type': 'character', 'raw_name': '토마스', 'translated_name': 'Tomas', 'gender': 'Male', 'aliases': ['Tom']},
        {'type': 'character', 'raw_name': '하나', 'translated_name': 'Hana', 'gender': 'Unknown'},
        {'type': 'character', 'raw_name': '리', 'translated_name': 'Lee', 'gender': 'Male'},
        {'type': 'character', 'raw_name': '리2', 'translated_name': 'Lee', 'gender': 'Female'},   # disagree
        {'type': 'location', 'raw_name': '그레이', 'translated_name': 'Greyhaven'},
    ]
    assert core.gender_label(' female ') == 'Female' and core.gender_label('N/A') == '' and core.gender_label(None) == ''
    assert core.gender_label('non-binary') == 'Non-binary'
    assert core.entry_gender(entries, 'Mira') == 'Female'
    assert core.entry_gender(entries, 'tom') == 'Male'          # an alias, any case
    assert core.entry_gender(entries, 'Hana') == ''             # "Unknown" says nothing
    assert core.entry_gender(entries, 'Lee') == ''              # its entries disagree
    assert core.entry_gender(entries, 'Greyhaven') == '' and core.entry_gender(entries, 'Nobody') == ''
    assert core.entry_genders(entries, core.pick_pool_names(entries)) == {
        'Mira': 'Female', 'Tomas': 'Male', 'Hana': '', 'Lee': '', 'Greyhaven': ''}


# ---- the folded cards ------------------------------------------------------------------------------------------

def test_a_card_is_a_folded_row_until_it_is_unfolded(book):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QPlainTextEdit

    owner, editor = _editor(book)
    editor.resize(1000, 700)
    editor.show()
    _app().processEvents()
    mira = editor._cards['Mira']
    assert mira._details is None and not editor.cards_host.findChildren(QPlainTextEdit)   # nothing heavy built
    assert mira.gender.text() == 'Female' and not mira.gender.isHidden()
    assert editor._cards['Tomas'].gender.text() == 'Male'
    assert mira.entry.text() == 'Mira: a young mage' and mira.state.text() == 'no profile'
    assert mira.profile_btn.isVisible() and mira.art_btn.isVisible() and mira.narrator_cb.isVisible()
    assert mira.thumb.text() == 'No art' and mira.thumb.toolTip() == "Add your art first, or Generate"
    assert mira.height() < 110, mira.height()                     # was ~290 px with the editor open
    # a click on the row unfolds it: the editor, Replace art, Add own image and the ⋯ menu are built then
    point = QPointF(mira.title.mapTo(mira, mira.title.rect().center()))   # on the name
    for kind in (QMouseEvent.MouseButtonPress, QMouseEvent.MouseButtonRelease):
        _app().sendEvent(mira, QMouseEvent(kind, point, point, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    assert mira.is_expanded() and mira._details is not None and mira.chevron.text() == '▾'
    _app().processEvents()
    assert mira.profile.isVisible() and mira.replace_btn.isVisible()
    assert mira.add_btn.isVisible() and mira.delete_btn.isVisible()
    assert editor._expanded == {'Mira'}
    mira.set_expanded(False)
    assert not mira._details.isVisible() and editor._expanded == set()
    # several can be open at once
    editor._cards['Tomas'].set_expanded(True)
    editor._cards['Hana'].set_expanded(True)
    assert editor._expanded == {'Tomas', 'Hana'}


def test_a_folded_cards_buttons_follow_a_job_and_the_details_built_later_too(book):
    owner, editor = _editor(book)
    mira = editor._cards['Mira']
    mira.set_busy(True)
    assert not mira.profile_btn.isEnabled() and not mira.narrator_cb.isEnabled()
    mira.set_expanded(True)                          # built while busy: born disabled
    assert not mira.delete_btn.isEnabled() and not mira.replace_btn.isEnabled() and not mira.priority_slider.isEnabled()
    mira.set_busy(False)
    assert mira.delete_btn.isEnabled() and mira.profile_btn.isEnabled() and mira.priority_slider.isEnabled()


def test_the_unfolded_part_shows_the_profile_and_a_draft_typed_before_a_refresh(book):
    owner, editor = _editor(book)
    core.set_profile(editor.refs, 'Mira', 'Tall, silver hair.', 'auto')
    editor.save()
    editor._render()
    mira = editor._cards['Mira']
    assert mira._details is None and 'written from the chapters' in mira.state.text()
    mira.set_expanded(True)
    assert mira.profile.toPlainText() == 'Tall, silver hair.'
    mira.profile.setPlainText('Short, black hair.')
    editor._render()
    assert editor._cards['Mira'] is mira and mira.profile.toPlainText() == 'Short, black hair.'


def test_a_pick_that_drops_one_name_keeps_the_other_cards_and_their_folding(book):
    names = _big_book(book, count=30, picked=30)
    owner, editor = _editor(book)
    assert list(editor._card_names) == names
    cards = dict(editor._cards)
    editor._cards['Person005'].set_expanded(True)
    core.set_picked_characters(editor.refs, names[1:])
    editor.save()
    editor._render()
    assert list(editor._card_names) == names[1:]
    assert all(editor._cards[name] is cards[name] for name in names[1:])          # not rebuilt
    assert editor._cards['Person005'].is_expanded() and 'Person000' not in editor._cards
    # the card order follows the list
    layout = editor.cards_layout
    order = [layout.itemAt(i).widget().name for i in range(layout.count())
             if getattr(layout.itemAt(i).widget(), 'name', None)]
    assert order == names[1:]
    # another book: fresh, folded cards
    editor._load(str(book))
    assert not editor._expanded and not editor._cards['Person005'].is_expanded()


def test_235_cards_build_nothing_heavy_and_read_no_picture_on_the_gui_thread(book, monkeypatch):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QPlainTextEdit

    names = _big_book(book, count=400, picked=235)
    refs = core.load_references(str(book))
    for name in names[:40]:
        core.add_generated_image(str(book), refs, name, _png((10, 20, 30)), 'png')
    core.save_references(str(book), refs)
    ixg._PORTRAIT_CACHE.clear()
    read_on = []
    real = ixg._scaled_image
    monkeypatch.setattr(ixg, '_scaled_image', lambda *a: read_on.append(threading.current_thread()) or real(*a))
    owner, editor = _editor(book)
    assert len(editor._cards) == 235
    assert not editor.cards_host.findChildren(QPlainTextEdit)
    assert not editor.cards_host.findChildren(ixg.ReferenceSplitButton)
    first = editor._cards[names[0]]
    assert first.thumb.text() == '…'                                   # being read
    assert _wait_for(lambda: first.thumb.pixmap() is not None and not first.thumb.pixmap().isNull())
    assert _wait_for(lambda: all(not editor._cards[n].thumb.pixmap().isNull() for n in names[:40]))
    assert read_on and all(t is not threading.main_thread() for t in read_on)
    assert editor._cards[names[50]].thumb.text() == 'No art'
    # a refresh reads nothing again
    read_on.clear()
    editor._render()
    assert not read_on and not first.thumb.pixmap().isNull()


# ---- Pick characters: the gender ---------------------------------------------------------------------------------

def test_pick_characters_shows_the_gender_and_filters_by_it(book):
    owner, editor = _editor(book)
    dlg = editor.pick_dialog()
    try:
        boxes = dlg.checkboxes
        assert [box.text() for box in boxes.values()] == ['Mira (Female)', 'Tomas (Male)', 'Hana (Female)']
        combo = dlg.group_combo
        assert [combo.itemText(i) for i in range(combo.count())] == ['All genders (3)', 'Female (2)', 'Male (1)']
        assert "Halgakos.ico" in combo.styleSheet()                    # the house dropdown
        shown = lambda: [n for n, box in boxes.items() if not box.isHidden()]  # noqa: E731
        combo.setCurrentIndex(2)
        assert shown() == ['Tomas']
        dlg.select_none_btn.click()                                    # only the shown ones change
        assert [n for n, box in boxes.items() if box.isChecked()] == ['Mira', 'Hana']
        combo.setCurrentIndex(1)
        dlg.search.setText('han')
        assert shown() == ['Hana']
        dlg.search.setText('male')                                     # the search reads the names, not the gender
        assert shown() == []
        combo.setCurrentIndex(0)
        dlg.search.setText('')
        assert shown() == ['Mira', 'Tomas', 'Hana']
    finally:
        dlg.deleteLater()


def test_the_checklist_group_dropdown_has_an_unknown_choice_and_combines_with_the_type():
    from other_settings import build_checklist_dialog
    from PySide6.QtWidgets import QCheckBox

    _app()
    host = SimpleNamespace(_create_styled_checkbox=lambda text: QCheckBox(text))
    items = [('A', 'Ann'), ('B', 'Bo'), ('C', 'Cy'), ('D', 'Di')]
    kinds = {'A': 'character', 'B': 'character', 'C': 'location', 'D': 'character'}
    groups = {'A': 'Female', 'B': '', 'C': '', 'D': 'Female'}
    dlg = build_checklist_dialog(host, None, "Pick", "Tick:", items, ['A', 'B', 'C', 'D'], select_buttons=True,
                                 kinds=kinds, groups=groups, group_texts=("All genders", "Unknown"))
    try:
        combo = dlg.group_combo
        assert [combo.itemText(i) for i in range(combo.count())] == ['All genders (4)', 'Female (2)', 'Unknown (2)']
        assert [box.text() for box in dlg.checkboxes.values()] == ['Ann (Female)', 'Bo', 'Cy', 'Di (Female)']
        combo.setCurrentIndex(2)                                       # Unknown
        dlg.kind_combo.setCurrentIndex(1)                              # Character
        assert [n for n, box in dlg.checkboxes.items() if not box.isHidden()] == ['B']
        dlg.select_none_btn.click()
        dlg.save_btn.click()
        assert dlg.selected == ['A', 'C', 'D']
    finally:
        dlg.deleteLater()
    # no groups: no third dropdown (the other callers)
    plain = build_checklist_dialog(host, None, "Types", "Tick:", items, [])
    try:
        assert plain.group_combo is None and plain.kind_combo is None and plain.search is None
        assert [box.text() for box in plain.checkboxes.values()] == ['Ann', 'Bo', 'Cy', 'Di']
    finally:
        plain.deleteLater()
