"""Interactive Images, Pick characters: the glossary characters ticked by hand for a profile and reference art.

The pick lives in the book's ``references.json`` (``picked``); a book with no pick keeps the old rule (the filter,
then the first ``interactive_images_reference_max_characters``). Core, runner (with the fake clients of
tests/test_interactive_images_characters.py: no real request) and the desktop Characters menu.
"""
import json
import os
import sys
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

import interactive_images_core as core  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import CONFIG, Fleet, book  # noqa: E402,F401

ENTRIES = [
    {'type': 'character', 'raw_name': '미라', 'translated_name': 'Mira', 'description': 'a young mage'},
    {'type': 'character', 'raw_name': '토마스', 'translated_name': 'Tomas', 'aliases': ['Tom']},
    {'type': 'character', 'raw_name': '하나', 'translated_name': 'Hana'},
    {'type': 'location', 'raw_name': '그레이', 'translated_name': 'Greyhaven'},
]


def _settings(**extra):
    return core.settings_from_config(dict({'interactive_images_reference_max_characters': 2}, **extra))


# ---------------------------------------------------------------------------------------------
# core
# ---------------------------------------------------------------------------------------------

def test_without_a_pick_the_filter_and_the_cap_choose_as_before():
    refs = core.empty_references()
    core.add_reference_names(refs, ['Rowan'])   # added by hand
    assert core.picked_characters(refs) is None
    assert core.selected_reference_characters(ENTRIES, _settings(), refs) == ['Mira', 'Tomas']
    assert core.selected_reference_characters(ENTRIES, _settings(interactive_images_reference_max_characters=0),
                                              refs) == ['Mira', 'Tomas', 'Hana', 'Rowan']
    assert core.selected_reference_characters(ENTRIES, _settings(), refs, hand_added=False) == ['Mira', 'Tomas']
    assert core.pick_state_text(ENTRIES, _settings(), refs) == (
        "None picked: the first 2 of 3 in glossary order (Max characters)")
    assert core.pick_state_text(ENTRIES, _settings(interactive_images_reference_max_characters=5), refs) == (
        "None picked: all 3")


def test_a_pick_takes_exactly_the_ticked_glossary_characters_in_glossary_order_with_no_cap():
    refs = core.empty_references()
    core.add_reference_names(refs, ['Rowan'])
    core.set_picked_characters(refs, ['Hana', ' mira ', 'MIRA', ''])
    assert refs[core.PICKED_KEY] == ['Hana', 'mira']
    settings = _settings(interactive_images_reference_max_characters=1)
    assert core.selected_reference_characters(ENTRIES, settings, refs) == ['Mira', 'Hana', 'Rowan']
    assert core.selected_reference_characters(ENTRIES, settings, refs, hand_added=False) == ['Mira', 'Hana']
    assert core.pick_state_text(ENTRIES, settings, refs) == "Picked by you: 2 of 4 glossary entries (Max characters is not used)"
    # an empty pick is a pick: no glossary character, the hand-added ones stay
    core.set_picked_characters(refs, [])
    assert core.selected_reference_characters(ENTRIES, settings, refs) == ['Rowan']
    # None forgets it: the cap chooses again
    core.set_picked_characters(refs, None)
    assert core.PICKED_KEY not in refs
    assert core.selected_reference_characters(ENTRIES, settings, refs) == ['Mira']


def test_a_pick_matches_the_raw_name_or_an_alias_and_takes_any_entry_type():
    refs = core.empty_references()
    core.set_picked_characters(refs, ['토마스', 'Greyhaven'])
    # a pick bypasses the entry types (Greyhaven is a location) and the minimum letters: you chose it
    assert core.selected_reference_characters(ENTRIES, _settings(), refs) == ['Tomas', 'Greyhaven']
    core.set_picked_characters(refs, ['Tom', 'Greyhaven'])
    assert core.selected_reference_characters(ENTRIES, _settings(interactive_images_reference_min_chars=9),
                                              refs) == ['Tomas', 'Greyhaven']
    # a picked entry of another type is also a name a chapter can mention
    assert core.selected_characters(ENTRIES, _settings(), refs) == ['Mira', 'Tomas', 'Hana', 'Greyhaven']


def test_saving_the_list_keeps_earlier_picks_no_longer_in_the_glossary():
    refs = core.empty_references()
    core.set_picked_characters(refs, ['Greyhaven', 'Mira'])
    core.set_picked_characters(refs, ['Greyhaven', 'Mira', 'Ghost'])
    # the list shows every entry: ticking Hana drops Greyhaven and Mira, keeps Ghost (no longer in the glossary)
    assert core.updated_pick(ENTRIES, _settings(), refs, ['Hana']) == ['Hana', 'Ghost']
    assert core.pick_pool(ENTRIES) == [('Mira', 'character'), ('Tomas', 'character'), ('Hana', 'character'),
                                       ('Greyhaven', 'location')]
    assert core.updated_pick(ENTRIES, _settings(), core.empty_references(), ['Tomas']) == ['Tomas']


def test_the_pick_is_stored_in_references_json_and_an_old_file_has_none(tmp_path):
    out = tmp_path / 'book'
    refs = core.empty_references()
    core.set_picked_characters(refs, ['Mira', 'Hana'])
    core.save_references(str(out), refs)
    stored = json.loads(Path(core.references_path(str(out))).read_text(encoding='utf-8'))
    assert stored['picked'] == ['Mira', 'Hana']
    assert core.picked_characters(core.load_references(str(out))) == ['Mira', 'Hana']
    stored['picked'] = ['Mira', 3, None, 'mira', '  Hana  ']
    Path(core.references_path(str(out))).write_text(json.dumps(stored), encoding='utf-8')
    assert core.load_references(str(out))['picked'] == ['Mira', 'Hana']
    stored['picked'] = 'Mira'   # not a list: no pick
    Path(core.references_path(str(out))).write_text(json.dumps(stored), encoding='utf-8')
    assert core.picked_characters(core.load_references(str(out))) is None
    assert 'picked' not in core.empty_references()


def test_the_cards_note_a_glossary_character_left_out_of_the_pick():
    refs = core.empty_references()
    core.set_profile(refs, 'Tomas', 'Short.', 'auto')
    core.set_profile(refs, 'Greyhaven', 'A town.', 'auto')
    core.set_profile(refs, 'Rowan', 'Hand-made.', 'edited')
    settings = _settings()
    selected = core.selected_reference_characters(ENTRIES, settings, refs, hand_added=False)
    assert core.reference_card_rows(ENTRIES, settings, refs, selected) == [
        ('Mira', ''), ('Tomas', ''), ('Greyhaven', '(outside the filter)'), ('Rowan', '(not in glossary)')]
    core.set_picked_characters(refs, ['Hana'])
    selected = core.selected_reference_characters(ENTRIES, settings, refs, hand_added=False)
    assert core.reference_card_rows(ENTRIES, settings, refs, selected) == [
        ('Hana', ''), ('Greyhaven', '(not picked)'), ('Rowan', '(not in glossary)'),
        ('Tomas', '(not picked)')]


# ---------------------------------------------------------------------------------------------
# runner: Generate all missing / a run make the picked characters only
# ---------------------------------------------------------------------------------------------

def test_generate_all_missing_makes_only_the_picked_characters(book):
    refs = core.load_references(str(book))
    core.set_picked_characters(refs, ['Hana'])
    core.save_references(str(book), refs)
    fleet, events = Fleet(), []
    result = runner.build_character_references(dict(CONFIG), str(book), client_factory=fleet.factory,
                                                log=lambda _m: None,
                                                on_progress=lambda name, status: events.append((name, status)))
    assert (result.profiles, result.images, result.failed) == (1, 1, 0)
    assert {name for name, _status in events} == {'Hana'}
    refs = core.load_references(str(book))
    assert list(refs['profiles']) == ['Hana'] and refs['picked'] == ['Hana']


# ---------------------------------------------------------------------------------------------
# desktop: the Pick characters row of the Characters menu
# ---------------------------------------------------------------------------------------------

def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def qt_cleanup(monkeypatch):
    """Close and delete every window a test built (Linux CI crashes at exit otherwise)."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent

    app = _app()
    before = list(app.topLevelWidgets())
    yield app
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _editor(book, **extra):
    import interactive_images_gui as ixg

    owner = SimpleNamespace(config=dict(CONFIG, **extra), logs=[])
    owner.save_config = lambda show_message=False: True
    owner.append_log = owner.logs.append
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    return ixg.ReferencesEditor(owner, output_dir=str(book))


def _answer(editor, tick):
    """Pick characters… answered: Select none, tick ``tick``, Save (the dialog is never shown)."""
    build = editor.pick_dialog
    seen = {}

    def dialog():
        dlg = build()
        seen['listed'] = list(dlg.checkboxes)
        seen['ticked'] = [name for name, box in dlg.checkboxes.items() if box.isChecked()]

        def run():
            dlg.select_none_btn.click()
            assert not any(box.isChecked() for box in dlg.checkboxes.values())
            for name in tick:
                dlg.checkboxes[name].setChecked(True)
            dlg.save_btn.click()
            return 1
        dlg.exec = run
        return dlg
    editor.pick_dialog = dialog
    return seen


def test_the_characters_menu_picks_characters_and_can_go_back_to_the_cap(book, qt_cleanup):
    editor = _editor(book, interactive_images_reference_max_characters=2)
    try:
        assert list(editor._card_names) == ['Mira', 'Tomas']
        assert editor.pick_btn.text() == "☑ Pick characters…" and editor.pick_btn.isEnabled()
        assert editor.unpick_btn.isHidden() and editor.max_chars_spin.isEnabled()
        assert editor.pick_label.text() == "None picked: the first 2 of 3 in glossary order (Max characters)"
        seen = _answer(editor, ['Hana', 'Tomas'])
        assert editor.pick_characters() == ['Tomas', 'Hana']
        assert seen == {'listed': ['Mira', 'Tomas', 'Hana'], 'ticked': ['Mira', 'Tomas']}
        assert list(editor._card_names) == ['Tomas', 'Hana']
        assert not editor.unpick_btn.isHidden() and not editor.max_chars_spin.isEnabled()
        assert editor.pick_label.text() == "Picked by you: 2 of 3 glossary entries (Max characters is not used)"
        assert core.load_references(str(book))['picked'] == ['Tomas', 'Hana']
        # the redraw / Generate targets follow the pick
        assert core.selected_reference_characters(editor._entries, editor._settings(), editor.refs) == ['Tomas', 'Hana']
        # reopened, the list ticks the pick
        seen = _answer(editor, ['Hana'])
        editor.pick_characters()
        assert seen['ticked'] == ['Tomas', 'Hana'] and list(editor._card_names) == ['Hana']
        editor.clear_pick()
        assert 'picked' not in core.load_references(str(book))
        assert list(editor._card_names) == ['Mira', 'Tomas'] and editor.unpick_btn.isHidden()
        assert editor.max_chars_spin.isEnabled()
    finally:
        editor.deleteLater()


def test_entry_preview_keeps_two_lines_and_240_characters():
    assert core.entry_preview("Mira: a keeper") == ("Mira: a keeper", False)
    assert core.entry_preview("a\nb") == ("a\nb", False)
    assert core.entry_preview("a\nb\nc") == ("a\nb…", True)
    assert core.entry_preview("x" * 300) == ("x" * 240 + "…", True)
    assert core.entry_preview("") == ("", False)


def test_a_cards_long_glossary_text_is_cut_behind_read_more(book, qt_cleanup):
    editor = _editor(book)
    try:
        card = editor._cards['Mira']
        long = "\n".join(["Mira: A lantern keeper", "Lamp Girl: her nickname", "The Keeper: her title"])
        card.refresh(editor.refs, long, "", None)
        assert card.entry.text() == "Mira: A lantern keeper\nLamp Girl: her nickname…"
        assert not card.entry_more.isHidden() and "Read more" in card.entry_more.text()
        card.entry_more.linkActivated.emit("toggle")
        assert card.entry.text() == long and "Show less" in card.entry_more.text()
        card.refresh(editor.refs, long, "", None)   # a refresh keeps it open
        assert card.entry.text() == long
        card.entry_more.linkActivated.emit("toggle")
        assert card.entry.text().endswith("…")
        card.refresh(editor.refs, "Mira: A lantern keeper", "", None)   # one line: nothing to hide
        assert card.entry.text() == "Mira: A lantern keeper" and card.entry_more.isHidden()
    finally:
        editor.deleteLater()


def test_cancel_keeps_the_book_without_a_pick(book, qt_cleanup):
    editor = _editor(book)
    try:
        build = editor.pick_dialog

        def dialog():
            dlg = build()
            dlg.exec = lambda: 0   # Cancel / closed
            return dlg
        editor.pick_dialog = dialog
        assert editor.pick_characters() is None
        assert 'picked' not in core.load_references(str(book))
        assert list(editor._card_names) == ['Mira', 'Tomas', 'Hana']
    finally:
        editor.deleteLater()


def test_the_pick_list_has_a_search_box_and_an_entry_type_dropdown(qt_cleanup):
    from other_settings import build_checklist_dialog

    host = SimpleNamespace(_create_styled_checkbox=lambda text: __import__(
        'PySide6.QtWidgets', fromlist=['QCheckBox']).QCheckBox(text))
    pool = core.pick_pool(ENTRIES)
    dlg = build_checklist_dialog(host, None, "Pick characters", "Tick:", [(n, n) for n, _k in pool], ['Mira'],
                                 select_buttons=True, search="Search names…", kinds=dict(pool))
    try:
        shown = lambda: [n for n, box in dlg.checkboxes.items() if not box.isHidden()]  # noqa: E731
        assert [dlg.kind_combo.itemText(i) for i in range(dlg.kind_combo.count())] == [
            'All types (4)', 'Character (3)', 'Location (1)']
        assert shown() == ['Mira', 'Tomas', 'Hana', 'Greyhaven']
        dlg.search.setText('HA')
        assert shown() == ['Hana', 'Greyhaven']
        dlg.kind_combo.setCurrentIndex(2)
        assert shown() == ['Greyhaven']
        # Select all ticks only what is shown; Save keeps the hidden ticks
        dlg.select_all_btn.click()
        dlg.search.setText('')
        dlg.kind_combo.setCurrentIndex(0)
        dlg.save_btn.click()
        assert dlg.selected == ['Mira', 'Greyhaven']
    finally:
        dlg.deleteLater()


def test_the_names_of_one_character_are_listed_together_in_blue_and_ticked_as_one(qt_cleanup):
    """Owner 2026-12-31: "sort self links, and mark them as blue, so enabling one enables all"."""
    from other_settings import CHECKLIST_LINKED_COLOR, build_checklist_dialog

    items = [('Tomas', 'Tomas'), ('Dr. Geum', 'Dr. Geum'), ('Hana', 'Hana'),
             ('Blue Rose-13', 'Blue Rose-13', core.pick_link_tooltip('Dr. Geum')), ('Geum-1', 'Geum-1')]
    dlg = build_checklist_dialog(SimpleNamespace(), None, "Pick characters", "Tick:", None, select_buttons=True,
                                 search="Search names…", kinds={}, sorts=core.PICK_SORT_TEXTS)
    try:
        dlg.set_items(items, ['Tomas'], {name: 'character' for name, *_ in items}, None, None,
                      {'Blue Rose-13': 'Dr. Geum', 'Geum-1': 'Dr. Geum'})
        assert dlg.shown_values() == ['Tomas', 'Dr. Geum', 'Blue Rose-13', 'Geum-1', 'Hana']
        dlg.set_order(0, ['Hana', 'Dr. Geum', 'Tomas'])
        assert dlg.shown_values() == ['Hana', 'Dr. Geum', 'Blue Rose-13', 'Geum-1', 'Tomas']
        rows = dlg.checkboxes
        assert [bool(row.linked) for row in rows.values()] == [False, True, False, True, True]
        assert rows['Blue Rose-13'].text() == '↳ Blue Rose-13' and CHECKLIST_LINKED_COLOR == '#5aa9ff'
        rows['Blue Rose-13'].setChecked(True)
        assert [name for name, row in rows.items() if row.isChecked()] == ['Tomas', 'Dr. Geum', 'Blue Rose-13', 'Geum-1']
        dlg.search.setText('blue rose')                                  # one name found: its group is shown
        assert dlg.shown_values() == ['Dr. Geum', 'Blue Rose-13', 'Geum-1']
        rows['Dr. Geum'].setChecked(False)
        assert not rows['Geum-1'].isChecked()
        dlg.select_all_btn.click()
        dlg.save_btn.click()
        assert dlg.selected == ['Tomas', 'Dr. Geum']                     # the main name stands for all of them
    finally:
        dlg.deleteLater()


def test_the_entry_types_dialog_is_the_same_checklist(qt_cleanup):
    from other_settings import build_checklist_dialog

    host = SimpleNamespace(_create_styled_checkbox=lambda text: __import__(
        'PySide6.QtWidgets', fromlist=['QCheckBox']).QCheckBox(text))
    dlg = build_checklist_dialog(host, None, "Custom types", "Pick:", [('character', 'Character'),
                                                                      ('item', 'Item', 'tip')], ['item'])
    try:
        assert [box.text() for box in dlg.checkboxes.values()] == ['Character', 'Item']
        assert dlg.checkboxes['item'].isChecked() and dlg.checkboxes['item'].toolTip() == 'tip'
        assert not hasattr(dlg, 'select_all_btn') and dlg.selected is None
        dlg.save_btn.click()
        assert dlg.selected == ['item']
    finally:
        dlg.deleteLater()


def test_a_big_glossary_picks_without_a_glossary_pass_per_name(monkeypatch):
    """Owner 2026-12-18: 235 picks of a 1198-entry glossary froze the window for minutes on Pick characters (each
    name re-read the whole glossary). The spellings are indexed once per glossary. Counted, not timed: a wall-clock
    limit failed on slow CI runners although the code made only a few passes."""
    entries = [{'type': 'character', 'raw_name': f'r{i}', 'translated_name': f'Name {i}',
                'aliases': [f'Alias {i}'], 'description': f'Person {i}'} for i in range(1200)]
    refs = core.empty_references()
    core.set_picked_characters(refs, [f'Name {i}' for i in range(0, 1200, 4)] + ['Gone'])
    settings = _settings()
    reads = []
    spellings = core._entry_spellings
    monkeypatch.setattr(core, '_entry_spellings', lambda entry: reads.append(1) or spellings(entry))
    monkeypatch.setattr(core, '_SPELLING_INDEX', [])
    pick = core.updated_pick(entries, settings, refs, [f'Name {i}' for i in range(0, 600, 2)])
    lines = [core.character_entry_text(entries, f'Name {i}', settings) for i in range(1200)]
    text = core.pick_state_text(entries, settings, refs)
    # a few whole-glossary passes at most; one pass per name would be about 1200 x 1200 reads
    assert len(reads) <= 5 * len(entries)
    assert pick[-1] == 'Gone' and len(pick) == 301
    assert lines[7] and '300 of 1200' in text
    assert core.character_entries(entries, ' alias  5 ') == [entries[5]]

def test_a_job_uses_the_model_and_key_the_window_shows_not_the_saved_ones(qapp=None):
    """Owner 2026-12-18: authgpt/gpt-6.3-astra picked in the main window, Generate art sent the stale saved
    'authgpt' (AuthGPT then asked for gpt-5.2) until a restart. sync_owner_model copies the live fields."""
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    owner = SimpleNamespace(config={'model': 'authgpt', 'api_key': 'old'}, model_var='authgpt/gpt-6.3-astra',
                            api_key_entry=SimpleNamespace(text=lambda: ' new '))
    runner.sync_owner_model(owner)
    assert owner.config['model'] == 'authgpt/gpt-6.3-astra' and owner.config['api_key'] == 'new'
    owner.model_var = ''
    runner.sync_owner_model(owner)   # an empty field leaves the saved model
    assert owner.config['model'] == 'authgpt/gpt-6.3-astra'