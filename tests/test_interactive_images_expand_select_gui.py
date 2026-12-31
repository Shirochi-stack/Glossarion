"""Interactive Images (desktop): ✨ Expand Art style reference, the Yes / No questions of the buttons that send
requests, and the ticked character cards with the bar above them."""
import os
import sys
import threading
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
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import Fleet, _png, book  # noqa: E402,F401
from test_interactive_images_characters_gui import (_app, _editor, _names, _owner, _wait, _wait_run,  # noqa: E402,F401
                                                    delete_widgets_after_test)
from test_interactive_images_fix import Painter, _picture  # noqa: E402


@pytest.fixture
def asked(monkeypatch):
    """The questions asked, as ``(title, text)``; ``asked.answer`` is the click, ``asked.count`` the number typed."""
    import interactive_images_gui as ixg

    class Asked(list):
        answer, count = True, 1
    found = Asked()
    monkeypatch.setattr(ixg, '_ask', lambda _parent, title, text: found.append((title, text)) or found.answer)
    monkeypatch.setattr(ixg, '_ask_count', lambda _parent, title, text, _label, _most: (
        found.append((title, text)) or (found.count if found.answer else 0)))
    return found


def _combo_values(editor):
    return [editor.style_ref_combo.itemData(i) for i in range(editor.style_ref_combo.count())]


# ---- Expand Art style reference ------------------------------------------------------------------------------

def test_expand_asks_sends_what_the_page_shows_and_selects_the_new_picture_at_once(book, asked, tmp_path):
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'halgakos_human'})
    saved = []
    owner.save_config = lambda show_message=False: saved.append(dict(owner.config)) or True
    painter = Painter(reply=_picture())
    editor.client_factory = painter.factory
    assert editor.expand_btn.isEnabled() and editor.expand_btn.text() == core.EXPAND_STYLE_LABEL
    assert 'expanded' not in _combo_values(editor)
    asked.answer = False
    editor.expand_btn.click()
    assert asked == [(core.EXPAND_STYLE_TITLE, core.EXPAND_STYLE_QUESTION)] and editor._running is None
    asked.answer = True
    editor.style_ref_combo.setCurrentIndex(editor.style_ref_combo.findData('lilith'))   # not saved
    seen = []
    real = runner.expand_style_reference
    try:
        runner.expand_style_reference = lambda config, *a, **k: seen.append(config) or real(config, *a, **k)
        editor.expand_btn.click()
        assert editor.expand_btn.text() == '⏹ Stop expanding' and not editor.generate_split.isEnabled()
        assert 'Drawing' in editor.expand_note.text() and not editor._cards['Mira'].art_btn.isEnabled()
        _wait(editor)
    finally:
        runner.expand_style_reference = real
    assert seen[0][core.STYLE_REFERENCE_KEY] == 'lilith' and len(painter.sent) == 1
    path = owner.config[core.STYLE_REFERENCE_EXPANDED_PATH_KEY]
    assert os.path.basename(path) == 'art_style_expanded_1.png' and os.path.isfile(path)
    assert owner.config[core.STYLE_REFERENCE_KEY] == 'expanded' and saved[-1] == owner.config      # with no Save
    assert editor.style_reference_value() == 'expanded' and editor._style_ref_source == path
    assert not editor.style_ref_thumb.pixmap().isNull()
    assert _combo_values(editor) == [value for value, _label in core.STYLE_REFERENCE_OPTIONS]
    assert editor.scope_config()[core.STYLE_REFERENCE_EXPANDED_PATH_KEY] == path
    assert editor.expand_btn.text() == core.EXPAND_STYLE_LABEL and editor.expand_btn.isEnabled()
    assert editor.generate_split.isEnabled()


def test_expand_draws_as_many_as_you_ask_for_and_the_newest_is_the_choice(book, asked):
    """Owner 2026-12-31: "expand how many art style references they want", the last one created by default."""
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'halgakos_human'})
    painter = Painter(reply=_picture())
    editor.client_factory = painter.factory
    asked.count = 3
    editor.expand_btn.click()
    assert '3' in editor.expand_note.text()
    _wait(editor)
    rows = owner.config[core.STYLE_REFERENCE_EXPANDED_KEY]
    assert len(painter.sent) == len(rows) == 3 and all(row['on'] for row in rows)
    assert owner.config[core.STYLE_REFERENCE_EXPANDED_PATH_KEY] == rows[-1]['path'] == editor._style_ref_source


def test_the_expand_question_has_a_number_field(book, monkeypatch):
    import interactive_images_gui as ixg
    import review_dialog
    from PySide6.QtWidgets import QSpinBox

    seen = []

    def confirm(_parent, _title, _text, extra=None):
        spin = extra.findChild(QSpinBox)
        seen.append((spin.minimum(), spin.maximum(), spin.value()))
        spin.setValue(4)
        return len(seen) == 1
    monkeypatch.setattr(review_dialog, 'confirm_prompt_profile_action', confirm)
    _owner_, editor = _editor(book)
    ask = lambda: ixg._ask_count(editor, 'Expand', 'How many?', core.EXPAND_STYLE_COUNT_LABEL,  # noqa: E731
                                 core.EXPAND_STYLE_MAX)
    assert (ask(), ask()) == (4, 0) and seen[0] == (1, 20, 1)


def test_a_failed_expansion_says_why_and_changes_nothing(book, asked):
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'halgakos_human'})
    before = dict(owner.config)
    editor.client_factory = Painter(reply='no picture').factory
    editor.expand_btn.click()
    _wait(editor)
    assert 'was not expanded' in editor.expand_note.text() and owner.config == before
    assert editor.style_reference_value() == 'halgakos_human' and 'expanded' not in _combo_values(editor)


def test_stop_ends_an_expansion_and_asks_nothing(book, asked, monkeypatch):
    started = threading.Event()

    def fake(config, output_dir, *, stop_event=None, **_kwargs):
        started.set()
        for _ in range(500):
            if stop_event.is_set():
                break
            threading.Event().wait(0.01)
        return runner.FixResult(stopped=stop_event.is_set())
    monkeypatch.setattr(runner, 'expand_style_reference', fake)
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'halgakos_human'})
    editor.expand_btn.click()
    assert started.wait(10)
    editor.expand_btn.click()
    assert len(asked) == 1 and editor.expand_btn.text() == 'Stopping…'
    _wait(editor)
    assert 'Stopped' in editor.expand_note.text() and core.STYLE_REFERENCE_EXPANDED_PATH_KEY not in owner.config


def test_expand_needs_a_book_a_picture_and_no_other_job(book, asked):
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'none'})
    assert not editor.expand_btn.isEnabled()
    editor.style_ref_combo.setCurrentIndex(editor.style_ref_combo.findData('lilith'))
    assert editor.expand_btn.isEnabled()
    owner._is_any_process_running = lambda: True
    editor._sync_idle()
    assert not editor.expand_btn.isEnabled()


def test_the_new_picture_is_kept_when_the_page_closed_meanwhile(book, asked, monkeypatch):
    import interactive_images_gui as ixg
    from PySide6.QtCore import QCoreApplication, QEvent

    gate = threading.Event()
    path = str(book / 'made.png')
    Path(path).write_bytes(_png((1, 2, 3)))
    monkeypatch.setattr(runner, 'expand_style_reference',
                        lambda *_a, on_path=None, **_k: gate.wait(10) and (
                            on_path(path) or runner.FixResult(path=path, paths=[path])))
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'lilith'})
    editor.expand_btn.click()
    editor.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    again = ixg.ReferencesEditor(owner, output_dir=str(book))   # opened again while it still draws
    gate.set()
    from PySide6.QtTest import QTest
    for _ in range(200):
        if owner.config.get(core.STYLE_REFERENCE_EXPANDED_PATH_KEY):
            break
        QTest.qWait(10)
    assert owner.config[core.STYLE_REFERENCE_EXPANDED_PATH_KEY] == path
    assert again.style_reference_value() == 'expanded' and again._style_ref_source == path


def test_your_own_image_not_saved_yet_is_kept_and_the_note_goes_with_another_choice(book, asked, tmp_path):
    from PySide6.QtCore import QThread
    import interactive_images_gui as ixg

    own = tmp_path / 'mine.png'
    own.write_bytes(_png((9, 9, 9)))
    owner, editor = _editor(book, **{core.STYLE_REFERENCE_KEY: 'lilith'})
    threads = []
    owner.save_config = lambda show_message=False: threads.append(QThread.currentThread()) or True
    editor.client_factory = Painter(reply=_picture()).factory
    editor.style_ref_path = str(own)                                           # picked, no Save
    editor.style_ref_combo.setCurrentIndex(editor.style_ref_combo.findData('custom'))
    editor.expand_btn.click()
    _wait(editor)
    assert threads and set(threads) == {_app().thread()}
    assert editor.expand_note.text().startswith('✅')
    again = ixg.ReferencesEditor(owner, output_dir=str(book))                  # the page closed without Save
    again.style_ref_combo.setCurrentIndex(again.style_ref_combo.findData('custom'))
    assert again._style_ref_source == str(own)
    editor.style_ref_combo.setCurrentIndex(editor.style_ref_combo.findData('lilith'))
    assert editor.expand_note.text() == ''


def test_the_expand_text_is_edited_with_the_other_placeholder_texts(book):
    import interactive_images_gui as ixg

    _app()
    dialog = ixg.PlaceholderTextDialog(_owner(book), None, select='expand_style_reference')
    assert dialog.combo.currentData() == 'expand_style_reference'
    assert dialog.editor.toPlainText() == core.placeholder_default('expand_style_reference')


# ---- the questions ---------------------------------------------------------------------------------------------

def test_no_to_generate_missing_or_generate_references_starts_nothing(book, asked, monkeypatch):
    import interactive_images_gui as ixg

    calls = []
    monkeypatch.setattr(runner, 'build_character_references',
                        lambda *a, **k: calls.append(k['steps']) or runner.ReferenceBuildResult())
    owner, editor = _editor(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    asked.answer = False
    editor.generate_all_btn.click()
    panel.references_split.main.click()
    assert asked == [(core.GENERATE_REFERENCES_TITLE, core.GENERATE_REFERENCES_QUESTION)] * 2 and not calls
    editor.generate_missing('profile')
    editor.generate_missing('art')
    assert 'picture' not in asked[2][1] and 'profile' not in asked[3][1]      # worded for the chosen step
    asked.answer = True
    editor.generate_all_btn.click()
    _wait(editor)
    assert calls == [('profile', 'art')]


def test_build_pending_asks_with_the_number_once_together_with_the_existing_images(book, asked, monkeypatch):
    import interactive_images_gui as ixg
    import interactive_images_progress_core as ipc

    _app()
    calls = []
    monkeypatch.setattr(runner, 'run_interactive_images', lambda *a, **k: calls.append(1) or runner.RunResult())
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    pending = len(ipc.pending_keys(panel.model))
    assert pending
    asked.answer = False
    panel.build_btn.click()
    missing = panel._missing_characters()
    question = core.build_pending_question(pending, missing)
    assert missing and f"pictures of {missing} character" in question
    assert asked == [(core.BUILD_PENDING_TITLE, question)] and not calls
    monkeypatch.setattr(core, 'existing_images_warning', lambda _s: "It has pictures.\n\nThey stay. Continue?")
    panel.build_btn.click()
    assert len(asked) == 2 and asked[1][1] == question + "\n\nIt has pictures.\n\nThey stay."
    monkeypatch.setattr(core, 'existing_images_warning', lambda _s: '')
    asked.answer = True
    panel.build_btn.click()
    _wait_run(owner)
    assert calls == [1] and len(asked) == 3
    monkeypatch.setattr(ipc, 'needs_build', lambda _row: False)               # the run would still draw characters
    asked.answer = False
    panel.build_btn.click()
    assert asked[3][1].startswith("No chapter is pending. Make the missing profiles") and calls == [1]
    asked.answer = True
    del asked[3:]
    owner.config['interactive_images_reference_auto'] = False                  # nothing to make: no question
    panel.build_btn.click()
    _wait_run(owner)
    assert len(asked) == 3 and calls == [1, 1]


def test_building_chosen_chapters_keeps_the_title_of_the_existing_images_question(book, asked, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    panel = ixg.ImagesFilePanel(_owner(book), None, str(book))
    monkeypatch.setattr(core, 'existing_images_warning', lambda _s: "It has pictures. Continue?")
    asked.answer = False
    panel._build([panel._rows[0].key])
    assert asked == [(core.EXISTING_IMAGES_TITLE, "It has pictures. Continue?")]


# ---- the ticked cards ------------------------------------------------------------------------------------------

def test_the_box_of_a_card_and_the_bar_regenerate_the_ticked_characters_in_one_job(book, asked, monkeypatch):
    _owner_, editor = _editor(book)
    names = _names(editor)
    started = []
    monkeypatch.setattr(editor, '_start', lambda *args, **kwargs: started.append(args) or True)
    buttons = [button for button, _text, _steps in editor._selection_buttons]
    assert not any(button.isEnabled() for button in buttons) and editor.selection_label.text() == '0 selected'
    card = editor._cards[names[1]]
    assert card.select_cb is not card.narrator_cb and not card.is_expanded()
    card.select_cb.click()
    assert editor.selected_names() == [names[1]] and not card.narrator_cb.isChecked()
    editor._cards[names[0]].select_cb.click()
    core.set_profile(editor.refs, names[0], 'mine', 'edited')
    assert [b.text() for b in buttons] == ['Regenerate profiles (2)', 'Regenerate art (2)', 'Regenerate both (2)']
    asked.answer = False
    buttons[2].click()
    title, text = asked[0]
    assert title == 'Regenerate profiles and art' and 'the 2 selected' in text and f'replaced: {names[0]}' in text
    assert not started
    asked.answer = True
    for button in buttons:
        button.click()
    assert started == [(names[:2], True, steps) for steps in (('profile',), ('art',), ('profile', 'art'))]
    assert len(asked) == 4 and 'own text' not in asked[2][1]
    card.select_cb.click()
    assert editor.selected_names() == [names[0]] and not card.select_cb.isChecked()


def test_the_bar_draws_the_ticked_characters_again_and_keeps_their_old_art(book, asked):
    _owner_, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    names = _names(editor)
    editor._start([names[0]], True, ('profile', 'art'))
    _wait(editor)
    before = core.art_versions(editor.refs, names[0])
    del fleet.sent[:]
    for name in names[:2]:                                                     # the second has no art yet
        editor._cards[name].select_cb.click()
    editor.regenerate_both_btn.click()
    assert not editor.regenerate_both_btn.isEnabled() and editor.select_none_btn.isEnabled()
    _wait(editor)
    assert len(asked) == 1 and len(fleet.of('text', runner.PROFILE_CONTEXT)) == 2 and fleet.of('image')
    assert len(core.art_versions(editor.refs, names[0])) == len(before) + 1
    for name in names[:2]:
        for rel in core.character_images(editor.refs, name)[1]:
            assert os.path.isfile(os.path.join(core.interactive_dir(str(book)), rel))
    assert core.character_images(editor.refs, names[1])[1] and not core.character_images(editor.refs, names[2])[1]
    assert editor.selected_names() == names[:2] and editor.regenerate_both_btn.isEnabled()


def test_the_ticks_survive_a_filter_a_refresh_and_cards_not_made_yet(book, monkeypatch):
    _owner_, editor = _editor(book)
    names = _names(editor)
    editor.select_all_btn.click()
    assert editor.selected_names() == names and not editor.select_all_btn.isEnabled()
    everyone = editor._card_rows()
    monkeypatch.setattr(editor, '_card_rows', lambda: everyone[:1])            # a filter hides the others
    editor._render()
    assert editor.selected_names() == names[:1] and editor.selection_label.text() == '1 selected'
    monkeypatch.setattr(editor, '_card_rows', lambda: everyone)
    monkeypatch.setattr(editor, '_work_cards', lambda *_a: None)               # their cards are not made yet
    editor._render()
    assert len(editor._cards) == 1 and editor.selected_names() == names
    monkeypatch.undo()
    editor._render()
    assert all(editor._cards[name].select_cb.isChecked() for name in names)
    editor.select_none_btn.click()
    assert not editor.selected_names() and not any(card.select_cb.isChecked() for card in editor._cards.values())
    editor.select_all()
    editor._load(None)                                                         # another book
    assert editor.selected_names() == [] and not editor._selected_names


def test_the_bar_waits_while_a_job_runs(book):
    owner, editor = _editor(book)
    editor.select_all()
    assert editor.regenerate_art_btn.isEnabled()
    owner._is_any_process_running = lambda: True
    editor._sync_idle()
    assert not editor.regenerate_art_btn.isEnabled() and editor.select_none_btn.isEnabled()


def test_the_card_buttons_sit_in_the_same_place_whatever_the_first_line_says(book):
    _owner_, editor = _editor(book)
    editor.resize(2600, 800)   # wide enough for one line whatever the fonts
    editor.show()
    names = _names(editor)
    cards = [editor._cards[name] for name in names[:2]]
    cards[0].gender.setText('A very long gender text')
    cards[0].gender.show()
    cards[1].gender.hide()
    core.set_profile(editor.refs, names[1], 'x', 'auto')
    cards[1].refresh(editor.refs, '', '', None)
    for card in cards:
        card.thumb.setFixedHeight(140)   # taller than the text beside it, as with small fonts
    for _ in range(3):
        _app().processEvents()
    places = [[button.mapTo(card, button.rect().topLeft()).toTuple() for button in (card.profile_btn, card.art_btn)]
              for card in cards]
    assert places[0] == places[1]


def test_a_crashed_regeneration_is_not_called_a_fix(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner(book)
    gallery = ixg.InteractiveImagesGalleryDialog(owner, str(book), None)
    for run, verb in (({'kind': 'redraw', 'fix': False}, 'regeneration'), ({'kind': 'redraw', 'fix': True}, 'fix'),
                      ({'kind': 'regenerate_image'}, 'regeneration'), ({'kind': 'fix'}, 'fix')):
        owner._interactive_images_run = dict(run, done=True)
        gallery._on_fix_finished(str(book), RuntimeError('boom'))
        assert gallery.note.text() == f'The {verb} failed: boom'
