"""Interactive Images, the Characters page (desktop): a card button never moves the cards list (owner 2026-12-18:
"why does clicking regenerate art affect my scroll position, buttons shouldn't push my scroll position"), and the
page is two columns: the settings and the art style on the left, the cards on the right ("move the settings and
reference image to the left, and the profiles to the right")."""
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
from test_interactive_images_characters import Fleet, _png, book  # noqa: E402,F401
from test_interactive_images_characters_gui import (_app, _editor, _wait,  # noqa: E402,F401
                                                    delete_widgets_after_test)

EXTRA = ['Aldric', 'Brenna', 'Corwin', 'Dalia', 'Edrik', 'Fenna', 'Gareth', 'Halde']


def _shown_editor(book, height=900):
    """The page on screen (not drawn), with eleven cards that have a profile, all unfolded but two."""
    from PySide6.QtCore import Qt

    owner, editor = _editor(book)
    core.add_reference_names(editor.refs, EXTRA)
    for name in ['Mira', 'Tomas', 'Hana'] + EXTRA:
        core.set_profile(editor.refs, name, f'{name}: tall, dark coat.', 'auto')
    editor.save()
    editor._card_names = None
    editor._render()
    for name in list(editor._cards)[2:]:
        editor._cards[name].set_expanded(True)
    editor.setAttribute(Qt.WA_DontShowOnScreen, True)
    editor.resize(1400, height)
    editor.show()
    editor.activateWindow()
    for _ in range(3):
        _app().processEvents()
    return owner, editor


def _settle():
    from PySide6.QtTest import QTest
    for _ in range(3):
        _app().processEvents()
    QTest.qWait(30)


def _card_in_view(editor):
    """A card wholly inside the cards viewport (not the first one)."""
    viewport = editor.scroll.viewport()
    for name in editor._card_names[1:]:
        card = editor._cards[name]
        top = card.mapTo(viewport, card.rect().topLeft()).y()
        if top >= 0 and top + card.head.height() <= viewport.height():
            return card
    raise AssertionError("no card in view")


def _top_in_view(editor, card):
    return card.mapTo(editor.scroll.viewport(), card.rect().topLeft()).y()


@pytest.mark.parametrize('button', ['art_btn', 'profile_btn', 'more_art_btn'])
def test_a_card_button_keeps_the_scroll_position_through_the_whole_job(book, button):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    _owner_, editor = _shown_editor(book)
    fleet = Fleet()
    if button == 'more_art_btn':
        # every card has drawn art and a profile with outfits it has no sheet of: Add additional art is enabled
        from test_interactive_images_additional_art import OUTFITS_PROFILE, SheetFleet
        fleet = SheetFleet()
        refs = editor.refs
        for name in editor._card_names:
            core.set_profile(refs, name, OUTFITS_PROFILE, 'edited')
            core.add_generated_image(str(book), refs, name, _png(), 'png')
        editor.save()
        editor._render()
        _settle()
    editor.client_factory = fleet.factory
    bar = editor.scroll.verticalScrollBar()
    assert bar.maximum() > 0, "the cards should not all fit"
    bar.setValue(bar.maximum() // 2)
    _settle()
    kept = bar.value()
    card = _card_in_view(editor)
    widget = getattr(card, button)
    assert widget.isEnabled() and not widget.isHidden()
    QTest.mouseClick(widget, Qt.LeftButton)           # the click also gives the button the keyboard focus
    assert editor._running is not None
    _settle()
    assert bar.value() == kept, "the click (the job starting) moved the list"
    # the disabled button's focus went to the list itself, not to a profile box further down
    assert editor.window().focusWidget() is editor.scroll
    where = _top_in_view(editor, card)
    _wait(editor)
    _settle()
    # the clicked card is where it was (the cards above may have changed height: the view follows them)
    assert _top_in_view(editor, card) == where, "the job's end moved the card"
    editor.hide()
    editor.deleteLater()


def test_the_narrator_box_keeps_the_scroll_position(book):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    _owner_, editor = _shown_editor(book)
    bar = editor.scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    _settle()
    kept = bar.value()
    card = _card_in_view(editor)
    QTest.mouseClick(card.narrator_cb, Qt.LeftButton)
    _settle()
    assert core.narrator_name(core.load_references(str(book))) == card.name and bar.value() == kept
    editor.hide()
    editor.deleteLater()


def test_the_page_is_two_columns_settings_left_cards_right_and_remembers_the_widths(book):
    from PySide6.QtWidgets import QGroupBox

    owner, editor = _shown_editor(book, height=800)
    splitter = editor.splitter
    left, right = splitter.widget(0), splitter.widget(1)
    assert left is editor.settings_scroll
    boxes = [box.title() for box in left.widget().findChildren(QGroupBox)]
    assert boxes == ['Which characters', 'Art style']
    for widget in (editor.types_row, editor.pick_btn, editor.max_chars_spin, editor.sheets_sent_spin, editor.auto_cb,
                   editor.style_ref_combo, editor.style_ref_thumb, editor.style_list):
        assert left.widget().isAncestorOf(widget)
    for widget in (editor.generate_split, editor.redraw_btn, editor.status, editor.search_edit, editor.add_char_btn,
                   editor.scroll):
        assert right.isAncestorOf(widget)
    assert not editor.splitter.isAncestorOf(editor.book_combo) and not splitter.isAncestorOf(editor.glossary_label)
    # the cards take the whole height of their column under the toolbar
    assert editor.scroll.height() > right.height() - editor.generate_split.height() - editor.selection_bar.height() - \
        editor.add_char_btn.height() - 50
    assert left.width() >= 380 and right.width() > left.width()
    splitter.moveSplitter(520, 1)
    _settle()
    assert owner.config['interactive_images_characters_splitter'] == splitter.sizes()
    saved = []
    owner.save_config = lambda show_message=False: saved.append(1) or True
    editor.hide()
    assert saved
    sizes = list(owner.config['interactive_images_characters_splitter'])
    import interactive_images_gui as ixg
    again = ixg.ReferencesEditor(owner, output_dir=str(book))
    assert ixg._remembered_splitter_sizes(owner.config) == sizes
    assert ixg._remembered_splitter_sizes({'interactive_images_characters_splitter': 'x'}) == [460, 690]
    assert ixg._remembered_splitter_sizes({'interactive_images_characters_splitter': [100, 500]}) == [380, 500]
    again.deleteLater()
    editor.deleteLater()


def test_a_card_kept_through_a_rebuild_still_grows_when_it_unfolds(book):
    """The list is rebuilt (another pick or filter) with the same card objects: unfolding one of them afterwards
    must push the next cards down (the layout items taken out but left alive kept its old height, and the cards
    overlapped)."""
    from PySide6.QtCore import Qt

    _owner_, editor = _editor(book)
    core.add_reference_names(editor.refs, EXTRA[:3])
    editor.save()
    mira = editor._cards['Mira']
    editor._card_names = None
    editor._render()                                  # the rebuild: Mira's card is kept
    assert editor._cards['Mira'] is mira
    editor.setAttribute(Qt.WA_DontShowOnScreen, True)
    editor.resize(1400, 900)
    editor.show()
    _settle()
    folded = mira.height()
    mira.set_expanded(True)
    _settle()
    assert mira.height() > folded + 50
    assert editor._cards['Tomas'].geometry().top() >= mira.geometry().bottom()
    editor.hide()
    editor.deleteLater()


def test_a_card_growing_above_the_view_keeps_the_visible_card_in_place(book):
    _owner_, editor = _shown_editor(book)
    bar = editor.scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    _settle()
    card = _card_in_view(editor)
    above = editor._cards[editor._card_names[0]]
    assert _top_in_view(editor, above) + above.height() < 0, "the first card should be above the view"
    where = _top_in_view(editor, card)
    real_refresh = above.refresh

    def taller(*args, **kwargs):   # a refresh that makes the card above taller (its pictures and profile show)
        real_refresh(*args, **kwargs)
        above.set_expanded(True)
    above.refresh = taller
    editor._running = {'thread': None}
    height = above.height()
    editor._on_progress(above.name, 'done')
    _settle()
    assert above.height() > height + 50
    assert _top_in_view(editor, card) == where
    editor._running = None
    editor.hide()
    editor.deleteLater()


# ---- the character search (owner: "we need a character search bar here") -------------------------------------------

def _visible(editor):
    return [name for name in editor._card_names if name in editor._cards and not editor._cards[name].isHidden()]


def _find(editor, text):
    editor.search_edit.setText(text)
    editor._apply_search()   # (the pause after the last key)
    _settle()


def _named(monkeypatch, name, ok=True):
    from PySide6.QtWidgets import QInputDialog
    monkeypatch.setattr(QInputDialog, 'getText', staticmethod(lambda *_a, **_k: (name, ok)))


def test_the_search_matches_every_word_in_the_shown_and_the_original_name_only():
    entries = [{'translated_name': 'Tomas Vale', 'raw_name': '\ud1a0\ub9c8\uc2a4', 'description': 'a knight', 'aliases': ['Tom']},
               {'translated_name': '', 'raw_name': '\ubbf8\ub77c'}]
    names = ['Tomas Vale', '\ubbf8\ub77c', 'Zed']
    for query, found in (('vale TOMAS', names[:1]), ('\ub9c8\uc2a4 vale', names[:1]), ('knight', []), ('tomas zed', []),
                         ('\ubbf8', names[1:2]), ('ZE', names[2:]), ('  ', names)):
        assert core.characters_matching(entries, names, query) == found, query


def test_typing_filters_the_cards_after_a_pause_and_keeps_them_and_their_drafts(book):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    _owner_, editor = _shown_editor(book)
    everyone, cards = list(editor._card_names), dict(editor._cards)
    bar = editor.scroll.verticalScrollBar()
    bar.setValue(bar.maximum())
    cards['Mira'].set_expanded(True)
    cards['Mira'].profile.setPlainText('typed, not saved yet')
    editor.hide()                                                              # the keys need the active window
    editor.setAttribute(Qt.WA_DontShowOnScreen, False)
    editor.show()
    editor.activateWindow()
    _settle()
    QTest.keyClick(editor, Qt.Key_F, Qt.ControlModifier)
    assert editor.window().focusWidget() is editor.search_edit
    QTest.keyClicks(editor.search_edit, 'DAL')
    assert _visible(editor) == everyone                                        # still typing
    QTest.qWait(250)
    assert _visible(editor) == ['Dalia'] and bar.value() == 0
    assert editor.search_count.text() == f'1 of {len(everyone)}' and not editor.search_count.isHidden()
    editor._render()                                                           # a refresh keeps the filter
    assert _visible(editor) == ['Dalia'] and editor._cards == cards
    assert cards['Mira'].profile.toPlainText() == 'typed, not saved yet'
    _find(editor, 'zzz')
    assert _visible(editor) == [] and editor.empty_label.text() == 'No character matches "zzz"'
    assert not editor.empty_label.isHidden() and not editor.clear_search_btn.isHidden()
    assert editor.generate_split.isEnabled() and not editor.select_all_btn.isEnabled()
    editor.clear_search_btn.click()
    assert _visible(editor) == everyone and editor.empty_label.isHidden() and editor.clear_search_btn.isHidden()
    _find(editor, 'mira')
    QTest.keyClick(editor.search_edit, Qt.Key_Escape)
    assert editor.search_edit.text() == '' and _visible(editor) == everyone and editor.search_count.isHidden()
    assert editor._cards == cards and editor.isVisible()
    editor.hide()
    editor.deleteLater()


def test_the_ticks_survive_the_search_and_select_all_takes_the_shown_ones(book, monkeypatch):
    import interactive_images_gui as ixg

    _owner_, editor = _shown_editor(book)
    editor.card_clicked('Mira', False)
    editor.card_clicked('Halde', False)
    _find(editor, 'en')                                                        # Brenna, Fenna
    assert _visible(editor) == ['Brenna', 'Fenna'] and editor.selection_label.text() == '2 selected (2 hidden)'
    editor.card_clicked('Brenna', True)                                        # its start is hidden: this card only
    editor.card_clicked('Fenna', True)                                         # the range of the shown order
    assert editor.selection_label.text() == '4 selected (2 hidden)' and not editor.select_all_btn.isEnabled()
    assert editor.selected_names() == ['Mira', 'Brenna', 'Fenna', 'Halde']
    asked, started = [], []
    monkeypatch.setattr(ixg, '_ask', lambda _p, _t, text: asked.append(text) or True)
    monkeypatch.setattr(editor, '_start', lambda names, *_a, **_k: started.append(names) or True)
    assert editor.regenerate_art_btn.text() == 'Regenerate art (4)'
    editor.regenerate_art_btn.click()
    assert 'the 4 selected' in asked[0] and started == [['Mira', 'Brenna', 'Fenna', 'Halde']]
    editor.select_none_btn.click()
    assert editor.selection_label.text() == '0 selected' and editor.selected_names() == []
    editor.select_all_btn.click()
    editor.clear_search()
    assert editor.selected_names() == ['Brenna', 'Fenna'] and editor.selection_label.text() == '2 selected'
    editor.hide()
    editor.deleteLater()


def test_add_character_shows_the_new_card_or_goes_to_the_one_there(book, monkeypatch):
    _owner_, editor = _shown_editor(book)
    before = list(editor._card_names)
    _named(monkeypatch, 'ignored', ok=False)
    editor.add_char_btn.click()
    assert editor._card_names == before
    _find(editor, 'mira')
    _named(monkeypatch, '  gareth ')                                           # there, hidden by the search
    editor.add_char_btn.click()
    _settle()
    assert editor._card_names == before and editor.search_edit.text() == ''
    view = editor.scroll.viewport()
    assert 0 <= _top_in_view(editor, editor._cards['Gareth']) < view.height()
    _find(editor, 'mira')
    _named(monkeypatch, 'Zed  Marrow')
    editor.add_char_btn.click()
    _settle()
    assert 'Zed Marrow' in core.load_references(str(book))['characters'] and _visible(editor) == before + ['Zed Marrow']
    assert 0 <= _top_in_view(editor, editor._cards['Zed Marrow']) < view.height()
    editor.hide()
    editor.deleteLater()


def test_the_searched_cards_are_made_first_and_the_search_stays_lazy(book, monkeypatch):
    """500 characters in the settings window (cards made a few at a time): a search shows its card at once."""
    from PySide6.QtTest import QTest
    import interactive_images_gui as ixg

    refs = core.load_references(str(book))
    core.add_reference_names(refs, [f'Person {i:03d}' for i in range(500)])
    core.save_references(str(book), refs)
    owner, _first = _editor(book)
    editor = ixg.ReferencesEditor(owner, output_dir=str(book), defer_load=True)
    editor.setAttribute(ixg.Qt.WA_DontShowOnScreen, True)
    editor.resize(1100, 800)
    editor.show()
    for _ in range(500):
        QTest.qWait(10)
        if editor._cards:
            break
    editor._cards_timer.stop()
    assert 0 < len(editor._cards) < 400
    editor.search_edit.setText('499')
    editor._apply_search()
    editor._cards_timer.stop()
    assert editor._cards_todo[0] == 'Person 499' and editor.empty_label.text() == 'Loading characters… (0 of 1)'
    editor._continue_cards()
    editor._cards_timer.stop()
    assert _visible(editor) == ['Person 499'] and editor.empty_label.isHidden()
    assert len(editor._cards) < 450
    editor.clear_search()
    editor.go_to_card('Person 480')
    editor._cards_timer.stop()
    assert 'Person 480' in editor._cards and not editor._cards['Person 480'].isHidden()
    editor.hide()
    editor.deleteLater()


@pytest.mark.parametrize('typed, card', [
    ('Hana', 'Hana'),               # also an alias of Tomas: the shown name comes first
    ('\ud1a0\ub9c8\uc2a4', 'Tomas'), ('tom', 'Tomas'), ('HANNIE', 'Hana')])
def test_add_character_goes_to_the_character_of_an_original_name_or_alias_in_any_case(book, monkeypatch, typed, card):
    _owner_, editor = _shown_editor(book)
    for entry in editor._entries:
        entry['aliases'] = {'Tomas': ['Tom', 'Hana'], 'Hana': ['Hannie']}.get(entry['translated_name'], [])
    before, went = list(editor._card_names), []
    monkeypatch.setattr(editor, 'go_to_card', went.append)
    _named(monkeypatch, typed)
    editor.add_char_btn.click()
    assert went == [card] and editor._card_names == before
    assert typed not in core.load_references(str(book))['characters'] or typed == card
    editor.hide()
    editor.deleteLater()


def test_the_page_shows_what_another_job_drew_and_never_saves_over_it(book):
    """Progress Manager > Generate references with the Characters page open: its old copy is not saved again."""
    from types import SimpleNamespace
    import interactive_images_gui as ixg

    owner, editor = _shown_editor(book)
    owner._interactive_images_run = {'thread': SimpleNamespace(is_alive=lambda: True), 'kind': 'references'}
    ixg.notify_run_state(owner)
    refs = core.load_references(str(book))
    drawn = core.add_generated_image(str(book), refs, 'Hana', _png(), 'png')
    refs[core.STYLE_TURN_KEY] = 5
    core.save_references(str(book), refs)
    owner._interactive_images_run['done'] = True
    ixg.notify_run_state(owner)
    editor.set_priority('Mira', 3)
    refs = core.load_references(str(book))
    assert refs['characters']['Hana'] == [drawn] and refs[core.STYLE_TURN_KEY] == 5
    assert core.character_priority(refs, 'Mira') == 3
    editor.hide()
    editor.deleteLater()
