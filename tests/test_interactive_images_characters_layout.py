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
    for widget in (editor.generate_split, editor.redraw_btn, editor.status, editor.name_edit, editor.add_char_btn,
                   editor.scroll):
        assert right.isAncestorOf(widget)
    assert not editor.splitter.isAncestorOf(editor.book_combo) and not splitter.isAncestorOf(editor.glossary_label)
    # the cards take the whole height of their column under the toolbar
    assert editor.scroll.height() > right.height() - editor.generate_split.height() - editor.selection_bar.height() - 40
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
