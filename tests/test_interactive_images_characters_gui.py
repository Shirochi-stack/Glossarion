"""Interactive Images, the Characters menu (desktop): one card per glossary character with its reference art,
glossary line and editable profile; the filter row built from the Emergency Glossary Compliance widgets; the
Generate / Regenerate buttons on a worker thread; the Progress Manager button that opens it."""
import json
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

import TransateKRtoEN  # noqa: E402,F401  (the worker thread imports it lazily; ~30 s cold, so warm it up here)
import interactive_images_core as core  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import prompt_defaults  # noqa: E402
from test_interactive_images_characters import CONFIG, PROFILE_REPLY, Fleet, _png, book  # noqa: E402,F401


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def delete_widgets_after_test(monkeypatch):
    """Close and delete every window a test built (Linux CI crashes at exit otherwise); no save sound."""
    from PySide6.QtCore import QCoreApplication, QEvent

    import qt_widget_helpers

    monkeypatch.setattr(qt_widget_helpers, 'saved_beep', lambda: None)
    app = _app()
    before = list(app.topLevelWidgets())
    yield
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _owner(book, **extra):
    logs = []
    owner = SimpleNamespace(config=dict(CONFIG, **extra), logs=logs, saves=0)
    owner.save_config = lambda show_message=False: True
    owner.append_log = logs.append
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    return owner


def _editor(book, **extra):
    import interactive_images_gui as ixg

    _app()
    owner = _owner(book, **extra)
    editor = ixg.ReferencesEditor(owner, output_dir=str(book))
    return owner, editor


def _wait(editor, seconds=15):
    from PySide6.QtTest import QTest

    waited = 0
    while editor._running is not None and waited < seconds * 1000:
        QTest.qWait(20)
        waited += 20
    QTest.qWait(30)
    assert editor._running is None, "the run did not finish"


def _names(editor):
    return list(editor._card_names)


def _wheel(widget):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    event = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120),
                        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    widget.wheelEvent(event)


def test_the_menu_lists_the_glossary_characters_with_their_glossary_line_and_the_house_widgets(book):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QComboBox, QStyle, QStyleOptionSpinBox

    owner, editor = _editor(book)
    editor.show()
    assert _names(editor) == ['Mira', 'Tomas', 'Hana']
    mira = editor._cards['Mira']
    assert mira.entry.text() == 'Mira: a young mage' and not mira.entry.isHidden()
    assert editor._cards['Tomas'].entry.text() == 'Tomas'
    assert mira.profile_btn.text() == 'Generate profile' and mira.art_btn.text() == 'Generate art'
    assert mira.save_btn.text().startswith('💾')
    # the entry types row is the Emergency Glossary Compliance one, the dropdown in the house style
    combo = editor.types_row.findChild(QComboBox)
    assert [combo.itemText(i) for i in range(combo.count())] == ['Characters', 'All', 'Custom']
    assert "Halgakos.ico" in combo.styleSheet() and "width: 22px" in combo.styleSheet()
    combo.setCurrentIndex(0)
    _wheel(combo)
    assert combo.currentIndex() == 0
    assert editor.scope_config() == {
        'interactive_images_reference_mode': 'characters', 'interactive_images_reference_custom_types': [],
        'interactive_images_reference_min_chars': 3, 'interactive_images_reference_max_characters': 12,
        'interactive_images_profile_max_passages': 12, 'interactive_images_reference_auto': True}
    # minimum letters (the compliance slider): Tomas has 5 letters, Mira and Hana 4
    assert editor.min_slider.maximum() == 10 and editor.min_slider.objectName() == 'interactive_images_reference_min_chars'
    editor.min_slider.setValue(5)
    editor._render()
    assert _names(editor) == ['Tomas'] and editor.scope_config()['interactive_images_reference_min_chars'] == 5
    editor.min_slider.setValue(0)
    combo.setCurrentIndex(1)                                           # All
    assert editor.scope_config()['interactive_images_reference_mode'] == 'all'
    editor._render()
    assert _names(editor) == ['Mira', 'Tomas', 'Hana']
    # the cap is a native spin box: no sheet, the wheel does nothing, the up button works
    spin = editor.max_chars_spin
    assert spin.value() == 12 and spin.styleSheet() == '' and 'QSpinBox' not in editor.window().styleSheet()
    _wheel(spin)
    assert spin.value() == 12
    option = QStyleOptionSpinBox()
    spin.initStyleOption(option)
    up = spin.style().subControlRect(QStyle.CC_SpinBox, option, QStyle.SC_SpinBoxUp, spin)
    QTest.mouseClick(spin, Qt.LeftButton, Qt.NoModifier, up.center())
    assert spin.value() == 13
    spin.setValue(2)
    editor._render()
    assert _names(editor) == ['Mira', 'Tomas']                         # glossary order, capped
    spin.setValue(0)
    editor._render()
    assert _names(editor) == ['Mira', 'Tomas', 'Hana']                 # 0 = no cap
    assert editor.auto_cb.isChecked() and editor.generate_all_btn.text().startswith('✨')


def test_the_card_shows_the_profile_the_pictures_and_keeps_names_outside_the_glossary(book):
    owner, editor = _editor(book)
    refs = editor.refs
    core.set_profile(refs, 'Mira', 'Tall, silver hair.', 'auto')
    core.add_reference_image(str(book), refs, None, 'Mira', data=_png(), ext='.png')
    core.add_generated_image(str(book), refs, 'Mira', _png((0, 0, 200)), 'png')
    core.add_reference_image(str(book), refs, None, 'Wanderer', data=_png(), ext='.png')      # not in the glossary
    editor.save()
    editor._card_names = None
    editor._render()
    assert _names(editor) == ['Mira', 'Tomas', 'Hana', 'Wanderer']
    mira, wanderer = editor._cards['Mira'], editor._cards['Wanderer']
    assert mira.profile.toPlainText() == 'Tall, silver hair.' and 'written from the chapters' in mira.state.text()
    assert mira.profile_btn.text() == 'Regenerate profile' and mira.art_btn.text() == 'Regenerate art'
    from PySide6.QtWidgets import QLabel
    pictures = [w for w in mira.thumbs.findChildren(QLabel) if w.pixmap() is not None and not w.pixmap().isNull()]
    assert len(pictures) == 2 and wanderer.note.text() == '(not in glossary)'
    assert editor._cards['Hana'].state.text() == 'no profile'


def test_saving_the_profile_marks_it_as_yours_and_a_draft_survives_a_refresh(book):
    owner, editor = _editor(book)
    mira = editor._cards['Mira']
    mira.profile.setPlainText('Silver hair, green coat.')
    assert 'unsaved' in mira.state.text() and editor._drafts['Mira'] == 'Silver hair, green coat.'
    editor._render()                                                   # a refresh keeps what is being typed
    assert editor._cards['Mira'].profile.toPlainText() == 'Silver hair, green coat.'
    editor._cards['Mira'].save_btn.click()
    refs = core.load_references(str(book))
    assert refs['profiles']['Mira']['text'] == 'Silver hair, green coat.' and refs['profiles']['Mira']['source'] == 'edited'
    assert 'Mira' not in editor._drafts and 'edited by you' in editor._cards['Mira'].state.text()
    editor._cards['Mira'].profile.setPlainText('')
    editor._cards['Mira'].save_btn.click()                             # an empty text removes the profile
    assert 'Mira' not in core.load_references(str(book))['profiles']


def test_the_generate_buttons_write_the_profile_then_draw_the_picture_and_never_block_the_window(book):
    owner, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    mira = editor._cards['Mira']
    mira.profile_btn.click()
    assert editor._running is not None and not mira.profile_btn.isEnabled() and editor.stop_btn.isEnabled()
    _wait(editor)
    mira = editor._cards['Mira']                                       # the list is rebuilt when a run ends
    assert mira.profile.toPlainText() == PROFILE_REPLY and mira.profile_btn.text() == 'Regenerate profile'
    assert [r['kind'] for r in fleet.sent] == ['text'] and mira.profile_btn.isEnabled() and not editor.stop_btn.isEnabled()
    editor._cards['Mira'].art_btn.click()
    _wait(editor)
    card = editor._cards['Mira']
    assert card.art_btn.text() == 'Regenerate art' and fleet.sent[-1]['ratio'] == '3:4'
    assert fleet.text(fleet.sent[-1]).endswith('Appearance: ' + PROFILE_REPLY)
    assert 'Done: 0 profile(s), 1 picture(s)' in editor.status.text()


def test_regenerating_your_own_profile_asks_first(book, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor = _editor(book)
    core.set_profile(editor.refs, 'Hana', 'My own Hana.', 'edited')
    editor.save()
    editor._render()
    fleet = Fleet()
    editor.client_factory = fleet.factory
    asked = []
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: asked.append(text) or False)
    editor._cards['Hana'].profile_btn.click()
    assert asked and 'your own text' in asked[0] and editor._running is None and not fleet.sent
    assert core.load_references(str(book))['profiles']['Hana']['text'] == 'My own Hana.'
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: True)
    editor._cards['Hana'].profile_btn.click()
    _wait(editor)
    refs = core.load_references(str(book))
    assert refs['profiles']['Hana']['text'] == PROFILE_REPLY and refs['profiles']['Hana']['source'] == 'auto'


def test_generate_all_missing_can_be_stopped(book):
    owner, editor = _editor(book)
    gate, started = threading.Event(), threading.Event()
    sent = []

    def factory(kind, model, config, output_dir):
        class Client:
            tls = threading.local()
            _forced_image_output_aspect_ratio = None

            def _get_thread_local_client(self):
                return self.tls

            def send(self, messages, temperature=None, max_tokens=None, context=None):
                sent.append(kind)
                started.set()
                gate.wait(10)
                if kind == 'image':
                    self.tls._last_generated_image_bytes = _png()
                    return '', 'stop'
                return PROFILE_REPLY, 'stop'

        return Client()

    editor.client_factory = factory
    editor.generate_all_btn.click()
    assert started.wait(10) and editor._running is not None
    assert not editor.generate_all_btn.isEnabled() and editor.stop_btn.isEnabled()
    editor.stop_btn.click()
    assert 'Stopping' in editor.status.text()
    gate.set()
    _wait(editor)
    assert 'stopped' in editor.status.text() and sent == ['text']          # no second request after Stop
    assert editor.generate_all_btn.isEnabled() and not editor.stop_btn.isEnabled()


def test_add_own_image_and_remove(book, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor = _editor(book)
    mine = book / 'mine.png'
    mine.write_bytes(_png())
    monkeypatch.setattr(editor, '_pick_images', lambda: [str(mine)])
    editor._cards['Mira'].add_btn.click()
    refs = core.load_references(str(book))
    assert len(refs['characters']['Mira']) == 1 and refs['generated'] == []
    assert core.character_images(refs, 'Mira')[0] == refs['characters']['Mira']
    core.set_profile(editor.refs, 'Mira', 'Tall.', 'auto')
    editor.save()
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: False)
    editor._cards['Mira'].remove_btn.click()                            # declined: everything stays
    assert core.load_references(str(book))['characters']['Mira']
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: True)
    editor._cards['Mira'].remove_btn.click()
    refs = core.load_references(str(book))
    assert 'Mira' not in refs['characters'] and 'Mira' not in refs['profiles']
    assert not list((book / core.INTERACTIVE_FOLDER / 'references').glob('mira_*'))     # the file is deleted too


def test_the_dialog_has_the_characters_page_and_saves_its_settings_and_the_two_new_prompts(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner(book)
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))
    assert [dialog.main_tabs.tabText(i) for i in range(dialog.main_tabs.count())] == ['Settings', 'Characters']
    assert dialog.main_tabs.widget(1) is dialog.references
    assert dialog.editors['profile'].toPlainText() == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert dialog.editors['reference'].toPlainText() == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    assert dialog.editors['image'].toPlainText() == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_IMAGE_PROMPT
    # the placeholders of the new prompts are described like the others
    assert core.describe_placeholder('passages', owner.config, field='profile')['per_request']
    assert core.describe_placeholder('character_profile', owner.config, field='reference')['per_request']
    assert core.describe_placeholder('character_profiles', owner.config, field='image')['per_request']
    dialog.references.max_chars_spin.setValue(5)
    dialog.references.auto_cb.setChecked(False)
    dialog.references.passages_spin.setValue(8)
    dialog.editors['profile'].setPlainText('zq {character_name}')
    dialog._save_all()
    assert owner.config['interactive_images_reference_max_characters'] == 5
    assert owner.config['interactive_images_reference_auto'] is False
    assert owner.config['interactive_images_profile_max_passages'] == 8
    assert owner.config['interactive_images_reference_mode'] == 'characters'
    assert owner.config['interactive_images_profile_prompt'] == 'zq {character_name}'
    assert owner.config['interactive_images_reference_prompt'] == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    settings = core.settings_from_config(owner.config)
    assert (settings.reference_max_characters, settings.reference_auto, settings.profile_prompt) == (5, False, 'zq {character_name}')
    # a Characters run uses the dialog as it shows now, saved or not
    dialog.editors['reference'].setPlainText('zr {character_name}')
    assert dialog.run_config()['interactive_images_reference_prompt'] == 'zr {character_name}'
    dialog.deleteLater()


def test_the_progress_manager_button_opens_the_dialog_on_the_characters_page(book):
    import interactive_images_gui as ixg

    _app()
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    assert panel.characters_btn.text() == '👤 Characters'
    panel.characters_btn.click()
    dialog = owner._interactive_images_dialog
    assert dialog.isVisible() and dialog.main_tabs.currentWidget() is dialog.references
    assert dialog.references.output_dir == str(book)
    dialog.main_tabs.setCurrentIndex(0)
    again = ixg.open_settings_dialog(owner, panel, str(book), focus='characters')       # open: it switches, never closes
    assert again is dialog and dialog.isVisible() and dialog.main_tabs.currentWidget() is dialog.references
    dialog.close()
    panel.deleteLater()
