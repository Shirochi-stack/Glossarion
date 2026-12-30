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


@pytest.fixture
def say_yes(monkeypatch):
    """Yes to every question."""
    import interactive_images_gui as ixg
    monkeypatch.setattr(ixg, '_ask', lambda *_a: True)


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
    # no Save button (the profile saves itself); one direct Delete button, no menu
    assert not hasattr(mira, 'save_btn') and not hasattr(mira, 'more_btn')
    assert mira.delete_btn.text() == '🗑 Delete' and mira.delete_btn.menu() is None
    assert mira.delete_btn.toolTip() == "Remove this character's reference images and profile"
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
        'interactive_images_profile_max_passages': 12, 'interactive_images_reference_auto': True,
        'interactive_images_reference_sheets': 4, 'interactive_images_reference_sheets_sent': 2,
        'interactive_images_skip_unspecified_art': True, 'interactive_images_auto_expand': True,
        'interactive_images_auto_expand_mode': 'characters', 'interactive_images_auto_expand_custom_types': [],
        'interactive_images_style_reference': 'none', 'interactive_images_style_reference_path': '',
        'interactive_images_style_reference_expanded': [],
        'interactive_images_style_reference_expanded_path': '', 'interactive_images_style_reference_crops': {}}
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
    # the picture strip: one item per picture, each with its portrait
    pictures = [mira.thumbs.item(i) for i in range(mira.thumbs.count()) if not mira.thumbs.item(i).icon().isNull()]
    assert len(pictures) == 2 and wanderer.note.text() == '(not in glossary)'
    assert editor._cards['Hana'].state.text() == 'no profile'


def test_saving_the_profile_marks_it_as_yours_and_a_draft_survives_a_refresh(book):
    owner, editor = _editor(book)
    mira = editor._cards['Mira']
    mira.profile.setPlainText('Silver hair, green coat.')
    assert 'unsaved' in mira.state.text() and editor._drafts['Mira'] == 'Silver hair, green coat.'
    editor._render()                                                   # a refresh keeps what is being typed
    assert editor._cards['Mira'].profile.toPlainText() == 'Silver hair, green coat.'
    assert mira.autosave_timer.isActive()                              # saved once the typing pauses
    mira.autosave_timer.timeout.emit()
    refs = core.load_references(str(book))
    assert refs['profiles']['Mira']['text'] == 'Silver hair, green coat.' and refs['profiles']['Mira']['source'] == 'edited'
    assert 'Mira' not in editor._drafts and 'edited by you' in editor._cards['Mira'].state.text()
    editor._cards['Mira'].profile.setPlainText('')
    editor._cards['Mira'].flush_profile()                              # an empty text removes the profile
    assert 'Mira' not in core.load_references(str(book))['profiles']


def test_the_generate_buttons_write_the_profile_then_draw_the_picture_and_never_block_the_window(book):
    owner, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    mira = editor._cards['Mira']
    mira.profile_btn.click()
    assert editor._running is not None and not mira.profile_btn.isEnabled()
    assert editor.generate_all_btn.text() == '⏹ Stop generating' and editor.generate_all_btn.isEnabled()
    _wait(editor)
    mira = editor._cards['Mira']                                       # the list is rebuilt when a run ends
    assert mira.profile.toPlainText() == PROFILE_REPLY and mira.profile_btn.text() == 'Regenerate profile'
    assert [r['kind'] for r in fleet.sent] == ['text'] and mira.profile_btn.isEnabled()
    assert editor.generate_all_btn.text() == '✨ Generate all missing' and not editor.generate_split.arrow.isHidden()
    editor._cards['Mira'].art_btn.click()
    _wait(editor)
    card = editor._cards['Mira']
    assert card.art_btn.text() == 'Regenerate art' and fleet.sent[-1]['ratio'] == '3:2'
    assert fleet.text(fleet.sent[-1]).endswith('Appearance: ' + PROFILE_REPLY)
    assert 'Done: 0 profile(s), 1 picture(s)' in editor.status.text()


def test_the_card_buttons_look_up_the_glossary_on_the_worker_thread(book, monkeypatch):
    # owner 2026-12-07: "there is input delay when clicking regenerate profile or regenerate art": the glossary lookup
    # (its first call imports the translator module) ran on the GUI thread before the job started
    import threading

    import interactive_images_core

    owner, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    lookups, scanned_on_gui = [], []
    real_find = interactive_images_core.find_book_glossary

    in_click = [False]

    def find(*args, **kwargs):
        if in_click[0] and threading.current_thread() is threading.main_thread():
            scanned_on_gui.append(args)
        return real_find(*args, **kwargs)

    monkeypatch.setattr(interactive_images_core, 'find_book_glossary', find)
    real = interactive_images_core.book_glossary_lookup

    def lookup(output_dir, owner=None):
        find = real(output_dir, owner)
        return lambda: lookups.append(threading.current_thread()) or find()

    monkeypatch.setattr(interactive_images_core, 'book_glossary_lookup', lookup)
    in_click[0] = True
    editor._cards['Mira'].profile_btn.click()
    in_click[0] = False
    assert editor._running is not None
    _wait(editor)
    assert lookups and all(t is not threading.main_thread() for t in lookups) and not scanned_on_gui
    assert editor._cards['Mira'].profile.toPlainText() == PROFILE_REPLY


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


@pytest.mark.usefixtures('say_yes')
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
    # the label is the Stop while it runs (the ▾ hides)
    assert editor.generate_all_btn.text() == '⏹ Stop generating' and editor.generate_all_btn.isEnabled()
    assert editor.generate_split.arrow.isHidden()
    editor.generate_all_btn.click()
    assert 'Stopping' in editor.status.text() and editor._running['stop'].is_set()
    assert editor.generate_all_btn.text() == 'Stopping…'
    gate.set()
    _wait(editor)
    assert 'stopped' in editor.status.text() and sent == ['text']          # no second request after Stop
    assert editor.generate_all_btn.isEnabled() and editor.generate_all_btn.text() == '✨ Generate all missing'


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
    editor._cards['Mira'].delete_btn.click()                            # declined: everything stays
    assert core.load_references(str(book))['characters']['Mira']
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: True)
    editor._cards['Mira'].delete_btn.click()
    refs = core.load_references(str(book))
    assert 'Mira' not in refs['characters'] and 'Mira' not in refs['profiles']
    assert not list((book / core.INTERACTIVE_FOLDER / 'references').glob('mira_*'))     # the file is deleted too


def test_replace_art_removes_the_drawn_pictures_adds_yours_and_offers_to_rewrite_the_profile(book, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    editor._cards['Mira'].art_btn.click()
    _wait(editor)
    editor._cards['Mira'].profile_btn.click()
    _wait(editor)
    core.set_profile(editor.refs, 'Mira', 'My own Mira.', 'edited')
    editor.refs = core.load_references(str(book))
    own = book / 'mine.png'
    own.write_bytes(_png((0, 0, 200)))
    monkeypatch.setattr(editor, '_pick_images', lambda: [str(own)])
    drawn_before = core.character_images(editor.refs, 'Mira')[1]
    assert len(drawn_before) == 1
    asked = []
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: asked.append(text) or False)
    fleet.sent.clear()
    replace = editor._cards['Mira'].replace_btn
    popup = replace.open_menu()        # Replace art is a dropdown: own image / the book's images / generated images
    assert popup.isVisible() and [b.text() for b in popup.buttons.values()] == [
        "Your own image…", "From the book's images…", "From generated images…"]
    assert not popup.buttons['book'].isEnabled() and popup.note.text() == "This book has no pictures of its own"
    assert popup.buttons['generated'].isEnabled()                          # Mira's drawn sheet
    popup.buttons['own'].click()
    refs = core.load_references(str(book))
    mine, drawn = core.character_images(refs, 'Mira')
    assert len(mine) == 1 and drawn == [] and refs['generated'] == []
    assert not (book / core.INTERACTIVE_FOLDER / drawn_before[0]).exists()
    assert asked == ["Rewrite the profile from this image?"]
    assert editor._running is None and not fleet.sent                      # No: the profile stays
    editor.refs = refs
    # Yes: the profile step for this character alone, regenerating
    calls = []
    monkeypatch.setattr(editor, '_start', lambda names, regenerate, steps: calls.append((names, regenerate, steps)))
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: True)
    editor.replace_art('Mira')
    assert calls == [(['Mira'], True, ('profile',))]
    # nothing picked: nothing changes
    monkeypatch.setattr(editor, '_pick_images', lambda: [])
    before = core.load_references(str(book))
    assert editor.replace_art('Mira') is False and core.load_references(str(book)) == before


def test_replace_art_from_the_books_own_pictures(book, monkeypatch):
    import interactive_images_gui as ixg

    (book / 'images').mkdir()
    (book / 'images' / 'p1_img.png').write_bytes(_png((0, 200, 0)))
    (book / 'images' / 'cover_img_1.png').write_bytes(_png((200, 0, 0)))
    owner, editor = _editor(book)
    assert [os.path.basename(p) for p in editor.book_images()] == ['cover_img_1.png', 'p1_img.png']   # cover first
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: False)
    shown = []

    def pick(parent, paths, **kwargs):
        shown.append([os.path.basename(p) for p in paths])
        return [paths[1]]
    monkeypatch.setattr(ixg, 'pick_book_images', pick)
    popup = editor._cards['Mira'].replace_btn.open_menu()
    assert popup.buttons['book'].isEnabled() and popup.note.text() == "No generated images yet"
    popup.buttons['book'].click()
    assert shown == [['cover_img_1.png', 'p1_img.png']]
    mine, _drawn = core.character_images(core.load_references(str(book)), 'Mira')
    assert len(mine) == 1 and (book / core.INTERACTIVE_FOLDER / mine[0]).read_bytes() == _png((0, 200, 0))
    assert (book / 'images' / 'p1_img.png').exists()                  # copied, the book's file stays


def test_replace_art_from_generated_images_is_disabled_without_any(book):
    owner, editor = _editor(book)
    popup = editor._cards['Mira'].replace_btn.open_menu()
    try:
        assert not popup.buttons['generated'].isEnabled() and not popup.buttons['book'].isEnabled()
        assert popup.note.text() == "This book has no pictures of its own\nNo generated images yet"
    finally:
        popup.hide()


def test_replace_art_from_generated_images_picks_a_chapter_picture_or_a_sheet(book, monkeypatch):
    # owner 2026-12-21: "expand replace art to include an option for the already generated gallery images as well"
    import interactive_images_gui as ixg
    import interactive_images_progress_core as ipc

    owner, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    editor._cards['Tomas'].art_btn.click()          # Tomas's drawn sheet is one of the generated images
    _wait(editor)
    sheet = core.character_images(editor.refs, 'Tomas')[1][0]
    chapter_pic = core.add_generated_image(str(book), core.empty_references(), 'scene', _png((5, 150, 5)), 'png')
    monkeypatch.setattr(ipc, 'gallery_images', lambda model: [ipc.GalleryImage(
        id='ch1|scene', key='ch1.html', chapter_number=1, chapter_title='Chapter 1', index=1, file=chapter_pic,
        path=os.path.join(core.interactive_dir(str(book)), chapter_pic))])
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: False)
    shown = []

    def pick(parent, paths, **kwargs):
        shown.append((paths, kwargs))
        return [paths[0]]
    monkeypatch.setattr(ixg, 'pick_book_images', pick)
    popup = editor._cards['Mira'].replace_btn.open_menu()
    assert popup.buttons['generated'].isEnabled()
    popup.buttons['generated'].click()
    paths, kwargs = shown[0]
    assert len(paths) == 2 and paths[0].endswith(os.path.basename(chapter_pic))
    assert any(p.endswith(os.path.basename(sheet)) for p in paths)
    assert kwargs['title'] == "Replace Mira's art: generated images" and len(kwargs['labels']) == 2
    refs = core.load_references(str(book))
    mine, drawn = core.character_images(refs, 'Mira')
    assert len(mine) == 1 and drawn == [] and (book / core.INTERACTIVE_FOLDER / mine[0]).read_bytes() == _png(
        (5, 150, 5))
    assert core.character_images(refs, 'Tomas')[1] == [sheet]               # copied: Tomas keeps his sheet
    assert core.art_version_position(refs, 'Mira')[1] >= 1                  # one art step, like the other choices


def test_the_book_picker_lists_the_pictures_and_returns_the_selected_ones(book):
    import interactive_images_gui as ixg

    _app()
    paths = []
    for i, name in enumerate(('a.png', 'b.png')):
        path = book / name
        path.write_bytes(_png((i * 100, 0, 0)))
        paths.append(str(path))
    dialog = ixg.BookImagePicker(paths, multiple=False, current=paths[1])
    assert dialog.list.count() == 2 and dialog.selected() == [paths[1]] and dialog.use_btn.isEnabled()
    dialog.list.clearSelection()
    assert not dialog.use_btn.isEnabled()


def test_replace_art_then_yes_sends_the_picture_to_the_text_model(book, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    own = book / 'mine.png'
    own.write_bytes(_png((0, 0, 200)))
    monkeypatch.setattr(editor, '_pick_images', lambda: [str(own)])
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: True)
    editor.replace_art('Hana')
    _wait(editor)
    (request,) = fleet.of('text', runner.PROFILE_CONTEXT)
    assert [p['type'] for p in request['messages'][-1]['content']] == ['text', 'image_url']
    assert core.load_references(str(book))['profiles']['Hana']['source'] == 'auto'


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
    # owner 2026-12-06: the button says it is opening (painted at once), then the window is built
    assert panel.characters_btn.text() == ixg.OPENING_LABEL
    _app().processEvents()
    assert panel.characters_btn.text() == '👤 Characters'
    dialog = owner._interactive_images_dialog
    assert dialog.isVisible() and dialog.main_tabs.currentWidget() is dialog.references
    assert dialog.references.output_dir == str(book)
    dialog.main_tabs.setCurrentIndex(0)
    again = ixg.open_settings_dialog(owner, panel, str(book), focus='characters')       # open: it switches, never closes
    assert again is dialog and dialog.isVisible() and dialog.main_tabs.currentWidget() is dialog.references
    dialog.close()
    panel.deleteLater()


# ---- Generate references: the Progress Manager button and the Characters page split button ----------------------

def _fake_builder(monkeypatch, calls, result=None, gate=None):
    def fake(config, output_dir, names=None, *, regenerate=False, steps=('profile', 'art'), **kwargs):
        calls.append({'names': names, 'regenerate': regenerate, 'steps': tuple(steps), 'dir': output_dir})
        if gate is not None:
            gate.wait(10)
        return result or runner.ReferenceBuildResult(profiles=1)
    monkeypatch.setattr(runner, 'build_character_references', fake)


def _wait_run(owner, seconds=10):
    import interactive_images_gui as ixg
    from PySide6.QtTest import QTest

    def alive():   # the worker ends right after its finished signal: wait for it, then deliver the signal
        run = getattr(owner, '_interactive_images_run', None)
        return bool(run and run['thread'].is_alive())

    waited = 0
    while (ixg.current_run(owner) is not None or alive()) and waited < seconds * 1000:
        QTest.qWait(20)
        waited += 20
    QTest.qWait(60)
    assert ixg.current_run(owner) is None


def test_generate_references_button_default_click_makes_profiles_and_art(book, monkeypatch):
    """Owner 2026-12-06: the click "just generated the profiles, it did not send the requests to generate the
    reference of each character": the default is Profiles + art, with or without profiles (only missing ones)."""
    import interactive_images_gui as ixg

    _app()
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    split = panel.references_split
    assert split.main.text() == '👤 Generate references' and panel.characters_btn.text() == '👤 Characters'
    assert panel.build_btn.text().startswith('▶')
    assert [(c, t) for c, t, _x in ixg.REFERENCE_CHOICES] == [
        ('profile', 'Profiles only (review first)'), ('art', 'Art from profiles'), ('both', 'Profiles + art')]
    assert split.default_choice == 'both' and 'missing reference pictures' in split.main.toolTip()
    refs = core.load_references(str(book))
    core.set_profile(refs, 'Mira', 'Tall.', 'auto')
    core.save_references(str(book), refs)
    panel._update_buttons()
    assert split.default_choice == 'both'

    panel.deleteLater()


@pytest.mark.usefixtures('say_yes')
@pytest.mark.parametrize('choice,steps', [('profile', ('profile',)), ('art', ('art',)), ('both', ('profile', 'art'))])
def test_each_menu_choice_calls_build_character_references_with_its_steps(book, monkeypatch, choice, steps):
    import interactive_images_gui as ixg

    _app()
    calls = []
    _fake_builder(monkeypatch, calls)
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    panel._generate_references(choice)
    _wait_run(owner)
    assert [c['steps'] for c in calls] == [steps] and calls[0]['names'] is None and not calls[0]['regenerate']
    assert calls[0]['dir'] == str(book)
    assert any('generating' in str(m) for m in owner.logs)
    panel.deleteLater()


@pytest.mark.usefixtures('say_yes')
def test_the_main_click_runs_profiles_and_art_with_no_menu(book, monkeypatch):
    """Owner 2026-12-06: "we don't need the dropdown, just make it default to profiles + art"."""
    import interactive_images_gui as ixg

    _app()
    calls = []
    _fake_builder(monkeypatch, calls)
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    split = panel.references_split
    split.main.click()
    _wait_run(owner)
    assert [c['steps'] for c in calls] == [('profile', 'art')]
    assert split.arrow.isHidden()
    split.set_running(True)
    split.set_running(False)
    assert split.arrow.isHidden()               # no ▾ comes back after a run
    panel.deleteLater()


def test_a_split_button_menu_toggles():
    """The Characters page keeps its ▾: it opens the list, a second click closes it, and the click that just closed
    it does not reopen it."""
    import interactive_images_gui as ixg

    _app()
    split = ixg.ReferenceSplitButton("Generate", 'accent')
    split.show()
    split.arrow.click()
    assert split.popup.isVisible()
    split.arrow.click()
    assert not split.popup.isVisible()
    split.popup.hide()
    split.arrow.click()
    assert not split.popup.isVisible()          # within 0.3 s of the close: that was the closing click
    split.hide()
    split.deleteLater()


@pytest.mark.usefixtures('say_yes')
def test_profiles_only_opens_the_characters_page_and_art_does_not(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    calls = []
    _fake_builder(monkeypatch, calls)
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    panel._generate_references('art')
    _wait_run(owner)
    assert getattr(owner, '_interactive_images_dialog', None) is None
    panel._generate_references('profile')
    _wait_run(owner)
    dialog = owner._interactive_images_dialog
    assert dialog.isVisible() and dialog.main_tabs.currentWidget() is dialog.references
    assert dialog.references.output_dir == str(book)
    dialog.close()
    panel.deleteLater()


@pytest.mark.usefixtures('say_yes')
def test_generate_references_stops_with_stop_and_is_refused_during_a_run(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    calls, gate = [], threading.Event()
    _fake_builder(monkeypatch, calls, gate=gate)
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    panel.references_split.main.click()
    run = ixg.current_run(owner)
    assert run is not None and run['kind'] == 'references'
    # Generate references is the Stop while it runs; Build pending waits
    assert not panel.build_btn.isEnabled() and panel.references_split.main.text() == '⏹ Stop generating'
    assert panel.references_split.isEnabled() and panel.references_split.main.isEnabled()
    assert ixg.start_references(owner, str(book), ('art',)) is False         # one at a time
    assert ixg.start_run(owner, str(book)) is False
    panel.references_split.main.click()
    assert run['stop'].is_set() and panel.references_split.main.text() == 'Stopping…'
    gate.set()
    _wait_run(owner)
    panel._update_buttons()
    assert panel.build_btn.isEnabled() and panel.references_split.isEnabled() and len(calls) == 1
    assert panel.references_split.main.text() == '👤 Generate references' and panel.references_split.arrow.isHidden()
    # an Interactive Images run in progress blocks it too
    hold = threading.Event()
    owner._interactive_images_run = {'thread': threading.Thread(target=hold.wait, args=(5,)), 'stop': threading.Event(),
                                     'output_dir': str(book)}
    owner._interactive_images_run['thread'].start()
    assert ixg.start_references(owner, str(book), ('profile',)) is False and len(calls) == 1
    hold.set()
    owner._interactive_images_run['thread'].join()
    panel.deleteLater()


@pytest.mark.usefixtures('say_yes')
def test_generate_all_missing_offers_the_three_choices_and_waits_for_a_running_run(book, monkeypatch):
    import interactive_images_gui as ixg

    owner, editor = _editor(book)
    calls = []
    _fake_builder(monkeypatch, calls)
    split = editor.generate_split
    assert split.main is editor.generate_all_btn and split.default_choice == 'both'
    for choice, steps in (('profile', ('profile',)), ('art', ('art',))):
        split.popup.buttons[choice].click()
        _wait(editor)
        assert calls[-1]['steps'] == steps
    editor.generate_all_btn.click()                                          # the label keeps profiles + art
    _wait(editor)
    assert calls[-1]['steps'] == ('profile', 'art') and len(calls) == 3
    owner._interactive_images_run = {'thread': threading.Thread(target=lambda: __import__('time').sleep(0.6)),
                                     'stop': threading.Event(), 'output_dir': str(book)}
    owner._interactive_images_run['thread'].start()
    assert editor.generate_missing('profile') is False and len(calls) == 3
    assert 'running' in editor.status.text()
    owner._interactive_images_run['thread'].join()

def _own_art(book, style=False, **characters):
    refs = core.load_references(str(book))
    if style:
        core.add_reference_image(str(book), refs, None, None, data=_png((1, 1, 1)), ext='.png')
    for name in characters:
        core.add_reference_image(str(book), refs, None, name, data=_png((2, 2, 2)), ext='.png')
    core.save_references(str(book), refs)


def test_a_card_without_any_image_asks_for_your_art_first(book):
    owner, editor = _editor(book)
    editor.show()
    card = editor._cards['Mira']
    card.ensure_details()
    assert card._no_art.text() == "Add your art first, or Generate"
    assert not card._no_art.isHidden() and card.thumbs.isHidden() and card.thumbs.count() == 0
    _own_art(book, Mira=True)
    editor._load(str(book))
    card = editor._cards['Mira']
    card.ensure_details()
    assert card._no_art.isHidden() and card.thumbs.count() == 1
    hana = editor._cards['Hana']
    hana.ensure_details()
    assert hana._no_art.text() == "Add your art first, or Generate" and not hana._no_art.isHidden()


def test_the_generate_menu_says_how_many_selected_characters_have_your_art(book):
    owner, editor = _editor(book)
    popup = editor.generate_split.popup
    assert popup.note.isHidden() and popup.note.text() == ''
    _own_art(book, Mira=True, Tomas=True)
    editor._load(str(book))
    assert popup.note.text() == "2 of 3 have your art \u2014 they are not drawn"
    assert not popup.note.isHidden()


def test_redraw_others_is_off_without_your_art_and_redraws_only_the_characters_that_have_none(book, monkeypatch):
    calls = []
    _fake_builder(monkeypatch, calls)
    owner, editor = _editor(book)
    editor.show()
    btn = editor.redraw_btn
    assert btn.text() == "🎨 Redraw the others to match my art" and not btn.isEnabled()
    assert "Add your own art first" in btn.toolTip()
    assert editor.redraw_others() is False and not calls                       # a drawn picture is not your art
    refs = core.load_references(str(book))
    core.add_generated_image(str(book), refs, 'Hana', _png((9, 9, 9)), 'png')
    core.save_references(str(book), refs)
    editor._load(str(book))
    assert not btn.isEnabled()
    _own_art(book, Mira=True)
    editor._load(str(book))
    assert btn.isEnabled() and "2 selected character(s)" in btn.toolTip()
    btn.click()
    _wait(editor)
    assert calls == [{'names': ['Tomas', 'Hana'], 'regenerate': True, 'steps': ('art',), 'dir': str(book)}]
    # a style image alone is enough; every character having your art turns the button off again
    _own_art(book, style=True, Tomas=True, Hana=True)
    editor._load(str(book))
    assert not btn.isEnabled() and "already has your art" in btn.toolTip()


def test_redraw_others_with_only_a_style_image_and_respects_the_run_guard(book, monkeypatch):
    calls = []
    _fake_builder(monkeypatch, calls)
    owner, editor = _editor(book)
    _own_art(book, style=True)
    editor._load(str(book))
    assert editor.redraw_btn.isEnabled()
    owner._interactive_images_run = {'thread': threading.Thread(target=lambda: threading.Event().wait(0.5)),
                                     'stop': threading.Event(), 'output_dir': str(book)}
    owner._interactive_images_run['thread'].start()
    assert editor.redraw_others() is False and not calls and 'running' in editor.status.text()
    owner._interactive_images_run['thread'].join()
    assert editor.redraw_others() is True
    _wait(editor)
    assert calls[-1]['names'] == ['Mira', 'Tomas', 'Hana'] and calls[-1]['regenerate'] and calls[-1]['steps'] == ('art',)


def test_a_finished_job_keeps_the_scroll_position(book):
    """Owner 2026-12-06: "why does clicking regenerate art scroll my down to the bottom when it received a result":
    the cards are refreshed in place, so the view stays where it was."""
    from types import SimpleNamespace

    from PySide6.QtCore import Qt

    _owner_, editor = _editor(book)
    editor.setAttribute(Qt.WA_DontShowOnScreen, True)
    editor.resize(900, 420)
    editor.show()
    for _ in range(3):   # the cards' wrapping rows settle their height after their first resize
        _app().processEvents()
    bar = editor.scroll.verticalScrollBar()
    assert bar.maximum() > 0, "the cards should not all fit"
    cards = dict(editor._cards)
    bar.setValue(bar.maximum() // 2)
    kept = bar.value()
    editor._running = {'thread': None}
    editor._on_finished(SimpleNamespace(profiles=0, images=1, failed=0, stopped=False, no_image_model=''))
    for _ in range(3):
        _app().processEvents()
    assert bar.value() == kept and editor._cards == cards     # same cards, same place
    editor.hide()
    editor.deleteLater()


def test_the_narrator_box_picks_one_narrator_per_book_and_saves_it(book):
    _owner_, editor = _editor(book)
    cards = editor._cards
    assert not any(card.narrator_cb.isChecked() for card in cards.values())
    cards['Mira'].narrator_cb.setChecked(True)
    assert core.narrator_name(core.load_references(str(book))) == 'Mira'
    cards['Tomas'].narrator_cb.setChecked(True)   # one at a time: Mira's box clears
    assert core.narrator_name(core.load_references(str(book))) == 'Tomas'
    assert not editor._cards['Mira'].narrator_cb.isChecked() and editor._cards['Tomas'].narrator_cb.isChecked()
    editor._cards['Tomas'].narrator_cb.setChecked(False)
    assert core.narrator_name(core.load_references(str(book))) is None
