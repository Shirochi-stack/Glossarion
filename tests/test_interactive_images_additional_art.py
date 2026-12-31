"""Interactive Images: **Add additional art** and the automatic paths.

The automatic paths (Auto at run start, Generate all missing, a run) never add reference sheets to a character
that already has drawn art (a sheet, or a picture drawn before there were sheets): a character without art gets
its whole sheet plan. The card's **Add additional art** draws only the planned sheets not drawn yet, each from its
parent sheet; sheet 1 is never redrawn. Once they are all there (or the picture is your own) it draws one more sheet.
"""
import os
import sys
import threading
from io import BytesIO
from pathlib import Path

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
from test_interactive_images_characters import CONFIG, Fleet, _png, book  # noqa: E402,F401
from test_interactive_images_priority_outfits import OUTFITS_PROFILE, SheetFleet, _colour_of  # noqa: E402

QUIET = {'log': lambda *_a: None}


def _file_colour(book, rel):
    from PIL import Image
    data = (Path(core.interactive_dir(str(book))) / rel).read_bytes()
    return Image.open(BytesIO(data)).convert('RGB').getpixel((0, 0))


def _mira(book, first='legacy', profile=OUTFITS_PROFILE):
    """Mira with a profile and one drawn picture: ``'legacy'`` (no sheet entry), ``'sheet'`` (recorded as sheet 1),
    ``'old_id'`` (sheet 1 of a profile since edited: another id, order 0) or None (no art)."""
    refs = core.load_references(str(book))
    if profile:
        core.set_profile(refs, 'Mira', profile, 'edited')
    rel = None
    if first:
        rel = core.add_generated_image(str(book), refs, 'Mira', _png((50, 0, 0)), 'png')
        if first == 'sheet':
            core.record_sheet(refs, rel, core.sheet_plan(OUTFITS_PROFILE, 1)[0], 0)
        elif first == 'old_id':
            core.record_sheet(refs, rel, {'id': 'an older outfit', 'label': 'old'}, 0)
    core.save_references(str(book), refs)
    return rel


# ---------------------------------------------------------------------------------------------
# core
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('first', ['legacy', 'sheet', 'old_id'])
def test_additional_sheets_are_the_missing_planned_ones_of_a_character_with_drawn_art(book, first):
    _mira(book, first)
    refs = core.load_references(str(book))
    plan = core.sheet_plan(OUTFITS_PROFILE, 4)
    assert core.has_drawn_art(refs, 'Mira')
    assert [s['id'] for s in core.additional_sheets(refs, 'Mira', 4)] == [s['id'] for s in plan[1:]]
    settings = core.settings_from_config(dict(CONFIG, interactive_images_reference_sheets=2))
    assert [s['id'] for s in core.additional_sheets(refs, 'Mira', settings)] == [plan[1]['id']]
    # every planned sheet is there: one more, from the first one, with no outfit
    assert core.planned_additions(refs, 'Mira', 1) == []
    (extra,) = core.additional_sheets(refs, 'Mira', 1)
    assert extra['id'] == 'extra#1' and extra['outfit_text'] == '' and extra['order'] >= len(plan)
    assert extra['parent'] == (core.sheet_info(refs, core.character_images(refs, 'Mira')[1][0]) or plan[0])['id']


def test_your_own_picture_gets_one_more_sheet_and_no_picture_gets_none(book):
    _mira(book, None)
    refs = core.load_references(str(book))
    assert core.additional_sheets(refs, 'Mira', 4) == []               # nothing to draw it from: Generate art
    own = book / 'mine.png'
    own.write_bytes(_png())
    rel = core.add_reference_image(str(book), refs, str(own), 'Mira')  # your own image is not drawn art
    assert not core.has_drawn_art(refs, 'Mira') and core.planned_additions(refs, 'Mira', 4) == []
    assert [s['parent'] for s in core.additional_sheets(refs, 'Mira', 4)] == [core.PICTURE_PARENT + rel]
    assert len(core.missing_sheets(refs, 'Mira', 4)) == 4


def test_the_tooltips():
    assert core.ADDITIONAL_ART_LABEL == "Add additional art"
    assert core.additional_art_tooltip(3) == (
        "Draw the 3 more reference sheets this profile plans (outfits and accessories), from the first sheet.")
    assert core.additional_art_tooltip(1) == (
        "Draw the 1 more reference sheet this profile plans (outfits and accessories), from the first sheet.")
    assert core.additional_art_tooltip(0) == (
        "Draw one more reference sheet of this character and add it; the pictures on the card stay.")


# ---------------------------------------------------------------------------------------------
# The automatic paths
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('first', ['legacy', 'sheet'])
def test_generate_all_missing_adds_no_sheets_to_drawn_art_and_draws_the_whole_plan_otherwise(book, first):
    rel = _mira(book, first)
    refs = core.load_references(str(book))
    core.set_profile(refs, 'Tomas', OUTFITS_PROFILE, 'edited')            # no art: the whole plan
    core.set_profile(refs, 'Hana', 'A short girl with red hair.', 'edited')
    core.save_references(str(book), refs)
    fleet = SheetFleet()
    result = runner.build_character_references(dict(CONFIG), str(book), None, steps=('art',),
                                               client_factory=fleet.factory, **QUIET)
    refs = core.load_references(str(book))
    assert core.character_images(refs, 'Mira')[1] == [rel]               # nothing new for Mira
    assert len(core.character_images(refs, 'Tomas')[1]) == 4
    assert len(core.character_images(refs, 'Hana')[1]) == 1
    assert result.images == 5 and all('Mira' not in fleet.text(r) for r in fleet.of('image'))


def test_auto_at_run_start_adds_no_sheets_to_drawn_art(book):
    rel = _mira(book, 'sheet')
    fleet = Fleet()
    runner.run_interactive_images(dict(CONFIG, interactive_images_reference_auto=True), str(book),
                                  ['response_001_ch1.html'], client_factory=fleet.factory, **QUIET)
    refs = core.load_references(str(book))
    assert core.character_images(refs, 'Mira')[1] == [rel]
    assert not any('Another reference sheet' in fleet.text(r) for r in fleet.of('image'))


def test_regenerate_art_still_redraws_every_planned_sheet(book):
    _mira(book, 'sheet')
    fleet = SheetFleet()
    runner.build_character_references(dict(CONFIG), str(book), ['Mira'], steps=('art',), regenerate=True,
                                      client_factory=fleet.factory, **QUIET)
    assert len(fleet.of('image')) == 4


# ---------------------------------------------------------------------------------------------
# Add additional art (the runner)
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('first', ['legacy', 'sheet', 'old_id'])
def test_add_additional_art_draws_exactly_the_missing_sheets_from_their_parents(book, first):
    rel = _mira(book, first)
    cap = 6
    plan = core.sheet_plan(OUTFITS_PROFILE, cap)
    fleet = SheetFleet()
    result = runner.build_additional_art(dict(CONFIG, interactive_images_reference_sheets=cap), str(book), ['Mira'],
                                         client_factory=fleet.factory, **QUIET)
    assert (result.images, result.failed) == (cap - 1, 0)
    refs = core.load_references(str(book))
    _own, drawn = core.character_images(refs, 'Mira')
    assert drawn[0] == rel and len(drawn) == cap                           # sheet 1 kept, not redrawn
    files = core.planned_drawn_sheets(refs, 'Mira', plan)
    assert files[plan[0]['id']] == rel
    by_id = {sheet['id']: sheet for sheet in plan}
    by_label = {sheet['label']: sheet for sheet in plan}
    parents = []
    for request in fleet.of('image'):
        text = fleet.text(request)
        assert 'Another reference sheet' in text                          # never the first sheet's prompt
        label = text.rsplit('Image 1: Mira (', 1)[1].rstrip(')')
        parent = by_label[label]
        parents.append(parent['id'])
        content = request['messages'][-1]['content']
        assert [_colour_of(part) for part in content[1:]] == [_file_colour(book, files[parent['id']])]
    assert sorted(parents) == sorted(by_id[sheet['parent']]['id'] for sheet in plan[1:])
    assert any(parent != plan[0]['id'] for parent in parents)              # a deeper sheet from its own parent
    # nothing planned is missing now: each further click adds one more, drawn from the first sheet
    fleet.sent.clear()
    again = runner.build_additional_art(dict(CONFIG, interactive_images_reference_sheets=cap), str(book), ['Mira'],
                                        client_factory=fleet.factory, **QUIET)
    assert again.images == 1
    (request,) = fleet.of('image')
    assert [_colour_of(part) for part in request['messages'][-1]['content'][1:]] == [_file_colour(book, rel)]
    after = core.character_images(core.load_references(str(book)), 'Mira')[1]
    assert after[:cap] == drawn and len(after) == cap + 1


def test_add_additional_art_draws_one_from_your_own_picture_and_keeps_it(book):
    refs = core.load_references(str(book))
    own = book / 'mine.png'
    own.write_bytes(_png((50, 0, 0)))
    rel = core.add_reference_image(str(book), refs, str(own), 'Mira')   # no profile either
    core.save_references(str(book), refs)
    fleet = SheetFleet()
    for count in (1, 2):
        result = runner.build_additional_art(dict(CONFIG), str(book), ['Mira'], client_factory=fleet.factory, **QUIET)
        assert (result.images, result.failed) == (1, 0)
        mine, drawn = core.character_images(core.load_references(str(book)), 'Mira')
        assert mine == [rel] and len(drawn) == count
    refs = core.load_references(str(book))
    assert [core.sheet_info(refs, r)['id'] for r in drawn] == ['extra#1', 'extra#2']
    assert _colour_of(fleet.of('image')[0]['messages'][-1]['content'][1]) == _file_colour(book, rel)


def test_add_additional_art_runs_a_level_in_parallel_with_batch_mode(book):
    _mira(book, 'sheet')
    fleet = SheetFleet(hold=0.15)
    batch = runner.BatchSettings(enabled=True, size=4, send_interval='0')
    runner.build_additional_art(dict(CONFIG), str(book), ['Mira'], client_factory=fleet.factory, batch=batch, **QUIET)
    assert len(fleet.of('image')) == 3 and fleet.most == 3


def test_add_additional_art_does_nothing_without_a_picture(book):
    _mira(book, None)
    fleet = SheetFleet()
    result = runner.build_additional_art(dict(CONFIG), str(book), ['Mira'], client_factory=fleet.factory, **QUIET)
    assert result.images == 0 and not fleet.sent


# ---------------------------------------------------------------------------------------------
# The card button (desktop)
# ---------------------------------------------------------------------------------------------

@pytest.fixture
def qt_cleanup(monkeypatch):
    pytest.importorskip("PySide6")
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


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _editor(book):
    from types import SimpleNamespace

    import interactive_images_gui as ixg

    _app()
    owner = SimpleNamespace(config=dict(CONFIG), logs=[])
    owner.save_config = lambda show_message=False: True
    owner.append_log = owner.logs.append
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    return ixg.ReferencesEditor(owner, output_dir=str(book))


def _wait(editor, seconds=15):
    from PySide6.QtTest import QTest

    waited = 0
    while editor._running is not None and waited < seconds * 1000:
        QTest.qWait(20)
        waited += 20
    QTest.qWait(30)
    assert editor._running is None, "the job did not finish"


def test_the_card_button_shows_enables_and_explains(book, qt_cleanup):
    editor = _editor(book)
    mira = editor._cards['Mira']
    assert mira.more_art_btn.text() == "Add additional art" and mira.more_art_btn.isHidden()   # no art yet
    _mira(book, 'legacy', profile=None)                                   # drawn art, no profile
    editor.refs = core.load_references(str(book))
    editor._render()
    mira = editor._cards['Mira']
    assert not mira.more_art_btn.isHidden() and mira.more_art_btn.isEnabled()
    assert mira.more_art_btn.toolTip() == core.additional_art_tooltip(0)
    core.set_profile(editor.refs, 'Mira', OUTFITS_PROFILE, 'edited')
    editor.save()
    editor._render()
    assert mira.more_art_btn.isEnabled() and mira.more_art_btn.toolTip().startswith("Draw the 3 more reference sheets")
    editor.sheets_spin.setValue(2)                                        # the setting caps the count at once
    assert mira.more_art_btn.toolTip().startswith("Draw the 1 more reference sheet this")
    editor.sheets_spin.setValue(1)
    assert mira.more_art_btn.isEnabled() and mira.more_art_btn.toolTip() == core.additional_art_tooltip(0)
    editor.hide()
    editor.deleteLater()


def test_the_card_button_draws_the_missing_sheets_through_the_card_job(book, qt_cleanup):
    rel = _mira(book, 'sheet')
    editor = _editor(book)
    fleet = SheetFleet()
    editor.client_factory = fleet.factory
    mira = editor._cards['Mira']
    mira.more_art_btn.click()
    assert editor._running is not None
    assert not mira.more_art_btn.isEnabled() and not mira.art_btn.isEnabled()
    _wait(editor)
    refs = core.load_references(str(book))
    _own, drawn = core.character_images(refs, 'Mira')
    assert len(fleet.of('image')) == 3 and drawn[0] == rel and len(drawn) == 4
    mira = editor._cards['Mira']
    assert mira.more_art_btn.isEnabled() and mira.more_art_btn.toolTip() == core.additional_art_tooltip(0)
    assert mira.art_btn.text() == "Regenerate art" and mira.art_btn.isEnabled()
    editor.hide()
    editor.deleteLater()


def test_stop_during_add_additional_art(book, qt_cleanup):
    from PySide6.QtTest import QTest

    _mira(book, 'sheet')
    editor = _editor(book)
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
                self.tls._last_generated_image_bytes = _png()
                return '', 'stop'

        return Client()

    editor.client_factory = factory
    mira = editor._cards['Mira']
    mira.more_art_btn.click()
    assert started.wait(10) and editor._running is not None
    QTest.qWait(50)
    assert mira.status.text() == "working…"
    editor.request_stop()
    assert editor._running['stop'].is_set() and 'Stopping' in editor.status.text()
    gate.set()
    _wait(editor)
    assert sent == ['image'] and 'stopped' in editor.status.text()        # no second sheet after Stop
    mira = editor._cards['Mira']
    assert mira.more_art_btn.isEnabled() and mira.art_btn.isEnabled()      # the sheets left can still be drawn
    editor.hide()
    editor.deleteLater()
