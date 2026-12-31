"""Interactive Images: the Expanded references gallery (its list, the turns the ticked pictures take, one per
character) and Create Reference sheet. Mocked clients: no paid request."""
import base64
import os
import sys
import threading
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import CONFIG, Fleet, book  # noqa: E402,F401
from test_interactive_images_fix import Painter, _picture  # noqa: E402

LIST, OLD, CHOICE = core.STYLE_REFERENCE_EXPANDED_KEY, core.STYLE_REFERENCE_EXPANDED_PATH_KEY, core.STYLE_REFERENCE_KEY
COLORS = {'a.png': (200, 0, 0), 'b.png': (0, 200, 0), 'c.png': (0, 0, 200)}


@pytest.fixture
def pictures(tmp_path):
    folder = tmp_path / 'styles'
    folder.mkdir()
    for name, color in COLORS.items():
        (folder / name).write_bytes(_picture(color, (40, 20)))
    return [str(folder / name) for name in COLORS]


def _gallery(paths, off=()):
    config = dict(CONFIG)
    core.add_expanded_references(config, paths, core.EXPANDED_KIND)
    for path in off:
        core.set_expanded_reference_on(config, path, False)
    config[CHOICE] = core.STYLE_REFERENCE_EXPANDED
    return config


def _build(book, config, names, fleet=None, **kwargs):
    fleet, logs = fleet or Fleet(), []
    kwargs.setdefault('steps', ('art',))
    result = runner.build_character_references(config, str(book), names, regenerate=True, client_factory=fleet.factory,
                                               log=logs.append, **kwargs)
    assert not result.failed, result.errors
    return fleet, logs


def _attached(fleet):
    """The art style picture (its file name, by colour) of each image request, in order."""
    found = []
    for request in fleet.of('image'):
        parts = [p for p in request['messages'][-1]['content'] if p['type'] == 'image_url']
        if not parts:
            found.append(None)
            continue
        with Image.open(BytesIO(base64.b64decode(parts[0]['image_url']['url'].split(',', 1)[1]))) as image:
            pixel = image.convert('RGB').getpixel((1, 1))
        found.append(next((name for name, color in COLORS.items() if color == pixel), 'other'))
    return found


def _given(logs):
    return [line.split('art style reference of ', 1)[1] for line in logs if 'art style reference of ' in line]


# ---- the list ---------------------------------------------------------------------------------------------

def test_a_stored_list_is_read_defensively(pictures):
    a, b, _c = pictures
    for bad in (None, 'x', 5, {}, [], [None, 3, 'x', {}, {'path': 3}, {'path': ' '}]):
        assert core.expanded_references({LIST: bad}) == []
        # an earlier version's one picture is the list
        assert core.expanded_references({LIST: bad, OLD: a}) == [{'path': a, 'on': True, 'kind': 'expanded'}]
    rows = [{'path': a, 'on': False, 'kind': 'sheet', 'more': 1}, {'path': b, 'kind': ['odd']},
            {'path': os.path.join(os.path.dirname(a), '.', 'a.png'), 'on': True}]
    expected = [{'path': a, 'on': False, 'kind': 'sheet'}, {'path': b, 'on': True, 'kind': 'expanded'}]
    config = {LIST: rows, OLD: 'ignored.png'}
    assert core.expanded_references(config) == expected == core.expanded_references(core.settings_from_config(config))
    assert core.settings_values(config)[LIST] == expected == core.coerce_setting(LIST, rows)
    assert core.DEFAULTS[LIST] == [] == core.settings_values({})[LIST]


def test_changes_append_and_keep_the_old_key_on_the_newest_in_rotation(pictures):
    a, b, c = pictures
    config = {OLD: a, CHOICE: 'lilith'}
    core.set_expanded_style_reference(config, b)                       # Expand: added to the earlier version's picture
    assert [(r['path'], r['on'], r['kind']) for r in config[LIST]] == [(a, True, 'expanded'), (b, True, 'expanded')]
    assert config[CHOICE] == 'expanded' and config[OLD] == b
    assert core.add_expanded_references(config, [b, c]) == 1           # listed once
    assert config[LIST][-1] == {'path': c, 'on': True, 'kind': 'own'}
    core.set_expanded_reference_on(config, a, False)
    assert config[OLD] == c and core.expanded_references_count(config) == '3 pictures, 2 in rotation'
    core.set_expanded_reference_on(config, None, False)
    assert config[OLD] == c and core.expanded_references_count(config) == '3 pictures, 0 in rotation'
    core.set_expanded_reference_on(config, None, True)
    assert core.remove_expanded_reference(config, a) and not core.remove_expanded_reference(config, a)
    assert os.path.isfile(a) and config[OLD] == c
    assert core.expanded_reference_values(config) == {LIST: config[LIST], OLD: c, CHOICE: 'expanded'}
    assert 'expanded' in dict(core.style_reference_options(config))
    core.remove_expanded_reference(config, b)
    core.remove_expanded_reference(config, c)
    # nothing left: the dropdown has no Expanded reference any more, nor is it the choice
    assert config == {LIST: [], OLD: '', CHOICE: core.STYLE_REFERENCE_DEFAULT}
    assert 'expanded' not in dict(core.style_reference_options(config))
    assert core.expanded_references_count(config) == 'No pictures'
    assert core.DEFAULTS[LIST] == []


def test_a_reference_sheet_is_not_ticked_unless_it_is_the_only_picture(pictures):
    a, b, _c = pictures
    config = {CHOICE: 'lilith'}
    core.add_reference_sheet(config, a)
    assert config[LIST] == [{'path': a, 'on': True, 'kind': 'sheet'}] and config[CHOICE] == 'lilith'
    assert 'Tick it' not in core.reference_sheet_added_note(config, a)
    core.add_reference_sheet(config, b)
    assert config[LIST][1] == {'path': b, 'on': False, 'kind': 'sheet'} and config[CHOICE] == 'lilith'
    assert 'Tick it' in core.reference_sheet_added_note(config, b)


def test_one_picture_is_the_newest_ticked_one_that_can_be_used(pictures, tmp_path):
    a, b, c = pictures
    config = _gallery([a, b, c], off=[a])
    assert core.expanded_rotation(config) == [b, c] and core.style_reference_file(config) == c
    os.remove(b)
    Path(c).write_text('no picture', encoding='utf-8')
    assert core.expanded_rotation(config) == [a]                       # no ticked one is left: the first that is there
    os.remove(a)
    assert core.expanded_rotation(config) == [] and core.style_reference_file(config) is None
    assert core.take_style_references(config, None, {}, 2) == [None, None]


# ---- the turns --------------------------------------------------------------------------------------------

def test_each_character_gets_the_next_picture_and_the_next_run_goes_on(book, pictures):
    a, b, c = pictures
    config = _gallery([a, b, c], off=[b])
    fleet, logs = _build(book, config, ['Hana', 'Mira', 'Tomas'])
    assert _attached(fleet) == ['a.png', 'c.png', 'a.png']
    assert _given(logs) == ['Hana: a.png', 'Mira: c.png', 'Tomas: a.png']
    assert core.load_references(str(book))['style_turn'] == 3          # kept with the book
    fleet, logs = _build(book, config, ['Hana'])                        # one character again: the next picture
    assert _attached(fleet) == ['c.png'] and _given(logs) == ['Hana: c.png']
    assert core.load_references(str(book))['style_turn'] == 4


def test_parallel_characters_get_the_picture_of_their_plan(book, pictures):
    config = _gallery(pictures)
    gate = threading.Barrier(3, timeout=20)                             # all three requests are under way at once

    class Slow(Fleet):
        def factory(self, *args):
            client = super().factory(*args)
            send = client.send

            def wait(*a, **k):
                gate.wait()
                return send(*a, **k)
            client.send = wait
            return client
    fleet, logs = _build(book, config, ['Hana', 'Mira', 'Tomas'], Slow(),
                         batch=runner.BatchSettings(enabled=True, size=3))
    assert sorted(_attached(fleet)) == ['a.png', 'b.png', 'c.png']
    assert sorted(_given(logs)) == ['Hana: a.png', 'Mira: b.png', 'Tomas: c.png']


def test_each_version_of_a_character_gets_the_next_picture(book, pictures):
    fleet, _logs = _build(book, _gallery(pictures), ['Hana'], versions=3)
    assert sorted(_attached(fleet)) == ['a.png', 'b.png', 'c.png']
    assert core.load_references(str(book))['style_turn'] == 3


def test_the_crop_of_each_picture_is_sent(book, pictures):
    a, b, _c = pictures
    config = _gallery([a, b])
    config[core.STYLE_REFERENCE_CROPS_KEY] = core.with_style_reference_crop({}, b, (0, 0, 0.5, 1))
    fleet, logs = _build(book, config, ['Hana', 'Mira'])
    sizes = []
    for request in fleet.of('image'):
        url = request['messages'][-1]['content'][1]['image_url']['url']
        with Image.open(BytesIO(base64.b64decode(url.split(',', 1)[1]))) as image:
            sizes.append(image.size)
    assert sizes == [(40, 20), (20, 20)]
    assert _given(logs) == ['Hana: a.png', 'Mira: b.png']               # the picture's own name, not the crop's


def test_the_books_own_art_style_images_win_and_use_no_turn(book, pictures):
    refs = core.load_references(str(book))
    core.add_reference_image(str(book), refs, None, None, data=_picture((9, 9, 9)), ext='.png')
    core.save_references(str(book), refs)
    fleet, logs = _build(book, _gallery(pictures), ['Hana'])
    assert _attached(fleet) == ['other'] and not _given(logs)
    assert 'style_turn' not in core.load_references(str(book))


def test_other_choices_and_a_run_without_art_use_no_turn(book, pictures):
    _build(book, dict(_gallery(pictures), **{CHOICE: 'lilith'}), ['Hana', 'Mira'])
    _build(book, _gallery(pictures), ['Hana'], steps=('profile',))
    assert 'style_turn' not in core.load_references(str(book))


def test_a_broken_turn_in_the_file_is_dropped(book):
    refs = core.load_references(str(book))
    for bad in ('x', -3, None, [], 0):
        core.save_references(str(book), dict(refs, style_turn=bad))
        assert 'style_turn' not in core.load_references(str(book))


# ---- Create Reference sheet and the texts -------------------------------------------------------------------

def test_create_reference_sheet_sends_the_picture_once_and_keeps_the_sheet_with_the_book(tmp_path, pictures):
    book, painter, logs = tmp_path / 'out', Painter(reply=_picture()), []
    book.mkdir()
    config = {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview', CHOICE: 'none'}
    before = dict(config)
    results = [runner.create_reference_sheet(config, str(book), pictures[0], client_factory=painter.factory,
                                             log=logs.append) for _ in range(2)]
    assert [(r.ok, r.file) for r in results] == [(True, 'reference_sheet_1.png'), (True, 'reference_sheet_2.png')]
    assert Path(results[0].path) == book / core.INTERACTIVE_FOLDER / 'references' / 'reference_sheet_1.png'
    text, image = painter.sent[0]['messages'][-1]['content']
    assert text['text'] == ('Create a character reference sheet of the character in the attached image, in the same art '
                            'style.')
    assert painter.sent[0]['ratio'] == '16:9' and image['image_url']['url'] == runner._data_url(pictures[0])
    assert config == before and len(painter.sent) == 2
    # nothing is sent without a picture or a text
    bad = tmp_path / 'bad.png'
    bad.write_text('x', encoding='utf-8')
    for path in ('', str(tmp_path / 'gone.png'), str(bad)):
        assert 'not a picture' in runner.create_reference_sheet(
            config, str(book), path, client_factory=painter.factory, log=logs.append).error
    core.set_placeholder_text(config, 'create_reference_sheet', ' ')
    assert 'create_reference_sheet' in runner.create_reference_sheet(
        config, str(book), pictures[0], client_factory=painter.factory, log=logs.append).error
    assert len(painter.sent) == 2


def test_create_reference_sheet_stops_and_reports_a_failure(tmp_path, pictures):
    book, stop = tmp_path / 'out', threading.Event()
    book.mkdir()
    config = {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview'}
    stopped = runner.create_reference_sheet(config, str(book), pictures[0], stop_event=stop, log=lambda _m: None,
                                            client_factory=Painter(on_send=stop.set).factory)
    assert stopped.stopped and not stopped.ok and not stopped.path
    failed = runner.create_reference_sheet(config, str(book), pictures[0], log=lambda _m: None,
                                           client_factory=Painter(error=RuntimeError('no quota')).factory)
    assert 'no quota' in failed.error and not failed.path
    assert not (book / core.INTERACTIVE_FOLDER / 'references').exists()


def test_the_question_names_the_file():
    assert core.create_reference_sheet_question(os.path.join('x', 'hero.png')) == (
        'Create a reference sheet of the character in this picture?\n\nhero.png\n\nThis sends 1 image request to your '
        'image model. The sheet is added to your expanded references.')


def test_the_expand_text_frames_no_character_and_an_unedited_old_copy_migrates_once():
    name, new = 'expand_style_reference', core.placeholder_default('expand_style_reference')
    assert new == ('Create 1 image with over 8 unique characters in the same art style as the attached art style '
                   'reference, excluding the characters seen in the reference. Show all the characters at the same size, '
                   'spread evenly across the image, with no single character in the center.')
    config = {core.PLACEHOLDER_TEXTS_KEY: {name: core.OLD_EXPAND_STYLE_TEXT}}
    assert core.placeholder_text(config, name) == new
    assert core.migrate_placeholder_texts(config) and config[core.PLACEHOLDER_TEXTS_KEY] == {name: new}
    config[core.PLACEHOLDER_TEXTS_KEY] = {name: core.OLD_EXPAND_STYLE_TEXT}   # typed again: stays
    assert not core.migrate_placeholder_texts(config) and core.placeholder_text(config, name) == core.OLD_EXPAND_STYLE_TEXT
    edited = {core.PLACEHOLDER_TEXTS_KEY: {name: 'mine'}}
    assert not core.migrate_placeholder_texts(edited) and core.placeholder_text(edited, name) == 'mine'


def test_a_chapter_picture_gets_the_art_style_images_only_without_a_character_picture():
    refs = {'characters': {'Mira': ['references/mira.png']}, 'generated': ['references/mira.png'],
            'style': ['references/cover.png']}
    # Tomas may well be on the cover: with Mira's sheet attached neither the cover nor its line goes along
    picked = core.select_references(refs, ['Mira', 'Tomas'], 5)
    assert picked == [('Mira', 'references/mira.png')]
    label = core.placeholder_default('style_reference')
    assert 'art style reference' not in core.reference_list_text(picked, 'Image {n}: {name}.', label)
    # an object's picture is no character: the art style stays
    extra = [('Silver Key', 'ch1_1.png')]
    assert core.select_references(refs, ['Tomas'], 5, extra=extra) == extra + [(None, 'references/cover.png')]
    assert core.select_references(refs, ['Mira'], 5, extra=extra) == [('Mira', 'references/mira.png')] + extra
    alone = core.select_references(refs, ['Tomas'], 5)
    assert alone == [(None, 'references/cover.png')]
    assert 'Do not reuse any of its characters' in core.reference_list_text(alone, 'Image {n}: {name}.', label)


def test_a_picture_drawn_again_or_fixed_keeps_the_rule_and_the_objects_name(tmp_path):
    folder = core.interactive_dir(str(tmp_path))
    mira, style, gone, key = 'references/mira.png', 'references/style.png', 'references/old_style.png', 'ch1_1.png'
    os.makedirs(os.path.join(folder, 'references'))
    for rel in (mira, style, gone, key):
        with open(os.path.join(folder, rel), 'wb') as handle:
            handle.write(b'x')
    core.save_references(str(tmp_path), {'characters': {'Mira': [mira]}, 'style': [style]})
    record = {'refs': [mira, key, style, gone], 'ref_names': {mira: 'Mira', key: 'Silver Key'}}
    assert runner._fix_references(str(tmp_path), record, 5) == [('Mira', mira), ('Silver Key', key)]
    # a record from before the names: what is not a character's own picture stays out
    assert runner._fix_references(str(tmp_path), {'refs': [style, gone, key, mira]}, 5) == [('Mira', mira)]
    # no character's picture: the art style goes along, after the object under its own name
    record = {'refs': [key, style], 'ref_names': {key: 'Silver Key'}}
    assert runner._fix_references(str(tmp_path), record, 5) == [('Silver Key', key), (None, style)]
