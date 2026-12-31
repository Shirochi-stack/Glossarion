"""Interactive Images: Create reference sheet on a character's own picture (the card's picture menu, the viewer, after
Replace art): the sheet takes the picture's place as one art version. Mocked clients: no paid request."""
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

COLORS = [(200, 0, 0), (0, 200, 0), (0, 0, 200)]


@pytest.fixture
def card(book):   # noqa: F811
    """Mira's card with three pictures of her own; ``(book folder, their relative paths)``."""
    refs = core.load_references(str(book))
    rels = [core.add_reference_image(str(book), refs, None, 'Mira', data=_picture(color, (40, 20)), ext='.png')
            for color in COLORS]
    core.save_references(str(book), refs)
    return str(book), rels


def _run(folder, pictures, painter=None, config=None, **kwargs):
    painter, logs, seen = painter or Painter(reply=_picture((9, 9, 9))), [], []
    result = runner.create_picture_sheets(
        dict(config or CONFIG), folder, 'Mira', pictures, client_factory=painter.factory, log=logs.append,
        on_progress=lambda name, status: seen.append((name, status)), **kwargs)
    return result, painter, logs, seen


def _shown(folder):
    refs = core.load_references(folder)
    return refs, [rel for rel, _drawn in core.character_pictures(refs, 'Mira')]


def _sent_image(request):
    url = request['messages'][-1]['content'][1]['image_url']['url']
    with Image.open(BytesIO(base64.b64decode(url.split(',', 1)[1]))) as image:
        return image.convert('RGB').getpixel((1, 1)), image.size


def _bytes(folder, rel):
    return (Path(core.interactive_dir(folder)) / rel).read_bytes()


def test_the_sheet_takes_the_pictures_place_as_your_own_picture_and_previous_brings_it_back(card):
    folder, (a, b, c) = card
    before = _bytes(folder, b)
    config = dict(CONFIG)
    result, painter, _logs, seen = _run(folder, [b], config=config)
    assert (result.images, result.failed, result.stopped, result.errors, result.as_version) == (1, 0, False, [], 0)
    assert seen == [('Mira', 'start'), ('Mira', 'done')] and config == CONFIG
    # the editable text, the picture, 16:9 and nothing else
    (request,) = painter.sent
    assert request['ratio'] == '16:9' and len(request['messages']) == 1 and len(request['messages'][0]['content']) == 2
    assert request['messages'][0]['content'][0]['text'] == (
        'Create a character reference sheet of Mira, the character in the attached image, in the same art style. If '
        'the sheet shows a name, write it exactly as Mira.')
    assert _sent_image(request) == (COLORS[1], (40, 20))
    refs, shown = _shown(folder)
    new = shown[1]
    assert shown == [a, new, c] and new != b and _bytes(folder, new) == painter.reply
    assert core.PICTURE_ORDER_KEY not in refs                           # no order is pinned by it
    assert core.picture_name(refs, new) == 'Reference sheet' and new not in refs.get('generated', [])
    assert core.expanded_references(config) == []                       # not in the gallery
    assert [v['label'] for v in core.art_versions(refs, 'Mira')] == ['First art', 'Create reference sheet']
    assert core.previous_art_version(folder, refs, 'Mira')
    assert [r for r, _d in core.character_pictures(refs, 'Mira')] == [a, b, c] and _bytes(folder, b) == before
    assert core.next_art_version(folder, refs, 'Mira')
    assert [r for r, _d in core.character_pictures(refs, 'Mira')] == [a, new, c]
    # automatic runs draw nothing for a character with it
    core.save_references(folder, refs)
    fleet = Fleet()
    runner.build_character_references(dict(CONFIG), folder, ['Mira'], steps=('art',), client_factory=fleet.factory,
                                      log=lambda _m: None)
    assert not fleet.of('image')


def test_regenerate_art_replaces_a_created_sheet_and_keeps_your_own_pictures(card):
    # owner 2026-12-31: "when i clicked regenerate art, it didn't replace the current version, it just added on top"
    folder, (a, b, c) = card
    _run(folder, [b])
    refs, shown = _shown(folder)
    created = shown[1]
    assert core.created_sheets(refs, 'Mira') == [created] and core.has_sheets(refs, 'Mira')
    core.set_profile(refs, 'Mira', 'A tall girl with black hair.', 'edited')
    core.save_references(folder, refs)
    fleet = Fleet()
    runner.build_character_references(dict(CONFIG), folder, ['Mira'], steps=('art',), regenerate=True,
                                      client_factory=fleet.factory, log=lambda _m: None)
    refs, shown = _shown(folder)
    drawn = core.character_images(refs, 'Mira')[1]
    assert len(drawn) == len(fleet.of('image')) >= 1 and created not in shown
    assert set(shown) == {a, c, *drawn}
    core.previous_art_version(folder, refs, 'Mira')
    assert {a, created, c} == {r for r, _d in core.character_pictures(refs, 'Mira')}
    # Replace art takes a created sheet away too
    core.next_art_version(folder, refs, 'Mira')
    _run(folder, [a])
    refs, shown = _shown(folder)
    assert core.remove_generated_images(folder, refs, 'Mira') == len(drawn) + 1
    assert [r for r, _d in core.character_pictures(refs, 'Mira')] == [c]


def test_the_place_in_your_own_order_and_next_to_drawn_sheets_is_kept(card):
    folder, (a, b, c) = card
    refs = core.load_references(folder)
    drawn = core.add_generated_image(folder, refs, 'Mira', _picture(), 'png')
    core.rename_picture(refs, c, 'My name')
    core.set_picture_order(refs, 'Mira', [c, drawn, b, a])
    core.save_references(folder, refs)
    result, *_rest = _run(folder, [c, a])
    refs, shown = _shown(folder)
    assert result.images == 2 and shown[1:3] == [drawn, b] and not {a, c} & set(shown) and len(shown) == 4
    assert core.picture_name(refs, shown[0]) == 'Reference sheet' and refs['generated'] == [drawn]
    assert core.art_version_position(refs, 'Mira') == (1, 2)            # both pictures: one version


def test_a_crop_is_for_the_request_only(card):
    folder, (a, b, _c) = card
    before, config = _bytes(folder, a), dict(CONFIG)
    result, painter, _logs, _seen = _run(folder, [[a, [0, 0, 0.5, 1]], (b, None)], config=config)
    assert result.images == 2 and [_sent_image(r)[1] for r in painter.sent] == [(20, 20), (40, 20)]
    assert config == CONFIG
    refs, _shown_now = _shown(folder)
    core.previous_art_version(folder, refs, 'Mira')
    assert _bytes(folder, a) == before


def test_a_failure_or_stop_leaves_the_picture_and_says_so(card):
    folder, (a, b, c) = card
    result, _p, logs, seen = _run(folder, [a], Painter(error=RuntimeError('no quota')))
    assert (result.images, result.failed) == (0, 1) and result.errors == ['Mira: reference sheet: no quota']
    assert seen[-1] == ('Mira', 'failed') and any('the picture is unchanged: no quota' in line for line in logs)
    stop = threading.Event()
    result, _p, logs, _seen = _run(folder, [a, b], Painter(on_send=stop.set), stop_event=stop)
    assert result.stopped and not result.images and not result.failed and 'unchanged' in logs[-1]
    os.remove(os.path.join(core.interactive_dir(folder), b))
    result, painter, _logs, _seen = _run(folder, [b])                   # a missing file: nothing is sent
    assert result.failed == 1 and not painter.sent
    config = dict(CONFIG)
    core.set_placeholder_text(config, 'create_character_sheet', ' ')
    result, painter, _logs, _seen = _run(folder, [a], config=config)
    assert 'create_character_sheet' in result.errors[0] and not painter.sent
    refs, shown = _shown(folder)
    assert shown == [a, b, c] and core.art_version_position(refs, 'Mira') == (0, 1)


def test_sheets_drawn_before_stop_or_beside_a_failure_are_kept(card):
    folder, (a, b, c) = card
    stop = threading.Event()
    painter = Painter()
    painter.on_send = lambda: stop.set() if len(painter.sent) == 2 else None
    result, *_rest = _run(folder, [a, b, c], painter, stop_event=stop)
    assert result.stopped and result.images == 1 and len(painter.sent) == 2
    _refs, shown = _shown(folder)
    assert shown[1:] == [b, c] and shown[0] != a


def test_several_pictures_are_drawn_at_once_as_the_batch_allows(card):
    folder, rels = card
    gate = threading.Barrier(3, timeout=20)
    result, painter, _logs, seen = _run(folder, rels, Painter(on_send=gate.wait),
                                        batch=runner.BatchSettings(enabled=True, size=3))
    assert result.images == 3 and len(painter.sent) == 3 and seen == [('Mira', 'start'), ('Mira', 'done')]
    refs, shown = _shown(folder)
    assert len(shown) == 3 and not set(rels) & set(shown) and core.art_version_position(refs, 'Mira') == (1, 2)


@pytest.mark.parametrize('away', ['deleted', 'version'])
def test_the_sheet_of_a_picture_that_left_the_card_is_kept_as_another_version(card, away):
    folder, (a, b, c) = card

    def leave():
        refs = core.load_references(folder)
        if away == 'deleted':
            core.delete_picture(folder, refs, 'Mira', b)
        else:
            core.art_change(folder, refs, 'Mira', core.ART_STEP_REPLACE, lambda: [
                core.retire_picture(folder, refs, rel) for rel in (b, c)])
        core.save_references(folder, refs)
    painter = Painter(on_send=leave)
    result, _p, logs, _seen = _run(folder, [b], painter)
    assert (result.images, result.as_version, result.failed) == (1, 1, 0) and any('another version' in m for m in logs)
    refs, shown = _shown(folder)
    assert shown == ([a, c] if away == 'deleted' else [a])              # the card stays as you left it
    versions = core.art_versions(refs, 'Mira')
    assert versions[-1]['label'] == 'Create reference sheet' and not versions[-1]['current']
    (sheet,) = versions[-1]['state']['pictures']
    assert Path(core.version_picture_path(folder, 'Mira', sheet)).read_bytes() == painter.reply
    assert core.switch_art_version(folder, refs, 'Mira', versions[-1]['index'])
    assert core.picture_name(refs, sheet) == 'Reference sheet' and _bytes(folder, sheet) == painter.reply


def test_after_replace_art_there_is_a_version_for_each_step(card, tmp_path):
    folder, _rels = card
    refs = core.load_references(folder)
    core.art_change(folder, refs, 'Mira', 'start', lambda: core.remove_reference_image(folder, refs, _rels[1]))
    core.add_generated_image(folder, refs, 'Mira', _picture(), 'png')
    mine = tmp_path / 'mine.png'
    mine.write_bytes(_picture((5, 5, 5)))
    (added,) = core.art_change(folder, refs, 'Mira', core.ART_STEP_REPLACE,
                               lambda: core.replace_art(folder, refs, 'Mira', [str(mine)]))
    core.save_references(folder, refs)
    result, *_rest = _run(folder, [added])
    refs, _pictures = _shown(folder)
    assert result.images == 1
    assert [v['label'] for v in core.art_versions(refs, 'Mira')][-2:] == ['Replace art', 'Create reference sheet']


def test_no_image_model_sends_nothing(card):
    folder, (a, _b, _c) = card
    result, painter, _logs, seen = _run(folder, [a], config=dict(CONFIG, model='',
                                                                interactive_images_image_model=''))
    assert result.no_image_model and result.failed == 1 and not painter.sent and seen == [('Mira', 'failed')]


def test_the_texts():
    assert core.PICTURE_SHEET_LABEL == '📋 Create reference sheet…' and core.PICTURE_SHEET_TITLE == 'Create reference sheet'
    assert core.picture_sheet_question('Mira') == (
        'Create a reference sheet from this picture of Mira?\n\nThis sends 1 image request to your image model. The '
        'sheet replaces the picture; ◀ Previous brings it back.')
    assert core.picture_sheet_question('Mira', 3) == (
        'Create a reference sheet from each of these 3 pictures of Mira?\n\nThis sends 3 image requests to your image '
        'model. The sheets replace the pictures; ◀ Previous brings them back.')
    assert core.PICTURE_SHEET_CROP_HINT == 'Crop the picture first, or keep all of it.'
    assert core.picture_sheet_tooltip({'busy': 'wait'}) == 'wait'
    assert core.picture_sheet_tooltip({'busy': ''}) == core.PICTURE_SHEET_TIP
    assert core.picture_sheet_note(1).startswith('✅ 1 reference sheet')
    assert core.picture_sheet_note(0, 1, error='no quota.') == (
        'The reference sheet was not created: no quota. The picture is unchanged.')
    assert core.picture_sheet_note(0, stopped=True) == 'Stopped; the picture is unchanged.'
    assert 'another version' in core.picture_sheet_note(1, as_version=1)
