"""Interactive Images: Replace art from the generated images and the characters' art versions (owner 2026-12-21).

Replace art > From generated images... (the Gallery's chapter pictures and drawn sheets), the art versions that replace
undo / redo (previous / next, nothing dropped, a change on an earlier version added at the end, an old undo / redo
history read as versions), the gallery's versions items, and Regenerate art with several versions: drawn within the
batch settings (Batch Translation off: one after another; on: up to Batch Size at once) and paced by the delay.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import CONFIG, Fleet, _png, book  # noqa: E402,F401

NOW = '2026-12-21T10:00:00'


def _draw(book, refs, name, colour):
    """One drawn picture of ``name`` replacing its drawn ones, as one art change (a new version)."""
    def change():
        for rel in core.character_images(refs, name)[1]:
            core.retire_picture(str(book), refs, rel)
        return core.add_generated_image(str(book), refs, name, _png(colour), 'png')
    return core.art_change(str(book), refs, name, core.ART_STEP_REGENERATE, change, now=NOW)


# ---------------------------------------------------------------------------------------------
# Replace art > From generated images...
# ---------------------------------------------------------------------------------------------

def test_the_three_replace_art_choices_and_their_empty_notes():
    assert [value for value, _l, _t in core.REPLACE_ART_CHOICES] == ['own', 'book', 'generated']
    assert [label for _v, label, _t in core.REPLACE_ART_CHOICES] == [
        "Your own image…", "From the book's images…", "From generated images…"]
    assert core.replace_art_note({'generated'}) == "No generated images yet"
    assert core.replace_art_note({'generated', 'book'}) == ("This book has no pictures of its own\n"
                                                           "No generated images yet")
    assert core.replace_art_note(set()) == ''


def test_generated_pictures_are_the_chapter_pictures_and_the_drawn_sheets_only(book, monkeypatch):
    refs = core.load_references(str(book))
    sheet = core.add_generated_image(str(book), refs, 'Tomas', _png((1, 2, 3)), 'png')
    core.add_reference_image(str(book), refs, None, 'Hana', data=_png((9, 9, 9)), ext='.png')   # your own: left out
    core.save_references(str(book), refs)
    folder = core.interactive_dir(str(book))
    scene = os.path.join(folder, 'ch1_1.png')
    Path(scene).write_bytes(_png((4, 5, 6)))
    gif = os.path.join(folder, 'ch1_2.gif')
    Path(gif).write_bytes(b'GIF89a')
    monkeypatch.setattr(ipc, 'gallery_images', lambda model: [
        ipc.GalleryImage(id=f'ch1|{os.path.basename(p)}', key='ch1.html', chapter_number=1, chapter_title='One',
                         index=i, file=os.path.basename(p), path=p) for i, p in enumerate((scene, gif), 1)])
    items = ipc.generated_pictures(str(book))
    assert [item.file for item in items] == ['ch1_1.png', sheet]
    assert items[0].is_chapter_picture and items[1].is_sheet and items[1].character == 'Tomas'
    assert ipc.generated_pictures('') == []


def test_replace_art_with_a_generated_picture_copies_it_and_retires_the_drawn_ones(book):
    refs = core.load_references(str(book))
    _draw(book, refs, 'Mira', (10, 0, 0))
    tomas = core.add_generated_image(str(book), refs, 'Tomas', _png((0, 77, 0)), 'png')
    source = os.path.join(core.interactive_dir(str(book)), tomas)
    added = core.art_change(str(book), refs, 'Mira', core.ART_STEP_REPLACE,
                            lambda: core.replace_art(str(book), refs, 'Mira', [source]), now=NOW)
    mine, drawn = core.character_images(refs, 'Mira')
    assert added == mine and len(mine) == 1 and drawn == []
    assert Path(core.interactive_dir(str(book)), mine[0]).read_bytes() == _png((0, 77, 0))
    assert core.character_images(refs, 'Tomas')[1] == [tomas] and os.path.isfile(source)   # Tomas keeps his
    assert core.art_version_position(refs, 'Mira') == (1, 2)
    errors = []
    assert core.replace_art(str(book), refs, 'Mira', [str(book / 'missing.png')],
                            lambda path, exc: errors.append(path)) == []
    assert errors and core.character_images(refs, 'Mira')[0] == mine        # nothing added: nothing retired


# ---------------------------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------------------------

def test_switching_versions_never_deletes_a_file_and_a_new_change_is_added_at_the_end(book):
    refs = core.load_references(str(book))
    firsts = [_draw(book, refs, 'Mira', (c, 0, 0)) for c in (10, 20, 30)]
    assert core.art_version_position(refs, 'Mira') == (2, 3) and core.art_version_text(refs, 'Mira') == 'v3 / 3'
    files = lambda: {os.path.basename(p) for p in (book / core.INTERACTIVE_FOLDER).rglob('mira_*.png')}  # noqa: E731
    every = files()
    assert core.previous_art_version(str(book), refs, 'Mira') and core.previous_art_version(str(book), refs, 'Mira')
    assert core.character_images(refs, 'Mira')[1] == [firsts[0]] and files() == every
    assert core.art_version_tooltip(refs, 'Mira', -1) == "This is the first version"
    assert core.art_version_tooltip(refs, 'Mira', 1, today=None).startswith(f"Show v2 ({core.ART_STEP_REGENERATE}, 1 sheet")
    assert core.switch_art_version(str(book), refs, 'Mira', 2) and core.character_images(refs, 'Mira')[1] == [firsts[2]]
    assert core.switch_art_version(str(book), refs, 'Mira', 0)
    # regenerate after switching back: v2 and v3 stay, the new art is v4 and current
    fourth = _draw(book, refs, 'Mira', (40, 0, 0))
    assert core.art_version_position(refs, 'Mira') == (3, 4)
    assert [v['state']['pictures'] for v in core.art_versions(refs, 'Mira')] == [[f] for f in firsts + [fourth]]
    assert files() == every | {os.path.basename(fourth)}
    for index, rel in enumerate(firsts + [fourth]):
        assert core.switch_art_version(str(book), refs, 'Mira', index) or index == 3
        assert core.character_images(refs, 'Mira')[1] == [rel]
        assert Path(core.interactive_dir(str(book)), rel).read_bytes() == _png(((index + 1) * 10, 0, 0))
    core.save_references(str(book), refs)
    assert core.art_versions(core.load_references(str(book)), 'Mira') == core.art_versions(refs, 'Mira')


def test_an_old_undo_redo_history_reads_as_versions_without_losing_a_picture(book):
    # the history saved before versions: ten steps at most, no 'made' keys, an undone step on the redo side
    refs = core.load_references(str(book))
    a = _draw(book, refs, 'Mira', (10, 0, 0))
    b = _draw(book, refs, 'Mira', (20, 0, 0))
    c = _draw(book, refs, 'Mira', (30, 0, 0))
    core.undo_art(str(book), refs, 'Mira')
    core.save_references(str(book), refs)
    path = next(Path(core.interactive_dir(str(book))).rglob('references.json'))
    data = json.loads(path.read_text(encoding='utf-8'))
    history = data[core.ART_HISTORY_KEY]['Mira']
    for side in ('undo', 'redo'):
        for step in history[side]:
            step.pop('made', None)
            step.pop('made_time', None)
    history.pop('made', None)
    history.pop('made_time', None)
    path.write_text(json.dumps(data), encoding='utf-8')
    old = core.load_references(str(book))
    versions = core.art_versions(old, 'Mira')
    assert [v['state']['pictures'] for v in versions] == [[a], [b], [c]]
    assert [v['current'] for v in versions] == [False, True, False] and core.art_version_text(old, 'Mira') == 'v2 / 3'
    assert versions[0]['label'] == 'First art'
    for index, rel in enumerate((a, b, c)):
        core.switch_art_version(str(book), old, 'Mira', index)
        assert core.character_images(old, 'Mira')[1] == [rel] and Path(core.interactive_dir(str(book)), rel).is_file()


def test_add_art_version_files_a_version_that_is_not_current_and_the_gallery_lists_them(book):
    refs = core.load_references(str(book))
    live = _draw(book, refs, 'Mira', (10, 0, 0))
    # a version drawn apart from the card (as Regenerate art with several versions draws one)
    extra = core.add_generated_image(str(book), refs, 'Mira', _png((99, 0, 0)), 'png')
    state = core.art_state(refs, 'Mira')
    state['pictures'], state['generated'] = [extra], [extra]
    refs['characters']['Mira'].remove(extra)
    index = core.add_art_version(str(book), refs, 'Mira', state, 'Regenerate art (1 of 1)', now=NOW)
    assert index == 1 and core.art_version_position(refs, 'Mira') == (0, 2)
    assert core.character_images(refs, 'Mira')[1] == [live]
    assert os.path.isfile(core.version_picture_path(str(book), 'Mira', extra))
    core.save_references(str(book), refs)
    items = ipc.gallery_art_versions(str(book), 'Mira')
    assert [(i.version, i.current, i.file, i.key) for i in items] == [
        (0, True, live, ipc.gallery_versions_key('Mira')), (1, False, extra, ipc.gallery_versions_key('Mira'))]
    assert items[1].is_version and not items[1].is_chapter_picture and items[1].caption.startswith('Mira v2')
    assert items[1].chapter_title == 'Regenerate art (1 of 1)'
    # the versions show under their own filter item only, never under All chapters
    assert ipc.gallery_filter(items, '', '') == []
    assert ipc.gallery_filter(items, '', ipc.gallery_versions_key('Mira')) == items
    assert ipc.gallery_chapters(items) == []
    assert core.switch_art_version(str(book), refs, 'Mira', 1)
    assert core.character_images(refs, 'Mira')[1] == [extra]
    assert Path(core.interactive_dir(str(book)), extra).read_bytes() == _png((99, 0, 0))


# ---------------------------------------------------------------------------------------------
# Regenerate art with several versions: the batch settings decide how many at once
# ---------------------------------------------------------------------------------------------

class SlowFleet(Fleet):
    """Image requests take a while; the most in flight and every start time are recorded."""

    def __init__(self, seconds=0.15):
        super().__init__()
        self.seconds = seconds
        self.flight = 0
        self.peak = 0
        self.starts = []

    def factory(self, kind, model, config, output_dir):
        client = super().factory(kind, model, config, output_dir)
        if kind != 'image':
            return client
        send, fleet = client.send, self

        def slow_send(*args, **kwargs):
            with fleet.lock:
                fleet.flight += 1
                fleet.peak = max(fleet.peak, fleet.flight)
                fleet.starts.append(time.monotonic())
            try:
                time.sleep(fleet.seconds)
                return send(*args, **kwargs)
            finally:
                with fleet.lock:
                    fleet.flight -= 1
        client.send = slow_send
        return client


def _versions(book, fleet, count, batch, **kwargs):
    refs = core.load_references(str(book))
    _draw(book, refs, 'Mira', (10, 0, 0))
    core.save_references(str(book), refs)
    logs = []
    result = runner.build_character_references(
        dict(CONFIG), str(book), ['Mira'], regenerate=True, steps=('art',), client_factory=fleet.factory,
        log=logs.append, batch=batch, versions=count, **kwargs)
    return result, core.load_references(str(book)), logs


def test_versions_are_drawn_one_after_another_with_batch_translation_off(book):
    fleet = SlowFleet(0.05)
    result, refs, _logs = _versions(book, fleet, 3, runner.BatchSettings(False, 3, '0', '', '0'))
    assert fleet.peak == 1 and len(fleet.of('image')) == 3 and result.images == 3 and not result.failed
    assert core.art_version_position(refs, 'Mira') == (0, 4)               # the card keeps its art
    labels = [v['label'] for v in core.art_versions(refs, 'Mira')][1:]
    assert labels == [f"{core.ART_STEP_REGENERATE} ({n} of 3)" for n in range(1, 4)]


def test_batch_size_3_draws_3_versions_at_once_until_all_are_done(book):
    fleet = SlowFleet(0.2)
    result, refs, _logs = _versions(book, fleet, 7, runner.BatchSettings(True, 3, '0', '', '0'))
    assert fleet.peak == 3 and len(fleet.of('image')) == 7 and result.images == 7
    assert core.art_version_position(refs, 'Mira') == (0, 8)
    pictures = [v['state']['pictures'] for v in core.art_versions(refs, 'Mira')]
    assert len({rel for rels in pictures for rel in rels}) == 8             # every version its own file
    for version in core.art_versions(refs, 'Mira'):
        for rel in version['state']['pictures']:
            assert os.path.isfile(core.version_picture_path(str(book), 'Mira', rel))


def test_version_requests_keep_the_request_delay(book):
    fleet = SlowFleet(0.05)
    result, _refs, _logs = _versions(book, fleet, 4, runner.BatchSettings(True, 3, '0', '', '0.3'))
    starts = sorted(fleet.starts)
    assert len(starts) == 4 and fleet.peak <= 3
    assert all(later - earlier >= 0.27 for earlier, later in zip(starts, starts[1:]))


def test_the_batch_env_carries_the_api_call_delay_while_versions_are_drawn(book, monkeypatch):
    seen = []
    fleet = SlowFleet(0.01)
    factory = fleet.factory

    def watching(kind, *args):
        seen.append((os.environ.get('SEND_INTERVAL_SECONDS'), os.environ.get('BATCH_SIZE')))
        return factory(kind, *args)
    fleet.factory = watching
    monkeypatch.delenv('SEND_INTERVAL_SECONDS', raising=False)
    _versions(book, fleet, 2, runner.BatchSettings(True, 3, '4', '6', '0'))
    assert ('4', '3') in seen and os.environ.get('SEND_INTERVAL_SECONDS') is None


def test_stop_ends_every_version(book):
    stop = threading.Event()
    fleet = SlowFleet(0.1)
    factory = fleet.factory

    def stopping(kind, *args):
        client = factory(kind, *args)
        if kind == 'image':
            send = client.send

            def then_stop(*a, **k):
                stop.set()
                return send(*a, **k)
            client.send = then_stop
        return client
    fleet.factory = stopping
    result, refs, _logs = _versions(book, fleet, 6, runner.BatchSettings(True, 2, '0', '', '0'), stop_event=stop)
    assert result.stopped and len(fleet.of('image')) <= 2
    assert core.character_images(refs, 'Mira')[1]                          # the card's art is still there
