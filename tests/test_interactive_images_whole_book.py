"""Interactive Images / TTS lists over the whole book during a running translation (owner report: "It only shows
the chapters that were completed from translation"; "Interactive images lack the skip marker for notice chapters").

A Korean-style EPUB (cover, info, chapter_notice0001..0005, chapter0001..0006) is mid-translation: the cover is an
image-only copy, info / the notices / chapter 1 are translated, chapter 2 is in progress and the rest has no entry.
The workspace holds no ``content.opf`` and no run sets ``EPUB_PATH`` (the app's process): the spine comes from the
book's source EPUB (``source_epub.txt``), the file the Glossary tab reads.
"""

import json
import os
import sys
import zipfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402

NAMES = (['cover', 'info'] + [f'chapter_notice{i:04d}' for i in range(1, 6)]
         + [f'chapter{i:04d}' for i in range(1, 7)])
NOTICES = [f'response_chapter_notice{i:04d}.html' for i in range(1, 6)]
IN_BETWEEN_OFF = {'never_consider_in_between_files_as_special': False}


def _body(name, lang='ko'):
    if name == 'cover':
        return '<img src="../Images/cover.jpg"/>'
    text = '본문 텍스트입니다' if lang == 'ko' else 'The text of the chapter'
    return f'<h1>{name}</h1><p>{text} ({name}).</p>'


def make_book(root, *, opf_in_workspace=False):
    """``(workspace, epub)``: the EPUB and a workspace with a partial ``translation_progress.json``."""
    root.mkdir(parents=True, exist_ok=True)
    epub = root / 'novel.epub'
    manifest = ''.join(f'<item id="{n}" href="Text/{n}.xhtml" media-type="application/xhtml+xml"/>' for n in NAMES)
    spine = ''.join(f'<itemref idref="{n}"/>' for n in NAMES)
    opf = ('<?xml version="1.0" encoding="utf-8"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
           f'<metadata/><manifest>{manifest}</manifest><spine>{spine}</spine></package>')
    with zipfile.ZipFile(epub, 'w') as archive:
        archive.writestr('mimetype', 'application/epub+zip')
        archive.writestr('META-INF/container.xml',
                         '<?xml version="1.0"?><container xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
                         'version="1.0"><rootfiles><rootfile full-path="OEBPS/content.opf" '
                         'media-type="application/oebps-package+xml"/></rootfiles></container>')
        archive.writestr('OEBPS/content.opf', opf)
        for name in NAMES:
            archive.writestr(f'OEBPS/Text/{name}.xhtml', f'<html><body>{_body(name)}</body></html>')
    out = root / 'novel_workspace'
    out.mkdir()
    (out / 'source_epub.txt').write_text(str(epub), encoding='utf-8')
    if opf_in_workspace:
        (out / 'content.opf').write_text(opf, encoding='utf-8')
    chapters = {}
    for index, name in enumerate(NAMES[:9]):          # cover .. chapter0002 have entries
        output = f'response_{name}.html'
        status = {'cover': 'completed_image_only', 'chapter0002': 'in_progress'}.get(name, 'completed')
        number = int(name[-4:]) if name[-1].isdigit() else 0
        chapters[f'{number}_{name}'] = {'actual_num': number, 'output_file': output, 'status': status,
                                        'original_basename': f'{name}.xhtml'}
        if status != 'in_progress':
            (out / output).write_text(f"<html><body>{_body(name, 'en')}</body></html>", encoding='utf-8')
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': chapters}), encoding='utf-8')
    return out, epub


@pytest.fixture(autouse=True)
def _no_run_env(monkeypatch):
    monkeypatch.delenv('EPUB_PATH', raising=False)
    cache = getattr(ipc, '_SOURCE_CACHE', {})
    cache.clear()
    yield
    cache.clear()


def _rows(out, config=None):
    model = ipc.open_progress(str(out), ipc.glossary_skip_rules(dict(config or {})))
    return model, {row.key: row for row in ipc.image_rows(model)}, {row.key: row for row in ipc.tts_rows(model)}


def test_every_chapter_of_the_book_is_listed_and_the_untranslated_ones_wait(tmp_path):
    out, _epub = make_book(tmp_path)
    model, rows, tts = _rows(out)
    assert list(rows) == [f'response_{name}.html' for name in NAMES]
    assert [chapter.position for chapter in model.chapters] == list(range(1, len(NAMES) + 1))
    waiting = [key for key, row in rows.items() if row.status == 'waiting']
    assert waiting == [f'response_chapter{i:04d}.html' for i in range(2, 7)]
    assert rows['response_cover.html'].error == 'Image Only (Skipped)'
    assert all('Waiting for translation' in rows[key].display for key in waiting)
    stats = ipc.image_stats(model)
    # the totals cover the whole book (13 documents, the cover skipped); a waiting chapter is never failed
    assert (stats['total'], stats['waiting'], stats['not_built'], stats['skipped'], stats['failed']) == (12, 5, 7, 1, 0)
    assert ipc.tab_count_text(stats) == '0/12'
    # never built: neither Build pending nor an explicit Build picks a waiting chapter
    assert not set(waiting) & set(ipc.pending_keys(model))
    assert ipc.action_targets('build', [rows[waiting[0]]]) == []
    # the TTS list is the same book
    assert list(tts) == list(rows)
    assert [key for key, row in tts.items() if row.status == 'waiting'] == waiting
    tstats = ipc.tts_stats(model)
    assert (tstats['total'], tstats['waiting'], tstats['pending'], tstats['skipped']) == (12, 5, 7, 1)
    assert ipc.tts_targets(list(tts.values())) == [row for row in tts.values() if row.status == 'pending']


def test_a_chapter_becomes_buildable_once_its_translation_completes(tmp_path):
    out, _epub = make_book(tmp_path)
    model, rows, _tts = _rows(out)
    assert rows['response_chapter0003.html'].status == 'waiting'
    progress = json.loads((out / 'translation_progress.json').read_text(encoding='utf-8'))
    progress['chapters']['3_chapter0003'] = {'actual_num': 3, 'output_file': 'response_chapter0003.html',
                                             'status': 'completed', 'original_basename': 'chapter0003.xhtml'}
    (out / 'response_chapter0003.html').write_text('<html><body><p>Chapter three.</p></body></html>',
                                                   encoding='utf-8')
    (out / 'translation_progress.json').write_text(json.dumps(progress), encoding='utf-8')
    ipc.reload_progress(model)
    rows = {row.key: row for row in ipc.image_rows(model)}
    assert list(rows) == [f'response_{name}.html' for name in NAMES]        # same rows, same place
    assert rows['response_chapter0003.html'].status == 'not_built'
    assert 'response_chapter0003.html' in ipc.pending_keys(model)


@pytest.mark.parametrize('opf_in_workspace', [False, True])
def test_notices_follow_the_glossary_special_file_decision(tmp_path, opf_in_workspace):
    """The notices are Special File (Skipped) exactly when the Glossary tab (``glossary_progress_core``) marks them
    special for the same settings: with "Never consider in-between files as special" off. With it on (the default)
    the cover and info before them keep them, for the glossary as well."""
    import glossary_progress_core as gpc
    import progress_core
    from epub_special_files import glossary_special_file_settings_for_owner

    out, epub = make_book(tmp_path, opf_in_workspace=opf_in_workspace)
    for config in ({}, IN_BETWEEN_OFF):
        owner = progress_core.ProgressOwner(dict(config), save_config=lambda *a, **k: None)
        special = glossary_special_file_settings_for_owner(owner)
        glossary_rows = gpc.glossary_special_preview_rows(owner, str(epub), special)
        model = ipc.open_progress(str(out), ipc.glossary_skip_rules(dict(config), owner))
        rows = {row.key: row for row in ipc.image_rows(model)}
        tts = {row.key: row for row in ipc.tts_rows(model)}
        marked = [key for key, row in rows.items() if row.error == ipc.SKIP_LABELS['special file']]
        if config:
            assert marked == NOTICES
            assert all(rows[key].icon == ipc.SKIP_ICONS['special file'] for key in NOTICES)
            assert all(tts[key].status == 'skipped' and tts[key].error == 'Special File (Skipped)' for key in NOTICES)
            assert not set(NOTICES) & set(ipc.pending_keys(model))
        else:
            assert marked == []
            assert all(rows[key].status == 'not_built' for key in NOTICES)
        # the Glossary tab marks the same files (its special rows, at the same spine places)
        assert [row.display.rsplit('| ', 1)[-1] for row in glossary_rows] == [
            f"{key[len('response_'):-len('.html')]}.xhtml" for key in marked]


def test_an_untranslated_special_file_is_skipped_not_waiting(tmp_path):
    out, _epub = make_book(tmp_path)
    progress = json.loads((out / 'translation_progress.json').read_text(encoding='utf-8'))
    for key in [k for k in progress['chapters'] if 'notice' in k]:
        del progress['chapters'][key]
        os.remove(out / f"response_{key.split('_', 1)[1]}.html")
    (out / 'translation_progress.json').write_text(json.dumps(progress), encoding='utf-8')
    _model, rows, _tts = _rows(out, IN_BETWEEN_OFF)
    assert [rows[key].status for key in NOTICES] == ['skipped'] * 5
    assert all(rows[key].error == 'Special File (Skipped)' for key in NOTICES)


def test_entries_without_a_spine_place_add_no_duplicate_placeholders(tmp_path):
    """Old output names (no ``original_basename``, a numbered prefix) match no spine document: the book is then
    listed from its entries only, never with a second, waiting copy of a translated chapter."""
    out, _epub = make_book(tmp_path)
    progress = json.loads((out / 'translation_progress.json').read_text(encoding='utf-8'))
    entry = progress['chapters']['1_chapter0001']
    os.replace(out / entry['output_file'], out / 'response_009_chapter0001.html')
    entry.update(output_file='response_009_chapter0001.html', original_basename='')
    (out / 'translation_progress.json').write_text(json.dumps(progress), encoding='utf-8')
    _model, rows, _tts = _rows(out)
    assert 'response_chapter0001.html' not in rows and 'response_009_chapter0001.html' in rows
    assert len(rows) == 9


def test_the_runner_never_builds_a_waiting_chapter(tmp_path):
    import interactive_images_runner as runner

    out, _epub = make_book(tmp_path)
    used = []

    def factory(kind, model, config, output_dir):
        used.append(kind)
        raise AssertionError('no request for a chapter waiting for its translation')

    result = runner.run_interactive_images(
        {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview',
         'interactive_images_reference_auto': False}, str(out),
        keys=['response_chapter0002.html', 'response_chapter0005.html'], client_factory=factory, log=lambda m: None)
    assert result.processed == 0 and not used
    data = ipc.read_progress_file(core.progress_path(str(out)))
    assert not set(data.get('chapters') or {}) & {'response_chapter0002.html', 'response_chapter0005.html'}
