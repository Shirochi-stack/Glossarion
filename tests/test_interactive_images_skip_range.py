"""Interactive Images skip range ("3" = images in every 3rd chapter, "3-7" = a random gap): the field reuses the API
call delay field's parser (settings_rules), the shared core picks the chapters (seeded by the book), the runner and
the progress views agree, and the desktop dialog / progress panel show it."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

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
import settings_rules  # noqa: E402

CHAPTER = ('<html><head><title>Ch {n}</title></head><body>\n<h1>Chapter {n}</h1>\n'
           '<p>Mira walked to the lantern gate in chapter {n}.</p>\n</body></html>')
CONFIG = {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview',
          'interactive_images_reference_auto': False, 'interactive_images_skip_without_glossary': False}


def _book(tmp_path, count=10, name='Lantern'):
    out = tmp_path / name
    out.mkdir()
    entries = {}
    for n in range(1, count + 1):
        file = f'response_{n:03d}_ch{n}.html'
        (out / file).write_text(CHAPTER.format(n=n), encoding='utf-8')
        entries[str(n)] = {'actual_num': n, 'output_file': file, 'status': 'completed'}
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': entries}), encoding='utf-8')
    return out


def _key(n):
    return f'response_{n:03d}_ch{n}.html'


class _Client:
    def __init__(self, kind, sent):
        self.kind, self.sent = kind, sent

    def _get_thread_local_client(self):
        return SimpleNamespace()

    def send(self, messages, temperature=None, max_tokens=None, context=None):
        self.sent.append((self.kind, messages))
        return '{"images": [], "classes": []}', 'stop'


def _factory(sent):
    return lambda kind, model, config, output_dir: _Client(kind, sent)


def _planned(sent):
    """The chapter numbers the planner was asked about, in order."""
    out = []
    for kind, messages in sent:
        if kind == 'text':
            text = messages[-1]['content']
            for n in range(1, 100):
                if f"Chapter: Ch {n}\n" in text or text.rstrip().endswith(f"Chapter: Ch {n}"):
                    out.append(n)
                    break
    return out


def _rows(folder, config):
    model = ipc.open_progress(str(folder), ipc.glossary_skip_rules(config))
    return model, ipc.image_rows(model)


# ---- the field: the API call delay field's parser -----------------------------------------------------------

def test_the_field_reuses_the_delay_parser_with_whole_numbers():
    # the delay field's forms: "3", "3-7", "3 – 7", "3-" and "7-3" (the max never below the min)
    assert settings_rules.parse_delay_range("3-7", integers=True) == (3, 7)
    assert settings_rules.parse_delay_range("3 – 7", integers=True) == (3, 7)
    assert settings_rules.parse_delay_range("3-", integers=True) == (3, 3)
    assert settings_rules.parse_delay_range("7-3", integers=True) == (7, 7)
    assert settings_rules.parse_delay_range("2.5", integers=True) is None   # a count: no fractions
    assert settings_rules.parse_delay_range("2.5") == (2.5, 2.5)            # the delay field is unchanged
    assert settings_rules.parse_delay_range("-3", integers=True) is None
    # the same storage shape as the delay: the min, and the max under _max ('' = fixed)
    assert core.skip_range_values("3-7") == {core.SKIP_RANGE_KEY: 3, core.SKIP_RANGE_MAX_KEY: 7}
    assert core.skip_range_values("3") == {core.SKIP_RANGE_KEY: 3, core.SKIP_RANGE_MAX_KEY: ''}
    assert core.skip_range_values("  ") == {core.SKIP_RANGE_KEY: '', core.SKIP_RANGE_MAX_KEY: ''}
    assert core.skip_range_values("three") is None and core.skip_range_values("1.5") is None
    assert core.skip_range_text(core.skip_range_values("7-3")) == "7"
    assert core.skip_range_text(core.skip_range_values("3 - 7")) == "3-7"


def test_blank_is_the_default_and_means_every_chapter():
    assert core.DEFAULTS[core.SKIP_RANGE_KEY] == '' and core.DEFAULTS[core.SKIP_RANGE_MAX_KEY] == ''
    for config in ({}, {core.SKIP_RANGE_KEY: ''}, {core.SKIP_RANGE_KEY: '', core.SKIP_RANGE_MAX_KEY: ''},
                   {core.SKIP_RANGE_KEY: 0}, {core.SKIP_RANGE_KEY: 1}, {core.SKIP_RANGE_KEY: 'junk'}):
        assert core.skip_range(config) == (1, 1), config
        assert ipc.glossary_skip_rules(config)['image_skip_range'] == (1, 1)
    assert core.skip_range_text({}) == '' and core.skip_range_text({core.SKIP_RANGE_KEY: ''}) == ''
    import settings_schema
    assert settings_schema.spec(core.SKIP_RANGE_KEY).default == ''
    assert settings_schema.spec(core.SKIP_RANGE_MAX_KEY).default == ''


# ---- the selection --------------------------------------------------------------------------------------------

def test_fixed_gap_picks_every_nth_chapter_from_the_first():
    keys = [f'c{n}' for n in range(10)]
    assert sorted(core.skip_range_picks(keys, 3, 3), key=keys.index) == ['c0', 'c3', 'c6', 'c9']
    assert core.skip_range_picks(keys, 1, 1) == set(keys)
    assert core.skip_range_picks(keys, 0, 0) == set(keys)


def test_random_range_is_reproducible_per_book_and_prefix_stable():
    keys = [f'c{n}' for n in range(60)]
    seed = core.skip_range_seed('/out/Lantern')
    assert seed == core.skip_range_seed('/out/Lantern/')
    first = core.skip_range_picks(keys, 3, 7, seed)
    assert first == core.skip_range_picks(keys, 3, 7, seed)
    ordered = sorted(first, key=keys.index)
    assert ordered[0] == 'c0'
    gaps = [keys.index(b) - keys.index(a) for a, b in zip(ordered, ordered[1:])]
    assert all(3 <= gap <= 7 for gap in gaps) and len(set(gaps)) > 1
    # chapters translated later never move the earlier picks
    assert core.skip_range_picks(keys[:25], 3, 7, seed) == {k for k in first if keys.index(k) < 25}
    # another book gets other chapters
    assert any(core.skip_range_picks(keys, 3, 7, core.skip_range_seed(f'/out/Book{n}')) != first for n in range(5))


# ---- progress rows: Skipped, never pending or failed -----------------------------------------------------------

def test_rows_show_the_left_out_chapters_as_skipped(tmp_path):
    folder = _book(tmp_path, 7)
    config = {core.SKIP_RANGE_KEY: 3, core.SKIP_RANGE_MAX_KEY: ''}
    model, rows = _rows(folder, config)
    status = {row.key: row.status for row in rows}
    assert [n for n in range(1, 8) if status[_key(n)] == 'not_built'] == [1, 4, 7]
    skipped = [row for row in rows if row.status == 'skipped']
    assert [row.key for row in skipped] == [_key(n) for n in (2, 3, 5, 6)]
    assert all(row.error == 'Skip Range (Skipped)' and row.icon == ipc.SKIP_ICONS['skip range'] for row in skipped)
    assert 'Skip Range (Skipped)' in skipped[0].display and skipped[0].color == ipc.STATUS_COLORS['skipped']
    stats = ipc.image_stats(model, rows)
    assert (stats['skipped'], stats['not_built'], stats['failed'], stats['total']) == (4, 3, 0, 3)
    assert ipc.pending_keys(model) == [_key(n) for n in (1, 4, 7)]
    assert ipc.skip_range_keys(model, rows) == [row.key for row in skipped]
    assert ipc.action_reason('build', [skipped[0]]) == "The skip range leaves out the selected chapters"
    assert "skip range" in ipc.plan_text(skipped[0])
    # no skip range: today's rows
    model, rows = _rows(folder, {})
    assert {row.status for row in rows} == {'not_built'}


def test_a_failed_or_stopped_chapter_left_out_is_skipped_but_a_built_one_keeps_its_pictures(tmp_path):
    folder = _book(tmp_path, 6)   # a gap of 2: 1, 3, 5 get images; 2, 4, 6 are left out
    path = core.progress_path(str(folder))
    html = (folder / _key(2)).read_text(encoding='utf-8')
    ipc.set_entry(path, _key(2), {'status': 'completed', 'source_hash': core.visible_text_hash(html),
                                  'images': [], 'classes': [{'class': 'glx-x'}]})
    (folder / _key(2)).write_text(html.replace('<body>', '<body class="glx-book">'), encoding='utf-8')
    ipc.set_status(path, _key(4), 'failed', 'boom')
    ipc.set_status(path, _key(6), 'pending', 'stopped')
    ipc.set_status(path, _key(3), 'failed', 'boom')
    config = {core.SKIP_RANGE_KEY: 2}
    model, rows = _rows(folder, config)
    status = {row.key: row.status for row in rows}
    assert status[_key(4)] == 'skipped' and status[_key(6)] == 'skipped'   # left out: no failure, nothing pending
    assert status[_key(3)] == 'failed'                       # a picked chapter keeps its failure
    assert status[_key(2)] in ('completed', 'stale')         # built before the range: kept as it is
    assert ipc.image_stats(model, rows)['failed'] == 1


# ---- the runner follows the same rows ---------------------------------------------------------------------------

def test_runner_builds_only_the_picked_chapters_and_a_resume_picks_the_same(tmp_path):
    folder = _book(tmp_path, 10)
    config = dict(CONFIG, **{core.SKIP_RANGE_KEY: 3, core.SKIP_RANGE_MAX_KEY: 7})
    _model, rows = _rows(folder, config)
    expected = [n for n in range(1, 11) if {r.key: r.status for r in rows}[_key(n)] == 'not_built']
    assert expected[0] == 1 and 1 < len(expected) < 10
    sent, logs = [], []
    result = runner.run_interactive_images(dict(config), str(folder), client_factory=_factory(sent),
                                           log=logs.append)
    assert _planned(sent) == expected
    assert result.failed == 0 and any('skip range 3-7' in line for line in logs)
    # a resume / a second run: nothing is pending, nothing new is planned, the same chapters stay skipped
    sent2 = []
    runner.run_interactive_images(dict(config), str(folder), client_factory=_factory(sent2), log=lambda m: None)
    assert _planned(sent2) == []
    model, rows = _rows(folder, config)
    assert [n for n in range(1, 11) if {r.key: r.status for r in rows}[_key(n)] == 'skipped'] == [
        n for n in range(1, 11) if n not in expected]
    assert ipc.pending_keys(model) == []
    # an explicit list never draws a chapter the range leaves out
    left_out = [n for n in range(1, 11) if n not in expected]
    sent3 = []
    runner.run_interactive_images(dict(config), str(folder), [_key(left_out[0])], client_factory=_factory(sent3),
                                  log=lambda m: None)
    assert _planned(sent3) == []


def test_runner_without_a_skip_range_plans_every_chapter(tmp_path):
    # a fresh config (no key) and an existing config with the blank default: no chapter is left out
    for n, config in enumerate((dict(CONFIG), dict(CONFIG, **{core.SKIP_RANGE_KEY: '', core.SKIP_RANGE_MAX_KEY: ''}))):
        folder = _book(tmp_path, 4, name=f'Book{n}')
        sent = []
        runner.run_interactive_images(config, str(folder), client_factory=_factory(sent), log=lambda m: None)
        assert _planned(sent) == [1, 2, 3, 4]


# ---- desktop: the settings field and the progress panel ---------------------------------------------------------

def _qt():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def delete_widgets():
    """Close and delete every window a test built (Linux CI crashes at exit otherwise)."""
    app = _qt()
    from PySide6.QtCore import QCoreApplication, QEvent
    before = list(app.topLevelWidgets())
    yield app
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _owner(config=None):
    owner = SimpleNamespace(config=dict(config or {}), logs=[])
    owner.save_config = lambda show_message=False: True
    owner.append_log = owner.logs.append
    return owner


def test_settings_dialog_skip_range_field(tmp_path, delete_widgets, monkeypatch):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QMessageBox

    owner = _owner()
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    edit = dialog.skip_range_edit
    assert edit.text() == '' and edit.placeholderText()        # blank: every chapter
    assert '3-7' in edit.toolTip() and 'every 3rd' in edit.toolTip()
    edit.setText('7 - 3')
    edit.editingFinished.emit()
    assert edit.text() == '7'                                  # the delay field's normalising
    edit.setText('3 – 7')
    edit.editingFinished.emit()
    assert edit.text() == '3-7'
    dialog.apply_settings()
    assert owner.config[core.SKIP_RANGE_KEY] == 3 and owner.config[core.SKIP_RANGE_MAX_KEY] == 7
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: errors.append(a[1:]))
    edit.setText('2.5')
    edit.editingFinished.emit()
    assert edit.text() == '2.5'                                # left for the Save check
    dialog._save_all()
    assert errors == [("Invalid Input", "Please enter a valid number for Image skip range")]
    assert owner.config[core.SKIP_RANGE_KEY] == 3              # nothing saved
    edit.setText('')
    dialog.apply_settings()
    assert owner.config[core.SKIP_RANGE_KEY] == '' and owner.config[core.SKIP_RANGE_MAX_KEY] == ''
    # an existing range shows in a new dialog
    second = ixg.InteractiveImagesDialog(_owner({core.SKIP_RANGE_KEY: 4, core.SKIP_RANGE_MAX_KEY: 9}), None,
                                         output_dir=str(tmp_path))
    assert second.skip_range_edit.text() == '4-9'


def test_progress_panel_shows_skip_range_rows_as_skipped(tmp_path, delete_widgets):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QWidget

    folder = _book(tmp_path, 6)
    owner = _owner({core.SKIP_RANGE_KEY: 3})
    window = QWidget()
    window._pm_set_tab_count = lambda name, text=None: None
    panel = ixg.ImagesFilePanel(owner, window, str(folder))
    panel.refresh(force=True)
    assert [row.status for row in panel._rows] == ['not_built', 'skipped', 'skipped', 'not_built', 'skipped',
                                                   'skipped']
    assert 'Skip Range (Skipped)' in panel.list.item(1).text()
    assert panel.stats['skipped'] == 4 and panel.stats['not_built'] == 2 and panel.stats['failed'] == 0
    label, _text = panel.stats_labels['skipped']
    assert label.text().endswith(': 4')
    # the setting changes while the panel is open: the rows follow
    owner.config[core.SKIP_RANGE_KEY] = ''
    panel.refresh()
    assert {row.status for row in panel._rows} == {'not_built'}
    panel.deleteLater()
    window.deleteLater()
