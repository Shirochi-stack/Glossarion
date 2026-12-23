"""Interactive Images, Pick characters sorted by how often the book mentions each entry (owner 2026-12-21: "sort by
which character (or gender enabled) entry appears the most").

Every spelling of an entry (translated name, raw name, aliases: the glossary spelling index) is counted in the book's
source text (``chapters_full.json``, else the source EPUB, else the translated chapters) in one pass, on a thread,
cached per book and glossary spellings. The list opens in glossary order with "counting…", then shows each count
("Mira (Female) · 3") and Most frequent re-sorts it; Glossary order switches back; ticks, filters and the search keep
working.
"""
import json
import os
import sys
import threading
import zipfile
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

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
from test_interactive_images_characters import CONFIG, book  # noqa: E402,F401

ENTRIES = [
    {'type': 'character', 'raw_name': '미라', 'translated_name': 'Mira', 'gender': 'Female'},
    {'type': 'character', 'raw_name': '토마스', 'translated_name': 'Tomas', 'aliases': ['Tom'], 'gender': 'Male'},
    {'type': 'character', 'raw_name': '하나', 'translated_name': 'Hana', 'gender': 'Female'},
    {'type': 'location', 'raw_name': '그레이', 'translated_name': 'Greyhaven'},
]


@pytest.fixture(autouse=True)
def fresh_cache():
    ipc._FREQUENCY_CACHE.clear()
    yield
    ipc._FREQUENCY_CACHE.clear()


# ---- core: counting --------------------------------------------------------------------------------------------

def test_every_spelling_of_an_entry_counts_in_any_case():
    spellings = core.pick_spellings(ENTRIES)
    assert spellings['Tomas'] == {'tomas', '토마스', 'tom'}            # the index: translated, raw, aliases
    text = '<p>TOMAS met Mira.</p><p>"Tom!" Mira called. tomas waved.</p><p>Greyhaven slept.</p>'
    assert core.mention_counts([text], spellings) == {'Mira': 2, 'Tomas': 3, 'Hana': 0, 'Greyhaven': 1}


def test_cjk_source_text_counts_the_raw_names_anywhere():
    spellings = core.pick_spellings(ENTRIES)
    chapters = ['<p>미라는 토마스를 보았다.</p>', '<p>토마스가 웃었다. 미라와 토마스는 그레이로 갔다.</p>']
    assert core.mention_counts(chapters, spellings) == {'Mira': 2, 'Tomas': 3, 'Hana': 0, 'Greyhaven': 1}


def test_latin_spellings_are_whole_words_and_the_longest_spelling_wins():
    entries = [
        {'type': 'character', 'translated_name': 'Kim Cheolsu', 'raw_name': '김철수'},
        {'type': 'character', 'translated_name': 'Kim', 'raw_name': '김'},       # one character: not counted
        {'type': 'character', 'translated_name': 'Mira'},
    ]
    spellings = core.pick_spellings(entries)
    text = ('Kim Cheolsu nodded. Kim smiled. Mirage, Miranda and Mira. kim  cheolsu again. Kimchi.<br/>'
            '<!-- Mira --><script>Mira</script>김철수와 김')
    counts = core.mention_counts([text], spellings)
    # "Kim Cheolsu" twice (spaces normalised) plus its raw name; "Kim" alone once; "Mira" not in "Mirage" or "Miranda",
    # nor in a comment or a script; the one-letter raw name 김 is never counted
    assert counts == {'Kim Cheolsu': 3, 'Kim': 1, 'Mira': 1}


def test_a_spelling_two_entries_share_counts_for_both():
    entries = [{'type': 'character', 'translated_name': 'Lee', 'aliases': ['Teacher']},
               {'type': 'character', 'translated_name': 'Park', 'aliases': ['Teacher']}]
    counts = core.mention_counts(['Teacher Lee and the teacher.'], core.pick_spellings(entries))
    assert counts == {'Lee': 3, 'Park': 2}


def test_most_frequent_order_keeps_glossary_order_for_ties():
    names = ['Mira', 'Tomas', 'Hana', 'Greyhaven']
    assert core.frequency_order(names, {'Mira': 1, 'Tomas': 5, 'Hana': 1, 'Greyhaven': 0}) == [
        'Tomas', 'Mira', 'Hana', 'Greyhaven']
    assert core.frequency_order(names, None) == names
    assert core.pick_row_label('Dr. Geum', 'Female', 412) == 'Dr. Geum (Female) · 412'
    assert core.pick_row_label('Greyhaven', '', 12345) == 'Greyhaven · 12,345'
    assert core.pick_row_label('Mira', 'Female') == 'Mira (Female)'
    assert core.PICK_SORT_TEXTS == ("Most frequent", "Glossary order")


def test_a_thousand_entries_and_a_long_book_count_in_one_pass():
    import time

    entries = [{'type': 'character', 'translated_name': f'Person{i:04d} Name', 'raw_name': f'인물{i:04d}',
                'aliases': [f'P{i:04d}']} for i in range(1200)]
    chapter = ' '.join(f'Person{i % 1200:04d} Name met 인물{(i * 7) % 1200:04d}.' for i in range(4000))
    spellings = core.pick_spellings(entries)
    started = time.perf_counter()
    counts = core.mention_counts([chapter] * 50, spellings)   # ~4 MB of text
    elapsed = time.perf_counter() - started
    assert sum(counts.values()) == 50 * 8000
    assert elapsed < 30, elapsed


# ---- the book's text and the cache -----------------------------------------------------------------------------

def _chapters_full(book, bodies):
    (book / 'chapters_full.json').write_text(json.dumps([{'body': b} for b in bodies]), encoding='utf-8')


def test_the_source_text_is_counted_before_the_translation(book):
    spellings = core.pick_spellings(ENTRIES)
    # no source text: the translated chapter (Mira once, Tomas once)
    counts, kind = ipc.pick_frequencies(str(book), spellings)
    assert kind == 'translated' and counts['Mira'] == 1 and counts['Tomas'] == 1
    _chapters_full(book, ['<p>토마스, 토마스, 토마스. 하나.</p>', '<p>하나와 토마스</p>'])
    counts, kind = ipc.pick_frequencies(str(book), spellings)
    assert kind == 'source' and counts == {'Mira': 0, 'Tomas': 4, 'Hana': 2, 'Greyhaven': 0}


def test_a_source_epub_is_read_when_there_is_no_extraction_cache(tmp_path, monkeypatch):
    out = tmp_path / 'out'
    out.mkdir()
    epub = tmp_path / 'book.epub'
    with zipfile.ZipFile(epub, 'w') as z:
        z.writestr('mimetype', 'application/epub+zip')
        z.writestr('OEBPS/content.opf', '<package>미라 미라 미라</package>')    # not a chapter
        z.writestr('OEBPS/ch1.xhtml', '<html><body><p>미라와 하나</p></body></html>')
        z.writestr('OEBPS/ch2.xhtml', '<html><body><p>하나</p></body></html>')
    monkeypatch.setattr(ipc, 'book_source_epub', lambda output_dir: str(epub))
    counts, kind = ipc.pick_frequencies(str(out), core.pick_spellings(ENTRIES))
    assert kind == 'source' and counts['Mira'] == 1 and counts['Hana'] == 2


def test_the_counts_are_cached_per_book_text_and_glossary_spellings(book, monkeypatch):
    calls = []
    real = core.mention_counts
    monkeypatch.setattr(core, 'mention_counts', lambda texts, spellings: calls.append(1) or real(texts, spellings))
    _chapters_full(book, ['<p>미라 하나 하나</p>'])
    spellings = core.pick_spellings(ENTRIES)
    assert ipc.remembered_pick_frequencies(str(book), spellings) is None
    first = ipc.pick_frequencies(str(book), spellings)
    assert ipc.pick_frequencies(str(book), spellings) == first and len(calls) == 1      # cached
    assert ipc.remembered_pick_frequencies(str(book), spellings) == first[0]
    # the glossary changed its spellings: counted again
    entries = [dict(e) for e in ENTRIES]
    entries[0]['aliases'] = ['Mirabelle']
    other = core.pick_spellings(entries)
    assert ipc.remembered_pick_frequencies(str(book), other) is None
    ipc.pick_frequencies(str(book), other)
    assert len(calls) == 2
    # the book's text changed: counted again
    _chapters_full(book, ['<p>미라 미라 미라 하나</p>' * 2])
    counts, _kind = ipc.pick_frequencies(str(book), other)
    assert len(calls) == 3 and counts['Mira'] == 6


def test_a_stopped_count_returns_none_and_caches_nothing(book):
    _chapters_full(book, ['<p>미라</p>'] * 5)
    stop = threading.Event()
    stop.set()
    spellings = core.pick_spellings(ENTRIES)
    assert ipc.pick_frequencies(str(book), spellings, stop) is None
    assert ipc.remembered_pick_frequencies(str(book), spellings) is None


# ---- PySide6 --------------------------------------------------------------------------------------------------------

@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6")
    from test_interactive_images_characters_gui import _app

    from PySide6.QtCore import QCoreApplication, QEvent

    import qt_widget_helpers

    monkeypatch.setattr(qt_widget_helpers, 'saved_beep', lambda: None)
    app = _app()
    before = list(app.topLevelWidgets())
    yield app
    for widget in app.topLevelWidgets():   # Linux CI crashes at exit with widgets left alive
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _wait_for(condition, seconds=10):
    from PySide6.QtTest import QTest

    waited = 0
    while not condition() and waited < seconds * 1000:
        QTest.qWait(20)
        waited += 20
    return condition()


def _shown(dlg):
    """The visible boxes' values in the list's order."""
    layout = dlg.checkboxes['Mira'].parentWidget().layout()
    by_box = {id(cb): value for value, cb in dlg.checkboxes.items()}
    order = [by_box.get(id(layout.itemAt(i).widget())) for i in range(layout.count())]
    return [v for v in order if v is not None and not dlg.checkboxes[v].isHidden()]


def test_pick_characters_counts_off_the_gui_thread_then_sorts_by_frequency(book, qt, monkeypatch):
    from test_interactive_images_characters_gui import _editor

    _chapters_full(book, ['<p>하나, 하나, 하나. 토마스.</p>', '<p>하나와 토마스. 미라.</p><p>그레이</p>'] )
    gate, threads = threading.Event(), []
    real = ipc.pick_frequencies

    def slow(*args):
        threads.append(threading.current_thread())
        gate.wait(10)
        return real(*args)

    monkeypatch.setattr(ipc, 'pick_frequencies', slow)
    owner, editor = _editor(book)
    dlg = editor.pick_dialog()
    try:
        combo, note = dlg.sort_combo, dlg.sort_note
        assert [combo.itemText(i) for i in range(combo.count())] == ['Most frequent', 'Glossary order']
        assert combo.currentIndex() == 0 and "Halgakos.ico" in combo.styleSheet()
        # while counting: glossary order and the grey note
        assert not note.isHidden() and note.text() == 'counting…'
        assert _shown(dlg) == ['Mira', 'Tomas', 'Hana']
        assert [cb.text() for cb in dlg.checkboxes.values()] == ['Mira (Female)', 'Tomas (Male)', 'Hana (Female)']
        dlg.checkboxes['Hana'].setChecked(False)
        dlg.checkboxes['Tomas'].setChecked(True)
        ticked = {n for n, cb in dlg.checkboxes.items() if cb.isChecked()}
        gate.set()
        assert _wait_for(lambda: dlg.pick_counts is not None)
        assert threads and threads[0] is not threading.main_thread()
        assert note.isHidden()
        assert _shown(dlg) == ['Hana', 'Tomas', 'Mira']                       # 4, 2, 1
        assert dlg.checkboxes['Hana'].text() == 'Hana (Female) · 4'
        assert dlg.checkboxes['Tomas'].text() == 'Tomas (Male) · 2'
        assert {n for n, cb in dlg.checkboxes.items() if cb.isChecked()} == ticked   # the re-sort kept the ticks
        # Glossary order switches back, Most frequent again
        combo.setCurrentIndex(1)
        assert _shown(dlg) == ['Mira', 'Tomas', 'Hana']
        combo.setCurrentIndex(0)
        assert _shown(dlg) == ['Hana', 'Tomas', 'Mira']
        # the filters and the search keep working in the sorted list (the search reads the name, not the count)
        dlg.group_combo.setCurrentIndex(1)                                    # Female
        assert _shown(dlg) == ['Hana', 'Mira']
        dlg.search.setText('4')
        assert _shown(dlg) == []
        dlg.search.setText('mi')
        assert _shown(dlg) == ['Mira']
        dlg.search.setText('')
        dlg.group_combo.setCurrentIndex(0)
        dlg.select_none_btn.click()
        dlg.checkboxes['Hana'].setChecked(True)
        dlg.save_btn.click()
        assert dlg.selected == ['Hana']                                       # glossary order, whatever the sort
    finally:
        dlg.deleteLater()


def test_a_second_opening_shows_the_remembered_counts_at_once(book, qt):
    from test_interactive_images_characters_gui import _editor

    _chapters_full(book, ['<p>토마스 토마스 하나</p>'])
    owner, editor = _editor(book)
    first = editor.pick_dialog()
    try:
        assert _wait_for(lambda: first.pick_counts is not None)
    finally:
        first.deleteLater()
    second = editor.pick_dialog()
    try:
        assert second.pick_counts == {'Mira': 0, 'Tomas': 2, 'Hana': 1}       # no "counting…" flash
        assert second.sort_note.isHidden()
        assert _shown(second) == ['Tomas', 'Hana', 'Mira']
        second.pick_count_thread.join(5)
    finally:
        second.deleteLater()


def test_closing_the_dialog_stops_the_count(book, qt, monkeypatch):
    from test_interactive_images_characters_gui import _editor

    seen = []
    monkeypatch.setattr(ipc, 'pick_frequencies', lambda out, spellings, stop: seen.append(stop.wait(10)) or None)
    owner, editor = _editor(book)
    dlg = editor.pick_dialog()
    dlg.reject()
    dlg.pick_count_thread.join(5)
    assert seen == [True]
    dlg.deleteLater()


def test_the_checklist_sort_dropdown_is_generic(qt):
    from other_settings import build_checklist_dialog
    from PySide6.QtWidgets import QCheckBox

    host = SimpleNamespace(_create_styled_checkbox=lambda text: QCheckBox(text))
    items = [('A', 'Ann'), ('B', 'Bo'), ('C', 'Cy')]
    dlg = build_checklist_dialog(host, None, "Pick", "Tick:", items, ['B'], sorts=("By size", "Given order"))
    try:
        layout = dlg.checkboxes['A'].parentWidget().layout()
        order = lambda: [layout.itemAt(i).widget().text() for i in range(len(items))]  # noqa: E731
        assert dlg.sort_note.isHidden() and order() == ['Ann', 'Bo', 'Cy']
        dlg.set_badges({'A': '1', 'C': '9'})
        dlg.set_order(0, ['C', 'A'])                     # a value the order leaves out keeps its place after them
        assert order() == ['Cy · 9', 'Ann · 1', 'Bo']
        dlg.sort_combo.setCurrentIndex(1)
        assert order() == ['Ann · 1', 'Bo', 'Cy · 9']
        dlg.set_badges({})
        assert order() == ['Ann', 'Bo', 'Cy']
        dlg.save_btn.click()
        assert dlg.selected == ['B']
    finally:
        dlg.deleteLater()
    plain = build_checklist_dialog(host, None, "Types", "Tick:", items, [])
    try:
        assert plain.sort_combo is None and plain.sort_note is None
    finally:
        plain.deleteLater()
