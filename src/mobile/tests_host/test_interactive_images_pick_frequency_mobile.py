"""Tools > Interactive Images > Pick characters on mobile, sorted by how often the book mentions each entry (desktop
``count_pick_mentions``): the sheet opens in glossary order with "counting…", the count runs off the UI thread
(``ipc.pick_frequencies``, cached per book), then each name shows its count ("Hana (Female) · 4") and Most frequent
re-sorts the list; Glossary order switches back; ticks, the search and the dropdowns keep working.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_pick_frequency_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MOBILE_DIR = HERE.parent
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")
pytest.importorskip("interactive_images_core")

import interactive_images_progress_core as ipc  # noqa: E402

GENDERS = ("type,raw_name,translated_name,gender,description\n"
           "character,미라,Mira,Female,A lantern keeper\n"
           "character,토마스,Tomas,Male,\n"
           "character,하나,Hana,Female,\n")


def _chars():
    """The Characters tab tests' helpers (book, screen)."""
    name = "_glossarion_interactive_images_characters"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_characters_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture(autouse=True)
def fresh_cache():
    ipc._FREQUENCY_CACHE.clear()
    yield
    ipc._FREQUENCY_CACHE.clear()


def _book(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    (folder / "glossary.csv").write_text(GENDERS, encoding="utf-8")
    (folder / "chapters_full.json").write_text(json.dumps([
        {"body": "<p>하나, 하나, 하나. 토마스.</p>"}, {"body": "<p>하나와 토마스. 미라.</p>"}]), encoding="utf-8")
    return folder


def _order(editor):
    """The boxes' option names in the list's order, the hidden ones left out."""
    by_box = {id(box): name for name, box in editor.boxes.items()}
    return [by_box[id(c)] for c in editor.list_view.controls
            if id(c) in by_box and editor.boxes[by_box[id(c)]].visible is not False]


def test_pick_characters_counts_off_the_ui_thread_then_sorts_by_frequency(tmp_path, monkeypatch):
    folder = _book(tmp_path)
    gate, threads = threading.Event(), []
    real = ipc.pick_frequencies

    def slow(*args):
        threads.append(threading.current_thread())
        gate.wait(10)
        return real(*args)

    monkeypatch.setattr(ipc, "pick_frequencies", slow)

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        ctx.show_dialog = lambda dialog: None
        try:
            await screen.load_references()
            editor = screen.open_pick()
            dropdown, note = editor.sort_dropdown, editor.sort_note
            assert dropdown.key == "ix-pick-sort" and dropdown.value == "0"
            assert [o.text for o in dropdown.options] == ["Most frequent", "Glossary order"]
            # while counting: glossary order and the grey note
            assert note.visible and note.value == "counting…"
            assert _order(editor) == ["Mira", "Tomas", "Hana"]
            assert [b.label for b in editor.boxes.values()] == ["Mira (Female)", "Tomas (Male)", "Hana (Female)"]
            editor.boxes["Hana"].value = False
            editor.boxes["Tomas"].value = True
            ticked = editor.collect()
            gate.set()
            await screen.pick_count_task
            assert threads and threads[0] is not threading.main_thread()
            assert not note.visible
            assert _order(editor) == ["Hana", "Tomas", "Mira"]
            assert editor.boxes["Hana"].label == "Hana (Female) · 4"
            assert editor.boxes["Mira"].label == "Mira (Female) · 1"
            assert editor.collect() == ticked                       # the re-sort kept the ticks
            # Glossary order switches back, Most frequent again
            dropdown.value = "1"
            editor.apply_order()
            assert _order(editor) == ["Mira", "Tomas", "Hana"]
            dropdown.value = "0"
            editor.apply_order()
            assert _order(editor) == ["Hana", "Tomas", "Mira"]
            # the gender dropdown and the search keep working (the search reads the name, not the count)
            editor.group_dropdown.value = "Female"
            editor.apply_filter()
            assert _order(editor) == ["Hana", "Mira"]
            editor.search_field.value = "4"
            editor.apply_filter()
            assert _order(editor) == [] and editor.no_match.visible
            editor.search_field.value = "mi"
            editor.apply_filter()
            assert _order(editor) == ["Mira"]
            # Save: glossary order, whatever the sort
            editor.search_field.value = ""
            editor.group_dropdown.value = editor.GROUP_ALL
            editor.apply_filter()
            editor.set_all(True)
            assert editor.collect() == ["Mira", "Tomas", "Hana"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_second_opening_shows_the_remembered_counts_at_once(tmp_path):
    folder = _book(tmp_path)

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        ctx.show_dialog = lambda dialog: None
        try:
            await screen.load_references()
            screen.open_pick()
            await screen.pick_count_task
            editor = screen.open_pick()
            # no "counting…": the counts of the first opening, before the check finishes
            assert not editor.sort_note.visible
            assert editor.pick_counts == {"Mira": 1, "Tomas": 2, "Hana": 4}
            assert _order(editor) == ["Hana", "Tomas", "Mira"]
            await screen.pick_count_task
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_sheet_closed_while_counting_ignores_the_result(tmp_path, monkeypatch):
    folder = _book(tmp_path)
    gate = threading.Event()
    real = ipc.pick_frequencies
    monkeypatch.setattr(ipc, "pick_frequencies", lambda *a: gate.wait(10) and real(*a))

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        ctx.show_dialog = lambda dialog: None
        try:
            await screen.load_references()
            editor = screen.open_pick()
            editor.close()
            gate.set()
            await screen.pick_count_task
            assert [b.label for b in editor.boxes.values()] == ["Mira (Female)", "Tomas (Male)", "Hana (Female)"]
            assert _order(editor) == ["Mira", "Tomas", "Hana"]
        finally:
            screen.dispose()

    asyncio.run(scenario())
