"""Interactive Images skip range on mobile: the Settings tile (blank / "3" / "3-7", the API call delay field's rules
from settings_rules, whole numbers), the Tools › Interactive Images Profile card's copy of that tile, and the Book
page's Images tab showing the chapters the range leaves out as "Skip Range (Skipped)" (shared progress core).

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \
        tests_host/test_interactive_images_skip_range_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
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

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _ms():
    return _load("_glossarion_ms_helpers_skip_range", "test_mobile_settings.py")


def _ix():
    return _load("_glossarion_interactive_images_mobile_skip", "test_interactive_images_mobile.py")


KEY = core.SKIP_RANGE_KEY
MAX = core.SKIP_RANGE_MAX_KEY


def _tile(tmp_path, data):
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess
    from glossarion_mobile.ui.settings.tiles import CountRangeTile, make_tile

    ms = _ms()
    schema = SchemaAccess()
    assert schema.available, schema.error
    store = ms._memory_store(tmp_path, data, schema)
    _conn, session = ms._fake_session("android")
    ctx = ms._ctx(store, schema, session.page)
    tile = make_tile(schema.spec(KEY), ctx)
    assert isinstance(tile, CountRangeTile)
    return tile, store


def test_blank_is_the_default_for_a_fresh_and_an_existing_config(tmp_path):
    async def scenario():
        for n, data in enumerate(({}, {"model": "x"}, {KEY: "", MAX: ""})):
            folder = tmp_path / str(n)
            folder.mkdir()
            tile, store = _tile(folder, data)
            assert tile.field.value == "" and tile.summary() == "Every chapter"
            assert core.skip_range(dict(data)) == (1, 1)
            assert KEY not in store.keys() or store.get((KEY,)) == ""      # display only, nothing written
    asyncio.run(scenario())


@pytest.mark.parametrize("typed,stored,shown", [
    ("3", (3, ""), "3"),
    ("3-7", (3, 7), "3-7"),
    ("3 – 7", (3, 7), "3-7"),
    ("7-3", (7, ""), "7"),
    ("3-", (3, ""), "3"),
    ("", ("", ""), ""),
])
def test_the_tile_stores_the_min_and_the_max_like_the_delay_field(tmp_path, typed, stored, shown):
    async def scenario():
        tile, store = _tile(tmp_path, {KEY: 4, MAX: 9})
        assert tile.field.value == "4-9"
        assert tile.apply(typed)
        assert (store.get((KEY,)), store.get((MAX,))) == stored
        assert tile.field.value == shown
    asyncio.run(scenario())


def test_the_tile_rejects_fractions_and_words(tmp_path):
    async def scenario():
        tile, store = _tile(tmp_path, {KEY: 3})
        for text in ("2.5", "often", "-3"):
            assert not tile.apply(text) and tile.error == core.SKIP_RANGE_INVALID
        assert store.get((KEY,)) == 3 and not store.has((MAX,))
    asyncio.run(scenario())


def test_the_max_key_is_folded_into_the_tile_and_listed_with_interactive_images():
    from glossarion_mobile.ui.settings.model import CURATED_SECTIONS, FOLDED_KEYS
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess

    assert FOLDED_KEYS[MAX] == KEY
    groups = dict(dict((s[0], s[3]) for s in CURATED_SECTIONS)["epub_output"])
    assert {KEY, MAX} <= set(groups["Interactive images"])
    schema = SchemaAccess()
    section = next(s for s in schema.sections() if KEY in s.keys)
    assert MAX not in [s.key for s in schema.specs_for(section)]


def test_tools_screen_profile_card_has_the_skip_range_tile(tmp_path):
    chars = _load("_glossarion_ix_characters_skip", "test_interactive_images_characters_mobile.py")

    async def scenario():
        screen, ctx, store, _jobs = chars._settings_screen(tmp_path)
        try:
            tile = screen.range_tiles[KEY]
            assert tile.field.value == "" and tile.summary() == "Every chapter"
            assert chars._find(screen.tabs, "ix-profile-card") is not None
            assert tile.apply("3-7")
            assert (store.get((KEY,)), store.get((MAX,))) == (3, 7)
            assert tile.summary() == "A random gap of 3-7 chapters"
            store.set((KEY,), 5)
            store.set((MAX,), "")
            screen.sync_from_config()   # changed in Settings: the tile shows it
            assert tile.field.value == "5"
        finally:
            screen.dispose()
    asyncio.run(scenario())


def _book(tmp_path, count=7):
    folder = tmp_path / "Output" / "Lantern"
    folder.mkdir(parents=True)
    entries = {}
    for n in range(1, count + 1):
        name = f"response_{n:03d}_Chapter {n}.html"
        (folder / name).write_text(f"<html><body><h1>Chapter {n}</h1><p>Text {n}.</p></body></html>",
                                   encoding="utf-8")
        entries[str(n)] = {"output_file": name, "status": "completed", "actual_num": n}
    (folder / "translation_progress.json").write_text(json.dumps({"chapters": entries}), encoding="utf-8")
    return folder


def test_images_tab_shows_the_left_out_chapters_as_skipped(tmp_path):
    folder = _book(tmp_path)
    ix = _ix()

    class Service(ix.FakeService):
        config = {KEY: 3, MAX: ""}

        def config_snapshot(self):
            return dict(self.config)

    async def scenario():
        from glossarion_mobile.ui.library.images_tab import ImagesTab

        u7 = ix._u7()
        _conn, session = u7._tb()._fake_session("android")
        service = Service(folder)
        ctx = u7._tools_ctx(session.page, service=service)
        page = ix.FakeBookPage(ctx, service, folder)
        tab = ImagesTab(page)
        page.images_tab = tab
        u7._tools()._mount(session.page, tab.build())
        await page.reload_images()
        statuses = [r.status for r in tab.visible_rows()]
        assert statuses == ["not_built", "skipped", "skipped", "not_built", "skipped", "skipped", "not_built"]
        skipped = [r for r in tab.view.rows if r.status == "skipped"]
        assert all("Skip Range (Skipped)" in r.error for r in skipped)
        chips = {c.key: c for c in tab.stats_row.controls}
        assert "ix-chip-skipped" in chips
        assert tab.view.tab_count == "0/3"
        tab.set_filter("skipped")
        assert [r.key for r in tab.visible_rows()] == [r.key for r in skipped]
        tab.set_filter(None)
        # a row sheet: Build explains why it is unavailable
        sheet = tab.open_row_sheet(skipped[0])
        labels = {item.key: item.disabled_reason for item in sheet.items}
        assert labels["ix-act-build"] == "The skip range leaves out the selected chapters"
        # the setting is cleared: the next load lists every chapter again
        Service.config = {}
        await page.reload_images()
        assert {r.status for r in tab.visible_rows()} == {"not_built"}

    asyncio.run(scenario())
