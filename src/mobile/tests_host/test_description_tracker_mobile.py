"""Description tracker on Glossarion Mobile: Glossary › Refinement shows the toggle (off), its entry-types dropdown
(Characters by default) and the Custom types picker right under "Reopen completed types", the dropdown and the picker
locked while the toggle is off (desktop: the row greyed with its checkbox)."""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location("_glossarion_relations_helpers_desc",
                                               Path(__file__).with_name("test_relations_tracker.py"))
_RT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RT)

pytestmark = _RT.pytestmark
iso = _RT.iso

TOGGLE = "glossary_description_tracker"
MODE = "glossary_description_tracker_mode"
CUSTOM = "glossary_description_tracker_custom_types"
MAX = "glossary_description_tracker_max"
ANCHOR = "glossary_refinement_reopen_on_source_change"


def test_schema_rows_defaults_and_labels():
    schema = _RT._schema()
    assert schema.spec(TOGGLE).label == "Description tracker" and schema.effective_default(TOGGLE) is False
    assert schema.effective_default(MODE) == "characters"
    assert schema.effective_default(CUSTOM) == []
    assert schema.spec(MAX).label == "Max previous descriptions" and schema.effective_default(MAX) == 3
    assert schema.spec(MAX).type == "int" and schema.spec(MAX).tooltip.endswith("-1 = all. Default 3.")
    for key in (TOGGLE, MODE, CUSTOM, MAX):
        assert schema.spec(key).section == "glossary.refinement", key


def test_refinement_tab_places_the_rows_and_locks_them_with_the_toggle(iso, tmp_path):
    from glossarion_mobile.ui.glossary.settings_tabs import GlossarySettingsTab
    from glossarion_mobile.ui.settings.tiles import ENTRY_TYPE_PICKER_KEYS, EntryTypePickerTile

    assert CUSTOM in ENTRY_TYPE_PICKER_KEYS
    schema = _RT._schema()
    store = _RT._store(tmp_path, schema)

    async def scenario():
        conn, session = _RT._TB._fake_session("android")
        ctx = _RT._ctx(session.page, store, schema)
        tab = GlossarySettingsTab(ctx, "refinement")
        _RT._mount(session.page, tab.build())
        tab.did_show()
        keys = tab.keys()
        at = keys.index(ANCHOR)
        assert keys[at + 1:at + 5] == [TOGGLE, MODE, CUSTOM, MAX]
        assert isinstance(tab.page.tiles[CUSTOM], EntryTypePickerTile)
        # Max previous descriptions: a number tile that goes down to -1 (all)
        assert tab.page.tiles[MAX].bounds()[0] == -1
        for key in (MODE, CUSTOM, MAX):
            assert tab.page.tiles[key].lock_reason == "Turn on Description tracker first"
        store.set(TOGGLE, True)
        await _RT._settle()
        for key in (MODE, CUSTOM, MAX):
            tab.page.tiles[key].refresh(push=False)
            assert not tab.page.tiles[key].lock_reason
        tab.dispose()
        store._saver.close()

    asyncio.run(scenario())


def test_editor_remove_duplicates_keeps_the_dropped_description(tmp_path, monkeypatch):
    """Glossary editor › Remove Duplicates runs without the job's os.environ: it reads the toggle from the live
    config (also when it was turned on after the glossary was opened) and writes <book>_description_tracker.json."""
    import description_tracking as dt
    from glossarion_mobile.services.glossary import GlossaryService

    for name in (dt.ENV_ENABLE, dt.ENV_MODE, dt.ENV_CUSTOM_TYPES):
        monkeypatch.delenv(name, raising=False)
    rows = ("type,raw_name,translated_name,gender,description\n"
            "character,미라,Mira,female,a child\ncharacter,미라,Mira,female,a young mage\n")
    off_path, on_path = tmp_path / "Off_glossary.csv", tmp_path / "Book_glossary.csv"
    off_path.write_text(rows, encoding="utf-8")
    on_path.write_text(rows, encoding="utf-8")
    store: dict = {}
    service = GlossaryService(config=store)
    # toggle off: duplicates go, nothing is kept
    off = service.open_document(str(off_path))
    assert service.remove_duplicates(off).changed
    assert not Path(dt.tracker_path_for_glossary(str(off_path))).exists()
    # toggle on after the editor opened the glossary
    doc = service.open_document(str(on_path))
    store[TOGGLE] = True
    report = service.remove_duplicates(doc)
    assert report is not None and report.changed
    tracker_path = Path(dt.tracker_path_for_glossary(str(on_path)))
    assert tracker_path.name == "Book_description_tracker.json" and tracker_path.exists()
    kept = dt.previous_descriptions(dt.load_tracker(str(tracker_path)), "미라")
    assert len(kept) == 1 and kept[0] in ("a child", "a young mage")
