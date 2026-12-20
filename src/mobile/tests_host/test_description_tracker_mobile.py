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
ANCHOR = "glossary_refinement_reopen_on_source_change"


def test_schema_rows_defaults_and_labels():
    schema = _RT._schema()
    assert schema.spec(TOGGLE).label == "Description tracker" and schema.effective_default(TOGGLE) is False
    assert schema.effective_default(MODE) == "characters"
    assert schema.effective_default(CUSTOM) == []
    for key in (TOGGLE, MODE, CUSTOM):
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
        assert keys[at + 1:at + 4] == [TOGGLE, MODE, CUSTOM]
        assert isinstance(tab.page.tiles[CUSTOM], EntryTypePickerTile)
        for key in (MODE, CUSTOM):
            assert tab.page.tiles[key].lock_reason == "Turn on Description tracker first"
        store.set(TOGGLE, True)
        await _RT._settle()
        for key in (MODE, CUSTOM):
            tab.page.tiles[key].refresh(push=False)
            assert not tab.page.tiles[key].lock_reason
        tab.dispose()
        store._saver.close()

    asyncio.run(scenario())
