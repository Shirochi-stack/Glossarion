"""Tools > Interactive Images on mobile, the desktop's priority / self-saving profile / outfit sheets PR:

* each character card has a Priority slider (0-5) saved in the book's references.json at once;
* the profile box has no Save button: it saves itself (as yours) a moment after the typing stops, when the card
  folds, when the field loses the focus, when the screen closes, before another book and before a job; Remove
  character… sits in the card's ⋯ menu;
* an open card shows every reference sheet, each tooltip naming its sheet; the two sheet settings are filter tiles;
  the Other sheets prompt is a prompt card; the new placeholder texts are listed;
* opening the profiles runs the one-time prompt migration and keeps its mark, so a line the user removed stays
  removed.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_priority_outfits_mobile.py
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


def _chars():
    """The Characters tab tests' helpers (book, screen, _find)."""
    name = "_glossarion_interactive_images_characters"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_characters_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _ix():
    from glossarion_mobile.ui.tools import interactive_images as ix

    return ix


def _stored(folder):
    return core.load_references(str(folder))


async def _answer(value):
    return value


@pytest.fixture
def quick(monkeypatch):
    """A short typing pause, so the tests do not wait 0.8 s."""
    monkeypatch.setattr(_ix(), "PROFILE_AUTOSAVE_S", 0.1)


# ---- (1) priority ---------------------------------------------------------------------------------------------

def test_the_priority_slider_is_saved_at_once_and_shown_on_the_card(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    ix = _ix()

    async def scenario():
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            mira = screen.cards["Mira"]
            assert mira.priority.value == 0 and mira.priority_value.value == "0"
            assert (mira.priority.min, mira.priority.max, mira.priority.divisions) == (0, 5, 5)
            assert mira.priority.tooltip == ix.PRIORITY_TOOLTIP
            assert _chars()._find(mira.control, "ix-ref-priority-Mira") is mira.priority   # on the folded row
            # dragging moves the number; the end of the drag saves
            mira.priority.on_change(type("E", (), {"control": type("C", (), {"value": 3.0})()})())
            assert mira.priority_value.value == "3"
            await screen.set_priority("Mira", 3.0)
            assert core.character_priority(_stored(folder), "Mira") == 3
            assert mira.priority.value == 3 and mira.priority_value.value == "3"
            await screen.set_priority("Tomas", 5)
            assert screen.cards["Tomas"].priority_value.value == "5"
            # 0 removes the entry
            await screen.set_priority("Mira", 0)
            assert "Mira" not in (_stored(folder).get("priority") or {})
            # during a job the slider is off and a late drag changes nothing
            job_id = await screen.card_generate("Tomas", "art")
            assert mira.priority.disabled
            await screen.set_priority("Mira", 4)
            assert core.character_priority(_stored(folder), "Mira") == 0 and mira.priority.value == 0
            jobs.finish(job_id, result={"references": {}})
            await asyncio.sleep(0.2)
            assert not mira.priority.disabled
        finally:
            screen.dispose()

    asyncio.run(scenario())


# ---- (2) the profile saves itself -----------------------------------------------------------------------------

def test_the_profile_saves_after_the_typing_pauses_and_each_edit_restarts_the_pause(tmp_path, quick):
    folder = _chars()._book_with_references(tmp_path)
    find = _chars()._find

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            screen.set_card_open("Mira", True)
            mira = screen.cards["Mira"]
            assert find(mira.control, "ix-ref-save-Mira") is None   # no Save button
            assert mira.profile.tooltip == _ix().PROFILE_BOX_TOOLTIP
            # typing (the field holds what was typed, a trailing newline included)
            for text in ("Tall", "Tall, red", "Tall, red scarf.\n"):
                mira.profile.value = text
                screen.profile_changed("Mira", text)
                assert mira.state.value == "profile: unsaved changes"
                await asyncio.sleep(0.04)   # shorter than the pause: nothing saved yet
                assert core.profile_text(_stored(folder), "Mira") == "Tall, brass lamp, grey cloak."
            await asyncio.sleep(0.3)
            saved = core.get_profile(_stored(folder), "Mira")
            assert saved == {**saved, "text": "Tall, red scarf.", "source": "edited"}
            assert mira.state.value == "profile: edited by you" and not screen.drafts
            # the box keeps the typed text (a new value would reset its cursor and Ctrl+Z history)
            assert mira.profile.value == "Tall, red scarf.\n"
            # undoing back to the stored text: nothing is pending, nothing is saved
            mira.profile.value = "Tall, red scarf. More"
            screen.profile_changed("Mira", mira.profile.value)
            mira.profile.value = "Tall, red scarf."
            screen.profile_changed("Mira", mira.profile.value)
            assert not screen.drafts and mira.state.value == "profile: edited by you"
            await asyncio.sleep(0.3)
            assert core.profile_text(_stored(folder), "Mira") == "Tall, red scarf."
            # a job's reload with another stored text never replaces the text being typed
            mira.profile.value = "Mine, being typed"
            screen.profile_changed("Mira", mira.profile.value)
            refs = _stored(folder)
            core.set_profile(refs, "Mira", "Written by a run.", "auto")
            core.save_references(str(folder), refs)
            await screen.load_references()
            assert mira.profile.value == "Mine, being typed"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_folding_losing_focus_closing_and_another_book_save_what_is_being_typed(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    other = tmp_path / "Other"
    other.mkdir()

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            screen.set_card_open("Mira", True)
            mira = screen.cards["Mira"]
            # folding (the row tap) saves at once, without the pause
            screen.profile_changed("Mira", "Folded text")
            mira.row.on_click(None)
            await asyncio.sleep(0.2)
            assert core.get_profile(_stored(folder), "Mira")["text"] == "Folded text" and not screen.drafts
            # the field loses the focus
            screen.set_card_open("Mira", True)
            screen.profile_changed("Mira", "Blurred text")
            mira.profile.on_blur(None)
            await asyncio.sleep(0.2)
            assert core.profile_text(_stored(folder), "Mira") == "Blurred text"
            # another book: the text goes to the book it was typed for
            screen.profile_changed("Tomas", "Tomas text")
            from glossarion_mobile.ui.tools import targets as tg
            screen.set_target(tg.ToolTarget(title="Other", folder=str(other), bid="ba9876543210"))
            await asyncio.sleep(0.3)
            assert core.get_profile(_stored(folder), "Tomas")["source"] == "edited"
            assert core.get_profile(_stored(other), "Tomas") is None
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_closing_the_screen_saves_the_text_being_typed(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        await screen.load_references()
        screen.profile_changed("Tomas", "Typed, then the screen closed")
        screen.dispose()
        await asyncio.sleep(0.3)
        assert core.profile_text(_stored(folder), "Tomas") == "Typed, then the screen closed"

    asyncio.run(scenario())


def test_a_job_reads_the_profile_as_typed(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            screen.profile_changed("Tomas", "Short, dark coat.")
            job_id = await screen.card_generate("Tomas", "art")
            assert job_id and core.get_profile(_stored(folder), "Tomas")["text"] == "Short, dark coat."
            jobs.finish(job_id, result={"references": {}})
            await asyncio.sleep(0.2)
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_remove_character_is_in_the_menu_and_drops_the_pending_text_and_the_priority(tmp_path, monkeypatch, quick):
    folder = _chars()._book_with_references(tmp_path)
    ix = _ix()
    asked: list = []

    async def answer(ctx, title, body, options, *, key="choice"):
        asked.append((title, body, [o[0] for o in options]))
        return "remove"

    monkeypatch.setattr(ix, "ask", answer)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            await screen.set_priority("Mira", 2)
            screen.set_card_open("Mira", True)
            mira = screen.cards["Mira"]
            assert isinstance(mira.more_button.content, ix.ft.Text) and mira.more_button.content.value == "⋯"
            [item] = mira.more_button.items
            assert item.content == "Remove character…" and item.key == "ix-ref-clear-Mira"
            screen.profile_changed("Mira", "Typed before removing")
            item.on_click(None)
            await asyncio.sleep(0.3)   # past the pause: the dropped text is not saved afterwards
            assert asked == [("Remove character", "Remove Mira's reference images and profile from this book?",
                              ["remove", "cancel"])]
            refs = _stored(folder)
            assert core.get_profile(refs, "Mira") is None and core.character_priority(refs, "Mira") == 0
            assert not core.character_images(refs, "Mira")[1] and not screen.drafts
        finally:
            screen.dispose()

    asyncio.run(scenario())


# ---- (3) outfit reference sheets ------------------------------------------------------------------------------

PROFILE = json.dumps({
    "appearance": {"age": "17", "hair": "black bob", "eyes": "grey", "face": "", "build": "slim", "other": ""},
    "outfits": [{"name": "school uniform", "clothes": "navy blazer, pleated skirt", "shoes": "loafers",
                 "accessories": ["red headband"], "when": "school"},
                {"name": "battle gear", "clothes": "leather armour", "shoes": "boots", "accessories": [],
                 "when": "fights"}],
    "accessories": [{"item": "red headband", "worn_on": "head", "when": ""}],
    "comment": ""})


def test_an_open_card_shows_every_sheet_with_its_name(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    base = _chars()._base()
    refs = core.load_references(str(folder))
    core.set_profile(refs, "Mira", PROFILE, "auto")
    for rel in list(core.character_images(refs, "Mira")[1]):
        core.remove_reference_image(str(folder), refs, rel)
    plan = core.sheet_plan(PROFILE, 4)
    assert len(plan) == 3
    for order in (2, 0, 1):   # drawn in any order: shown in plan order
        rel = core.add_generated_image(str(folder), refs, "Mira", base._png())
        core.record_sheet(refs, rel, plan[order], order)
    core.save_references(str(folder), refs)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            await _chars()._opened(screen, "Mira")
            mira = screen.cards["Mira"]
            tiles = mira.pictures.controls
            assert len(tiles) == 3
            labels = [t.tooltip.split("\n")[0] for t in tiles]
            assert labels == [f"Reference sheet: {s['label']}" for s in plan]
            assert all("drawn by Glossarion" in t.tooltip for t in tiles)
            assert mira.art_button.content == "Regenerate art" and "reference sheets" in mira.art_button.tooltip
            # Tomas has no art: the tooltip says what Generate art draws
            assert screen.cards["Tomas"].art_button.tooltip == _ix().ART_TIP_NEW
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_single_sheet_has_no_sheet_name(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            await _chars()._opened(screen, "Mira")
            [tile] = screen.cards["Mira"].pictures.controls
            assert tile.tooltip.startswith("drawn by Glossarion")
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_two_sheet_settings_are_filter_tiles_and_in_settings(tmp_path):
    from glossarion_mobile.ui.settings.model import CURATED_SECTIONS

    folder = _chars()._book_with_references(tmp_path)
    keys = ("interactive_images_reference_sheets", "interactive_images_reference_sheets_sent")
    groups = dict(dict((s[0], s[3]) for s in CURATED_SECTIONS)["epub_output"])
    assert set(keys) <= set(groups["Interactive images"])

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            for key in keys:
                assert key in _ix().FILTER_KEYS and key in screen.filter_tiles
            assert screen.filter_tiles["interactive_images_reference_sheets"].value() == 4
            assert screen.filter_tiles["interactive_images_reference_sheets_sent"].value() == 2
            assert screen.filter_tiles["interactive_images_reference_sheets"].apply(6)
            assert store.get("interactive_images_reference_sheets") == 6
            assert screen.character_settings().reference_sheets == 6
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_new_placeholder_texts_are_listed_and_editable(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            find = _chars()._find
            for name, default in (
                    ("priority_characters",
                     "Show these characters in more of the pictures, most important first: {names}."),
                    ("sheet_outfit_bare",
                     "{outfit}, with only the accessories this character wears in the attached art-style pictures: "
                     "no other mask, goggles, glasses, headband, hat or jewellery."),
                    ("sheet_outfit_with", "{outfit}, wearing {accessories}.")):
                assert core.placeholder_default(name) == default
                assert find(screen.placeholder_rows, f"ix-ph-text-{name}").value == default
                editor = screen.edit_placeholder(name)
                assert editor is not None
            assert screen.set_placeholder("sheet_outfit_with", "{outfit} plus {accessories}.") is None
            assert core.placeholder_text(store, "sheet_outfit_with") == "{outfit} plus {accessories}."
        finally:
            screen.dispose()

    asyncio.run(scenario())


# ---- the one-time prompt migration through the Flet profile row ----------------------------------------------

def test_opening_the_profiles_migrates_the_saved_prompts_once(tmp_path):
    import prompt_defaults as pd

    base = _chars()._base()
    planner = pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT.replace("{priority_characters}\n", "")
    reference = pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT.replace("This sheet: {sheet_outfit}\n", "")
    assert "{priority_characters}" not in planner and "{sheet_outfit}" not in reference
    saved = dict(core.builtin_profile_texts(1), planner=planner + "\nMy own rule.", reference=reference)
    store = {"interactive_images_prompt_profile_default": saved}

    async def scenario():
        screen, _ctx, _store, _jobs = base._screen(tmp_path, store=store)
        try:
            texts = screen.profiles.texts
            assert "{character_names}\n{priority_characters}\n" in texts["planner"]
            assert "My own rule." in texts["planner"]
            assert "This sheet: {sheet_outfit}\n{reference_list}" in texts["reference"]
            stored = store["interactive_images_prompt_profile_default"]
            assert "{priority_characters}" in stored["planner"] and "{sheet_outfit}" in stored["reference"]
            assert "{priority_characters}" in store["interactive_images_planner_prompt"]
            assert core.SHEETS_PRIORITY_MIGRATION in store[core.PROMPT_MIGRATIONS_KEY]
            # the user removes the line again: it stays removed at the next open
            assert screen._stage("planner", planner) is None
        finally:
            screen.dispose()
        again, _ctx, _store, _jobs = base._screen(tmp_path, store=store)
        try:
            assert "{priority_characters}" not in again.profiles.texts["planner"]
            assert "{priority_characters}" not in store["interactive_images_planner_prompt"]
        finally:
            again.dispose()

    asyncio.run(scenario())
