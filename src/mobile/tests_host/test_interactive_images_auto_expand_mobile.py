"""Tools > Interactive Images on mobile: Auto Expand Profiles (the toggle, its entry-type dropdown and Custom
types, the Object art prompt) and the multi-select Generate profile / Generate art.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_auto_expand_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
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
    name = "_glossarion_interactive_images_characters"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_characters_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


async def _answer(value):
    return value


def test_the_toggle_and_the_type_dropdown_are_the_core_settings(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            await screen.load_references()
            tiles = screen.filter_tiles
            for key in ("interactive_images_auto_expand", "interactive_images_auto_expand_mode",
                        "interactive_images_auto_expand_custom_types"):
                assert key in tiles
            # on, Characters: the defaults
            assert core.DEFAULTS["interactive_images_auto_expand"] is True
            assert core.DEFAULTS["interactive_images_auto_expand_mode"] == "characters"
            tiles["interactive_images_auto_expand_mode"].apply("custom")
            tiles["interactive_images_auto_expand_custom_types"].apply(["item"])
            tiles["interactive_images_auto_expand"].apply(False)
            assert store.get("interactive_images_auto_expand_mode") == "custom"
            assert store.get("interactive_images_auto_expand_custom_types") == ["item"]
            assert store.get("interactive_images_auto_expand") is False
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_object_art_prompt_is_an_editable_prompt_with_the_owner_default(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            assert screen.edit_prompt("object_reference") is not None
            links = screen._links(core.OBJECT_REFERENCE_PLACEHOLDERS, "object_reference")
            assert links.names_now() == frozenset(core.OBJECT_REFERENCE_PLACEHOLDERS)
            import prompt_defaults

            text = prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT
            assert len(text) == 418
            assert screen.profiles.builtin_texts("Default")["object_reference"] == text
            assert screen._stage("object_reference", "My object {character_name}") is None
            assert store.get("interactive_images_object_reference_prompt") == "My object {character_name}"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_ticked_cards_generate_together_as_one_job_with_every_name(tmp_path, monkeypatch):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        ix = _chars()._ix()
        try:
            await screen.load_references()
            screen.select_all()   # Mira, Tomas (filter: characters), in card order
            order = list(screen.card_order)
            assert len(order) >= 2 and screen.selected == set(order)
            assert screen.selection_text.value == f"{len(order)} selected"
            assert not screen.clear_selection_button.disabled
            card = screen.cards[order[0]]
            assert card.art_button.content.endswith(f"({len(order)})")
            assert card.profile_button.content.endswith(f"({len(order)})")
            monkeypatch.setattr(ix, "ask_yes_no", lambda *a, **k: _answer(True))
            job_id = await screen.card_generate(order[1], "art")   # any ticked card's button works on all of them
            params = jobs.specs[-1].params["references"]
            assert params == {"names": order, "steps": ["art"], "regenerate": True}
            jobs.finish(job_id, result={"references": {}})
            # an unticked card still works on its own, with its own label
            screen.clear_selection()
            assert not screen.selected and screen.clear_selection_button.disabled
            assert not screen.cards[order[0]].art_button.content.endswith(")")
            await screen.card_generate(order[0], "profile")
            assert jobs.specs[-1].params["references"]["names"] == [order[0]]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_batch_asks_once_before_replacing_your_own_profiles(tmp_path, monkeypatch):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        ix = _chars()._ix()
        try:
            refs = core.load_references(str(folder))
            core.set_profile(refs, "Mira", "My own words.", "edited")
            core.save_references(str(folder), refs)
            await screen.load_references()
            screen.select_all()
            asked = []

            def ask(*a, **k):
                asked.append(a)
                return _answer(False)

            monkeypatch.setattr(ix, "ask_yes_no", ask)
            count = len(jobs.specs)
            assert await screen.card_generate("Mira", "profile") is None
            assert len(asked) == 1 and len(jobs.specs) == count
            assert "1 of these profiles is your own text and will be replaced: Mira" in asked[0][2]
            monkeypatch.setattr(ix, "ask_yes_no", lambda *a, **k: _answer(True))
            assert await screen.card_generate("Mira", "profile")
            assert jobs.specs[-1].params["references"]["names"] == screen.selected_in_order()
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_card_the_filter_hides_stays_ticked_but_is_left_out(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            await screen.load_references()
            screen.filter_tiles["interactive_images_reference_mode"].apply("all")
            screen.set_selected("Greyhaven", True)
            screen.set_selected("Tomas", True)
            assert screen.selected == {"Greyhaven", "Tomas"}
            screen.filter_tiles["interactive_images_reference_mode"].apply("characters")
            assert screen.selected_in_order() == ["Tomas"] and screen.selection_text.value == "1 selected"
            assert screen.cards["Tomas"].select.value is True
            screen.filter_tiles["interactive_images_reference_mode"].apply("all")
            assert screen.selection_text.value == "2 selected" and screen.cards["Greyhaven"].select.value is True
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_type_dropdown_greys_with_the_toggle_and_custom_types_show_only_for_custom(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            await screen.load_references()
            tiles = screen.filter_tiles
            mode, custom = tiles["interactive_images_auto_expand_mode"], tiles["interactive_images_auto_expand_custom_types"]
            assert mode.value() in (None, "characters") and mode.summary().startswith("Characters")
            assert not mode.lock_reason and not custom.lock_reason
            assert custom.control.visible is False   # only Custom shows its types
            mode.apply("custom")
            assert custom.control.visible is True
            tiles["interactive_images_auto_expand"].apply(False)
            assert mode.lock_reason and custom.lock_reason   # greyed while the toggle is off
            tiles["interactive_images_auto_expand"].apply(True)
            assert not mode.lock_reason and custom.control.visible is True
            mode.apply("all")
            assert custom.control.visible is False
            # the character filter's own Custom types follow its dropdown the same way
            ref_custom = tiles["interactive_images_reference_custom_types"]
            assert ref_custom.control.visible is False
            tiles["interactive_images_reference_mode"].apply("custom")
            assert ref_custom.control.visible is True
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_object_profile_prompt_is_an_editable_prompt_with_the_owner_default(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            ix = _chars()._ix()
            fields = [f[0] for f in ix.PROMPT_FIELDS]
            assert fields.index("object_profile") == fields.index("profile") + 1
            assert screen.edit_prompt("object_profile") is not None
            links = screen._links(core.OBJECT_PROFILE_PLACEHOLDERS, "object_profile")
            assert links.names_now() == frozenset(core.OBJECT_PROFILE_PLACEHOLDERS)
            import prompt_defaults

            text = prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT
            assert len(text) == 726 and text.startswith("Describe how {character_name} looks, for an illustrator.")
            assert screen.profiles.builtin_texts("Default")["object_profile"] == text
            assert screen.profiles.texts["object_profile"] == text
            assert screen._stage("object_profile", "My object {character_name}") is None
            assert store.get("interactive_images_object_profile_prompt") == "My object {character_name}"
            # the object art prompt takes the object profile
            assert "character_profile" in core.OBJECT_REFERENCE_PLACEHOLDERS
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_marked_entry_shows_not_a_visible_thing_and_ask_again_clears_the_mark(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    refs = core.load_references(str(folder))
    assert core.set_not_visible(refs, "Greyhaven", True, "The name of a town gate.")
    core.save_references(str(folder), refs)

    async def scenario():
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            await screen.load_references()
            screen.filter_tiles["interactive_images_reference_mode"].apply("all")
            assert "Greyhaven" in screen.cards
            card = screen.cards["Greyhaven"]
            assert card.not_visible.value == core.NOT_VISIBLE_LABEL == "Not a visible thing"
            assert card.not_visible.visible and card.ask_again_button.visible
            assert card.ask_again_button.content == core.NOT_VISIBLE_CLEAR_LABEL
            # the profile reply's comment shows next to the mark (and in its tooltip)
            assert card.not_visible_comment.visible and card.not_visible_comment.value == "The name of a town gate."
            assert "The name of a town gate." in card.not_visible.tooltip
            assert not screen.cards["Tomas"].not_visible.visible and not screen.cards["Tomas"].ask_again_button.visible
            assert not screen.cards["Tomas"].not_visible_comment.visible
            # the profile's type: Character for a gender-field type; Other shows as the mark, not as a type
            assert screen.cards["Tomas"].kind.visible and screen.cards["Tomas"].kind.value == "Character"
            assert not card.kind.visible
            await screen.clear_not_visible("Greyhaven")
            assert not core.is_not_visible(core.load_references(str(folder)), "Greyhaven")
            assert not screen.cards["Greyhaven"].not_visible.visible
            assert not screen.cards["Greyhaven"].ask_again_button.visible
            assert not screen.cards["Greyhaven"].not_visible_comment.visible
        finally:
            screen.dispose()

    asyncio.run(scenario())

def test_an_old_saved_object_art_prompt_loads_as_the_new_default_and_an_edited_one_stays(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            import prompt_defaults

            store.set("interactive_images_object_reference_prompt", core.OLD_OBJECT_REFERENCE_PROMPT)
            assert len(core.OLD_OBJECT_REFERENCE_PROMPT) == 285
            settings = core.settings_from_config(ctx.config_snapshot())
            assert settings.object_reference_prompt == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT
            store.set("interactive_images_object_reference_prompt", "My own {character_name}")
            assert core.settings_from_config(ctx.config_snapshot()).object_reference_prompt == "My own {character_name}"
        finally:
            screen.dispose()

    asyncio.run(scenario())