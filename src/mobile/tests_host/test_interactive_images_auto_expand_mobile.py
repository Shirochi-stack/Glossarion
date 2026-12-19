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
            # on, All: the defaults
            assert core.DEFAULTS["interactive_images_auto_expand"] is True
            assert core.DEFAULTS["interactive_images_auto_expand_mode"] == "all"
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
            assert len(text) == 285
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
            assert screen.clear_selection_button.visible
            card = screen.cards[order[0]]
            assert card.art_button.content.endswith(f"({len(order)})")
            assert card.profile_button.content.endswith(f"({len(order)})")
            monkeypatch.setattr(ix, "ask", lambda *a, **k: _answer("replace"))
            job_id = await screen.card_generate(order[1], "art")   # any ticked card's button works on all of them
            params = jobs.specs[-1].params["references"]
            assert params == {"names": order, "steps": ["art"], "regenerate": True}
            jobs.finish(job_id, result={"references": {}})
            # an unticked card still works on its own, with its own label
            screen.clear_selection()
            assert not screen.selected and not screen.clear_selection_button.visible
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
                return _answer("cancel")

            monkeypatch.setattr(ix, "ask", ask)
            count = len(jobs.specs)
            assert await screen.card_generate("Mira", "profile") is None
            assert len(asked) == 1 and len(jobs.specs) == count
            monkeypatch.setattr(ix, "ask", lambda *a, **k: _answer("replace"))
            assert await screen.card_generate("Mira", "profile")
            assert jobs.specs[-1].params["references"]["names"] == screen.selected_in_order()
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_card_the_filter_drops_leaves_the_selection(tmp_path):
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
            assert screen.selected == {"Tomas"}
            assert screen.cards["Tomas"].select.value is True
        finally:
            screen.dispose()

    asyncio.run(scenario())
