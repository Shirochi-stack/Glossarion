"""Tools > Interactive Images > Characters on mobile, the compact list (desktop PR "folded cards"): every card starts
folded (chevron, first picture, name, gender, note, state, Narrator, Generate buttons, glossary line), a tap opens
it and builds the open part once; a re-render keeps the cards of the names that stay; the pictures are read off the
UI thread and cached by path, size, change time and box; Pick characters shows each entry's gender and filters by
it; leaving the screen does not stop a Characters job.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_compact_cards_mobile.py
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


GENDERS = ("type,raw_name,translated_name,gender,description\n"
           "character,미라,Mira, female ,A lantern keeper with a brass lamp\n"
           "character,토마스,Tomas,Male,\n"
           "character,하나,Hana,Female,\n")


def _book(tmp_path, glossary=None):
    folder = _chars()._book_with_references(tmp_path)
    if glossary is not None:
        (folder / "glossary.csv").write_text(glossary, encoding="utf-8")
    return folder


def _card(screen, name):
    return screen.cards[name]


def _face_text(card):
    content = card.face.content
    return getattr(content, "value", None)


def test_cards_start_folded_and_a_tap_builds_the_open_part_once(tmp_path):
    folder = _book(tmp_path)
    find = _chars()._find
    ix = _ix()

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            mira = _card(screen, "Mira")
            row = screen.refs_list.controls[0]
            assert row is mira.control and row.key == "ix-ref-Mira"
            # folded: the row has the picture, gender, state, Narrator and the two Generate buttons ...
            assert mira.open is False and mira.details is None
            assert mira.chevron.value == "▸" and mira.chevron.tooltip == ix.CARD_OPEN_TIP
            assert (mira.face.width, mira.face.height) == ix.FOLDED_PICTURE
            assert mira.face.content.src and mira.face.tooltip == "1 picture(s): unfold the card to see them all"
            assert find(row, "ix-ref-gender-Mira").value == "Female"
            assert find(row, "ix-ref-state-Mira").value == "profile: written from the chapters"
            assert find(row, "ix-ref-profile-Mira").content == "Regenerate profile"
            assert find(row, "ix-ref-art-Mira").content == "Regenerate art"
            assert find(row, "ix-ref-narrator-Mira") is not None
            assert "brass lamp" in find(row, "ix-ref-glossary-Mira").value
            # ... and nothing of the open part
            for key in ("ix-ref-text-Mira", "ix-ref-pictures-Mira", "ix-ref-delete-Mira", "ix-ref-replace-Mira",
                        "ix-ref-img-Mira"):
                assert find(row, key) is None, key
            # Tomas: no picture yet, a box that says so
            tomas = _card(screen, "Tomas")
            assert _face_text(tomas) == "No art" and tomas.face.tooltip == "Add your art first, or Generate"
            # a tap on the row opens it: the open part is built
            mira.row.on_click(None)
            await screen.load_thumbs()
            assert mira.open and screen.cards_open == {"Mira"}
            assert mira.chevron.value == "▾" and mira.chevron.tooltip == ix.CARD_FOLD_TIP
            details = mira.details
            assert details is not None and details.visible
            assert find(row, "ix-ref-text-Mira").value == "Tall, brass lamp, grey cloak."
            for key in ("ix-ref-replace-Mira", "ix-ref-img-Mira", "ix-ref-delete-Mira"):
                assert find(row, key) is not None, key
            assert find(row, "ix-ref-save-Mira") is None   # no Save button: the profile saves itself
            assert mira.delete_button.content == "🗑 Delete" and mira.delete_button.tooltip == ix.DELETE_CHARACTER_TIP
            assert len(find(row, "ix-ref-pictures-Mira").controls) == 1
            # folding hides it; opening again reuses it
            mira.row.on_click(None)
            assert not mira.open and not details.visible and screen.cards_open == set()
            screen.set_card_open("Mira", True)
            assert mira.details is details and details.visible
            # several cards open at once
            screen.set_card_open("Tomas", True)
            assert screen.cards_open == {"Mira", "Tomas"}
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_re_render_keeps_the_cards_that_stay_and_which_are_open(tmp_path):
    folder = _book(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            mira, tomas = _card(screen, "Mira"), _card(screen, "Tomas")
            screen.set_card_open("Mira", True)
            details = mira.details
            # Pick characters drops Tomas: Mira's card (and its open part) is the same object
            await screen.save_pick(["Mira"])
            assert list(screen.cards) == ["Mira"] and screen.cards["Mira"] is mira
            assert screen.refs_list.controls == [mira.control] and mira.details is details and mira.open
            # Tomas comes back as a new card, folded
            await screen.save_pick(["Mira", "Tomas"])
            assert screen.cards["Tomas"] is not tomas and not screen.cards["Tomas"].open
            assert [c.key for c in screen.refs_list.controls] == ["ix-ref-Mira", "ix-ref-Tomas"]
            # a profile saved elsewhere shows in the kept card
            screen.profile_changed("Mira", "Short, red scarf.")
            assert mira.state.value == "profile: unsaved changes"
            await screen.save_drafts(["Mira"])
            assert mira.state.value == "profile: edited by you" and mira.profile.value == "Short, red scarf."
            # another book forgets which cards are open
            other = tmp_path / "Other"
            other.mkdir()
            from glossarion_mobile.ui.tools import targets as tg
            screen.set_target(tg.ToolTarget(title="Other", folder=str(other), bid="ba9876543210"))
            assert screen.cards_open == set() and screen.cards == {}
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_folded_pictures_load_off_the_ui_thread_and_are_cached_by_size_time_and_box(tmp_path, monkeypatch):
    import interactive_images_progress_core as ipc

    folder = _book(tmp_path)
    ix = _ix()
    reads: list = []
    from glossarion_mobile.ui.library import thumbs
    real = thumbs.file_bytes

    def counted(path):
        reads.append((Path(path).name,))
        return real(path)

    monkeypatch.setattr(thumbs, "file_bytes", counted)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            await screen.load_references()
            await asyncio.sleep(0.2)   # (set_target's own load too)
            reads[:] = [r for r in reads if r[0].startswith("mira")]   # (not the style reference)
            mira = _card(screen, "Mira")
            rel = core.character_images(screen.refs, "Mira")[1][0]
            key = screen.thumb_keys[rel]
            assert key[0] == rel and key[3] == ix.CHARACTER_THUMB and len(key) == 4
            assert len(reads) == 1 and mira.face.content.src   # read once, cached for the second load
            # not read yet: the card shows "…" until it arrives
            screen.thumb_keys.clear()
            screen._render_refs()
            assert _face_text(mira) == "…"
            await screen.load_thumbs()
            assert mira.face.content.src and len(reads) == 1   # the cache still had it
            # the file changed under the same name: read again; it cannot be decoded: "missing"
            full = Path(core.interactive_dir(str(folder))) / rel
            full.write_bytes(b"not a picture at all")
            await screen.load_references()
            assert len(reads) == 2 and _face_text(mira) == "missing"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_open_part_shows_every_picture_and_starts_disabled_during_a_job(tmp_path):
    folder = _book(tmp_path)
    find = _chars()._find
    refs = core.load_references(str(folder))
    for _n in range(4):
        core.add_reference_image(str(folder), refs, None, "Mira", data=_chars()._base()._png(), ext=".png")
    core.save_references(str(folder), refs)

    async def scenario():
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            mira = _card(screen, "Mira")
            # the folded picture is the first of your own images
            own = core.character_images(screen.refs, "Mira")[0]
            assert mira.face.tooltip == "5 picture(s): unfold the card to see them all"
            screen.set_card_open("Mira", True)
            await screen.load_thumbs()
            tiles = find(mira.control, "ix-ref-pictures-Mira").controls
            drawn = core.character_images(screen.refs, "Mira")[1]
            assert [t.key for t in tiles] == [f"ix-ref-thumb-Mira-{Path(r).name}" for r in [*own, *drawn]]
            # every picture, no "+N" (a tile: the thumbnail over its ⋯ menu)
            assert len(tiles) == 5 and all(t.content.controls[0].content.src for t in tiles)
            # a right-click on the picture has the ⋯ menu's entries
            for tile in tiles:
                right, dots = tile.content.controls[0].secondary_items, tile.content.controls[1].content.items
                assert [getattr(i.content, "value", None) for i in right] == [
                    getattr(i.content, "value", None) for i in dots]
            # a job runs: a card opened now starts with its buttons off
            job_id = await screen.card_generate("Tomas", "art")
            screen.set_card_open("Tomas", True)
            tomas = _card(screen, "Tomas")
            assert tomas.replace_button.disabled and tomas.add_button.disabled and tomas.delete_button.disabled
            # the profile box is read-only, never disabled: a disabled field hands its focus to another card's
            # field, which scrolls the list to it
            assert tomas.profile.read_only and not tomas.profile.disabled
            assert tomas.priority.disabled and mira.priority.disabled
            assert tomas.status.value == "working…" and tomas.status.visible
            assert mira.delete_button.disabled and not mira.profile.read_only   # Mira is not being worked on
            assert tomas.profile_button.disabled and tomas.profile_button.tooltip == "Interactive Images is running"
            jobs.finish(job_id, result={"references": {}})
            await asyncio.sleep(0.2)
            assert not tomas.delete_button.disabled and not tomas.profile.read_only and not tomas.status.visible
            assert not tomas.priority.disabled
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_pick_characters_shows_the_gender_and_filters_by_it(tmp_path):
    folder = _book(tmp_path, GENDERS)

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            editor = screen.open_pick()
            await screen.pick_task
            assert [box.label for box in editor.boxes.values()] == ["Mira (Female)", "Tomas (Male)", "Hana (Female)"]
            dropdown = editor.group_dropdown
            assert dropdown.key == "ix-pick-group"
            assert [o.text for o in dropdown.options] == ["All genders (3)", "Female (2)", "Male (1)"]

            def shown():
                return [name for name, box in editor.boxes.items() if box.visible is not False]

            # the search matches the name only: "male" is not found in "(Female)"
            editor.search_field.value = "male"
            editor.apply_filter()
            assert shown() == [] and editor.no_match.visible
            editor.search_field.value = ""
            dropdown.value = "Female"
            editor.apply_filter()
            assert shown() == ["Mira", "Hana"]
            # Select none changes the shown rows only; Save keeps the ticks of the hidden ones
            before = editor.collect()
            assert "Tomas" in before
            editor.set_all(False)
            assert editor.collect() == ["Tomas"]
            # the gender and the search together
            editor.search_field.value = "ha"
            editor.apply_filter()
            assert shown() == ["Hana"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_pick_characters_counts_the_entries_without_a_gender_as_unknown(tmp_path):
    folder = _book(tmp_path)   # Greyhaven (a location) has no gender

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            editor = screen.open_pick()
            await screen.pick_task
            assert [box.label for box in editor.boxes.values()] == ["Mira (Female)", "Tomas (Male)", "Greyhaven"]
            assert [o.text for o in editor.group_dropdown.options] == ["All genders (3)", "Female (1)", "Male (1)",
                                                                       "Unknown (1)"]
            editor.group_dropdown.value = editor.GROUP_NONE
            editor.apply_filter()
            assert [n for n, b in editor.boxes.items() if b.visible is not False] == ["Greyhaven"]
            # with the type dropdown too: no location is a man
            editor.group_dropdown.value = "Male"
            editor.kind_dropdown.value = "location"
            editor.apply_filter()
            assert not any(b.visible for b in editor.boxes.values()) and editor.no_match.visible
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_leaving_the_screen_does_not_stop_a_characters_job_and_a_new_screen_reaches_it(tmp_path):
    """The desktop bug (closing the window stopped its job without a log line and left Stop red) cannot happen
    here: the job belongs to the JobService; the screen only watches it."""
    from glossarion_mobile.ui.router import parse_route

    folder = _book(tmp_path)

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        await screen.load_references()
        job_id = await screen.card_generate("Tomas", "profile")
        screen.dispose()
        assert jobs.stops == [] and not jobs.snapshot(job_id).is_terminal
        again = _ix().InteractiveImagesScreen(parse_route("/tools/interactive-images?tab=characters"), ctx)
        try:
            again.get_body()
            again.did_show()
            assert again.refs_job == job_id and again.working == {"Tomas"}
            assert not again.stop_button.disabled and again.stop_references() and jobs.stops == [job_id]
            jobs.finish(job_id, result={"references": {"profiles": 1}})
            assert again.refs_job is None and again.working == set()
        finally:
            again.dispose()

    asyncio.run(scenario())


def test_the_mounted_cards_update_in_place_after_re_renders(tmp_path):
    """On a real page: a kept card is the same object, so opening it, its Read more and its labels update in place
    after any number of re-renders (a card rebuilt under the same key is frozen by Flet and refuses changes)."""
    folder = _book(tmp_path)

    async def scenario():
        from glossarion_mobile.ui.router import parse_route
        from glossarion_mobile.ui.tools import targets as tg

        u7 = _chars()._base()._u7()
        _conn, session = u7._tb()._fake_session("android")   # kept: the page lives as long as its session
        ctx = u7._tools_ctx(session.page, store={}, jobs=u7.U7Jobs())
        screen = _ix().InteractiveImagesScreen(parse_route("/tools/interactive-images?tab=characters"), ctx)
        u7._tools()._mount(session.page, screen.get_body())
        screen.did_show()
        screen.set_target(tg.ToolTarget(title="Lantern", folder=str(folder), bid="0123456789ab"))
        try:
            await screen.load_references()
            page = screen.characters_page
            page.update()
            mira = _card(screen, "Mira")
            for value in (True, False, True):
                mira.set_open(value, push=False)
                mira.control.update()
            await screen.save_pick(["Mira"])
            page.update()
            await screen.save_pick(["Mira", "Tomas"])
            page.update()
            assert not hasattr(mira.control, "_frozen") and not hasattr(mira.profile, "_frozen")
            mira.set_open(False, push=False)
            mira.control.update()
            screen.profile_changed("Mira", "A new draft")
            mira.state.update()
            mira.entry_more.on_click(None)
            screen._render_refs()
            page.update()
        finally:
            screen.dispose()

    asyncio.run(scenario())