"""Interactive Images on the Flet app: Create reference sheet from a character's picture (menu, viewer, job), greyed menu
entries, the character search and + Add character…."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent / "app"
SRC_DIR = HERE.parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")
pytest.importorskip("interactive_images_core")

import interactive_images_core as core  # noqa: E402
import interactive_images_runner as runner  # noqa: E402


def _batch():
    name = "_glossarion_interactive_images_gallery_batch"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_gallery_batch_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _book(tmp_path, own=2):
    """The characters tests' book; Mira has a drawn sheet and ``own`` pictures of yours."""
    folder = _batch()._chars()._book_with_references(tmp_path)
    refs = core.load_references(str(folder))
    for n in range(own):
        path = tmp_path / f"mine{n}.png"
        path.write_bytes(_batch()._png((40 * n, 90, 200), (160, 90)))
        core.add_reference_image(str(folder), refs, str(path), "Mira")
    core.save_references(str(folder), refs)
    return folder, [rel for rel, drawn in core.character_pictures(refs, "Mira") if not drawn]


def _names(screen):
    return [c.key.removeprefix("ix-ref-") for c in screen.refs_list.controls]


async def _crop(screen, before=None):
    """The crop step once it is on (not ``before``) and its picture is read."""
    await _batch()._until(lambda: screen.pictures.crop_sheet not in (None, before))
    await screen.pictures.crop_sheet.loading
    return screen.pictures.crop_sheet


def test_a_picture_of_yours_becomes_a_reference_sheet(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds
    from glossarion_mobile.ui.library.book_pictures import picture_menu_items

    folder, (first, second) = _book(tmp_path)
    calls = []

    def draw(config, output_dir, name, pictures, **options):
        calls.append((name, pictures))
        options["on_progress"](name, "start")
        refs = core.load_references(output_dir)
        core.place_picture_sheets(output_dir, refs, name, [(rel, _batch()._png((1, 2, 3)), ".png") for rel, _ in pictures])
        core.save_references(output_dir, refs)
        options["on_progress"](name, "done")
        return runner.ReferenceBuildResult(images=len(pictures))
    monkeypatch.setattr(runner, "create_picture_sheets", draw)

    def run(spec):
        ctx = _batch()._base()._u7().FakeCtx(
            types.SimpleNamespace(config={}), params=spec.params, inputs=spec.inputs, config={},
            host=types.SimpleNamespace(emit=lambda *a, **k: None))
        return job_kinds.get_kind("interactive_images").run(ctx), ctx.results

    async def scenario():
        screen, ctx, _store, jobs = _batch()._chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            order = [rel for rel, _ in core.character_pictures(screen.refs, "Mira")]
            drawn = next(rel for rel in order if rel not in (first, second))

            def menu(rel):
                items = picture_menu_items(screen.pictures.state("Mira", rel), lambda what: None, key="m")
                return {str(item.key): item for item in items}
            # your own pictures only; the entries that cannot be used are greyed
            assert "m-create_sheet" not in menu(drawn)
            entry = menu(first)["m-create_sheet"]
            assert entry.content.value == core.PICTURE_SHEET_LABEL and entry.content.tooltip == core.PICTURE_SHEET_TIP
            left, right = menu(order[0])["m-left"], menu(order[0])["m-right"]
            assert left.disabled and left.content.opacity < 0.5 and not right.disabled and right.content.opacity == 1
            viewer = screen.open_reference_image(first, "Mira")
            assert viewer.create_sheet_button.visible and not viewer.create_sheet_button.disabled
            viewer.show_image(next(i for i in screen.pictures.items("Mira") if i.file == drawn))
            assert not viewer.create_sheet_button.visible

            # No, then a cancelled crop: nothing is sent
            ctx.extras["answers"] = [False, True]
            assert await screen.picture_action("Mira", first, "create_sheet") is None and screen.pictures.crop_sheet is None
            assert ctx.extras["asked"][-1][1:] == (core.PICTURE_SHEET_TITLE, core.picture_sheet_question("Mira"))
            asking = asyncio.ensure_future(screen.picture_action("Mira", first, "create_sheet"))
            sheet = await _crop(screen)
            assert sheet.save_button.content == "OK"
            sheet.close()
            assert await asking is None and not jobs.specs

            # two pictures: one question, one crop after the other
            ctx.extras["answers"] = [True]
            asking = asyncio.ensure_future(screen.pictures.create_sheets("Mira", [first, second]))
            sheet = await _crop(screen, sheet)
            sheet.crop.set((0.0, 0.0, 0.5, 1.0))
            await sheet.save()
            await (await _crop(screen, sheet)).save()
            job_id = await asking
            assert ctx.extras["asked"][-1][2] == core.picture_sheet_question("Mira", 2)
            spec = jobs.specs[-1]
            assert spec.params["references"]["pictures"] == [[first, [0.0, 0.0, 0.5, 1.0]], [second, None]]
            assert core.STYLE_REFERENCE_CROPS_KEY not in _store   # for this request only
            assert screen.cards["Mira"].status.value == "working…" and not screen.stop_button.disabled
            state = screen.pictures.state("Mira", second)
            entry = {str(i.key): i for i in picture_menu_items(state, lambda what: None, key="m")}["m-create_sheet"]
            assert entry.disabled and entry.content.tooltip == core.PICTURE_BUSY_NOTE

            outcome, results = run(spec)
            assert outcome["ok"] is True and calls == [("Mira", spec.params["references"]["pictures"])]
            jobs.finish(job_id, result=results)
            await _batch()._until(lambda: first not in screen.cards["Mira"].order)
            card = screen.cards["Mira"]
            assert screen.refs_status.value == core.picture_sheet_note(2)
            assert len(card.order) == 3 and card.order.index(drawn) == order.index(drawn) and len(card.user) == 2
            assert await screen.undo_art("Mira") == core.ART_STEP_CREATE_SHEET
            assert screen.cards["Mira"].order == order

            # a failure says so and leaves the picture
            monkeypatch.setattr(runner, "create_picture_sheets", lambda *a, **k: runner.ReferenceBuildResult(
                failed=1, errors=["the server is busy"]))
            outcome, results = run(spec)
            assert outcome["ok"] is False and "picture is unchanged" in results["references"]["note"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_search_finds_words_in_the_name_and_the_original_name():
    from glossarion_mobile.ui.tools.interactive_images import raw_names, search_characters

    names = ["Kim Mira", "Mira Stone", "Tomas"]
    raws = raw_names([{"translated_name": "Kim Mira", "raw_name": "김미라", "description": "Tomas"},
                      {"translated_name": "Tomas", "raw_name": "토마스"}])
    assert search_characters(names, raws, "MIRA") == names[:2]
    assert search_characters(names, raws, "mira kim") == names[:1]
    assert search_characters(names, raws, "미라") == names[:1]
    assert search_characters(names, raws, "토마 tom") == ["Tomas"]   # not the description
    assert search_characters(names, raws, "zed") == []


def test_the_search_filters_the_cards_and_keeps_ticks_and_drafts(tmp_path, monkeypatch):
    from glossarion_mobile.ui.responsive import SizeClass
    from glossarion_mobile.ui.tools import interactive_images as ix

    folder = _batch()._long_book(tmp_path)
    monkeypatch.setattr(ix, "SEARCH_DEBOUNCE", 0.01)

    async def scenario():
        screen, ctx, _store, jobs = _batch()._chars()._screen(tmp_path, folder)
        until = _batch()._until

        async def search(text):
            screen.search_field.value = text
            screen.search_changed()
            await until(lambda: screen.search == text)
        try:
            await until(lambda: screen.cards and not screen.refs_loading)
            await search("person059")   # not built yet: it comes first
            await until(lambda: _names(screen) == ["Person059"])
            await until(lambda: not screen.cards_waiting)
            everyone = list(screen.card_order)
            kept = dict(screen.cards)
            screen.drafts["Person003"] = "Typed."
            screen.clear_search()
            assert _names(screen)[:ix.SEARCH_CARDS] == everyone[:ix.SEARCH_CARDS]   # the rest follow in small steps
            await until(lambda: not screen.placing)
            assert _names(screen) == everyone and not screen.search_info.visible

            screen.set_selected("Person003", True)
            await search("05")
            shown = [name for name in everyone if "05" in name]
            assert _names(screen) == shown and screen.search_count.value == f"{len(shown)} of {len(everyone)}"
            assert screen.selection_text.value == "1 selected (1 hidden)" and screen.drafts["Person003"] == "Typed."
            screen.select_all()
            assert screen.selection_text.value == f"{len(shown) + 1} selected (1 hidden)" and screen.select_all_button.disabled
            # one list: the ticks' bar and the cards found, the search above them
            screen.apply_size_class(SizeClass.PHONE)
            assert screen.characters_page.controls == [screen.selection_bar, *screen.refs_list.controls]
            assert screen.add_icon.visible and not screen.add_button.visible
            # the buttons cover every ticked card; Generate all missing ignores the search
            ctx.extras["answers"] = [True]
            job_id = await screen.regenerate_selected(("art",))
            assert len(jobs.specs[-1].params["references"]["names"]) == len(shown) + 1 and screen.search_stop.visible
            assert core.profile_text(screen.refs, "Person003") == "Typed."   # a hidden card's text is saved as well
            jobs.finish(job_id, result={"references": {}})
            await until(lambda: not screen.search_stop.visible)
            assert _names(screen) == shown
            screen.clear_selection()
            assert screen.selection_text.value == "0 selected" and not screen.selected

            await search("zed")
            row = screen.refs_list.controls[0]
            assert row.controls[0].value == 'No character matches "zed"' and screen.search_count.value.startswith("0 of")
            assert not screen.keyboard_escape()   # the field has no focus
            screen.search_focused = True
            assert screen.keyboard_escape() and screen.search_field.value == ""
            await until(lambda: not screen.placing)
            assert _names(screen) == everyone
            assert not screen.keyboard_escape()
            assert all(screen.cards[name] is card for name, card in kept.items())   # nothing was rebuilt
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_add_character_asks_for_the_name_and_goes_to_its_card(tmp_path):
    folder, _own = _book(tmp_path, 0)

    async def scenario():
        screen, ctx, _store, _jobs = _batch()._chars()._screen(tmp_path, folder)
        went = []

        async def scroll(control):
            went.append(control and control.key)
        try:
            await screen.load_references()
            screen._scroll_to = scroll
            screen.set_search("tomas")
            ctx.extras["answers"] = [False, " mira ", "Zed  Marrow"]
            assert await screen.add_character() == 0 and screen.search == "tomas"   # cancelled
            assert await screen.add_character() == 0   # Mira has a card
            assert went[-1] == "ix-ref-Mira" and screen.search == "" and "Mira" in _names(screen)
            screen.set_search("tomas")
            assert await screen.add_character() == 1
            assert went[-1] == "ix-ref-Zed Marrow" and "Zed Marrow" in _names(screen) and not screen.search
            assert "Zed Marrow" in core.load_references(str(folder))["characters"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_ctrl_f_and_escape_reach_the_screen_on_top():
    from glossarion_mobile.ui.keyboard import KeyboardShortcuts

    calls = []
    screen = types.SimpleNamespace(keyboard_search=lambda: calls.append("find"),
                                   keyboard_escape=lambda: calls.append("clear") or len(calls) == 2)
    panel = types.SimpleNamespace(is_open=True, pinned=False, close=lambda: calls.append("panel"))
    keys = KeyboardShortcuts(types.SimpleNamespace(shell=types.SimpleNamespace(top_screen=screen, side_panel=panel)))

    def press(key, ctrl=False):
        keys.on_keyboard_event(types.SimpleNamespace(key=key, ctrl=ctrl, meta=False, alt=False, shift=False))
    press("F", True)
    press("Escape")
    press("Escape")
    assert calls == ["find", "clear", "clear", "panel"]
