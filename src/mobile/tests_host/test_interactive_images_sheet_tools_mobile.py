"""Tools > Interactive Images on mobile, the desktop's sheet tools PR (picture viewer, reference sheets in the gallery,
per-sheet Regenerate / Regenerate from… / Rename / Move / Delete, art undo / redo, drag to reorder, wrapped tooltips,
the sheet_outfit_bare text):

* a card's pictures are a horizontal ReorderableListView in card order with a ⋯ menu per picture (the shared
  ``book_pictures.picture_menu_items``); dragging saves the order (one art undo step) that Sheets sent per character
  uses; ◀ Previous / Next ▶ say which version they show;
* Rename (an empty name brings the label back), Delete sheet… (the file goes to the art history; undo brings it
  back), Regenerate sheet (from…) submit the card's job with ``sheets``; the job kind passes it to the runner;
* the viewer (the gallery's ``ImageViewer``): fitted on open, zoom buttons and keys, ← / → through the character's
  pictures, ↑ / ↓ through the characters, Esc closes, the sheet actions as buttons;
* the gallery's "Reference sheets" item, tile captions, the Character filter, Delete selected through the card and
  Go to chapter off for sheets;
* long tooltips wrap (the theme's tooltip width), and the sheet_outfit_bare migration through the profiles.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_sheet_tools_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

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


def _chars():
    """The Characters tab tests' helpers (book, screen, _find)."""
    name = "_glossarion_interactive_images_characters"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_characters_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _profile():
    import json

    return json.dumps({
        "appearance": {"age": "17", "hair": "black bob", "eyes": "grey", "face": "", "build": "slim", "other": ""},
        "outfits": [{"name": "school uniform", "clothes": "navy blazer, pleated skirt", "shoes": "loafers",
                     "accessories": ["red headband"], "when": "school"},
                    {"name": "battle gear", "clothes": "leather armour", "shoes": "boots", "accessories": [],
                     "when": "fights"}],
        "accessories": [{"item": "red headband", "worn_on": "head", "when": ""}],
        "comment": ""})


def _with_sheets(folder, name="Mira", tomas=False):
    """``name`` gets a profile with 3 planned sheets, all drawn (in plan order); Tomas one picture of his own."""
    base = _chars()._base()
    refs = core.load_references(str(folder))
    core.set_profile(refs, name, _profile(), "auto")
    for rel in list(core.character_images(refs, name)[1]):
        core.remove_reference_image(str(folder), refs, rel)
    plan = core.sheet_plan(_profile(), 4)
    assert len(plan) == 3
    for order, sheet in enumerate(plan):
        rel = core.add_generated_image(str(folder), refs, name, base._png())
        core.record_sheet(refs, rel, sheet, order, sheet.get("parent"))
    if tomas:
        core.add_reference_image(str(folder), refs, None, "Tomas", data=base._png(), ext=".png")
    core.save_references(str(folder), refs)
    return plan


def _pictures(screen, name="Mira"):
    return [rel for rel, _drawn in core.character_pictures(screen.refs, name)]


async def _settle(times=25):
    for _ in range(times):
        await asyncio.sleep(0.01)


def _answers(ctx, *values):
    extras = getattr(ctx, "extras", None)
    if not isinstance(extras, dict):
        ctx.extras = extras = {}
    extras["answers"] = list(values)


# ---- the card: strip, menu, reorder, undo / redo ------------------------------------------------------------------


def test_the_card_strip_reorders_with_undo_and_its_menu_follows_the_sheet(tmp_path):
    import flet as ft

    from glossarion_mobile.ui.tools.interactive_images import STRIP_HEIGHT, reordered

    folder = _chars()._book_with_references(tmp_path)
    plan = _with_sheets(folder)

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            await _chars()._opened(screen, "Mira")
            card = screen.cards["Mira"]
            strip = card.pictures
            assert isinstance(strip, ft.ReorderableListView) and strip.horizontal and strip.height == STRIP_HEIGHT
            order = _pictures(screen)
            assert [t.key for t in strip.controls] == [f"ix-ref-thumb-Mira-{os.path.basename(r)}" for r in order]
            # one version yet: ◀ / ▶ are off and say so, "v1 / 1" and View versions are shown
            assert card.undo_art_button.content == "◀ Previous" and card.redo_art_button.content == "Next ▶"
            assert card.undo_art_button.disabled and card.undo_art_button.tooltip == "This is the first version"
            assert card.redo_art_button.disabled and card.redo_art_button.tooltip == "This is the last version"
            assert card.version_text.value == "v1 / 1" and card.versions_button.visible
            # the first sheet's menu: no "from…" (it is drawn from the art style); the second offers the first
            first_menu = _chars()._find(strip.controls[0], f"ix-ref-thumb-menu-Mira-{os.path.basename(order[0])}")
            keys = [i.key for i in first_menu.items if i.key]
            base0 = os.path.basename(order[0])
            assert keys == [f"ix-ref-thumb-Mira-{base0}-{w}" for w in
                            ("open", "regenerate", "regenerate_from", "rename", "left", "right", "save", "delete")]
            by_key = {i.key: i for i in first_menu.items if i.key}
            assert by_key[f"ix-ref-thumb-Mira-{base0}-regenerate_from"].disabled
            assert by_key[f"ix-ref-thumb-Mira-{base0}-regenerate_from"].content.tooltip == core.FIRST_SHEET_NOTE
            assert by_key[f"ix-ref-thumb-Mira-{base0}-left"].disabled
            assert not by_key[f"ix-ref-thumb-Mira-{base0}-right"].disabled
            state = screen.pictures.state("Mira", order[2])
            assert [rel for rel, _label in state["choices"]] and not state["first"]
            # drag the last picture to the front: saved, one undo step, the strip follows
            assert reordered(order, 2, 0) == [order[2], order[0], order[1]]
            task = card._on_reorder(SimpleNamespace(old_index=2, new_index=0))
            if task is not None:
                await task
            await _settle()
            assert _pictures(screen) == [order[2], order[0], order[1]]
            assert core.load_references(str(folder))[core.PICTURE_ORDER_KEY]["Mira"] == [order[2], order[0], order[1]]
            assert [t.key for t in card.pictures.controls][0].endswith(os.path.basename(order[2]))
            # a reorder edits the version: still one
            assert card.undo_art_button.disabled and card.version_text.value == "v1 / 1"
            # the order is what "Sheets sent per character" takes (the first ones)
            assert [rel for _name, rel in core.select_references(screen.refs, ["Mira"], 5, 1)] == [order[2]]
            # Move right from the menu (in place), then a deleted sheet is v2; ◀ shows v1 again, ▶ v2
            assert await screen.picture_action("Mira", order[2], "right")
            assert _pictures(screen) == [order[0], order[2], order[1]]
            assert await screen.pictures.delete([("Mira", order[1])], ask=False) == 1
            assert card.version_text.value == "v2 / 2" and not card.undo_art_button.disabled
            assert card.undo_art_button.tooltip.startswith("Show v1 (First art, 3 sheets")
            assert await screen.undo_art("Mira") == core.ART_STEP_DELETE
            assert _pictures(screen) == [order[0], order[2], order[1]] and card.version_text.value == "v1 / 2"
            assert card.undo_art_button.disabled and not card.redo_art_button.disabled
            assert card.redo_art_button.tooltip.startswith(f"Show v2 ({core.ART_STEP_DELETE}, 2 sheets")
            assert await screen.redo_art("Mira") == core.ART_STEP_DELETE
            assert _pictures(screen) == [order[0], order[2]]
            assert plan  # (the plan's three sheets)
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_rename_delete_and_undo_bring_the_sheet_and_its_file_back(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    plan = _with_sheets(folder)

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            await _chars()._opened(screen, "Mira")
            card = screen.cards["Mira"]
            order = _pictures(screen)
            # Rename sheet…: your name replaces the label in the tooltip (and in the reference lines)
            _answers(ctx, "Battle gear (night)")
            assert await screen.picture_action("Mira", order[1], "rename") == "Battle gear (night)"
            assert core.load_references(str(folder))[core.PICTURE_NAMES_KEY] == {order[1]: "Battle gear (night)"}
            tile = card.pictures.controls[1]
            assert tile.tooltip.message.startswith("Reference sheet: Battle gear (night)\ndrawn by Glossarion")
            assert core.picture_caption(screen.refs, "Mira", order[1]) == "Mira (Battle gear (night))"
            # an empty name brings the generated label back
            _answers(ctx, "")
            assert await screen.picture_action("Mira", order[1], "rename") == plan[1]["label"]
            assert core.PICTURE_NAMES_KEY not in core.load_references(str(folder))
            # cancelled: nothing changes
            _answers(ctx, False)
            assert await screen.picture_action("Mira", order[1], "rename") is None
            # Delete sheet…: one question (here: no), then yes; the file moves to the art history
            _answers(ctx, False)
            assert await screen.picture_action("Mira", order[2], "delete") == 0
            _answers(ctx, True)
            assert await screen.picture_action("Mira", order[2], "delete") == 1
            gone = folder / core.INTERACTIVE_FOLDER / order[2]
            kept = Path(core.history_dir(str(folder), "Mira")) / os.path.basename(order[2])
            assert not gone.exists() and kept.exists()
            assert _pictures(screen) == order[:2] and len(card.pictures.controls) == 2
            # a deleted drawn sheet counts as missing again (Add additional art may draw it)
            assert [s["id"] for s in core.additional_sheets(screen.refs, "Mira", screen.character_settings())] == \
                [plan[2]["id"]]
            assert card.undo_art_button.tooltip.startswith("Show v1 (First art, 3 sheets")
            assert await screen.undo_art("Mira") == core.ART_STEP_DELETE
            assert gone.exists() and _pictures(screen) == order
            # while a job draws, nothing changes (the menu says why)
            job_id = await screen.card_generate("Tomas", "art")
            assert screen.picture_busy() == core.PICTURE_BUSY_NOTE
            assert screen.pictures.state("Mira", order[0])["busy"] == core.PICTURE_BUSY_NOTE
            _answers(ctx, True)
            assert await screen.picture_action("Mira", order[0], "delete") == 0
            assert card.undo_art_button.disabled and card.redo_art_button.disabled
            jobs.finish(job_id, result={"references": {}})
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_regenerate_sheet_and_from_another_sheet_submit_the_cards_job(tmp_path):
    folder = _chars()._book_with_references(tmp_path)
    _with_sheets(folder)

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            order = _pictures(screen)
            job_id = await screen.picture_action("Mira", order[0], "regenerate")
            params = jobs.specs[-1].params["references"]
            assert params == {"names": ["Mira"], "steps": [core.REGENERATE_SHEET_STEP], "regenerate": False,
                              "sheets": {"Mira": {order[0]: None}}}
            assert screen.working == {"Mira"} and screen.build_reason() == "Interactive Images is running"
            jobs.finish(job_id, result={"references": {}})
            # Regenerate sheet from…: the choice (scripted) becomes the sheet it is drawn from
            choices = screen.pictures.state("Mira", order[2])["choices"]
            parent = choices[0][0]
            _answers(ctx, parent)
            await screen.picture_action("Mira", order[2], "regenerate_from")
            assert jobs.specs[-1].params["references"]["sheets"] == {"Mira": {order[2]: parent}}
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_job_kind_passes_the_sheets_to_the_runner(tmp_path, monkeypatch):
    import interactive_images_runner as runner

    from glossarion_mobile.job_kinds import interactive_images as kind

    seen: dict = {}

    def fake_build(config, output_dir, names=None, *, regenerate=False, steps=(), stop_event=None, log=None,
                   on_progress=None, client_factory=None, glossary_path=None, batch=None, skip_rules=None, sheets=None):
        seen.update(names=names, steps=steps, sheets=sheets)
        return runner.ReferenceBuildResult(profiles=0, images=1, skipped=0, failed=0)

    monkeypatch.setattr(runner, "build_character_references", fake_build)
    folder = _chars()._book_with_references(tmp_path)
    ctx = SimpleNamespace(owner=SimpleNamespace(config={}), config={}, inputs=(str(folder),),
                          params={"references": {"names": ["Mira"], "steps": ["sheet"], "regenerate": False,
                                                 "sheets": {"Mira": {"references/a.png": "references/b.png"}}}},
                          set_output_dir=lambda f: None, phase=lambda *a: None, log=lambda *a: None,
                          host=SimpleNamespace(emit=lambda *a, **k: None), stop_requested=lambda: False,
                          set_result=lambda **k: seen.update(result=k))
    assert kind.run(ctx)["ok"] is True
    assert seen["steps"] == ("sheet",) and seen["sheets"] == {"Mira": {"references/a.png": "references/b.png"}}


# ---- the viewer ----------------------------------------------------------------------------------------------------


def test_the_viewer_walks_pictures_and_characters_zooms_and_offers_the_sheet_actions(tmp_path):
    from glossarion_mobile.ui.keyboard import push_key_handler

    folder = _chars()._book_with_references(tmp_path)
    plan = _with_sheets(folder, tomas=True)

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            order = _pictures(screen)
            viewer = screen.open_reference_image(order[0], "Mira")
            await viewer.loading   # the file is read off the UI thread
            assert [i.file for i in viewer.items] == order and viewer.index == 0
            assert viewer.title.value == f"Mira — {plan[0]['label']} (1 / 3)"
            # a sheet: the sheet actions, no chapter buttons; the first sheet has no "from…"
            assert viewer.regenerate_button.visible and viewer.rename_button.visible
            assert not viewer.delete_button.visible and not viewer.chapter_button.visible
            assert viewer.regenerate_from_button.disabled
            assert viewer.regenerate_from_button.tooltip == core.FIRST_SHEET_NOTE
            assert viewer.move_left_button.disabled and not viewer.move_right_button.disabled
            # opens fitted; 1 = 100 %, + / − step 1.25x, 0 fits again
            assert viewer.fitted() and viewer.zoom_label.value.startswith("Fit · ")
            assert viewer.on_key(SimpleNamespace(key="1")) and abs(viewer.scale() - 1.0) < 1e-9
            assert viewer.zoom_label.value == "100%"
            viewer.on_key(SimpleNamespace(key="+"))
            assert abs(viewer.scale() - core.VIEWER_ZOOM_STEP) < 1e-9
            viewer.on_key(SimpleNamespace(key="0"))
            assert viewer.fitted()
            assert viewer.set_zoom(1000) == core.clamp_viewer_zoom(1000, viewer.fit_scale)   # held to the limits
            # Ctrl+= stays the app's text size
            assert viewer.on_key(SimpleNamespace(key="=", ctrl=True)) is False
            # → / ← walk the set (each picture fitted), ↓ / ↑ the characters
            assert viewer.on_key(SimpleNamespace(key="Arrow Right")) and viewer.index == 1 and viewer.fitted()
            assert viewer.title.value.endswith("(2 / 3)") and not viewer.regenerate_from_button.disabled
            assert viewer.on_key(SimpleNamespace(key="Arrow Down"))
            assert viewer.image.character == "Tomas" and viewer.title.value == "Tomas — your image"
            assert not viewer.regenerate_button.visible and viewer.rename_button.content == "✏ Rename image…"
            viewer.on_key(SimpleNamespace(key="Arrow Up"))
            assert viewer.image.character == "Mira" and viewer.index == 0
            # Alt+→ moves the sheet; the viewer stays on it
            viewer.on_key(SimpleNamespace(key="Arrow Right", alt=True))
            await _settle()
            assert _pictures(screen)[1] == order[0] and viewer.image.file == order[0] and viewer.index == 1
            # the Delete key: one question, then the next picture is shown
            _answers(ctx, True)
            viewer.on_key(SimpleNamespace(key="Delete"))
            await _settle()
            assert order[0] not in _pictures(screen) and viewer.image.file != order[0] and len(viewer.items) == 2
            # the page gives an open viewer the keys first, and gets them back when it closes
            page = SimpleNamespace(on_keyboard_event=None)
            handled: list = []
            page.on_keyboard_event = lambda e: handled.append(e.key)
            remove = push_key_handler(page, viewer.on_key)
            page.on_keyboard_event(SimpleNamespace(key="F5"))
            assert handled == ["F5"]
            page.on_keyboard_event(SimpleNamespace(key="Arrow Left"))
            assert handled == ["F5"]
            remove()
            page.on_keyboard_event(SimpleNamespace(key="Arrow Left"))
            assert handled == ["F5", "Arrow Left"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


# ---- the gallery ---------------------------------------------------------------------------------------------------


def test_the_gallery_lists_reference_sheets_under_their_own_chapter_item(tmp_path):
    base = _chars()._base()

    async def scenario():
        from glossarion_mobile.ui.library.images_gallery import ALL_CHAPTERS

        gallery, ctx, folder = base._gallery(tmp_path)
        plan = _with_sheets(folder)
        opened: list = []
        gallery.open_chapter = lambda image: opened.append(image)
        await gallery.load()
        chapter_options = [(o.key, o.text) for o in gallery.chapter_dd.options]
        assert chapter_options[0][1] == ALL_CHAPTERS and chapter_options[-1] == (ipc.GALLERY_SHEETS_KEY,
                                                                               ipc.GALLERY_SHEETS_LABEL)
        # "All chapters" is the chapter pictures; the counts include the sheets
        assert not any(i.is_sheet for i in gallery.visible())
        assert gallery.count_text.value == "3 of 6 images"
        gallery.set_chapter(ipc.GALLERY_SHEETS_KEY)
        sheets = gallery.visible()
        assert [i.caption for i in sheets] == [f"Mira ({s['label']})" for s in plan]
        assert gallery.count_text.value == "3 of 6 images"
        gallery.set_character("Tomas")
        assert gallery.visible() == []
        gallery.set_character("Mira")
        assert len(gallery.visible()) == 3
        # a sheet tile has the card's ⋯ menu (Rename sheet…)
        menu = _chars()._find(gallery.grid, f"ixg-tile-menu-{sheets[1].id}")
        assert any(i.key == f"ixg-tile-{sheets[1].id}-rename" for i in menu.items)
        _answers(ctx, "Night watch")
        assert await gallery.sheet_action(sheets[1], "rename") == "Night watch"
        assert "Mira (Night watch)" in [i.caption for i in gallery.visible()]
        # the viewer: the gallery's filtered list, Go to chapter off for a sheet (and why)
        viewer = gallery.open_viewer(gallery.visible()[0])
        assert len(viewer.items) == 3 and viewer.chapter_button.visible and viewer.chapter_button.disabled
        assert viewer.chapter_button.tooltip == ipc.GALLERY_SHEET_NO_CHAPTER
        assert gallery.go_to_chapter(viewer.image) is None and opened == []
        assert not viewer.regenerate_button.visible   # no job path from this gallery
        viewer.close()
        # Delete selected takes sheets off their card (one art undo step)
        gallery.long_press(gallery.visible()[0].id)
        _answers(ctx, True)
        assert await gallery.delete_selected() == 1
        asked = ctx.extras.get("asked") or []
        assert "◀ Previous on Mira's card brings it back." in asked[-1][-1]
        refs = core.load_references(str(folder))
        assert len(core.character_pictures(refs, "Mira")) == 2 and core.can_undo_art(refs, "Mira")
        assert gallery.count_text.value == "2 of 5 images"

    asyncio.run(scenario())


# ---- tooltips and the accessories text ---------------------------------------------------------------------------


def test_long_tooltips_wrap_at_the_theme_width():
    from glossarion_mobile.ui.theme import TOOLTIP_MAX_WIDTH, build_theme

    for dark in (False, True):
        theme = build_theme(dark=dark)
        assert theme.tooltip_theme.size_constraints.max_width == TOOLTIP_MAX_WIDTH


def test_the_sheet_outfit_bare_default_is_the_accessories_text_and_the_old_one_migrates():
    new = ("{outfit}, with only the accessories this character wears in the attached pictures: "
           "no other mask, goggles, glasses, headband, hat or jewellery.")
    assert core.placeholder_default("sheet_outfit_bare") == new
    config = {core.PLACEHOLDER_TEXTS_KEY: {"sheet_outfit_bare": core.OLD_SHEET_OUTFIT_BARE_TEXT}}
    assert core.migrate_placeholder_texts(config) is True
    assert config[core.PLACEHOLDER_TEXTS_KEY]["sheet_outfit_bare"] == new
    assert core.SHEET_ACCESSORIES_MIGRATION in config[core.PROMPT_MIGRATIONS_KEY]
    assert core.SHEET_ATTACHED_PICTURES_MIGRATION in config[core.PROMPT_MIGRATIONS_KEY]
    # the 2026-12-18 text ("in the attached art-style pictures") migrates to it too
    mid = {core.PLACEHOLDER_TEXTS_KEY: {"sheet_outfit_bare": core.ART_STYLE_SHEET_OUTFIT_BARE_TEXT}}
    assert core.migrate_placeholder_texts(mid) is True and mid[core.PLACEHOLDER_TEXTS_KEY]["sheet_outfit_bare"] == new
    assert core.migrate_placeholder_texts(config) is False   # once
    edited = {core.PLACEHOLDER_TEXTS_KEY: {"sheet_outfit_bare": "{outfit}, my own words."}}
    core.migrate_placeholder_texts(edited)
    assert edited[core.PLACEHOLDER_TEXTS_KEY]["sheet_outfit_bare"] == "{outfit}, my own words."
