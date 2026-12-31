"""Tools > Interactive Images > Characters on mobile: the cards (reference art, glossary line, editable profile),
the filter, Save, the three Generate references choices as ``interactive_images`` jobs with
``params["references"]``, the job kind calling ``build_character_references`` and the Book page entry.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_characters_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import types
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
import interactive_images_runner as runner  # noqa: E402


def _base():
    name = "_glossarion_interactive_images_base"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


GLOSSARY = ("type,raw_name,translated_name,gender,description\n"
            "character,미라,Mira,Female,A lantern keeper with a brass lamp\n"
            "character,토마스,Tomas,Male,\n"
            "location,그레이,Greyhaven,,A harbour town\n")


def _book_with_references(tmp_path: Path) -> Path:
    base = _base()
    folder = base._book(tmp_path)
    (folder / "glossary.csv").write_text(GLOSSARY, encoding="utf-8")
    refs = core.empty_references()
    core.set_profile(refs, "Mira", "Tall, brass lamp, grey cloak.", "auto")
    core.add_generated_image(str(folder), refs, "Mira", base._png())
    core.save_references(str(folder), refs)
    return folder


def _settings_screen(tmp_path):
    """The Tools screen over the real settings schema + a MobileConfigStore (the filter tiles need both)."""
    import json

    from glossarion_mobile.state.config_store import MobileConfigStore
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.settings.context import SettingsContext
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess

    u7 = _base()._u7()
    path = tmp_path / "config.json"
    path.write_text("{}", encoding="utf-8")
    schema = SchemaAccess()
    store = MobileConfigStore(path, debounce=10, defaults=schema.effective_default,
                              reader=lambda p, decrypt=True: json.loads(Path(p).read_text(encoding="utf-8")),
                              writer=lambda disk, p, backup=False: Path(p).write_text(json.dumps(disk), encoding="utf-8"))
    store.load()
    _conn, session = u7._tb()._fake_session("android")
    page = session.page
    jobs = u7.U7Jobs()
    ctx = u7._tools_ctx(page, store=store, jobs=jobs, settings=SettingsContext(page=page, store=store, schema=schema))
    screen = _ix().InteractiveImagesScreen(parse_route("/tools/interactive-images"), ctx)
    u7._tools()._mount(page, screen.get_body())
    screen.did_show()
    return screen, ctx, store, jobs


def _screen(tmp_path, folder, settings=False):
    from glossarion_mobile.ui.tools import targets as tg

    screen, ctx, store, jobs = _settings_screen(tmp_path) if settings else _base()._screen(tmp_path)
    ctx.page = None   # sheets are built and returned, not shown on the fake page
    screen.set_target(tg.ToolTarget(title="Lantern", folder=str(folder), bid="0123456789ab"))
    return screen, ctx, store, jobs


async def _opened(screen, *names):
    """Open (unfold) the cards of ``names`` and read their pictures, as a tap on each row does."""
    for name in names:
        screen.set_card_open(name, True)
    await screen.load_thumbs()


def _keys(screen):
    return [c.key for c in screen.refs_list.controls]


def _find(control, key):
    """The control with ``key`` somewhere under ``control`` (cards are plain nested containers)."""
    if getattr(control, "key", None) == key:
        return control
    for attr in ("content", "controls"):
        child = getattr(control, attr, None)
        for item in (child if isinstance(child, list) else [child]):
            if item is not None and not isinstance(item, str):
                found = _find(item, key)
                if found is not None:
                    return found
    return None


def test_a_long_glossary_text_is_cut_behind_read_more(tmp_path):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            mira = screen.refs_list.controls[0]
            assert _find(mira, "ix-ref-glossary-more-Mira").visible is False   # one short line: nothing to hide
            long = "\n".join(["Mira: A lantern keeper", "Lamp Girl: her nickname", "The Keeper: her title"])
            text, more = screen._entry_controls("Mira", long)
            assert text.value == "Mira: A lantern keeper\nLamp Girl: her nickname…"
            assert more.visible and more.content == "Read more"
            more.on_click(None)
            assert text.value == long and more.content == "Show less"
            more.on_click(None)
            assert text.value.endswith("…") and more.content == "Read more"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_references_tab_is_the_characters_tab_and_the_old_link_still_opens_it(tmp_path):
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import interactive_images as ix

    assert ix.TABS == ("profile", "models", "characters", "styles")

    async def scenario():
        u7 = _base()._u7()
        _conn, session = u7._tb()._fake_session("android")
        for tab in ("characters", "references"):
            ctx = u7._tools_ctx(session.page, store={}, jobs=u7.U7Jobs())
            screen = ix.InteractiveImagesScreen(parse_route(f"/tools/interactive-images?tab={tab}"), ctx)
            try:
                assert screen.initial_tab == "characters"
            finally:
                screen.dispose()

    asyncio.run(scenario())


def test_character_cards_show_art_glossary_line_and_profile_from_the_book(tmp_path):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            # the default filter: Characters only (Greyhaven is a location), min 3 letters
            assert _keys(screen) == ["ix-ref-Mira", "ix-ref-Tomas"]
            await _opened(screen, "Mira", "Tomas")
            mira = screen.refs_list.controls[0]
            thumbs = [c for c in _find(mira, "ix-ref-pictures-Mira").controls]
            assert len(thumbs) == 1 and thumbs[0].key.startswith("ix-ref-thumb-Mira-")
            assert thumbs[0].content.controls[0].content.src  # the thumbnail bytes (over the tile's ⋯ menu)
            assert "brass lamp" in _find(mira, "ix-ref-glossary-Mira").value
            assert _find(mira, "ix-ref-text-Mira").value == "Tall, brass lamp, grey cloak."
            assert screen.card_states["Mira"].value == "profile: written from the chapters"
            # Regenerate where something exists, Generate where nothing does
            assert _find(mira, "ix-ref-profile-Mira").content == "Regenerate profile"
            assert _find(mira, "ix-ref-art-Mira").content == "Regenerate art"
            tomas = screen.refs_list.controls[1]
            assert _find(tomas, "ix-ref-profile-Tomas").content == "Generate profile"
            assert _find(tomas, "ix-ref-art-Tomas").content == "Generate art"
            assert screen.card_states["Tomas"].value == "no profile"
            # tapping the picture opens the full-size viewer
            viewer = screen.open_reference_image(core.character_images(screen.refs, "Mira")[1][0], "Mira")
            assert viewer.image.path.endswith(".png") and "Mira" in viewer.image.caption
            assert "glossary.csv" in screen.glossary_note.value
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_filter_tiles_change_the_card_list(tmp_path):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _screen(tmp_path, folder, settings=True)
        try:
            await screen.load_references()
            assert set(screen.filter_tiles) == set(_ix().FILTER_KEYS)
            screen.filter_tiles["interactive_images_reference_mode"].apply("all")
            assert store.get("interactive_images_reference_mode") == "all"
            assert _keys(screen) == ["ix-ref-Mira", "ix-ref-Tomas", "ix-ref-Greyhaven"]
            screen.filter_tiles["interactive_images_reference_max_characters"].apply(1)
            assert _keys(screen) == ["ix-ref-Mira"]
            screen.filter_tiles["interactive_images_reference_max_characters"].apply(0)
            screen.filter_tiles["interactive_images_reference_mode"].apply("custom")
            screen.filter_tiles["interactive_images_reference_custom_types"].apply(["location"])
            assert _keys(screen) == ["ix-ref-Greyhaven", "ix-ref-Mira"]   # Mira stays: the book keeps her images
            assert _find(screen.refs_list.controls[1], "ix-ref-note-Mira").value == "(outside the filter)"
            screen.filter_tiles["interactive_images_reference_mode"].apply("characters")
            screen.filter_tiles["interactive_images_reference_min_chars"].apply(5)
            assert _keys(screen) == ["ix-ref-Tomas", "ix-ref-Mira"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def _ix():
    from glossarion_mobile.ui.tools import interactive_images as ix

    return ix


def test_the_profile_saves_itself_as_edited_after_a_pause_and_an_empty_text_removes_it(tmp_path, monkeypatch):
    folder = _book_with_references(tmp_path)
    monkeypatch.setattr(_ix(), "PROFILE_AUTOSAVE_S", 0.05)

    async def scenario():
        screen, _ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            screen.profile_changed("Tomas", "Short, red scarf.")
            assert screen.drafts == {"Tomas": "Short, red scarf."}   # the label follows when its card is not frozen
            assert screen.card_states["Tomas"].value == "profile: unsaved changes"
            await asyncio.sleep(0.3)   # the pause
            saved = core.get_profile(core.load_references(str(folder)), "Tomas")
            assert saved["text"] == "Short, red scarf." and saved["source"] == "edited"
            assert screen.card_states["Tomas"].value == "profile: edited by you" and not screen.drafts
            screen.profile_changed("Tomas", "")
            await screen.save_drafts(["Tomas"])
            assert core.get_profile(core.load_references(str(folder)), "Tomas") is None
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_images_per_chapter_auto_and_its_limit_are_profile_fields(tmp_path):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _screen(tmp_path, folder)
        try:
            assert screen.per_chapter.value == "1" and screen.auto_limit.disabled     # the limit is only for Auto
            assert screen.set_per_chapter("auto") is None
            assert store["interactive_images_per_chapter"] == "auto"
            assert store["interactive_images_prompt_profile_default"]["per_chapter"] == "auto"
            assert screen.per_chapter.value == "auto" and not screen.auto_limit.disabled
            assert screen.set_auto_limit("5") is None
            assert store["interactive_images_auto_limit"] == "5"
            assert store["interactive_images_prompt_profile_default"]["auto_limit"] == "5"
            assert screen.auto_limit.value == "5"
            assert screen.set_auto_limit("99") is None and store["interactive_images_auto_limit"] == "10"
            settings = core.settings_from_config(store)
            assert settings.per_chapter_auto and settings.auto_limit == 10
            screen.set_per_chapter("2")
            assert screen.auto_limit.disabled and store["interactive_images_per_chapter"] == "2"
            screen.bar.select("Styles only")                     # the built-in profiles keep their counts
            assert screen.per_chapter.value == "0" and screen.auto_limit.value == "3"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_skip_switch_is_a_filter_tile_and_a_run_switch_that_follow_each_other(tmp_path):
    folder = _book_with_references(tmp_path)
    key = "interactive_images_skip_without_glossary"

    async def scenario():
        screen, _ctx, store, _jobs = _screen(tmp_path, folder, settings=True)
        try:
            assert key in _ix().FILTER_KEYS and key in screen.filter_tiles and key in screen.run_switches
            assert screen.run_switches[key].value is True                      # default on
            assert screen.filter_tiles[key].apply(False)
            assert store.get(key) is False and screen.run_switches[key].value is False
            screen.set_value(key, True)                                         # the Models tab's switch
            assert store.get(key) is True and screen.run_switches[key].value is True
            assert screen.filter_tiles[key].value() is True
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_character_added_by_hand_is_selected_for_generate_all(tmp_path):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            ctx.extras["answers"] = ["Zed Marrow"]
            assert await screen.add_character() == 1
            assert screen.selected_names()[-1] == "Zed Marrow" and "Mira" in screen.selected_names()
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_load_that_was_overtaken_by_a_save_does_not_bring_back_the_old_references(tmp_path):
    """The flaky ``test_save_writes_the_profile_as_edited...`` (it failed in CI and alone, about one run in three):
    ``set_target`` spawns a load of its own that the test never awaits. If that read finished after the save, its
    older ``references.json`` replaced ``screen.refs`` and the card showed "no profile". Here the stale read is
    held until the save is done."""
    import threading

    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            gate, reading = threading.Event(), threading.Event()
            real = screen._read_characters

            def slow(path):
                data = real(path)          # the file as it is now: Tomas has no profile
                reading.set()
                assert gate.wait(10)
                return data

            screen._read_characters = slow
            stale = asyncio.ensure_future(screen.load_references())
            while not reading.is_set():
                await asyncio.sleep(0.01)
            screen.profile_changed("Tomas", "Short, red scarf.")
            await screen.save_drafts(["Tomas"])
            gate.set()
            await stale
            profile = core.get_profile(screen.refs, "Tomas")
            assert profile and profile["source"] == "edited" and profile["text"] == "Short, red scarf."
            assert screen.card_states["Tomas"].value == "profile: edited by you"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def _params(jobs):
    return jobs.specs[-1].params["references"]


def test_each_generate_choice_submits_the_right_job_params(tmp_path, monkeypatch):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, jobs = _screen(tmp_path, folder)
        ix = _ix()
        try:
            await screen.load_references()
            for choice, steps in (("profile", ["profile"]), ("art", ["art"]), ("both", ["profile", "art"])):
                async def answer(ctx, title, body, extras=None, _c=choice):
                    assert (title, body) == (core.GENERATE_REFERENCES_TITLE, core.GENERATE_REFERENCES_QUESTION)
                    assert [r.value for r in extras[0].content.controls] == ["both", "profile", "art"]
                    extras[0].value = _c
                    return True
                monkeypatch.setattr(ix, "ask_yes_no", answer)
                job_id = await screen.choose_generate()
                spec = jobs.specs[-1]
                assert spec.kind == "interactive_images" and spec.inputs == (str(folder),)
                assert spec.params == {"references": {"names": None, "steps": steps, "regenerate": False}}
                # a running job blocks the next one (and Stop reaches it)
                assert screen.build_reason() == "Interactive Images is running"
                assert screen.generate_button.disabled and not screen.stop_button.disabled
                assert screen.stop_references() and jobs.stops[-1] == job_id
                jobs.finish(job_id, result={"references": {"profiles": 2, "images": 0, "failed": 0}})
                assert "2 profile(s)" in screen.refs_status.value
            # a cancelled choice submits nothing
            count = len(jobs.specs)
            monkeypatch.setattr(ix, "ask_yes_no", lambda *a, **k: _none())
            assert await screen.choose_generate() is None and len(jobs.specs) == count
            # card buttons: this character only, you asked so existing work is replaced
            job_id = await screen.card_generate("Mira", "profile")
            assert _params(jobs) == {"names": ["Mira"], "steps": ["profile"], "regenerate": True}
            jobs.finish(job_id, result={"references": {}})
            job_id = await screen.card_generate("Tomas", "art")
            assert _params(jobs) == {"names": ["Tomas"], "steps": ["art"], "regenerate": True}
            jobs.finish(job_id, result={"references": {}})
            # your own profile is replaced only after a yes
            core_refs = core.load_references(str(folder))
            core.set_profile(core_refs, "Mira", "My own words.", "edited")
            core.save_references(str(folder), core_refs)
            await screen.load_references()
            count = len(jobs.specs)
            monkeypatch.setattr(ix, "ask", lambda *a, **k: _answer("cancel"))
            assert await screen.card_generate("Mira", "profile") is None and len(jobs.specs) == count
            monkeypatch.setattr(ix, "ask", lambda *a, **k: _answer("replace"))
            assert await screen.card_generate("Mira", "profile")
            assert _params(jobs)["names"] == ["Mira"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


async def _none():
    return None


async def _answer(value):
    return value


def test_replace_art_swaps_the_drawn_picture_for_yours_and_offers_a_reference_sheet(tmp_path, monkeypatch):
    folder = _book_with_references(tmp_path)
    mine = tmp_path / "mine.png"
    mine.write_bytes(_base()._png())

    async def scenario():
        screen, ctx, _store, jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            await _opened(screen, "Mira")
            card = screen.refs_list.controls[0]
            menu = _find(card, "ix-ref-replace-Mira")
            assert menu.content.value == "🖼 Replace art ▾"
            assert [item.key for item in menu.items] == [f"ix-ref-replace-{c}-Mira" for c in ("own", "book", "generated")]
            # the book has no pictures of its own; Mira's drawn sheet is a generated image
            assert menu.items[1].disabled and not menu.items[2].disabled and not menu.items[0].disabled
            assert menu.items[1].content.opacity < 0.5 and menu.items[0].content.opacity == 1.0   # greyed
            assert menu.items[1].content.value == "From the book's images… (This book has no pictures of its own)"
            assert _find(card, "ix-ref-img-Mira").content == "Add own image…"   # still there, adds alongside
            drawn_before = core.character_images(screen.refs, "Mira")[1]
            assert len(drawn_before) == 1

            async def pick():
                return [str(mine)]

            monkeypatch.setattr(screen, "pick_image_paths", pick)
            ctx.extras["answers"] = [False]
            added = await screen.replace_art("Mira")
            refs = core.load_references(str(folder))
            own, drawn = core.character_images(refs, "Mira")
            assert len(added) == 1 and own == added and drawn == [] and refs["generated"] == []
            assert not (folder / "Interactive_Images" / drawn_before[0]).exists()
            assert ctx.extras["asked"][-1][1:] == (core.PICTURE_SHEET_TITLE, core.picture_sheet_question("Mira"))
            assert not jobs.specs                                        # No: the profile stays
            assert core.profile_text(refs, "Mira") == "Tall, brass lamp, grey cloak."
            # Yes and the whole picture kept: the job that draws a sheet from the picture just added
            ctx.extras["answers"] = [True]
            replacing = asyncio.ensure_future(screen.replace_art("Mira"))
            while screen.pictures.crop_sheet is None or not screen.pictures.crop_sheet.loading:
                await asyncio.sleep(0.01)
            await screen.pictures.crop_sheet.loading
            await screen.pictures.crop_sheet.save()
            added = await replacing
            job_id = screen.refs_job
            assert _params(jobs) == {"names": ["Mira"], "steps": [], "regenerate": False, "pictures": [[added[0], None]]}
            assert jobs.specs[-1].kind == "interactive_images"
            # a running job blocks it; nothing picked changes nothing
            assert screen.watch.active() is not None and await screen.replace_art("Mira") == []
            jobs.finish(job_id, result={"references": {}})

            async def nothing():
                return []

            monkeypatch.setattr(screen, "pick_image_paths", nothing)
            before = core.load_references(str(folder))
            assert await screen.replace_art("Mira") == [] and core.load_references(str(folder)) == before
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_job_kind_calls_build_character_references_with_names_steps_and_regenerate(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds

    folder = _book_with_references(tmp_path)
    base = _base()
    u7 = base._u7()
    seen: dict = {}

    def fake_build(config, output_dir, names=None, *, regenerate=False, steps=("profile", "art"), stop_event=None,
                   log=None, on_progress=None, client_factory=None, glossary_path=None, batch=None, skip_rules=None,
                   sheets=None):
        seen.update(config=config, output_dir=output_dir, names=names, regenerate=regenerate, steps=steps,
                    glossary_path=glossary_path, stopped=stop_event.is_set(), sheets=sheets)
        for name in names or ["Mira", "Tomas"]:
            on_progress(name, "start")
            on_progress(name, "done")
        return runner.ReferenceBuildResult(profiles=2, images=1, skipped=0, failed=0)

    monkeypatch.setattr(runner, "build_character_references", fake_build)

    def run(params, stop=False):
        events: list = []
        config = dict(base.CONFIG)
        ctx = u7.FakeCtx(types.SimpleNamespace(config=config), params=params, inputs=(str(folder),), config=config,
                         host=types.SimpleNamespace(emit=lambda kind, **data: events.append((kind, data))))
        ctx.stop = stop
        return ctx, job_kinds.get_kind("interactive_images").run(ctx), events

    ctx, result, events = run({"references": {"names": ["Mira"], "steps": ["profile"], "regenerate": True}})
    assert result == {"ok": True, "outputs": []}
    assert seen["names"] == ["Mira"] and seen["steps"] == ("profile",) and seen["regenerate"] is True
    assert seen["output_dir"] == str(folder) and seen["glossary_path"] == str(folder / "glossary.csv")
    assert ctx.results["references"] == {"profiles": 2, "images": 1, "skipped": 0, "failed": 0, "stopped": False,
                                         "no_image_model": "", "errors": []}
    assert [e[1]["completed"] for e in events if e[0] == "progress"] == [0, 1]
    assert "Character references: Mira" in ctx.phases
    # no names: the characters the filter selects (the cap and the types are config keys the runner reads)
    ctx, result, events = run({"references": {"names": None, "steps": ["profile", "art"], "regenerate": False}})
    assert seen["names"] is None and seen["steps"] == ("profile", "art") and seen["regenerate"] is False
    assert [e[1]["total"] for e in events if e[0] == "progress"][0] == 2   # Mira and Tomas
    # the job's Stop reaches the runner's stop event
    ctx, result, _events = run({"references": {"names": None, "steps": ["art"], "regenerate": False}}, stop=True)
    assert seen["stopped"] is True and result == {"ok": None, "outputs": []}
    # the translation-less path leaves the chapters alone: no Interactive Images run happened
    assert not list(folder.glob("Glossarion_ch*"))


def test_the_job_kind_reports_a_missing_image_model(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds

    folder = _book_with_references(tmp_path)
    base = _base()
    u7 = base._u7()
    monkeypatch.setattr(runner, "build_character_references",
                        lambda *a, **k: runner.ReferenceBuildResult(no_image_model="no image-capable model found",
                                                                    errors=["no image model"]))
    config = dict(base.CONFIG)
    ctx = u7.FakeCtx(types.SimpleNamespace(config=config), params={"references": {"steps": ["art"]}},
                     inputs=(str(folder),), config=config,
                     host=types.SimpleNamespace(emit=lambda *a, **k: None))
    result = job_kinds.get_kind("interactive_images").run(ctx)
    assert result["ok"] is False and "no image-capable model" in result["error"]
    assert ctx.results["references"]["no_image_model"]


def test_book_page_images_tab_opens_the_characters_tab_for_the_book(tmp_path):
    base = _base()
    folder = _book_with_references(tmp_path)

    async def scenario():
        from glossarion_mobile.ui.library.images_tab import ImagesTab

        u7 = base._u7()
        _conn, session = u7._tb()._fake_session("android")
        service = base.FakeService(folder)
        ctx = u7._tools_ctx(session.page, service=service)
        page = base.FakeBookPage(ctx, service, folder)
        tab = ImagesTab(page)
        page.images_tab = tab
        u7._tools()._mount(session.page, tab.build())
        item = next(i for i in tab.more_menu.items if i.key == "ix-characters")
        assert "Characters" in item.content
        item.on_click(None)
        assert ctx.navigated[-1] == ("tools.interactive-images", None, {"out": page.bid, "tab": "characters"})

    asyncio.run(scenario())


def test_profile_tab_has_the_three_character_prompt_cards_with_their_placeholders(tmp_path):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _screen(tmp_path, folder, settings=True)
        try:
            keys = [c.key for c in screen.prompt_cards.controls]
            assert keys[-6:-1] == ["ix-char-profile-card", "ix-object-profile-card", "ix-char-art-card", "ix-char-art-variant-card",
                                   "ix-object-art-card"]
            assert [f[0] for f in _ix().PROMPT_FIELDS][-6:-1] == ["profile", "object_profile", "reference", "reference_variant",
                                                                   "object_reference"]
            for field, placeholders in (("profile", core.PROFILE_PLACEHOLDERS), ("reference", core.REFERENCE_PLACEHOLDERS),
                                        ("reference_variant", core.REFERENCE_VARIANT_PLACEHOLDERS)):
                editor = screen.edit_prompt(field)
                assert editor is not None
                links = screen._links(placeholders, field)
                assert links.names_now() == frozenset(placeholders)
                # the text shown for a placeholder is the core's own describe_placeholder (never sent to a model)
                assert links.value("character_name", "") == core.describe_placeholder(
                    "character_name", screen.ctx.config_snapshot(), None, field)
            # saving a prompt writes the profile field and the runtime key the runner reads
            assert screen._stage("profile", "My profile prompt {character_name}") is None
            assert store.get("interactive_images_profile_prompt") == "My profile prompt {character_name}"
            assert screen._stage("reference", "My art prompt {character_name}") is None
            assert store.get("interactive_images_reference_prompt") == "My art prompt {character_name}"
            profile = store.get("interactive_images_prompt_profile_default")
            assert profile["profile"] == "My profile prompt {character_name}"
            assert profile["reference"] == "My art prompt {character_name}"
            # the other sheets' prompt: its own field, runtime key and built-in text
            assert screen._stage("reference_variant", "My sheet {sheet_outfit}") is None
            assert store.get("interactive_images_reference_variant_prompt") == "My sheet {sheet_outfit}"
            assert store.get("interactive_images_prompt_profile_default")["reference_variant"] == "My sheet {sheet_outfit}"
            editor = screen.edit_prompt("reference_variant")
            assert editor is not None
            import prompt_defaults

            assert screen.profiles.builtin_texts("Default")["reference_variant"] == \
                prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
        finally:
            screen.dispose()

    asyncio.run(scenario())


def _own_art(folder, *, style=False, **characters):
    refs = core.load_references(str(folder))
    if style:
        core.add_reference_image(str(folder), refs, None, None, data=_base()._png(), ext=".png")
    for name in characters:
        core.add_reference_image(str(folder), refs, None, name, data=_base()._png(), ext=".png")
    core.save_references(str(folder), refs)


def test_a_card_without_images_asks_for_your_art_first(tmp_path):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            await _opened(screen, "Tomas")
            tomas = screen.refs_list.controls[1]
            assert _find(tomas, "ix-ref-none-Tomas").value == "Add your art first, or Generate"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_redraw_the_others_is_off_without_your_art_and_submits_the_characters_that_have_none(tmp_path, monkeypatch):
    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, jobs = _screen(tmp_path, folder)
        ix = _ix()
        try:
            await screen.load_references()
            button = screen.redraw_button
            assert button.content == "🎨 Redraw the others to match my art" and button.key == "ix-refs-redraw"
            # Mira's only picture was drawn by Glossarion: that is not your art
            assert button.disabled and "Add your own art first" in button.tooltip
            count = len(jobs.specs)
            assert await screen.redraw_others() is None and len(jobs.specs) == count
            # your art on Tomas: Mira (drawn only) is the one redrawn
            _own_art(folder, Tomas=True)
            await screen.load_references()
            assert not button.disabled and "1 selected character(s)" in button.tooltip
            seen = []

            async def answer(ctx, title, body, extras=None):
                seen.append(body)
                return False
            monkeypatch.setattr(ix, "ask_yes_no", answer)
            await screen.choose_generate()
            assert "1 of 2 have your art \u2014 they are not drawn" in seen[-1]
            job_id = await screen.redraw_others()
            assert job_id
            assert jobs.specs[-1].params == {"references": {"names": ["Mira"], "steps": ["art"], "regenerate": True}}
            # a running job blocks it
            assert screen.redraw_button.disabled
            jobs.finish(job_id, result={"references": {}})
            # a style image alone is enough; all selected characters having your art turns it off
            _own_art(folder, style=True, Mira=True)
            await screen.load_references()
            assert screen.redraw_button.disabled and "already has your art" in screen.redraw_button.tooltip
            assert await screen.redraw_others() is None
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_redraw_the_others_with_only_a_style_image(tmp_path):
    folder = _book_with_references(tmp_path)
    _own_art(folder, style=True)

    async def scenario():
        screen, _ctx, _store, jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            assert not screen.redraw_button.disabled
            assert await screen.redraw_others()
            assert jobs.specs[-1].params["references"] == {"names": ["Mira", "Tomas"], "steps": ["art"],
                                                           "regenerate": True}
        finally:
            screen.dispose()

    asyncio.run(scenario())

def test_the_parallel_image_requests_dropdown_is_auto_and_writes_the_key(tmp_path):
    folder = _book_with_references(tmp_path)
    key = "interactive_images_image_workers"

    async def scenario():
        screen, _ctx, store, _jobs = _screen(tmp_path, folder, settings=True)
        try:
            dropdown = screen.image_workers
            assert [o.key for o in dropdown.options] == ["auto"] + [str(n) for n in range(1, 17)]
            assert [o.text for o in dropdown.options][:3] == ["Auto", "1", "2"]
            assert dropdown.value == "auto" and store.get(key) is None        # default Auto, nothing written yet
            screen.set_value(key, "4")
            assert store.get(key) == "4"
            screen.set_value(key, 99)
            assert store.get(key) == "16"
            for auto in (0, -1, "0", "auto"):
                screen.set_value(key, auto)
                assert store.get(key) == "auto"
            screen.ctx.set_cfg(key, "3")                                         # changed elsewhere (Settings)
            screen.sync_from_config()
            assert dropdown.value == "3"
        finally:
            screen.dispose()

    asyncio.run(scenario())

def test_tapping_a_thumbnail_opens_the_chapter_gallery_viewer(tmp_path):
    """The viewer is the gallery's own ``ImageViewer`` (one class), shown on the page, with Close and no Delete."""
    from glossarion_mobile.ui.library.images_gallery import ImageViewer

    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            shown: list = []
            ctx.page = types.SimpleNamespace(show_dialog=shown.append, pop_dialog=lambda: None, update=lambda: None)
            await _opened(screen, "Mira")
            mira = screen.refs_list.controls[0]
            thumb = _find(mira, "ix-ref-pictures-Mira").controls[0]
            thumb.on_click(None)   # what a tap does
            assert len(shown) == 1 and isinstance(screen.sheet, ImageViewer) and shown[0] is screen.sheet.sheet
            await screen.viewer.loading
            assert _find(screen.sheet.sheet.content, "ix-ref-viewer-image") is not None
            assert _find(screen.sheet.sheet.content, "ix-ref-viewer-delete").visible is False
            assert _find(screen.sheet.sheet.content, "ix-ref-viewer-chapter").visible is False
        finally:
            screen.dispose()

    asyncio.run(scenario())


def _job_snap(job_id):
    return types.SimpleNamespace(id=job_id, result={}, error=None, phase="")


def test_characters_appear_after_a_run_finishes_and_when_the_tab_is_shown_and_keep_drafts(tmp_path):
    base = _base()
    folder = base._book(tmp_path)
    (folder / "glossary.csv").write_text(GLOSSARY, encoding="utf-8")

    async def scenario():
        screen, _ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            assert [k for k in _keys(screen)] == ["ix-ref-Mira", "ix-ref-Tomas"]
            await _opened(screen, "Mira", "Tomas")
            assert core.get_profile(screen.refs, "Mira") is None
            # the user starts typing a profile ...
            screen.profile_changed("Mira", "My own draft")
            # ... while a run writes profiles and pictures to references.json
            refs = core.empty_references()
            core.set_profile(refs, "Mira", "Tall, brass lamp.", "auto")
            core.add_generated_image(str(folder), refs, "Mira", base._png())
            core.save_references(str(folder), refs)
            # a run (the Build pending job) ends
            screen._on_job_end(_job_snap("job-1"))
            await asyncio.sleep(0.2)
            assert core.get_profile(screen.refs, "Mira") is not None
            mira = screen.refs_list.controls[0]
            assert len(_find(mira, "ix-ref-pictures-Mira").controls) == 1
            assert _find(mira, "ix-ref-text-Mira").value == "My own draft"   # the unsaved edit survived
            assert screen.drafts["Mira"] == "My own draft"
            # the chat run changed the file with no job watched here: showing the tab reads it again
            core.set_profile(refs, "Tomas", "Short, dark coat.", "auto")
            core.save_references(str(folder), refs)
            screen.set_tab("characters")
            await asyncio.sleep(0.2)
            assert core.get_profile(screen.refs, "Tomas") is not None
            assert _find(screen.refs_list.controls[1], "ix-ref-text-Tomas").value == "Short, dark coat."
        finally:
            screen.dispose()

    asyncio.run(scenario())


async def _references_loaded(screen, folder, timeout: float = 120.0) -> None:
    """Wait until the cards were read for ``folder`` (``load_references`` runs on the io pool)."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while screen.refs_loading or screen.refs_folder != str(folder):
        assert loop.time() < end, "the character cards never loaded"
        await asyncio.sleep(0.05)


def test_the_last_book_opens_again_through_the_shared_workspace_prefs(tmp_path):
    from glossarion_mobile.ui.tools import interactive_images as ix
    from glossarion_mobile.ui.tools import targets as tg
    from glossarion_mobile.ui.tools.common import recall_workspace, remember_workspace

    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            saved = recall_workspace(ctx.prefs, ix.LAST_PREF)
            assert saved["folder"] == str(folder) and saved["title"] == "Lantern"
        finally:
            screen.dispose()
        # a new screen (the app was restarted): no book, the saved one is chosen and its cards load
        from glossarion_mobile.ui.router import parse_route

        fresh = ix.InteractiveImagesScreen(parse_route("/tools/interactive-images"), ctx)
        ctx.tool_state.clear()
        fresh.target = None
        try:
            fresh.build_body()
            target = await fresh.open_last()
            assert target is not None and fresh.folder == str(folder) and fresh.target.title == "Lantern"
            # (the first read of a glossary can take many seconds on a cold host: a fixed short sleep was flaky)
            await _references_loaded(fresh, folder)
            assert "ix-ref-Mira" in [c.key for c in fresh.refs_list.controls]
        finally:
            fresh.dispose()
        # a folder that is gone is not restored
        remember_workspace(ctx.prefs, ix.LAST_PREF, str(tmp_path / "gone"), title="x")
        assert recall_workspace(ctx.prefs, ix.LAST_PREF) is None
        assert tg.ToolTarget  # (import used)

    asyncio.run(scenario())


def test_no_book_chosen_picks_the_book_being_translated_before_the_last_one(tmp_path):
    from types import SimpleNamespace

    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import interactive_images as ix

    folder = _book_with_references(tmp_path)
    running = tmp_path / "Ineo"
    running.mkdir()
    (running / "response_0001.html").write_text("<p>x</p>", encoding="utf-8")
    source = tmp_path / "Ineo.epub"
    source.write_bytes(b"")

    def snap(kind, out):
        return SimpleNamespace(kind=kind, is_terminal=False, output_dir=str(out),
                               spec=SimpleNamespace(kind=kind, origin={}, inputs=(str(source),)))

    async def scenario():
        screen, ctx, _store, _jobs = _screen(tmp_path, folder)  # remembers Lantern as the last book
        screen.dispose()
        real_jobs = ctx.jobs
        try:
            for active, expected in ((snap("qa_scan", running), str(folder)),  # not a translation: last book
                                     (None, str(folder)),
                                     (snap("translate", running), str(running)),
                                     # the book the screen showed is remembered: after a restart with nothing
                                     # running it opens again (owner: "it was not auto selected after a restart")
                                     (None, str(running))):
                ctx.jobs = SimpleNamespace(view=lambda a=active: SimpleNamespace(active=a, running=(), queue=()))
                fresh = ix.InteractiveImagesScreen(parse_route("/tools/interactive-images"), ctx)
                ctx.tool_state.clear()
                fresh.target = None
                try:
                    fresh.build_body()
                    target = await fresh.open_running_or_last()
                    assert target is not None and fresh.folder == expected, (active, fresh.folder)
                finally:
                    fresh.dispose()
        finally:
            ctx.jobs = real_jobs

    asyncio.run(scenario())


# ---- the last book after an app restart ------------------------------------------------------------------------


def _shown_screen(tmp_path, *, prefs, jobs=None, service=None):
    """A fresh Interactive Images screen (a new app session: empty tool state) over ``prefs``, shown."""
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import interactive_images as ix

    u7 = _base()._u7()
    _conn, session = u7._tb()._fake_session("android")
    ctx = u7._tools_ctx(session.page, store={}, jobs=jobs if jobs is not None else u7.U7Jobs(), prefs=prefs,
                        service=service)
    ctx._keepalive = (_conn, session)   # the page only holds a weak reference to its session
    screen = ix.InteractiveImagesScreen(parse_route("/tools/interactive-images"), ctx)
    u7._tools()._mount(session.page, screen.get_body())
    screen.did_show()
    return screen, ctx


def _running(kind, folder, source):
    from types import SimpleNamespace

    snap = SimpleNamespace(kind=kind, is_terminal=False, output_dir=str(folder),
                           spec=SimpleNamespace(kind=kind, origin={}, inputs=(str(source),)))
    return SimpleNamespace(view=lambda: SimpleNamespace(active=snap, running=(), queue=()))


def test_a_restart_opens_the_book_the_screen_picked_on_its_own_and_the_gallery_waits_for_it(tmp_path):
    """Owner: "I had to manually select the last input, it was not auto selected after a restart". The screen
    picked the book being translated on its own and never wrote it to mobile_state.json, so the next app start
    said "No book chosen". It is remembered now; on the next start Gallery / Images tab are usable while it is
    restored, and a tap on Gallery opens the gallery of that book."""
    from glossarion_mobile.state.prefs import Prefs

    folder = _book_with_references(tmp_path)
    source = tmp_path / "Lantern.epub"
    source.write_bytes(b"")
    path = tmp_path / "mobile_state.json"

    async def scenario():
        prefs = Prefs(path, debounce=60)
        prefs.load()
        screen, _ctx = _shown_screen(tmp_path, prefs=prefs, jobs=_running("translate", folder, source))
        try:
            await screen.restore_task
            assert screen.folder == str(folder)
        finally:
            screen.dispose()
        prefs.close()   # the app goes away (its lifecycle flush)

        # the next app start: nothing running, a new Prefs read from disk, an empty tool state
        again = Prefs(path, debounce=60)
        again.load()
        assert again.get("interactive_images_last")["folder"] == str(folder)
        screen, ctx = _shown_screen(tmp_path, prefs=again)
        try:
            assert screen.target is None and screen.restoring()
            assert screen.gallery_button.disabled is False and screen.progress_button.disabled is False
            assert screen.open_gallery() is None   # a tap before the restore finished: it opens after it
            await screen.restore_task
            assert screen.folder == str(folder) and not screen.restoring()
            assert "No book chosen" not in screen.book_text.value and "Lantern" in screen.book_text.value
            for _ in range(200):
                if getattr(screen, "gallery", None) is not None:
                    break
                await asyncio.sleep(0.01)
            assert screen.gallery.folder == str(folder)
            screen.gallery.close()
            assert screen.gallery_button.disabled is False
            assert screen.progress_button.disabled is True   # no Library id: no Book page to open
        finally:
            screen.dispose()
            again.close()

    asyncio.run(scenario())


def test_the_last_book_follows_its_folder_when_it_moved(tmp_path):
    """A remembered (or chosen) book whose folder moved (a chat book filed into the Library at the end of its run
    or at the next start) opens where it is now instead of being dropped: ``LibraryService.moved_workspace``."""
    from types import SimpleNamespace

    from glossarion_mobile.ui.tools import interactive_images as ix
    from glossarion_mobile.ui.tools import targets as tg
    from glossarion_mobile.ui.tools.common import recall_workspace, remember_workspace

    folder = _book_with_references(tmp_path)
    gone = tmp_path / "direct_text_runs" / "run1" / "Lantern"
    asked: list = []

    def moved_workspace(path):
        asked.append(path)
        return str(folder) if os.path.basename(path) == "Lantern" else ""

    service = SimpleNamespace(moved_workspace=moved_workspace)

    async def scenario():
        prefs = _base()._u7()._tools().FakePrefs()
        remember_workspace(prefs, ix.LAST_PREF, str(gone), title="Lantern")
        assert recall_workspace(prefs, ix.LAST_PREF) is None   # without the Library: gone
        assert recall_workspace(prefs, ix.LAST_PREF, service=service)["folder"] == str(folder)
        screen, ctx = _shown_screen(tmp_path, prefs=prefs, service=service)
        try:
            await screen.restore_task
            assert screen.folder == str(folder) and screen.target.title == "Lantern"
            assert prefs.get(ix.LAST_PREF)["folder"] == str(folder)   # the new place is remembered
            # a chosen book whose folder moves while the screen is open: Gallery follows it
            elsewhere = tmp_path / "Attachments" / "Lantern"
            screen.set_target(tg.ToolTarget(title="Lantern", folder=str(elsewhere)))
            assert screen.open_gallery() is None   # deferred: the folder is gone
            for _ in range(200):
                if getattr(screen, "gallery", None) is not None:
                    break
                await asyncio.sleep(0.01)
            assert screen.gallery.folder == str(folder) and screen.folder == str(folder)
            screen.gallery.close()
            # nothing to follow: the gallery does not open and says why
            asked.clear()
            screen.set_target(tg.ToolTarget(title="Other", folder=str(tmp_path / "nowhere" / "Other")))
            screen.gallery = None
            screen.open_gallery()
            for _ in range(100):
                if asked and ctx.notes and "gone" in ctx.notes[-1]:
                    break
                await asyncio.sleep(0.01)
            assert screen.gallery is None and "gone" in ctx.notes[-1]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_no_book_remembered_opens_the_book_whose_images_were_built_last(tmp_path, monkeypatch):
    """Images built elsewhere (the Book page, after a chat translation) after the screen last showed a book: the
    screen opens that book, as the SDLXLIFF reviewer opens the workspace a job worked on since."""
    import time
    from types import SimpleNamespace

    from glossarion_mobile.ui.tools import interactive_images as ix
    from glossarion_mobile.ui.tools import targets as tg
    from glossarion_mobile.ui.tools.common import remember_workspace

    lantern = _book_with_references(tmp_path)
    progress = _touch(core.progress_path(str(lantern)))   # its images were built an hour ago
    earlier = time.time() - 3600
    os.utime(progress, (earlier, earlier))
    other = tmp_path / "Output" / "Other"
    other.mkdir(parents=True)
    rows = [tg.ToolTarget(title="Other", folder=str(other)), tg.ToolTarget(title="Lantern", folder=str(lantern))]
    monkeypatch.setattr(tg, "recent_output_targets", lambda service, **kw: list(rows))
    monkeypatch.setattr(tg, "chat_workspace_targets", lambda root, **kw: [])
    service = SimpleNamespace()

    async def scenario():
        prefs = _base()._u7()._tools().FakePrefs()
        # nothing remembered: the book with images
        screen, _ctx = _shown_screen(tmp_path, prefs=prefs, service=service)
        try:
            await screen.restore_task
            assert screen.folder == str(lantern)
        finally:
            screen.dispose()
        # the screen showed Other after Lantern's images were built: Other stays
        remember_workspace(prefs, ix.LAST_PREF, str(other), title="Other")
        screen, _ctx = _shown_screen(tmp_path, prefs=prefs, service=service)
        try:
            await screen.restore_task
            assert screen.folder == str(other)
        finally:
            screen.dispose()
        # Lantern's images are built again later: it opens
        later = time.time() + 60
        os.utime(progress, (later, later))
        screen, _ctx = _shown_screen(tmp_path, prefs=prefs, service=service)
        try:
            await screen.restore_task
            assert screen.folder == str(lantern)
        finally:
            screen.dispose()

    asyncio.run(scenario())


def _touch(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('{"chapters": {}}', encoding="utf-8")
    return path


def test_pick_characters_lists_the_names_of_one_character_together_in_blue(tmp_path):
    """Owner 2026-12-31: "sort self links, and mark them as blue, so enabling one enables all"."""
    from glossarion_mobile.ui.settings.editors import LINKED_COLOR

    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            screen.glossary_entries = [
                {"type": "character", "translated_name": "Mira"},
                {"type": "character", "translated_name": "Dr. Geum", "aliases": ["Blue Rose-13"],
                 core.SAME_CHARACTER_ENTRIES: [{"type": "term", "translated_name": "Blue Rose-13"}]},
                {"type": "character", "translated_name": "Tomas"}]
            editor = screen.open_pick()
            await screen.pick_task
            assert editor.shown_options() == ["Mira", "Dr. Geum", "Blue Rose-13", "Tomas"]
            row = editor.boxes["Blue Rose-13"]
            assert row.label == "↳ Blue Rose-13" and row.tooltip == core.pick_link_tooltip("Dr. Geum")
            assert [bool(r.linked) for r in map(editor.boxes.get, editor.shown_options())] == [False, True, True, False]
            assert row.build().label_style.color == LINKED_COLOR
            assert row.box.margin.left == 24 and editor.boxes["Dr. Geum"].build().margin is None   # indented
            editor.set_all(False)
            box = editor.boxes["Dr. Geum"].build()
            row._ticked(types.SimpleNamespace(control=types.SimpleNamespace(value=True)))
            assert box.value and editor.boxes["Dr. Geum"].value and editor.collect() == ["Dr. Geum"]
            editor.search_field.value = "blue rose"
            editor.apply_filter()
            assert editor.shown_options() == ["Dr. Geum", "Blue Rose-13"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_pick_characters_ticks_exactly_which_glossary_characters_get_a_card(tmp_path):
    """☑ Pick characters…: the shared checklist sheet (the entry-type picker's), Select all / Select none; the pick
    lives in the book's references.json; ↺ Use Max characters again forgets it."""
    from glossarion_mobile.ui.settings.editors import ChecklistEditor

    folder = _book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, _jobs = _screen(tmp_path, folder)
        try:
            await screen.load_references()
            assert _keys(screen) == ["ix-ref-Mira", "ix-ref-Tomas"]
            assert screen.pick_note.value == "None picked: all 2" and not screen.unpick_button.visible
            assert screen.pick_button.content == "☑ Pick characters…" and not screen.pick_button.disabled
            editor = screen.open_pick()
            await screen.pick_task
            assert isinstance(editor, ChecklistEditor)
            assert editor.options == ["Mira", "Tomas", "Greyhaven"]   # every entry type: Greyhaven is a location
            assert [box.key for box in editor.boxes.values()] == ["ix-pick-Mira", "ix-pick-Tomas", "ix-pick-Greyhaven"]
            # the search box and the entry-type dropdown narrow the list; Select all / none change only what shows
            assert editor.search_field.key == "ix-pick-search"
            assert [o.text for o in editor.kind_dropdown.options] == ["All types (3)", "Character (2)", "Location (1)"]
            editor.search_field.value = "tom"
            editor.apply_filter()
            assert [n for n, box in editor.boxes.items() if box.visible] == ["Tomas"]
            editor.set_all(False)
            assert editor.collect() == ["Mira"]
            editor.search_field.value = "zzz"
            editor.apply_filter()
            assert editor.no_match.visible
            editor.search_field.value = ""
            editor.apply_filter()
            assert not editor.no_match.visible and all(box.visible for box in editor.boxes.values())
            editor.set_all(False)
            assert editor.collect() == []
            editor.set_all(True)
            editor.boxes["Mira"].value = editor.boxes["Greyhaven"].value = False
            assert await editor.save() is True
            assert core.load_references(str(folder))["picked"] == ["Tomas"]
            # Mira stays listed (the book keeps her picture and profile), noted as not picked
            assert _keys(screen) == ["ix-ref-Tomas", "ix-ref-Mira"]
            assert _find(screen.refs_list.controls[1], "ix-ref-note-Mira").value == "(not picked)"
            assert screen.pick_note.value == "Picked by you: 1 of 3 glossary entries (Max characters is not used)"
            assert screen.unpick_button.visible
            assert screen.selected_names() == ["Tomas"]
            # reopened, the sheet ticks the pick
            again = screen.open_pick()
            await screen.pick_task
            assert again.checked == {"Mira": False, "Tomas": True, "Greyhaven": False}
            await screen.clear_pick()
            assert "picked" not in core.load_references(str(folder))
            assert _keys(screen) == ["ix-ref-Mira", "ix-ref-Tomas"] and not screen.unpick_button.visible
        finally:
            screen.dispose()

    asyncio.run(scenario())
