"""Tools > Interactive Images on mobile, the desktop's Add additional art PR:

* a character card shows **Add additional art** next to Generate / Regenerate art once Glossarion drew art of the
  character; it is on when the profile plans reference sheets (up to Reference sheets per character) that are not
  drawn yet, with the desktop's tooltips (count, none left, no profile); changing the setting updates it;
* a tap runs the same card job as Generate art (``steps ["additional_art"]``, not regenerating): the status line
  says working…, the buttons are off during the job and Stop reaches it;
* the job kind passes the step to the runner, which draws only the missing sheets from the first one (the first
  sheet is never redrawn).

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_additional_art_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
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


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _chars():
    return _load("_glossarion_interactive_images_characters", "test_interactive_images_characters_mobile.py")


def _base():
    return _load("_glossarion_interactive_images_base", "test_interactive_images_mobile.py")


PROFILE = json.dumps({
    "appearance": {"age": "17", "hair": "black bob", "eyes": "grey", "face": "", "build": "slim", "other": ""},
    "outfits": [{"name": "school uniform", "clothes": "navy blazer, pleated skirt", "shoes": "loafers",
                 "accessories": ["red headband"], "when": "school"},
                {"name": "battle gear", "clothes": "leather armour", "shoes": "boots", "accessories": [],
                 "when": "fights"}],
    "accessories": [{"item": "red headband", "worn_on": "head", "when": ""}],
    "comment": ""})


def _book(tmp_path, profile=PROFILE, sheet_one=False):
    """Mira with ``profile`` and one drawn picture (from before sheets existed, or recorded as sheet 1)."""
    folder = _chars()._book_with_references(tmp_path)
    refs = core.load_references(str(folder))
    if profile is None:
        refs.get("profiles", {}).pop("Mira", None)
    else:
        core.set_profile(refs, "Mira", profile, "auto")
    if sheet_one:
        [rel] = core.character_images(refs, "Mira")[1]
        core.record_sheet(refs, rel, core.sheet_plan(PROFILE, 4)[0], 0)
    core.save_references(str(folder), refs)
    return folder


@pytest.mark.parametrize("sheet_one", [False, True])
def test_the_button_shows_on_drawn_art_and_counts_the_missing_sheets(tmp_path, sheet_one):
    folder = _book(tmp_path, sheet_one=sheet_one)
    find = _chars()._find

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            mira, tomas = screen.cards["Mira"], screen.cards["Tomas"]
            assert find(mira.control, "ix-ref-more-art-Mira") is mira.more_art_button   # on the folded row
            assert mira.more_art_button.content == "Add additional art"
            # Tomas has no drawn art: no button (Generate art draws the whole plan)
            assert not tomas.more_art_button.visible
            # Mira: three planned sheets, one drawn -> two more
            assert mira.more_art_button.visible and not mira.more_art_button.disabled
            assert mira.more_art_button.tooltip == ("Draw the 2 more reference sheets this profile plans (outfits and "
                                                    "accessories), from the first sheet.")
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_button_follows_the_reference_sheets_setting(tmp_path):
    folder = _book(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder, settings=True)
        try:
            await screen.load_references()
            mira = screen.cards["Mira"]
            assert mira.more_art_button.tooltip.startswith("Draw the 2 more reference sheets ")
            assert screen.filter_tiles["interactive_images_reference_sheets"].apply(2)
            assert mira.more_art_button.tooltip == ("Draw the 1 more reference sheet this profile plans (outfits and "
                                                    "accessories), from the first sheet.")
            assert screen.filter_tiles["interactive_images_reference_sheets"].apply(1)
            assert mira.more_art_button.disabled and mira.more_art_button.visible
            assert mira.more_art_button.tooltip == ("Every reference sheet this profile plans is drawn. Raise Reference "
                                                    "sheets per character for more.")
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_prose_profile_plans_one_sheet_and_no_profile_says_so(tmp_path):
    folder = _book(tmp_path, profile="Tall, brass lamp, grey cloak.")
    other = tmp_path / "other"
    other.mkdir()
    folder2 = _book(other, profile=None)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            button = screen.cards["Mira"].more_art_button
            assert button.visible and button.disabled
            assert button.tooltip.startswith("Every reference sheet this profile plans is drawn.")
            # a click on a disabled button submits nothing
            assert await screen.card_generate("Mira", "additional_art") is None
        finally:
            screen.dispose()
        screen, _ctx, _store, _jobs = _chars()._screen(other, folder2)
        try:
            await screen.load_references()
            button = screen.cards["Mira"].more_art_button
            assert core.profile_text(screen.refs, "Mira") == ""
            assert button.visible and button.disabled
            assert button.tooltip == "Generate a profile first: the sheets come from its outfits and accessories."
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_tap_runs_the_card_job_and_stop_reaches_it(tmp_path):
    folder = _book(tmp_path)

    async def scenario():
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            mira = screen.cards["Mira"]
            mira.more_art_button.on_click(None)
            await asyncio.sleep(0.2)
            job_id = screen.refs_job
            assert job_id and jobs.specs[-1].kind == "interactive_images"
            assert jobs.specs[-1].params == {"references": {"names": ["Mira"], "steps": ["additional_art"],
                                                            "regenerate": False}}
            # the card says it works; every Generate button waits for the job
            assert mira.status.visible and mira.status.value == "working…"
            for button in (mira.more_art_button, mira.art_button, mira.profile_button,
                           screen.cards["Tomas"].art_button):
                assert button.disabled
            assert mira.more_art_button.tooltip == "Interactive Images is running"
            assert await screen.card_generate("Mira", "additional_art") is None   # one job at a time
            # Stop reaches the job
            assert screen.stop_references() and jobs.stops[-1] == job_id
            jobs.finish(job_id, result={"references": {"stopped": True}})
            await asyncio.sleep(0.2)
            assert not mira.more_art_button.disabled and not mira.status.visible
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_job_kind_passes_the_step(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds

    folder = _book(tmp_path)
    u7 = _base()._u7()
    seen: dict = {}

    def fake_build(config, output_dir, names=None, *, regenerate=False, steps=("profile", "art"), **kwargs):
        seen.update(names=names, regenerate=regenerate, steps=steps)
        return runner.ReferenceBuildResult(profiles=0, images=2, skipped=0, failed=0)

    monkeypatch.setattr(runner, "build_character_references", fake_build)
    config = dict(_base().CONFIG)
    ctx = u7.FakeCtx(types.SimpleNamespace(config=config),
                     params={"references": {"names": ["Mira"], "steps": ["additional_art", "bogus"],
                                            "regenerate": False}},
                     inputs=(str(folder),), config=config, host=types.SimpleNamespace(emit=lambda kind, **d: None))
    assert job_kinds.get_kind("interactive_images").run(ctx) == {"ok": True, "outputs": []}
    assert seen == {"names": ["Mira"], "regenerate": False, "steps": ("additional_art",)}


@pytest.mark.parametrize("sheet_one", [False, True])
def test_the_job_draws_only_the_missing_sheets_from_the_first(tmp_path, monkeypatch, sheet_one):
    """Through the real job kind and runner (fake models): two new sheets, sheet 1 kept, each drawn from it."""
    from glossarion_mobile import job_kinds

    sent: list = []
    base = _base()
    monkeypatch.setattr(runner, "_default_client_factory",
                        lambda kind, model, config, output_dir: base.FakeClient(kind, sent))
    monkeypatch.setattr(runner, "configure_image_key_pool", lambda config, log: None)
    folder = _book(tmp_path, sheet_one=sheet_one)
    [first] = core.character_images(core.load_references(str(folder)), "Mira")[1]
    u7 = base._u7()
    config = dict(base.CONFIG)
    ctx = u7.FakeCtx(types.SimpleNamespace(config=config),
                     params={"references": {"names": ["Mira"], "steps": ["additional_art"], "regenerate": False}},
                     inputs=(str(folder),), config=config, host=types.SimpleNamespace(emit=lambda kind, **d: None))
    assert job_kinds.get_kind("interactive_images").run(ctx) == {"ok": True, "outputs": []}
    refs = core.load_references(str(folder))
    drawn = core.character_images(refs, "Mira")[1]
    plan = core.sheet_plan(PROFILE, 4)
    assert first in drawn and (folder / "Interactive_Images" / first).exists()   # sheet 1 kept
    assert sorted(core.drawn_sheet_ids(refs, "Mira", plan)) == sorted(s["id"] for s in plan)
    images = [m for kind, _c, m in sent if kind == "image"]
    assert len(images) == 2 and ctx.results["references"]["images"] == 2
    label = plan[0]["label"]
    for messages in images:   # each drawn from the first sheet
        assert f"Mira ({label})" in json.dumps(messages, ensure_ascii=False)
    # Tomas (no drawn art) is untouched by the step
    assert not core.character_images(refs, "Tomas")[1]
