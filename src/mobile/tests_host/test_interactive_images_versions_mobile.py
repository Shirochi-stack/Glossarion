"""Tools > Interactive Images on mobile (owner 2026-12-21): Replace art ▾ with From the book's images… / From generated
images… (the shared picture picker), the Art style reference thumbnail in the app's own viewer, the art versions on a
card (◀ Previous, "v2 / 5", Next ▶, View versions), Regenerate art ▾ with a number of versions (the
job's ``versions``, passed to the runner) and ✔ Use this version in the versions gallery and its viewer.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_versions_mobile.py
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
import interactive_images_progress_core as ipc  # noqa: E402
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


def _answers(ctx, *values):
    extras = getattr(ctx, "extras", None)
    if not isinstance(extras, dict):
        ctx.extras = extras = {}
    extras["answers"] = list(values)


async def _versions(screen, count=3):
    """``count`` versions of Mira's art: each change after the first adds a drawn picture (one new version each)."""
    base = _chars()._base()
    for _ in range(count - 1):
        await screen.pictures.change("Mira", core.ART_STEP_REGENERATE, lambda refs: core.add_generated_image(
            screen.folder, refs, "Mira", base._png()))


def test_replace_art_from_generated_images_uses_the_picker_and_the_same_save(tmp_path, monkeypatch):
    folder = _chars()._book_with_references(tmp_path)
    ix = _chars()._ix()

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            refs = core.load_references(str(folder))
            tomas = core.add_generated_image(str(folder), refs, "Tomas", _chars()._base()._png())
            core.save_references(str(folder), refs)
            await screen.load_references()
            await _chars()._opened(screen, "Mira")
            card = screen.cards["Mira"]
            assert screen.replace_empty == frozenset({core.REPLACE_ART_BOOK})
            assert not card.replace_items["generated"].disabled and card.replace_items["book"].disabled
            assert "This book has no pictures of its own" in card.replace_button.tooltip
            # the Replace art row wraps: no expanding control in it (a Flutter layout error, a grey card)
            row = card.details.controls[-1]
            assert row.wrap and not any(getattr(c, "expand", None) for c in row.controls)
            shown = []

            async def pick(title, paths, labels=None):
                shown.append((title, [os.path.basename(p) for p in paths], labels))
                return [p for p in paths if p.endswith(os.path.basename(tomas))]
            monkeypatch.setattr(screen, "pick_pictures", pick)
            monkeypatch.setattr(ix, "ask", lambda *a, **k: _chars()._answer("keep"))
            added = await screen.replace_art("Mira", "generated")
            title, names, labels = shown[0]
            assert title == "Replace Mira's art: generated images" and os.path.basename(tomas) in names
            assert len(labels) == len(names) and any(label.startswith("Tomas") for label in labels)
            refs = core.load_references(str(folder))
            own, drawn = core.character_images(refs, "Mira")
            assert own == added and len(own) == 1 and drawn == []
            assert core.character_images(refs, "Tomas")[1] == [tomas]            # copied: Tomas keeps his
            assert core.art_version_text(refs, "Mira") == "v2 / 2"                # one art change, like the others
            assert not jobs.specs
            # nothing to pick: the menu's note says why, nothing changes
            said = []
            monkeypatch.setattr(ctx, "say", said.append, raising=False)
            assert await screen.replace_art("Mira", "book") == []
            assert said == [core.REPLACE_ART_EMPTY[core.REPLACE_ART_BOOK]]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_picture_picker_ticks_and_answers_the_paths(tmp_path):
    from glossarion_mobile.ui.library.images_gallery import PicturePicker

    base = _chars()._base()
    paths = []
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(base._png())
        paths.append(str(tmp_path / name))
    ctx = types.SimpleNamespace(page=None, push=lambda *a: None)
    picker = PicturePicker(ctx, paths, title="Pick", labels=["A", "B"], multiple=False)
    picker.render()
    assert [t.content.key for t in picker.grid.controls] == ["ix-pick-tile-0", "ix-pick-tile-1"] and picker.use_button.disabled
    assert picker.toggle(1) == [paths[1]] and picker.toggle(0) == [paths[0]]   # one at a time
    assert not picker.use_button.disabled
    ticked = PicturePicker(ctx, paths, title="Pick", multiple=False, current=paths[1])
    assert ticked.picked == [paths[1]] and not ticked.use_button.disabled         # the current one ticked
    several = PicturePicker(ctx, paths, title="Pick")
    several.toggle(0)
    assert several.toggle(1) == paths and several.use_button.content == "Use (2)"


def test_the_style_reference_thumbnail_opens_the_apps_viewer(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        from glossarion_mobile.ui.library.images_gallery import ImageViewer

        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            screen.set_value(core.STYLE_REFERENCE_KEY, "halgakos_human")
            await screen.load_style_thumb()
            assert screen.style_ref_thumb.on_click is not None
            viewer = screen.open_style_reference()
            assert isinstance(viewer, ImageViewer) and viewer.image.kind == "picture"
            assert viewer.image.path.endswith("halgakos_human.jpg") and os.path.isfile(viewer.image.path)
            assert viewer.image.label.startswith("Art style reference: ")
            assert not viewer.delete_button.visible and not viewer.chapter_button.visible
            assert not any(button.visible for button in viewer.sheet_buttons) and not viewer.version_button.visible
            screen.set_value(core.STYLE_REFERENCE_KEY, core.STYLE_REFERENCE_NONE)
            assert screen.open_style_reference() is None
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_card_shows_the_versions_and_regenerate_asks_how_many(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            card = screen.cards["Mira"]
            assert card.version_text.value == "v1 / 1" and card.versions_button.visible
            assert card.art_versions_button.content == "▾"
            assert card.art_versions_button.tooltip == core.REGENERATE_VERSIONS_TIP
            await _versions(screen, 3)
            assert card.version_text.value == "v3 / 3" and not card.undo_art_button.disabled
            assert await screen.undo_art("Mira") and card.version_text.value == "v2 / 3"
            assert not card.redo_art_button.disabled
            # Regenerate art ▾: the number asked (any count from 1), the job carries it
            _answers(ctx, "4")
            job_id = await screen.card_versions("Mira")
            assert _chars()._params(jobs) == {"names": ["Mira"], "steps": ["art"], "regenerate": True, "versions": 4}
            assert card.art_versions_button.disabled                           # a job runs
            jobs.finish(job_id, result={"references": {}})
            # a plain click: one version (no "versions" key); not a number: nothing submitted
            job_id = await screen.card_generate("Mira", "art")
            assert "versions" not in _chars()._params(jobs)
            jobs.finish(job_id, result={"references": {}})
            count = len(jobs.specs)
            _answers(ctx, "lots")
            assert await screen.card_versions("Mira") is None and len(jobs.specs) == count
            _answers(ctx, "0")
            assert await screen.card_versions("Mira") is None and len(jobs.specs) == count
            _answers(ctx, False)
            assert await screen.card_versions("Mira") is None and len(jobs.specs) == count
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_view_versions_and_use_this_version(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            await _versions(screen, 3)
            card = screen.cards["Mira"]
            gallery = screen.view_versions("Mira")
            await gallery.load()
            key = ipc.gallery_versions_key("Mira")
            assert gallery.filter_chapter == key
            assert (key, "Mira: art versions") in [(o.key, o.text) for o in gallery.chapter_dd.options]
            shown = gallery.visible()
            # every picture of every version (v1 one picture, v2 two, v3 three); the current one marked
            assert [i.version for i in shown] == [0, 1, 1, 2, 2, 2]
            assert [i.current for i in shown] == [False] * 3 + [True] * 3
            use = _chars()._find(gallery.grid, f"ixg-use-{shown[0].id}")
            assert use is not None and not use.disabled
            assert _chars()._find(gallery.grid, f"ixg-use-{shown[-1].id}").disabled
            # the viewer: ✔ Use this version, no chapter or delete buttons
            viewer = gallery.open_viewer(shown[0])
            assert viewer.version_button.visible and not viewer.version_button.disabled
            assert not viewer.chapter_button.visible and not viewer.delete_button.visible
            assert await viewer.use_version()
            refs = core.load_references(str(folder))
            assert core.art_version_text(refs, "Mira") == "v1 / 3" and card.version_text.value == "v1 / 3"
            assert len(core.character_pictures(refs, "Mira")) == 1
            viewer.close()
            # the tile's button
            assert await gallery.use_version(next(i for i in gallery.visible() if i.version == 2))
            assert core.art_version_text(core.load_references(str(folder)), "Mira") == "v3 / 3"
            # a version picture is never deleted from the gallery
            assert await gallery.delete_images(gallery.visible()) == 0
            gallery.close()
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_job_kind_passes_the_number_of_versions(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds

    folder = _chars()._book_with_references(tmp_path)
    base = _chars()._base()
    u7 = base._u7()
    seen: dict = {}

    def fake_build(config, output_dir, names=None, **kwargs):
        seen.update(kwargs, names=names)
        return runner.ReferenceBuildResult(profiles=0, images=3, skipped=0, failed=0)

    monkeypatch.setattr(runner, "build_character_references", fake_build)
    for params, expected in (({"names": ["Mira"], "steps": ["art"], "regenerate": True, "versions": 3}, 3),
                             ({"names": ["Mira"], "steps": ["art"], "regenerate": True}, None),
                             ({"names": ["Mira"], "steps": ["art"], "regenerate": True, "versions": "x"}, None)):
        seen.clear()
        config = dict(base.CONFIG)
        ctx = u7.FakeCtx(types.SimpleNamespace(config=config), params={"references": params}, inputs=(str(folder),),
                         config=config, host=types.SimpleNamespace(emit=lambda kind, **data: None))
        ctx.stop = False
        assert job_kinds.get_kind("interactive_images").run(ctx)["ok"] is True
        assert seen.get("versions") == expected and seen["batch"] is not None


# ---------------------------------------------------------------------------------------------
# The Gallery viewer's Regenerate image and the regenerated picture's versions (owner 2026-12-21)
# ---------------------------------------------------------------------------------------------

def _pixel(path):
    from PIL import Image
    with Image.open(path) as picture:
        return picture.convert("RGB").getpixel((1, 1))


def _solid(color):
    from io import BytesIO

    from PIL import Image
    buffer = BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_the_gallery_viewer_regenerates_a_picture_and_switches_its_versions(tmp_path):
    base = _chars()._base()
    asked: list = []

    async def regenerate(image):
        asked.append(image.file)
        return "job-1"

    async def scenario():
        gallery, ctx, folder = base._gallery(tmp_path, regenerate_image=regenerate)
        await gallery.load()
        first = next(i for i in gallery.visible() if i.kind == "image")
        viewer = gallery.open_viewer(first)
        assert viewer.regenerate_image_button.visible and not viewer.regenerate_image_button.disabled
        assert viewer.regenerate_image_button.content == core.REGENERATE_IMAGE_LABEL
        # the title row holds an expanding title: a wrapping row there is a Flutter layout error (a grey viewer)
        assert viewer.title.expand and not any(row.wrap for row in viewer.column.controls[:1])
        assert viewer.regenerate_image_button.tooltip == core.REGENERATE_IMAGE_TIP
        row = list(viewer.column.controls[-1].controls)   # Go to chapter, Fix this image… (hidden here), Regenerate
        assert row.index(viewer.regenerate_image_button) == row.index(viewer.fix_button) + 1 == \
            row.index(viewer.chapter_button) + 2
        assert not viewer.version_row.visible                                   # one version: no row
        assert await viewer.regenerate_image() == "job-1" and asked == [first.file]
        assert gallery.note.value.startswith("🔄 Regenerating " + first.file)
        # what the job does (the shared runner): the old picture kept, the new one shown
        old = _pixel(first.path)
        assert ipc.add_picture_version(str(folder), first.file, _solid((250, 250, 250))) == (1, 2)
        await gallery.load()                                                    # the poll's read
        assert viewer.version_row.visible and viewer.picture_version_text.value == "v2 / 2"
        assert "v2 / 2" not in viewer.info.value                                # the version row says it once
        assert not viewer.previous_version_button.disabled and viewer.next_version_button.disabled
        assert await viewer.step_picture_version(-1) == (0, 2)
        assert viewer.picture_version_text.value == "v1 / 2" and viewer.previous_version_button.disabled
        assert _pixel(os.path.join(core.interactive_dir(str(folder)), first.file)) == old
        viewer.close()
        # no submitter (another host): the button is hidden
        plain = base._gallery(tmp_path / "other")[0]
        await plain.load()
        other = plain.open_viewer(next(i for i in plain.visible() if i.kind == "image"))
        assert not other.regenerate_image_button.visible
        other.close()

    asyncio.run(scenario())


def test_the_submitter_and_the_job_kind_run_the_shared_regenerate(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds
    from glossarion_mobile.ui.tools.interactive_images import regenerate_image_submitter

    base = _chars()._base()
    u7 = base._u7()
    specs: list = []

    async def submit(spec):
        specs.append(spec)
        return "job-2"

    ctx = types.SimpleNamespace(say=lambda message: None)
    regenerate = regenerate_image_submitter(ctx, str(tmp_path), "Lantern", "bid1", submit=submit)
    assert asyncio.run(regenerate(types.SimpleNamespace(file="Glossarion_ch001_1.png"))) == "job-2"
    spec = specs[0]
    assert spec.kind == "interactive_images" and spec.inputs == (str(tmp_path),)
    assert spec.params == {"regenerate_image": {"file": "Glossarion_ch001_1.png"}}
    seen: dict = {}

    def fake_regenerate(config, output_dir, image, **kwargs):
        seen.update(kwargs, image=image, output_dir=output_dir)
        return runner.RegenerateResult(file=image, version=1, versions=2)

    monkeypatch.setattr(runner, "regenerate_image", fake_regenerate)
    config = dict(base.CONFIG)
    job = u7.FakeCtx(types.SimpleNamespace(config=config), params=spec.params, inputs=(str(tmp_path),),
                     config=config, host=types.SimpleNamespace(emit=lambda kind, **data: None))
    job.stop = False
    assert job_kinds.get_kind("interactive_images").run(job)["ok"] is True
    assert seen["image"] == "Glossarion_ch001_1.png" and seen["batch"] is not None
    assert seen["stop_event"] is not None

def test_the_generated_image_art_style_picks_with_the_replace_art_picker(tmp_path, monkeypatch):
    # owner 2026-12-21: "the art style reference should include the generated gallery images too"
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            options = [o.text for o in screen.style_ref_dropdown.options]
            assert options[-3:] == ["Book's own image", "Generated image", "Your own image"]
            refs = core.load_references(str(folder))
            core.add_generated_image(str(folder), refs, "Tomas", _chars()._base()._png())
            second = core.add_generated_image(str(folder), refs, "Tomas", _chars()._base()._png())
            core.save_references(str(folder), refs)
            await screen.load_references()
            first = core.generated_style_images(str(folder))[0].path
            await screen.set_style_reference(core.STYLE_REFERENCE_GENERATED)
            assert screen.style_ref_pick.visible and screen.style_ref_pick.content == "Choose picture…"
            assert screen.style_ref_thumb.tooltip.endswith(os.path.basename(first))      # the first until picked
            shown = []

            async def pick(title, paths, labels=None, multiple=True, current=None):   # the Replace art picker
                shown.append((title, paths, labels, multiple, current))
                return [p for p in paths if p.endswith(os.path.basename(second))]
            monkeypatch.setattr(screen, "pick_pictures", pick)
            picked = await screen.pick_style_reference()
            title, paths, labels, multiple, current = shown[0]
            assert title == core.STYLE_REFERENCE_GENERATED_TITLE and multiple is False and len(labels) == len(paths)
            assert os.path.samefile(current, first)                                       # the one in use is ticked
            assert picked.endswith(os.path.basename(second))
            saved = core.load_references(str(folder))[core.STYLE_GENERATED_KEY]          # kept with the book
            assert saved.endswith(os.path.basename(second))
            assert screen.style_ref_thumb.tooltip.endswith(os.path.basename(second))
            viewer = screen.open_style_reference()                                        # the app's own viewer
            assert viewer.image.path.endswith(os.path.basename(second))
            viewer.close()
            config = {core.STYLE_REFERENCE_KEY: "generated"}
            assert core.style_reference_file(config, str(folder)).endswith(os.path.basename(second))
            # a book with no generated picture: the thumbnail says so, no Choose button
            monkeypatch.setattr(core, "generated_style_images", lambda *a, **k: [])
            refs = core.load_references(str(folder))
            refs.pop(core.STYLE_GENERATED_KEY, None)
            screen.refs = refs
            await screen.load_style_thumb()
            assert screen.style_ref_thumb.content.value == core.STYLE_REFERENCE_NO_GENERATED
            assert not screen.style_ref_pick.visible
        finally:
            screen.dispose()

    asyncio.run(scenario())