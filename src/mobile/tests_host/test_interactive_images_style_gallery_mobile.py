"""Interactive Images on the Flet app: the Expanded references gallery (rotation, add, crop, remove), Create Reference
sheet, Save image… and the 16:9 picture of the character cards."""

from __future__ import annotations

import asyncio
import importlib.util
import os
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


def _picture(path, color=(10, 90, 200), size=(160, 90)):
    path.write_bytes(_batch()._png(color, size))
    return str(path)


def _screen(tmp_path, rows=(), picks=()):
    chars = _batch()._chars()
    folder = chars._book_with_references(tmp_path)
    screen, ctx, store, jobs = chars._screen(tmp_path, folder)
    store[core.STYLE_REFERENCE_EXPANDED_KEY] = list(rows)
    ctx.files = Files(picks)
    ctx.data_dir = str(tmp_path / "appdata")
    return screen, ctx, store, jobs, folder


class Files:
    """The file bridge: scripted picks, and the save dialog's answers."""

    def __init__(self, picks=(), saves=()):
        self.picks, self.saves, self.asked, self.saved, self.names = list(picks), list(saves), [], [], []

    async def pick_files(self, **kwargs):
        self.asked.append(kwargs)
        return [types.SimpleNamespace(path=p) for p in (self.picks.pop(0) if self.picks else [])]

    async def export(self, option, path, confirmed=False, name=None):
        from glossarion_mobile.services.files import SaveResult

        self.names.append(name)
        self.saved.append((option, path))
        return self.saves.pop(0) if self.saves else SaveResult(True, location=path)


def _row(path, on=True, kind="expanded"):
    return {"path": str(path), "on": on, "kind": kind}


def test_the_gallery_ticks_adds_crops_and_removes(tmp_path):
    first, second = _picture(tmp_path / "a.png"), _picture(tmp_path / "b.png", (200, 30, 30))
    own, bad = _picture(tmp_path / "mine.png", (0, 200, 0)), tmp_path / "bad.png"
    bad.write_text("no picture")

    async def scenario():
        rows = [_row(first), _row(second, False, "sheet"), _row(tmp_path / "gone.png")]
        screen, ctx, store, _jobs, _folder = _screen(tmp_path, rows, [[own, str(bad)], [own]])
        try:
            await screen.set_style_reference("lilith")
            # reachable whatever is chosen, with the count beside it
            assert screen.expanded_button.visible and screen.expanded_count.value == "3 pictures, 2 in rotation"
            assert screen.expanded_button.content == core.EXPANDED_GALLERY_LABEL
            await screen.set_style_reference("expanded")
            assert screen.style_ref_thumb.tooltip == first and not screen.style_ref_pick.visible
            gallery = screen.open_expanded()
            await gallery.load()
            cards = gallery.cards
            assert [c.path for c in gallery.shown] == [row["path"] for row in rows]
            assert [c.tick.value for c in gallery.shown] == [True, False, True]
            assert [c.tile.text.value for c in gallery.shown] == ["Expanded", "Reference sheet", "Expanded · file not found"]
            assert cards[str(tmp_path / "gone.png")].crop_button.disabled
            # a tick is saved at once; the old key follows for older versions
            cards[second].tick.on_change(types.SimpleNamespace(control=types.SimpleNamespace(value=True)))
            cards[first].tick.on_change(types.SimpleNamespace(control=types.SimpleNamespace(value=False)))
            assert [row["on"] for row in store[core.STYLE_REFERENCE_EXPANDED_KEY]] == [False, True, True]
            assert store[core.STYLE_REFERENCE_EXPANDED_PATH_KEY] == str(tmp_path / "gone.png")   # the newest ticked
            gallery.none_button.on_click(None)
            assert not any(row["on"] for row in core.expanded_references(store))
            await gallery.load()
            assert gallery.none_button.disabled and gallery.count_text.value == "3 pictures, 0 in rotation"
            gallery.all_button.on_click(None)
            await gallery.load()
            assert gallery.all_button.disabled and gallery.cards[first] is cards[first]
            # your own pictures are copied, a file that is none is named, the same picture is not added twice
            await gallery.add()
            added = core.expanded_references(store)[-1]
            assert added["kind"] == "own" and added["on"] and Path(added["path"]).read_bytes() == Path(own).read_bytes()
            assert added["path"].startswith(ctx.data_dir) and gallery.note.value.endswith("bad.png")
            await gallery.add()
            assert len(core.expanded_references(store)) == 4 and not gallery.note.visible
            # the crop of one picture, and the tile shows it
            sheet = gallery.crop(second)
            await sheet._on_save((0.0, 0.0, 0.5, 1.0))
            assert core.style_reference_crop(store[core.STYLE_REFERENCE_CROPS_KEY], second)
            assert cards[second].tile.text.value == "Reference sheet · cropped" and cards[second].tile.path != second
            # the viewer walks over the pictures that are there, whole
            viewer = gallery.open_viewer(second)
            assert viewer.image.path == second and len(viewer.items) == 3
            assert viewer.step(1) and viewer.image.path == added["path"]
            # Remove keeps the file
            gallery.remove(first)
            await gallery.load()
            assert os.path.isfile(first) and gallery.note.value == core.expanded_removed_note("expanded")
            assert [c.path for c in gallery.shown] == [row["path"] for row in core.expanded_references(store)]
            # the last one gone: the choice goes back and the button hides
            for row in core.expanded_references(store):
                gallery.remove(row["path"])
            await screen.load_style_thumb()
            assert store[core.STYLE_REFERENCE_KEY] == "halgakos_human" and not screen.expanded_button.visible
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_pictures_of_one_name_are_kept_once_each_and_an_open_viewer_follows(tmp_path):
    first = _picture(tmp_path / "a.png")
    (tmp_path / "one").mkdir(), (tmp_path / "two").mkdir()
    same_name = [_picture(tmp_path / "one" / "hero.png", (1, 2, 3)), _picture(tmp_path / "two" / "hero.png", (9, 9, 9))]

    async def scenario():
        screen, ctx, store, _jobs, _folder = _screen(tmp_path, [_row(first)], [same_name, [same_name[1]]])
        try:
            gallery = screen.open_expanded()
            await gallery.load()
            await gallery.add()
            assert [Path(r["path"]).name for r in store[core.STYLE_REFERENCE_EXPANDED_KEY]] == \
                ["a.png", "hero.png", "hero (2).png"]
            await gallery.add()   # the second one again: its copy is there already
            assert len(core.expanded_references(store)) == 3
            # a job that ends while the viewer is open: its picture joins the set (also mid-save)
            viewer = gallery.open_viewer(first)
            viewer._remove_keys = lambda: None
            core.add_reference_sheet(store, _picture(tmp_path / "reference_sheet_1.png"))
            await gallery.load()
            assert len(viewer.items) == 4 and viewer.image.path == first

            async def failing(**_kwargs):
                raise OSError("no picker")
            ctx.files.pick_files = failing
            await gallery.add()
            assert "no picker" in gallery.note.value   # in the sheet: a snackbar is behind it
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_cropped_art_style_picture_is_saved_under_a_readable_name(tmp_path):
    first = _picture(tmp_path / "hero.png")

    async def scenario():
        screen, ctx, store, _jobs, _folder = _screen(tmp_path, [_row(first)])
        try:
            await screen.set_style_reference("expanded")
            viewer = screen.open_style_reference()
            assert await viewer.save_image() and ctx.files.names[-1] is None   # its own name
            await screen.crop_style_reference()._on_save((0.0, 0.0, 0.5, 1.0))
            viewer = screen.open_style_reference()
            assert viewer.info.value == "hero_crop.png"
            assert await viewer.save_image()
            assert ctx.files.names[-1] == "hero_crop.png" and ctx.files.saved[-1][1] != first
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_create_reference_sheet_asks_runs_and_joins_the_gallery_unticked(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds

    before, mine = _picture(tmp_path / "a.png"), _picture(tmp_path / "hero.webp.png")
    drawn, expanded = _picture(tmp_path / "reference_sheet_1.png"), _picture(tmp_path / "art_style_expanded_2.png")
    calls = []
    monkeypatch.setattr(runner, "create_reference_sheet",
                        lambda config, folder, picture, **k: calls.append(picture) or runner.FixResult(path=drawn))
    monkeypatch.setattr(runner, "expand_style_reference",
                        lambda *a, **k: k["on_path"](expanded) or runner.FixResult(path=expanded, paths=[expanded]))

    class Store:
        def __init__(self, values):
            self.values, self.get, self.set_many = values, values.get, values.update

        def flush(self):
            pass

    def run(spec, store):
        job = _batch()._base()._u7().FakeCtx(
            types.SimpleNamespace(config={}), params=spec.params, inputs=spec.inputs, config={},
            host=types.SimpleNamespace(emit=lambda *a, **k: None))
        job.service = types.SimpleNamespace(config_store=Store(store))
        assert job_kinds.get_kind("interactive_images").run(job)["ok"] is True
        return job.results

    async def scenario():
        screen, ctx, store, jobs, folder = _screen(tmp_path, [_row(before)], [[], [mine], [mine]])
        try:
            await screen.load_references()
            await screen.set_style_reference("none")   # no art style is needed for it
            row = next(c for c in screen.characters_bottom[0].content.controls
                       if screen.sheet_button in (getattr(c, "controls", None) or ()))
            assert row.controls == [screen.sheet_button, screen.expand_button]   # to the left of Expand
            assert not screen.sheet_button.disabled and screen.expand_button.disabled
            assert await screen.create_reference_sheet() is None and not ctx.extras.get("asked")   # nothing picked
            ctx.extras["answers"] = [False, True]
            assert await screen.create_reference_sheet() is None and not jobs.specs
            assert ctx.extras["asked"][-1][1:] == (core.CREATE_SHEET_TITLE, core.create_reference_sheet_question(mine))
            assert ctx.files.asked[-1]["allow_multiple"] is False
            job_id = await screen.create_reference_sheet()
            spec = jobs.specs[-1]
            assert spec.params == {"create_reference_sheet": mine} and spec.inputs == (str(folder),)
            assert screen.sheet_button.content == "⏹ Stop" and screen.expand_button.disabled
            assert screen.expand_text.value == core.CREATE_SHEET_DRAWING
            assert await screen.expand_style_reference() is None and not jobs.stops
            assert await screen.create_reference_sheet() is None and jobs.stops == [job_id]
            results = run(spec, store)
            assert calls == [mine] and store[core.STYLE_REFERENCE_KEY] == "none"
            assert store[core.STYLE_REFERENCE_EXPANDED_KEY] == [_row(before), _row(drawn, False, "sheet")]
            jobs.finish(job_id, result=results)
            assert screen.expand_text.value == core.reference_sheet_added_note(store, drawn)
            assert screen.expand_link.visible and screen.sheet_button.content == core.CREATE_SHEET_LABEL
            # Expand adds too: nothing is replaced
            run(types.SimpleNamespace(params={"expand_style_reference": True}, inputs=spec.inputs), store)
            assert [r["path"] for r in store[core.STYLE_REFERENCE_EXPANDED_KEY]] == [before, drawn, expanded]
            assert store[core.STYLE_REFERENCE_KEY] == "expanded"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_viewer_and_the_picture_menu_save_the_file(tmp_path):
    from glossarion_mobile.services.files import SaveResult
    from glossarion_mobile.ui.library.images_gallery import ImageViewer

    path = _picture(tmp_path / "Glossarion_ch001_1.png")

    async def scenario():
        import interactive_images_progress_core as ipc

        screen, ctx, _store, _jobs, folder = _screen(tmp_path)
        try:
            await screen.load_references()
            viewer = ImageViewer(ctx, ipc.viewer_picture(path))
            assert viewer.save_button.visible and viewer.save_button.content == "💾 Save image…"
            assert viewer.on_key(types.SimpleNamespace(key="S", ctrl=True, meta=False, alt=False))   # Ctrl+S
            await _batch()._until(lambda: ctx.files.saved)
            assert ctx.files.saved == [("save", path)] and viewer.info.value == "Image saved"
            ctx.files.saves = [SaveResult(False), SaveResult(False, error="disk full")]
            assert not await viewer.save_image() and viewer.info.value == os.path.basename(path)   # cancelled
            assert not await viewer.save_image() and "disk full" in viewer.info.value
            # a card's ⋯ menu
            rel = core.character_pictures(screen.refs, "Mira")[0][0]
            assert await screen.picture_action("Mira", rel, "save")
            assert ctx.files.saved[-1] == ("save", os.path.join(core.interactive_dir(str(folder)), rel))
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_real_save_writes_the_same_bytes(tmp_path):
    from glossarion_mobile.services.files import FileBridge
    from glossarion_mobile.ui.library.media_export import save_image

    path, target = _picture(tmp_path / "art.png"), tmp_path / "chosen name.png"
    asked = []

    class Picker:
        async def save_file(self, **kwargs):
            asked.append(kwargs)
            return str(target)

    async def scenario():
        said = []
        files = FileBridge(inbox_dir=str(tmp_path), platform="windows", picker_factory=Picker)
        assert await save_image(types.SimpleNamespace(files=files, say=said.append), path)
        await save_image(types.SimpleNamespace(files=files, say=lambda text: None), path, name="hero_crop.png")
        assert asked[1]["file_name"] == "hero_crop.png"
        assert asked[0]["file_name"] == "art.png" and target.read_bytes() == Path(path).read_bytes()
        assert said == ["Image saved"]
        assert not await save_image(types.SimpleNamespace(files=files, say=said.append), str(tmp_path / "gone.png"))
        assert "could not be saved" in said[-1]

    asyncio.run(scenario())


def test_a_card_shows_the_whole_sheet_and_a_phone_card_keeps_room(tmp_path):
    import flet as ft
    from glossarion_mobile.ui.responsive import SizeClass
    from glossarion_mobile.ui.tools import interactive_images as ix

    async def scenario():
        screen, _ctx, _store, _jobs, _folder = _screen(tmp_path)
        try:
            await screen.load_references()
            await screen.load_thumbs()
            card = screen.cards["Mira"]
            width, height = ix.FOLDED_PICTURE
            assert height == 64 and abs(width / height - 16 / 9) < 0.01
            assert (card.face.width, card.face.height) == (width, height)
            assert card.face.content.fit == ft.BoxFit.CONTAIN
            screen.apply_size_class(SizeClass.PHONE)
            assert card.choices_row.visible and card.narrator in card.choices_row.controls
            assert card.narrator not in card.top.controls
            assert not card.arrange(True)   # already so: the card is not sent again
            screen.apply_size_class(SizeClass.TABLET)
            assert not card.choices_row.visible and card.narrator in card.top.controls
        finally:
            screen.dispose()

    asyncio.run(scenario())
