"""Interactive Images on mobile / Flet: the gallery follows every redraw by itself, Fix / Regenerate selected, the crop
of the art style picture, and the Characters page and its picker opening at once over a long glossary."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import os
import sys
import threading
import time
import types
from io import BytesIO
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
from glossarion_mobile.ui.library import thumbs  # noqa: E402
from glossarion_mobile.ui.library.crop_sheet import MARGIN, CropBox, CropSheet  # noqa: E402

KIND = "interactive_images"
CHAPTER_1, CHAPTER_2, CHAPTER_3 = (f"Glossarion_ch{n:03d}_1.png" for n in (1, 2, 3))


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _base():
    return _load("_glossarion_interactive_images_mobile", "test_interactive_images_mobile.py")


def _chars():
    return _load("_glossarion_interactive_images_characters", "test_interactive_images_characters_mobile.py")


def _png(color, size=(40, 60)):
    from PIL import Image

    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


class Painter:
    """A recording image client: picture n is drawn in its own colour; ``fail`` names the pictures that get none."""

    def __init__(self, fail=(), gate=None):
        self.fail, self.gate = tuple(fail), gate
        self.sent: list = []
        self.lock = threading.Lock()

    def factory(self, kind, model, config, output_dir):
        painter = self

        class Client:
            _forced_image_output_aspect_ratio = "unset"

            def __init__(self):
                self.tls = threading.local()

            def _get_thread_local_client(self):
                return self.tls

            def send(self, messages, temperature=None, max_tokens=None, context=None):
                content = messages[-1]["content"]
                text = "".join(p["text"] for p in content if p.get("type") == "text") if isinstance(content, list) \
                    else str(content)
                with painter.lock:
                    painter.sent.append(text)
                    count = len(painter.sent)
                if painter.gate is not None:
                    painter.gate(count)
                if any(mark in text for mark in painter.fail):
                    raise RuntimeError("refused")
                self.tls._last_generated_image_bytes = _png((10 * count, 200, 90))
                return "", "stop"

        return Client()


def running_jobs(config, painter):
    """The host job double whose submitted Interactive Images jobs really run (the job kind over the shared runner),
    one thread each, reporting to ``subscribe`` and ``on_transition`` as the job service does."""
    from glossarion_mobile import job_kinds
    from glossarion_mobile.services.jobs import JobState, Progress

    u7 = _base()._u7()
    jobs = u7.U7Jobs()
    loop = asyncio.get_running_loop()
    followers: list = []
    submit = jobs.submit
    jobs.done = []

    def follow(callback, immediate=False):
        followers.append(callback)
        return lambda: followers.remove(callback)

    def show(job_id, **changes):
        def apply():
            before = jobs.snaps[job_id].state
            snap = jobs.snaps[job_id] = dataclasses.replace(jobs.snaps[job_id], **changes)
            for callback in list(followers):
                callback(jobs.view())
            if snap.state != before:
                for callback in list(jobs.listeners):
                    callback(snap, before)
        loop.call_soon_threadsafe(apply)

    async def start(spec):
        job_id = await submit(spec)

        def emit(kind, **data):
            if kind == "progress":
                show(job_id, progress=Progress(completed=data["completed"], total=data["total"]))

        def run():
            ctx = u7.FakeCtx(types.SimpleNamespace(config=config), params=spec.params, inputs=spec.inputs,
                             config=config, host=types.SimpleNamespace(emit=emit))
            ctx.stop_requested = lambda: job_id in jobs.stops
            show(job_id, state=JobState.RUNNING)
            result = job_kinds.get_kind(KIND).run(ctx)
            state = JobState.CANCELLED if result["ok"] is None else JobState.DONE if result["ok"] else JobState.FAILED
            jobs.done.append((job_id, result, ctx.results))
            show(job_id, state=state, result=ctx.results, error=result.get("error"))

        jobs.runner = asyncio.ensure_future(asyncio.to_thread(run))
        return job_id

    jobs.submit, jobs.subscribe = start, follow
    return jobs


def _gallery(tmp_path, monkeypatch, painter, **extra):
    """A gallery over a book of three chapter pictures and two character pictures, with working jobs."""
    from glossarion_mobile.ui.library.images_gallery import ImagesGallery
    from glossarion_mobile.ui.tools import interactive_images as ix

    monkeypatch.setattr(runner, "_default_client_factory", painter.factory)
    monkeypatch.setattr(runner, "configure_image_key_pool", lambda config, log: None)
    base = _base()
    config = {**base.CONFIG, "batch_translation": True, "batch_size": 3, "delay": 0, **extra}
    u7 = base._u7()
    _conn, session = u7._tb()._fake_session("android")
    jobs = running_jobs(config, painter)
    ctx = u7._tools_ctx(session.page, jobs=jobs, store=dict(config))
    ctx._keepalive = (_conn, session)
    folder = base._gallery_book(tmp_path)
    gallery = ImagesGallery(
        ctx, str(folder), fix_image=ix.fix_image_submitter(ctx, str(folder), "Gallery", "bid1"),
        regenerate_image=ix.regenerate_image_submitter(ctx, str(folder), "Gallery", "bid1"),
        redraw_images=ix.redraw_images_submitter(ctx, str(folder), "Gallery", "bid1"))
    return gallery, ctx, jobs, folder


async def _until(check, limit=45.0):   # (the first read imports the whole backend: 14 s on a busy PC)
    end = time.monotonic() + limit
    while not check():
        assert time.monotonic() < end, "timed out"
        await asyncio.sleep(0.02)


def _tile(gallery, file):
    return next(tile for tile in gallery.shown if os.path.basename(tile.path) == file)


def _bytes(gallery, file):
    return getattr(_tile(gallery, file).picture.content, "src", None)


def _filled(gallery):
    return bool(gallery.shown) and all(tile.stamp == tile.wanted for tile in gallery.shown)


# ---- the gallery follows a redraw -------------------------------------------------------------------


def test_a_picture_fixed_by_someone_else_shows_in_the_card_and_the_open_viewer(tmp_path, monkeypatch):
    """Cause of the stale gallery: a fix writes the same file name and no progress file, and the poll only looked at
    the progress files."""
    async def scenario():
        from glossarion_mobile.ui.library.images_gallery import ImagesGallery

        painter = Painter()
        gallery, ctx, _jobs, folder = _gallery(tmp_path, monkeypatch, painter)
        # opened through a relative path, as the Progress Manager may have it
        monkeypatch.chdir(folder.parent)
        gallery = ImagesGallery(ctx, folder.name)
        gallery.show(ctx.page)
        await _until(lambda: _filled(gallery))
        before, other = _bytes(gallery, CHAPTER_1), _bytes(gallery, CHAPTER_2)
        viewer = gallery.open_viewer(next(i for i in gallery.images if i.file == CHAPTER_1))
        await viewer.loading
        stamp, shown = viewer._stamp, viewer.picture.src
        result = await asyncio.to_thread(lambda: runner.fix_image(
            _base().CONFIG, str(folder), CHAPTER_1, "Redraw it.", client_factory=painter.factory))
        assert result.ok, result.error
        await gallery.poller.run_once()
        await _until(lambda: _filled(gallery))
        await viewer.loading
        assert _bytes(gallery, CHAPTER_1) != before and _bytes(gallery, CHAPTER_2) == other
        assert viewer._stamp != stamp and viewer.picture.src != shown
        gallery.close()

    asyncio.run(scenario())


def test_a_job_that_was_running_before_the_gallery_opened_refreshes_each_card(tmp_path, monkeypatch):
    async def scenario():
        from glossarion_mobile.ui.library.images_gallery import ImagesGallery

        release = threading.Event()
        painter = Painter(gate=lambda count: None if count < 3 else release.wait(8))
        first, ctx, jobs, folder = _gallery(tmp_path, monkeypatch, painter)
        await first._redraw_images([CHAPTER_1, CHAPTER_2, CHAPTER_3], "Fix it")
        gallery = ImagesGallery(ctx, str(folder))   # another sheet, opened while the job runs
        gallery.show(ctx.page)
        await _until(lambda: "2 of 3 done" in gallery.note.value)
        assert gallery.note.value.startswith("🛠 Fixing") and gallery.stop_button.visible
        await _until(lambda: _filled(gallery) and len(gallery.shown) == len(gallery.visible()))
        assert not jobs.done   # still at work on the third picture: the other two already show
        first_data = {f: _bytes(gallery, f) for f in (CHAPTER_1, CHAPTER_2, CHAPTER_3)}
        assert len(set(first_data.values())) >= 2
        release.set()
        await jobs.runner
        await _until(lambda: "done" not in gallery.note.value or not gallery.stop_button.visible)
        await _until(lambda: _filled(gallery)
                     and all(thumbs.file_stamp(tile.path) == tile.stamp for tile in gallery.shown))
        gallery.close()

    asyncio.run(scenario())


# ---- Fix selected / Regenerate selected -------------------------------------------------------------


def _tick(gallery, *files):
    from glossarion_mobile.ui.library.images_gallery import _image_id

    for image in gallery.images:
        if image.file in files:
            gallery.toggle(_image_id(image), True)


def test_fix_selected_asks_once_and_names_the_pictures_that_failed(tmp_path, monkeypatch):
    async def scenario():
        painter = Painter(fail=())
        gallery, ctx, jobs, folder = _gallery(tmp_path, monkeypatch, painter)
        gallery.show(ctx.page)
        await gallery.load()
        gallery.start_selection()
        assert not gallery.fix_selected_button.visible or gallery.fix_selected_button.disabled
        _tick(gallery, CHAPTER_1, CHAPTER_2, CHAPTER_3)
        assert gallery.fix_selected_button.content == "🛠 Fix selected (3)…"
        assert gallery.regenerate_selected_button.content == "🔄 Regenerate selected (3)"
        real = runner.fix_image

        def one_fails(config, output_dir, image, *args, **kwargs):
            if image == CHAPTER_2:
                raise RuntimeError("boom")
            return real(config, output_dir, image, *args, **kwargs)
        monkeypatch.setattr(runner, "fix_image", one_fails)
        sheet = gallery.fix_selected()
        assert sheet.fix_button.content == "🛠 Fix 3 pictures" and sheet.title.value == "3 pictures"
        sheet.editor.value = "Fix the hands"
        await sheet.fix()
        [spec] = jobs.specs
        assert spec.params == {"redraw_images": {"files": [CHAPTER_1, CHAPTER_2, CHAPTER_3], "prompt": "Fix the hands"}}
        assert spec.inputs == (str(folder),) and not gallery.selected
        await jobs.runner
        await _until(lambda: gallery.note.value.startswith("2 of 3 pictures fixed. Failed: " + CHAPTER_2))
        assert len(painter.sent) == 2 and all("Fix the hands" in text for text in painter.sent)
        [(_job, result, told)] = jobs.done
        assert result["ok"] is True and told["redraw_images"]["done"] == 2   # one failure does not end the rest
        gallery.close()

    asyncio.run(scenario())


def test_regenerate_selected_asks_first_and_leaves_out_what_cannot_be_redrawn(tmp_path, monkeypatch):
    async def scenario():
        painter = Painter()
        gallery, ctx, jobs, folder = _gallery(tmp_path, monkeypatch, painter)
        refs = core.load_references(str(folder))
        core.add_generated_image(str(folder), refs, "Mira", _png((1, 2, 3)))
        core.save_references(str(folder), refs)
        gallery.show(ctx.page)
        await gallery.load()
        sheets = [i for i in gallery.images if i.kind != "image"]
        assert sheets, "the character picture is listed"
        gallery.set_character(None)
        _tick(gallery, CHAPTER_1, CHAPTER_3, *[i.file for i in sheets])
        assert gallery.regenerate_selected_button.content == "🔄 Regenerate selected (2)"
        ctx.extras["answers"] = [False]
        assert await gallery.regenerate_selected() is None and not jobs.specs   # it costs money: asked first
        ctx.extras["answers"] = [True]
        assert await gallery.regenerate_selected()
        assert jobs.specs[-1].params["redraw_images"] == {"files": [CHAPTER_1, CHAPTER_3], "prompt": None}
        assert f"{len(sheets)} left out" in gallery.note.value
        await jobs.runner
        await _until(lambda: not gallery.stop_button.visible)
        assert f"{len(sheets)} left out" in gallery.note.value
        await _until(lambda: [i.picture_versions for i in gallery.images if i.file == CHAPTER_1] == [2])
        shown = next(i for i in gallery.images if i.file == CHAPTER_1)
        viewer = gallery.open_viewer(shown)
        assert viewer.picture_version_text.value == "v2 / 2"
        gallery.close()

    asyncio.run(scenario())


def test_stop_ends_the_batch_after_the_pictures_under_way(tmp_path, monkeypatch):
    async def scenario():
        release = threading.Event()
        painter = Painter(gate=lambda count: release.wait(8))
        gallery, ctx, jobs, _folder = _gallery(tmp_path, monkeypatch, painter, interactive_images_image_workers=1)
        gallery.show(ctx.page)
        await gallery.load()
        await gallery._start_redraw([i for i in gallery.images if i.kind == "image"], "Fix")
        await _until(lambda: painter.sent)
        assert gallery.stop_job() and jobs.stops == ["job1"]
        release.set()
        await jobs.runner
        [(_job, result, told)] = jobs.done
        assert result["ok"] is None and told["redraw_images"]["stopped"] and len(painter.sent) < 3
        gallery.close()

    asyncio.run(scenario())


# ---- thumbnails --------------------------------------------------------------------------------------


def test_thumbnails_are_read_once_per_file_state(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(_png((250, 0, 0), (900, 1200)))
    data = thumbs.read(str(path), 200)
    assert data and thumbs.cached(str(path), thumbs.file_stamp(str(path)), 200) is data
    path.write_bytes(_png((0, 250, 0), (900, 1201)))   # the same name, a new picture
    assert thumbs.cached(str(path), thumbs.file_stamp(str(path)), 200) is None
    assert thumbs.read(str(path), 200) != data


# ---- the crop ----------------------------------------------------------------------------------------


def test_the_crop_selection_moves_resizes_and_stays_inside():
    box = CropBox(200, 100)
    assert box.fractions() == (0, 0, 1, 1) and box.grab(1, 1) == "tl" and box.grab(100, 50) == "move"
    assert box.grab(300, 50) == ""
    box.drag(box.rect, "br", -100, -50)
    assert box.fractions() == (0, 0, 0.5, 0.5)
    box.drag(box.rect, "move", 500, 20)
    assert box.rect == (100, 20, 200, 70)
    start = box.rect
    box.drag(start, "l", 500, 0)   # never turned inside out
    assert box.rect[2] - box.rect[0] == 32
    box.set((0.1, 0.2, 0.5, 0.6))
    assert box.rect == pytest.approx((20, 20, 100, 60))


def test_the_art_style_picture_is_cropped_in_the_settings_only(tmp_path):
    own = tmp_path / "style.png"
    own.write_bytes(_png((200, 30, 30), (400, 800)))
    whole = own.read_bytes()

    async def scenario():
        base = _base()
        store = {core.STYLE_REFERENCE_KEY: "custom", core.STYLE_REFERENCE_PATH_KEY: str(own)}
        screen, ctx, store, _jobs = base._screen(tmp_path, store=store)
        try:
            await screen.load_style_thumb()
            assert screen.style_ref_crop.visible and screen.style_ref_crop.content == "✂ Crop…"
            full = screen.style_ref_thumb.content.src
            sheet = screen.crop_style_reference()
            assert isinstance(sheet, CropSheet) and sheet.save_button.disabled
            assert await sheet.loading
            assert not sheet.save_button.disabled and "400 × 800 of 400 × 800 px" == sheet.size_text.value
            width, height = sheet.crop.width, sheet.crop.height
            assert sheet.press(MARGIN + width, MARGIN + height) == "br"
            sheet.drag_to(MARGIN + width / 2, MARGIN + height / 2)
            assert sheet.size_text.value.startswith("200 × 400 of")
            await sheet.save()
            entry = store[core.STYLE_REFERENCE_CROPS_KEY]
            assert [v["box"] for v in entry.values()] == [pytest.approx([0, 0, 0.5, 0.5])]
            assert own.read_bytes() == whole                                      # the file stays whole
            assert screen.style_ref_thumb.content.src != full                     # the section shows the crop
            assert screen.style_ref_crop.content == "✂ Crop… (cropped)"
            viewer = screen.open_style_reference()
            assert viewer.image.path != str(own)
            from PIL import Image
            with Image.open(viewer.image.path) as shown, Image.open(core.style_reference_file(store)) as sent:
                assert shown.size == sent.size == (200, 400)
            viewer.close()
            # it opens on the stored box; Reset takes the whole picture again
            again = screen.crop_style_reference()
            await again.loading
            assert again.crop.fractions() == pytest.approx((0, 0, 0.5, 0.5))
            again.reset()
            await again.save()
            assert not store[core.STYLE_REFERENCE_CROPS_KEY]
            assert screen.style_ref_thumb.content.src == full
            # None and a missing picture have nothing to crop
            screen.set_value(core.STYLE_REFERENCE_PATH_KEY, str(tmp_path / "gone.png"))
            await screen.load_style_thumb()
            assert not screen.style_ref_crop.visible and screen.crop_style_reference() is None
            screen.set_value(core.STYLE_REFERENCE_KEY, core.STYLE_REFERENCE_NONE)
            await screen.load_style_thumb()
            assert not screen.style_ref_crop.visible
        finally:
            screen.dispose()

    asyncio.run(scenario())


# ---- the Characters page over a long glossary -------------------------------------------------------


def _long_book(tmp_path, name="Long", count=300):
    folder = tmp_path / "Output" / name
    folder.mkdir(parents=True)
    rows = "".join(f"character,원{n},Person{n:03d}\n" for n in range(count))
    (folder / "glossary.csv").write_text("type,raw_name,translated_name\n" + rows, encoding="utf-8")
    refs = core.empty_references()
    core.set_picked_characters(refs, [f"Person{n:03d}" for n in range(60)])
    core.save_references(str(folder), refs)
    return folder


def test_the_cards_come_in_steps_behind_the_loading_halgakos(tmp_path):
    folder = _long_book(tmp_path)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            assert screen.refs_list.controls == [screen.cards_loader] and screen.book_loading
            assert screen.cards_loader.label.value == "Loading characters…"
            assert screen.generate_button.disabled
            await _until(lambda: screen.cards)
            assert len(screen.cards) < 60 and screen.refs_list.controls[-1] is screen.cards_loader
            await _until(lambda: not screen.cards_waiting and not screen.cards_dirty)
            assert [c.key for c in screen.refs_list.controls] == [f"ix-ref-Person{n:03d}" for n in range(60)]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_picker_opens_at_once_and_saves_only_a_loaded_list(tmp_path):
    folder, other = _long_book(tmp_path), _long_book(tmp_path, "Other", 20)
    stored = core.load_references(str(folder))

    async def scenario():
        from glossarion_mobile.ui.tools import targets as tg

        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            editor = screen.open_pick()   # the book itself is not read yet
            assert editor is not None and editor.loading and editor.save_button.disabled and not editor.boxes
            assert editor.save() is False
            assert await screen.save_pick([]) == "The characters are still loading"
            assert core.load_references(str(folder)) == stored
            await screen.pick_task
            assert not editor.loading and not editor.save_button.disabled
            assert len(editor.boxes) == 300 and sum(editor.checked.values()) == 60
            assert len(editor.list_view.controls) < 100   # only a window of the rows is on the page
            # another book: the open list closes, and nothing of it reaches the new book
            screen.set_target(tg.ToolTarget(title="Other", folder=str(other), bid="ba9876543210"))
            assert screen.pick_editor is None and editor.closed and not screen.cards
            before = core.load_references(str(other))
            await screen._save_refs()
            assert core.load_references(str(other)) == before
            await screen.load_references()
            assert screen.refs_folder == str(other)
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_no_glossary_mode_keeps_the_characters(tmp_path, monkeypatch):
    """Glossary Mode "No glossary" keeps the glossary out of the translation only."""
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            store["glossary_mode"] = "no_glossary"
            store["enable_auto_glossary"] = False
            store["append_glossary"] = False
            await screen.load_references()
            assert screen.glossary_file and os.path.basename(screen.glossary_file).startswith("glossary")
            assert "Mira" in screen.cards and "not in glossary" not in screen.cards["Mira"].note.value
            assert str(screen.glossary_file) in screen.glossary_note.value
            editor = screen.open_pick()
            await screen.pick_task
            assert "Mira" in editor.boxes
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_tools_context_can_show_a_dialog():
    """Pick characters did nothing in the app: the sheet asked the Tools context for ``show_dialog``."""
    from glossarion_mobile.ui.library.common import LibraryContext
    from glossarion_mobile.ui.tools.common import ToolsContext

    assert issubclass(ToolsContext, LibraryContext) and callable(ToolsContext.show_dialog)


# ---- odd cases ---------------------------------------------------------------------------------------


def _turned_jpeg(size=(120, 40)):
    """A phone photo: stored ``size`` with "turn me 90 degrees"; left half red, so upright its top half is red."""
    from PIL import Image

    image = Image.new("RGB", size, (0, 0, 220))
    image.paste((220, 0, 0), (0, 0, size[0] // 2, size[1]))
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif, quality=95)
    return buffer.getvalue()


def test_a_turned_photo_is_upright_in_thumbnail_viewer_and_crop(tmp_path):
    from PIL import Image

    from glossarion_mobile.ui.library.images_gallery import _size_of

    path = tmp_path / "photo.jpg"
    path.write_bytes(_turned_jpeg())
    with Image.open(BytesIO(thumbs.read(str(path), 100))) as thumb:
        assert thumb.size[1] > thumb.size[0]
        assert thumb.getpixel((thumb.width // 2, 5))[0] > 150   # red on top
    assert _size_of(path.read_bytes()) == (40, 120)
    assert core.crop_picture(str(path), (0, 0, 1, 0.5)).size == (40, 60)
    assert thumbs.read(str(path), 100) and _size_of(_png((1, 2, 3), (1, 1))) == (1, 1)


def test_the_books_own_style_picture_follows_the_chosen_book(tmp_path):
    """Its thumbnail and Crop were read before the book was, and stayed the book's before."""
    from glossarion_mobile.ui.tools import targets as tg

    books = []
    for name, color in (("One", (250, 0, 0)), ("Two", (0, 250, 0))):
        folder = _long_book(tmp_path, name, 5)
        (folder / "images").mkdir()
        (folder / "images" / "cover.png").write_bytes(_png(color, (300, 400)))
        books.append(folder)

    async def scenario():
        screen, _ctx, store, _jobs = _chars()._screen(tmp_path, books[0])
        try:
            screen.set_value(core.STYLE_REFERENCE_KEY, core.STYLE_REFERENCE_BOOK)
            await screen.load_references()
            assert screen.style_ref_crop.visible and str(books[0]) in screen.style_ref_read["path"]
            screen.set_target(tg.ToolTarget(title="Two", folder=str(books[1]), bid="ba9876543210"))
            assert not screen.style_ref_crop.visible and screen.crop_style_reference() is None
            await _until(lambda: screen.style_ref_crop.visible)
            assert str(books[1]) in screen.style_ref_read["path"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_picker_whose_book_cannot_be_read_says_so(tmp_path):
    folder = _long_book(tmp_path, count=5)

    async def scenario():
        screen, _ctx, _store, _jobs = _chars()._screen(tmp_path, folder)
        try:
            def broken(_folder):
                raise OSError("disk gone")
            screen._read_characters = broken
            editor = screen.open_pick()
            await screen.pick_task
            assert "disk gone" in editor.error_text.value and editor.host.content is None   # no endless loader
            assert editor.save() is False and editor.save_button.disabled
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_the_answer_to_stop_stays_while_pictures_finish(tmp_path, monkeypatch):
    async def scenario():
        from glossarion_mobile.services.jobs import JobState, Progress

        gallery, ctx, jobs, _folder = _gallery(tmp_path, monkeypatch, Painter())
        gallery.show(ctx.page)
        await gallery.load()
        spec = types.SimpleNamespace(params={"redraw_images": {"files": ["a", "b", "c"], "prompt": None}})
        snap = types.SimpleNamespace(id="x", state=JobState.RUNNING, progress=Progress(completed=1, total=3), spec=spec,
                                     is_terminal=False)
        queued = types.SimpleNamespace(id="w", state=JobState.QUEUED, progress=Progress(), spec=spec, is_terminal=False)
        monkeypatch.setattr(jobs, "snapshot", lambda job_id=None: {"x": snap, "w": queued}.get(job_id), raising=False)
        gallery._watch_job("w")
        assert gallery._watch.active() is queued
        gallery._watch_job("x")
        assert gallery._watch.active() is snap   # Stop and the count belong to the job that runs
        gallery._follow_progress()
        assert "1 of 3 done" in gallery.note.value and gallery.stop_button.visible
        snap.state, snap.progress = JobState.STOPPING, Progress(completed=2, total=3)
        gallery._follow_progress()
        assert gallery.note.value.startswith("Stopping") and not gallery.stop_button.visible
        gallery.close()

    asyncio.run(scenario())


def test_a_tiny_picture_fills_its_box_in_the_viewer(tmp_path, monkeypatch):
    async def scenario():
        gallery, ctx, _jobs, folder = _gallery(tmp_path, monkeypatch, Painter())
        path = Path(core.interactive_dir(str(folder))) / CHAPTER_1
        path.write_bytes(_png((1, 2, 3), (24, 18)))
        gallery.show(ctx.page)
        await gallery.load()
        viewer = gallery.open_viewer(next(i for i in gallery.images if i.file == CHAPTER_1))
        await viewer.loading
        assert viewer.fit_scale == core.VIEWER_MAX_ZOOM
        assert (viewer.picture.width, viewer.picture.height) == (192, 144)
        assert (viewer.picture_box.width, viewer.picture_box.height) == (192, 144)
        gallery.close()

    asyncio.run(scenario())


# ---- Expand Art style reference, the questions and the multi-select bar --------------------------------


def _with_page(ctx):
    """A page that shows the question boxes (``_screen`` takes it away)."""
    ctx.page = types.SimpleNamespace(show_dialog=lambda dialog: None, pop_dialog=lambda: None, update=lambda *a: None,
                                     width=375)


def _drive_dialog(ctx, answer, seen):
    """Answer the next question box by its own button, as a tap does."""
    async def go():
        await _until(lambda: ctx.extras.get("last_dialog") not in (None, *seen))
        dialog = ctx.extras["last_dialog"]
        seen.append(dialog)
        if answer == "escape":
            dialog.dialog.on_dismiss(None)
        else:
            assert dialog.dialog.actions == [dialog.cancel_button, dialog.confirm_button]
            await dialog._on_confirm() if answer else dialog._on_cancel()
    return asyncio.ensure_future(go())


def test_expand_asks_runs_as_a_job_and_the_job_stores_the_new_picture(tmp_path, monkeypatch):
    import flet as ft
    from glossarion_mobile import job_kinds

    folder = _chars()._book_with_references(tmp_path)
    drawn = tmp_path / "art_style_expanded_1.png"
    drawn.write_bytes(_png((9, 90, 200)))

    async def scenario():
        screen, ctx, store, jobs = _chars()._screen(tmp_path, folder)
        _with_page(ctx)
        seen = []
        try:
            assert screen.expand_button.disabled   # the book and the picture are not read yet
            await screen.load_references()
            await screen.load_style_thumb()
            assert not screen.expand_button.disabled and screen.expand_button.content == core.EXPAND_STYLE_LABEL
            for no in (False, "escape"):
                tap = _drive_dialog(ctx, no, seen)
                assert await screen.expand_style_reference() is None and not jobs.specs
                await tap
            box = seen[0]
            assert (box.title, box.body) == (core.EXPAND_STYLE_TITLE, core.EXPAND_STYLE_QUESTION)
            assert box.dialog.actions_alignment == ft.MainAxisAlignment.CENTER and box.cancel_button.autofocus
            assert (box.cancel_button.content, box.confirm_button.content) == ("No", "Yes")
            _drive_dialog(ctx, True, seen)
            job_id = await screen.expand_style_reference()
            spec = jobs.specs[-1]
            assert spec.params == {"expand_style_reference": True, "count": 1} and spec.inputs == (str(folder),)
            # while it runs: the button is Stop (no question), a note says so, the other buttons wait
            assert screen.expand_button.content == "⏹ Stop" and screen.expand_note.visible and screen.expand_ring.visible
            assert screen.generate_button.disabled and all(b.disabled for b in screen.batch_buttons.values())
            assert await screen.expand_style_reference() is None and jobs.stops == [job_id] and len(seen) == 3

            # a failure and a stop change nothing
            before = dict(store)
            jobs.finish(job_id, result={"expand_style_reference": {"path": "", "stopped": False, "error": "no model"}},
                        error="no model")
            assert "no model" in screen.expand_text.value and not screen.expand_ring.visible and store == before
            assert "expanded" not in [o.key for o in screen.style_ref_dropdown.options]

            # the job kind: the settings as shown, and the real config gets the picture (the screen may be closed)
            results = [runner.FixResult(error="refused"), runner.FixResult(stopped=True),
                       runner.FixResult(path=str(drawn), paths=[str(drawn)])]

            def expand(*_a, on_path=None, **_k):
                found = results.pop(0)
                if found.path:
                    on_path(found.path)
                return found
            monkeypatch.setattr(runner, "expand_style_reference", expand)
            u7 = _base()._u7()

            class Store(dict):
                flushed = 0

                def set_many(self, values):
                    store.update(values)

                def flush(self):
                    self.flushed += 1

            job_store = Store()

            def run():
                job = u7.FakeCtx(types.SimpleNamespace(config={}), params=spec.params, inputs=spec.inputs, config={},
                                 host=types.SimpleNamespace(emit=lambda *a, **k: None))
                job.service = types.SimpleNamespace(config_store=job_store)
                return job, job_kinds.get_kind("interactive_images").run(job)

            assert run()[1] == {"ok": False, "outputs": [], "error": "refused"} and store == before
            assert run()[1] == {"ok": None, "outputs": []} and store == before
            _drive_dialog(ctx, True, seen)
            job_id = await screen.expand_style_reference()
            job, result = run()
            assert result["ok"] is True and job_store.flushed == 1
            assert store[core.STYLE_REFERENCE_KEY] == "expanded"
            jobs.finish(job_id, result=job.results)
            await _until(lambda: screen.style_ref_thumb.tooltip == str(drawn))
            assert screen.style_ref_dropdown.value == "expanded" and screen.style_ref_thumb.content.src
            assert [o.key for o in screen.style_ref_dropdown.options] == [k for k, _l in core.STYLE_REFERENCE_OPTIONS]
            assert screen.open_style_reference().image.path == str(drawn)
            # the others are still there, and an art style without a picture cannot be expanded
            await screen.set_style_reference("lilith")
            assert not screen.expand_button.disabled and not screen.expand_note.visible
            await screen.set_style_reference("none")
            assert screen.expand_button.disabled
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_generate_references_asks_once_and_the_question_follows_the_choice(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        _with_page(ctx)
        try:
            await screen.load_references()
            task = asyncio.ensure_future(screen.choose_generate())
            await _until(lambda: ctx.extras.get("last_dialog"))
            box = ctx.extras["last_dialog"]
            assert box.body_text.value == core.GENERATE_REFERENCES_QUESTION
            screen.generate_choice.value = "art"
            screen.generate_choice.on_change(None)
            assert box.body_text.value.startswith("Draw the missing reference pictures")
            await box._on_confirm()
            assert await task and jobs.specs[-1].params["references"]["steps"] == ["art"]
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_select_all_takes_cards_not_built_yet_and_regenerates_them_in_one_job(tmp_path):
    folder, other = _long_book(tmp_path), _long_book(tmp_path, "Other", 20)
    names = [f"Person{n:03d}" for n in range(60)]
    refs = core.load_references(str(folder))
    for name in names[:7]:
        core.set_profile(refs, name, "My own words.", "edited")
    core.save_references(str(folder), refs)

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        profiles, art, both = screen.batch_buttons.values()
        try:
            assert profiles.disabled and art.disabled and both.disabled
            await _until(lambda: screen.cards)
            screen.select_all()
            assert len(screen.cards) < 60 and screen.selection_text.value == "60 selected"
            assert (profiles.content, art.content) == ("Regenerate profiles (60)", "Regenerate art (60)")
            await _until(lambda: not screen.cards_waiting and not screen.cards_dirty and not screen.refs_loading)
            assert all(card.select.value for card in screen.cards.values())
            assert not profiles.disabled and screen.select_all_button.disabled
            ctx.extras["answers"] = [False]
            assert await screen.regenerate_selected(("profile",)) is None and not jobs.specs
            _kind, title, body = ctx.extras["asked"][-1]
            assert title == "Regenerate profiles" and "60 selected characters" in body
            assert "7 of these profiles are your own text and will be replaced: Person000, Person001" in body and "…" in body
            ctx.extras["answers"] = [True]
            asked = len(ctx.extras["asked"])
            job_id = await screen.regenerate_selected(("profile", "art"))
            assert len(ctx.extras["asked"]) == asked + 1
            assert jobs.specs[-1].params["references"] == {"names": names, "steps": ["profile", "art"],
                                                           "regenerate": True}
            assert profiles.disabled and screen.selection_text.value == "60 selected"
            jobs.finish(job_id, result={"references": {}})
            assert not profiles.disabled
            # another book starts without a selection
            screen.set_target(types.SimpleNamespace(title="Other", folder=str(other), bid="", source=""))
            assert screen.selection_text.value == "0 selected" and profiles.disabled
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_cards_show_each_finished_character_while_the_job_runs(tmp_path):
    import dataclasses

    from glossarion_mobile.services.jobs import JobState

    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        views = []
        screen, _ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        jobs.subscribe = lambda callback: views.append(callback) or (lambda: None)
        try:
            await screen.load_references()
            screen.select_all()
            screen.ctx.extras["answers"] = [True]
            job_id = await screen.regenerate_selected(("profile",))
            assert views and all(c.status.value == "working…" for c in screen.cards.values())
            refs = core.load_references(str(folder))
            core.set_profile(refs, "Mira", "A new profile.", "auto")
            core.save_references(str(folder), refs)
            jobs.snaps[job_id] = dataclasses.replace(jobs.snaps[job_id], state=JobState.RUNNING,
                                                     result={"references_finished": ["Mira"]})
            views[-1](None)
            await _until(lambda: core.profile_text(screen.refs, "Mira") == "A new profile.")
            assert screen.cards["Mira"].status.value == "" and screen.cards["Tomas"].status.value == "working…"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_character_whose_profile_failed_and_art_was_drawn_counts_once(tmp_path, monkeypatch):
    from glossarion_mobile import job_kinds

    def build(*_a, on_progress=None, **_k):
        for name, status in (("Mira", "start"), ("Mira", "failed"), ("Mira", "done"), ("Tomas", "done")):
            on_progress(name, status)
        return runner.ReferenceBuildResult(images=2)

    folder, sent = _chars()._book_with_references(tmp_path), []
    monkeypatch.setattr(runner, "build_character_references", build)
    job = _base()._u7().FakeCtx(
        types.SimpleNamespace(config={}), inputs=(str(folder),), config={},
        params={"references": {"names": ["Mira", "Tomas"], "steps": ["profile", "art"], "regenerate": True}},
        host=types.SimpleNamespace(emit=lambda kind, **data: sent.append((kind, data.get("completed")))))
    assert job_kinds.get_kind("interactive_images").run(job)["ok"] is True
    assert [n for kind, n in sent if kind == "progress"] == [0, 1, 1, 2]


def test_a_second_tap_on_build_pending_does_not_ask_twice_and_expand_stops_only_its_own_job(tmp_path):
    folder = _chars()._book_with_references(tmp_path)

    async def scenario():
        from glossarion_mobile.ui.tools import interactive_images as ix

        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await screen.load_references()
            ctx.extras["answers"] = [False, False]
            asked = len(ctx.extras.get("asked") or ())
            answers = await asyncio.gather(*(ix.confirm_build_pending(ctx, [], lambda: (3, 0)) for _ in range(2)))
            assert answers == [False, False] and len(ctx.extras["asked"]) == asked + 1
            # no chapter pending, but the run would draw characters: asked too; nothing at all: not asked
            ctx.extras["answers"] = [False]
            assert not await ix.confirm_build_pending(ctx, [], lambda: (0, 86))
            assert "No chapter is pending" in ctx.extras["asked"][-1][2] and "86 characters" in ctx.extras["asked"][-1][2]
            assert await ix.confirm_build_pending(ctx, [], lambda: (0, 0)) and len(ctx.extras["asked"]) == asked + 2
            assert ix.missing_characters(ctx.config_snapshot(), str(folder)) >= 0
            # a book run is running and the expansion waits behind it (both adopted by a reopened page)
            running = await screen.generate_references(["Mira"], ("art",), True)
            screen._show_expanding("waiting")
            await screen.expand_style_reference()
            assert jobs.stops == ["waiting"] and running != "waiting"
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_edits_wait_while_the_characters_job_runs(tmp_path):
    folder = _long_book(tmp_path)

    async def scenario():
        screen, ctx, _store, jobs = _chars()._screen(tmp_path, folder)
        try:
            await _until(lambda: screen.cards and not screen.refs_loading)
            ctx.extras["answers"] = [True]
            screen.select_all()
            job_id = await screen.regenerate_selected(("art",), 3)
            assert "3 versions each?" in ctx.extras["asked"][-1][2]
            # what the job saves meanwhile
            refs = core.load_references(str(folder))
            core.set_profile(refs, "Person001", "Written by the job.")
            core.save_references(str(folder), refs)
            screen.drafts["Person002"] = "Typed during the job."
            assert not await screen.save_drafts()
            screen.flush_profile("Person002")
            await screen.set_narrator("Person003", True)
            asked = len(ctx.extras["asked"])
            assert await screen.add_character() == 0 and len(ctx.extras["asked"]) == asked
            await screen.remove_character("Person004")
            stored = core.load_references(str(folder))
            assert core.profile_text(stored, "Person001") == "Written by the job."
            assert not core.is_narrator(stored, "Person003") and not core.profile_text(stored, "Person002")
            jobs.finish(job_id, result={"references": {}})
            await _until(lambda: not screen.drafts)
            await _until(lambda: core.profile_text(core.load_references(str(folder)), "Person002"))
            stored = core.load_references(str(folder))
            assert core.profile_text(stored, "Person002") == "Typed during the job."
            assert core.profile_text(stored, "Person001") == "Written by the job."
        finally:
            screen.dispose()

    asyncio.run(scenario())
