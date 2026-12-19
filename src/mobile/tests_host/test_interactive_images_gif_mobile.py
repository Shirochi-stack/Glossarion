"""Interactive Images GIF mode in the Flet app: the Media dropdown (Images / GIFs / Mixed) in the main settings only,
the GIF prompt card, the video model / key / duration / resolution rows (duration and resolution are the Video
output mode's own keys), the Image / GIF labels and counts in the Images tab, and exporting the kept clips and GIFs.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \
        tests_host/test_interactive_images_gif_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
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
import interactive_images_progress_core as ipc  # noqa: E402

MEDIA = "interactive_images_media"
GIF_RANGE = core.GIF_SKIP_RANGE_KEY


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _ix():
    return _load("_glossarion_interactive_images_mobile_gif", "test_interactive_images_mobile.py")


def _chars():
    return _load("_glossarion_ix_characters_gif", "test_interactive_images_characters_mobile.py")


def _files():
    return _load("_glossarion_tools_ui_gif", "test_tools_ui.py").FakeFiles()


def _find(control, key):
    return _chars()._find(control, key)


def _screen(tmp_path):
    screen, ctx, store, _jobs = _chars()._settings_screen(tmp_path)
    return screen, ctx, store


# ---- the main settings -------------------------------------------------------------------------------


def test_media_dropdown_is_in_the_profile_tab_and_defaults_to_images(tmp_path):
    async def scenario():
        screen, ctx, store = _screen(tmp_path)
        try:
            assert screen.media.value == "images"
            assert [(o.key, o.text) for o in screen.media.options] == [
                (v, label) for v, label in core.media_options()]
            assert "experimental" in screen.media.options[1].text and "experimental" in screen.media.options[2].text
            assert _find(screen.tabs, "ix-media") is screen.media
            assert screen.set_value(MEDIA, "mixed") == "mixed" and store.get((MEDIA,)) == "mixed"
            assert screen.set_value(MEDIA, "nonsense") == "images"
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_skip_ranges_and_the_video_card_follow_the_media_mode(tmp_path):
    async def scenario():
        screen, ctx, store = _screen(tmp_path)
        try:
            image_tile = screen.range_tiles[core.SKIP_RANGE_KEY]
            gif_tile = screen.range_tiles[GIF_RANGE]
            assert (image_tile.control.visible, gif_tile.control.visible) == (True, False)
            screen.set_value(MEDIA, "gifs")
            assert (image_tile.control.visible, gif_tile.control.visible) == (False, True)
            screen.set_value(MEDIA, "mixed")
            assert (image_tile.control.visible, gif_tile.control.visible) == (True, True)
            assert gif_tile.apply("10")
            assert store.get((GIF_RANGE,)) == 10 and gif_tile.summary() == "Every 10 chapters"
            screen.set_value(MEDIA, "images")
            assert (image_tile.control.visible, gif_tile.control.visible) == (True, False)
            # the Video card of the Models tab: GIFs / Mixed only
            screen.set_tab("models")
            assert screen.video_card.visible is False
            screen.set_value(MEDIA, "gifs")
            assert screen.video_card.visible is True
            # changed elsewhere (Settings): the screen follows
            store.set((MEDIA,), "images")
            screen.sync_from_config()
            assert screen.video_card.visible is False and screen.media.value == "images"
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_the_gif_prompt_is_a_prompt_card_saved_in_the_profile(tmp_path):
    async def scenario():
        screen, ctx, store = _screen(tmp_path)
        try:
            from glossarion_mobile.ui.tools import interactive_images as ix

            assert [f[0] for f in ix.PROMPT_FIELDS][-1] == "gif"
            assert len(screen.prompt_cards.controls) == len(ix.PROMPT_FIELDS) == 10
            assert _find(screen.prompt_cards, "ix-gif-card") is not None
            assert "GIF_PLACEHOLDERS" in [f[2] for f in ix.PROMPT_FIELDS]
            assert hasattr(core, "GIF_PLACEHOLDERS")
            default = core.InteractiveImagesProfiles.DEFAULT_BUILTIN["gif"]
            assert "camera" in default and len(default) < 400
            assert screen.profiles.texts["gif"] == default
            assert screen._stage("gif", "Slow pan over {scene_prompt}") is None
            assert store.get(("interactive_images_gif_prompt",)) == "Slow pan over {scene_prompt}"
            assert store.get(("interactive_images_prompt_profile_default",))["gif"] == "Slow pan over {scene_prompt}"
            assert core.settings_from_config(ctx.config_snapshot()).gif_prompt == "Slow pan over {scene_prompt}"
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_duration_and_resolution_are_the_video_output_mode_keys_in_both_directions(tmp_path):
    async def scenario():
        screen, ctx, store = _screen(tmp_path)
        try:
            import interactive_images_media as iim

            screen.set_tab("models")
            # never set: the GIF defaults show (the Video output mode keeps its own 60 / 720p fallback)
            assert (screen.video_duration.value, screen.video_resolution.value) == ("5", "480p")
            assert [o.key for o in screen.video_resolution.options] == [
                "240p", "360p", "480p", "540p", "720p", "1080p", "1440p", "2160p"] == list(iim.VIDEO_RESOLUTIONS)
            assert "5" in [o.key for o in screen.video_duration.options]
            # this screen -> the Video output mode's keys
            screen.set_value(core.VIDEO_RESOLUTION_KEY, "1080p")
            screen.set_value(core.VIDEO_DURATION_KEY, "10")
            assert store.get(("nanogpt_video_resolution",)) == "1080p" and store.get(("nanogpt_video_duration",)) == "10"
            # the Video output mode's tiles -> this screen
            store.set(("nanogpt_video_resolution",), "720p")
            store.set(("nanogpt_video_duration",), "15")
            screen.sync_from_config()
            assert (screen.video_duration.value, screen.video_resolution.value) == ("15", "720p")
            settings = core.settings_from_config(ctx.config_snapshot())
            assert (settings.video_duration, settings.video_resolution) == ("15", "720p")
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_video_modes_own_defaults_are_not_the_gif_length_until_chosen(tmp_path):
    async def scenario():
        screen, ctx, store = _screen(tmp_path)
        try:
            # a config that holds the Video mode's own 60 s / 720p (a desktop settings save writes them): the screen
            # shows what the runner reads, the GIF default
            store.set(("nanogpt_video_duration",), "60")
            store.set(("nanogpt_video_resolution",), "720p")
            screen.sync_from_config()
            settings = core.settings_from_config(ctx.config_snapshot())
            assert (screen.video_duration.value, screen.video_resolution.value) == ("5", "480p")
            assert (settings.video_duration, settings.video_resolution) == ("5", "480p")
            # choosing 60 s here is a choice: the runner reads 60 s
            screen.set_value(core.VIDEO_DURATION_KEY, "60")
            settings = core.settings_from_config(ctx.config_snapshot())
            assert (settings.video_duration, settings.video_resolution) == ("60", "480p")
        finally:
            screen.dispose()
    asyncio.run(scenario())


def test_video_model_and_the_video_keys_button(tmp_path):
    async def scenario():
        screen, ctx, store = _screen(tmp_path)
        try:
            screen.set_tab("models")
            screen.video_model.set_value("seedance-2-0")
            assert store.get(("interactive_images_video_model",)) == "seedance-2-0"
            button = _find(screen.tabs, "ix-video-keys")
            assert button is not None and "Video" in button.content
            button.on_click(None)
            assert ctx.navigated[-1] == ("settings.keys.pool", {"pool": "translation"}, None)   # the main pool
            assert _find(screen.tabs, "ix-image-keys") is not None   # the image button stays
        finally:
            screen.dispose()
    asyncio.run(scenario())


# ---- where it must not show ----------------------------------------------------------------------------


def test_the_media_settings_are_not_on_the_plan_card_or_the_output_mode_sheet():
    from glossarion_mobile.ui.chat import mode_options_sheet, plan_images

    new_keys = {MEDIA, GIF_RANGE, GIF_RANGE + "_max", "interactive_images_video_model", "interactive_images_gif_prompt"}
    assert not new_keys & set(plan_images.config_keys())
    for module in (plan_images,):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert "interactive_images_media" not in text and "gif_skip" not in text and "video_model" not in text
    sheet = Path(mode_options_sheet.__file__).read_text(encoding="utf-8")
    assert "interactive_images_media" not in sheet and "interactive_images_gif" not in sheet


def test_the_images_tab_has_no_media_or_video_settings(tmp_path):
    folder = _gif_book(tmp_path)
    ix = _ix()

    async def scenario():
        tab, page, ctx = await _tab(folder, ix)
        assert _find(tab.root, "ix-media") is None and _find(tab.root, "ix-video-duration") is None
        assert _find(tab.root, "ix-video-keys") is None
        assert [getattr(i, "key", "") for i in tab.more_menu.items if "media" in str(getattr(i, "key", ""))] == []
    asyncio.run(scenario())


# ---- the Images tab: Image / GIF labels, counts and export --------------------------------------------


def _gif_book(tmp_path):
    folder = tmp_path / "Output" / "Lantern"
    folder.mkdir(parents=True)
    images = folder / core.INTERACTIVE_FOLDER
    (images / "videos").mkdir(parents=True)
    chapters = {}
    for n in range(1, 5):
        name = f"response_{n:03d}_Chapter {n}.html"
        (folder / name).write_text(f"<html><body><h1>Chapter {n}</h1><p>Text {n}.</p></body></html>", encoding="utf-8")
        chapters[str(n)] = {"output_file": name, "status": "completed", "actual_num": n}
    (folder / "translation_progress.json").write_text(json.dumps({"chapters": chapters}), encoding="utf-8")
    path = core.progress_path(str(folder))
    for n, ext in ((1, "png"), (2, "gif")):
        name = f"response_{n:03d}_Chapter {n}.html"
        stem = f"Glossarion_ch{n:03d}_1"
        record = {"file": f"{stem}.{ext}", "status": "completed", "characters": ["Mira"], "prompt": f"scene {n}"}
        (images / record["file"]).write_bytes(b"GIF89a" if ext == "gif" else b"\x89PNG")
        if ext == "gif":
            record.update(media="gif", video=f"videos/{stem}.mp4")
            (images / "videos" / f"{stem}.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        ipc.set_entry(path, name, {"chapter": n, "status": "completed", "images": [record], "classes": []})
    return folder


async def _tab(folder, ix, files=None, config=None):
    from glossarion_mobile.ui.library.images_tab import ImagesTab

    u7 = ix._u7()
    _conn, session = u7._tb()._fake_session("android")

    class Service(ix.FakeService):
        def config_snapshot(self):
            return dict(config or {})

    service = Service(folder)
    ctx = u7._tools_ctx(session.page, service=service, files=files)
    ctx._keepalive = (_conn, session)
    page = ix.FakeBookPage(ctx, service, folder)
    tab = ImagesTab(page)
    page.images_tab = tab
    u7._tools()._mount(session.page, tab.build())
    await page.reload_images()
    return tab, page, ctx


def test_rows_say_image_or_gif_and_the_totals_count_them_apart(tmp_path):
    folder = _gif_book(tmp_path)
    ix = _ix()

    async def scenario():
        tab, page, ctx = await _tab(folder, ix, config={MEDIA: "mixed", GIF_RANGE: 2})
        rows = {r.key: r for r in tab.view.rows}
        first, second = tab.view.rows[0], tab.view.rows[1]
        assert (first.media, second.media) == ("image", "gif") and second.gifs == 1
        assert "🖼 1 image" in first.subtitle and "🎞 1 GIF" in second.subtitle
        assert "GIFs: 1" in tab.view.total_text and "Images: 1" in tab.view.total_text
        assert tab.view.gifs == 1 and len(rows) == 4
    asyncio.run(scenario())


def test_images_only_books_keep_the_old_totals_line(tmp_path):
    folder = _gif_book(tmp_path)
    ix = _ix()
    from glossarion_mobile.ui.library import progress_model as pm

    assert pm.images_total_text({"total": 3, "images": 2}) == "Total: 3 · Images: 2"
    assert "GIFs: 1" in pm.images_total_text({"total": 3, "images": 2, "still_images": 1, "gifs": 1})


def test_export_videos_and_gifs_use_the_file_bridge(tmp_path):
    folder = _gif_book(tmp_path)
    ix = _ix()

    async def scenario():
        files = _files()
        tab, page, ctx = await _tab(folder, ix, files=files)
        gif_row = tab.view.rows[1]
        sheet = tab.open_row_sheet(gif_row)
        reasons = {i.key: i.disabled_reason for i in sheet.items}
        assert reasons["ix-act-export_videos"] is None and reasons["ix-act-export_gifs"] is None
        # a still-image row has nothing to export: the action says why
        still = {i.key: i.disabled_reason for i in tab.open_row_sheet(tab.view.rows[0]).items}
        assert still["ix-act-export_videos"] == "No video clips kept for the selected chapters"
        assert still["ix-act-export_gifs"] == "No GIFs for the selected chapters"
        # one clip: the export options (share / save); the original video, not the GIF
        sheet = await tab.run_action("export_videos", [gif_row])
        assert [i.key for i in sheet.items][:2] == ["ix-export-share", "ix-export-save"]
        assert sheet.title.endswith(".mp4")
        # a selection of several rows with clips: one share sheet of every clip
        more = ipc.videos_for_rows(str(folder), [r.raw for r in tab.view.rows])
        assert [Path(p).name for p in more] == ["Glossarion_ch002_1.mp4"]
        extra = Path(folder) / core.INTERACTIVE_FOLDER / "videos" / "Glossarion_ch003_1.mp4"
        extra.write_bytes(b"x")
        third = tab.view.rows[2].raw
        third.entry = {"images": [{"status": "completed", "file": "Glossarion_ch003_1.gif",
                                   "video": "videos/Glossarion_ch003_1.mp4"}]}
        paths = ipc.videos_for_rows(str(folder), [tab.view.rows[1].raw, third])
        await tab_share(ctx, paths)
        assert [Path(p).name for p in files.shared[-1]] == ["Glossarion_ch002_1.mp4", "Glossarion_ch003_1.mp4"]
        # the bulk bar lists them under More once the book has GIFs
        tab.on_row_long_press(gif_row)
        _primary, bulk_more = tab.bulk_actions(tab.selected_rows())
        assert {"export_videos", "export_gifs"} <= {a.id for a in bulk_more}
    asyncio.run(scenario())


async def tab_share(ctx, paths):
    from glossarion_mobile.ui.library.media_export import export_files

    return await export_files(ctx, paths)


def test_export_actions_are_hidden_for_a_book_without_gifs(tmp_path):
    folder = tmp_path / "Output" / "Plain"
    folder.mkdir(parents=True)
    (folder / "response_001_Chapter 1.html").write_text("<html><body><p>x</p></body></html>", encoding="utf-8")
    (folder / "translation_progress.json").write_text(json.dumps({"chapters": {"1": {
        "output_file": "response_001_Chapter 1.html", "status": "completed", "actual_num": 1}}}), encoding="utf-8")
    ix = _ix()

    async def scenario():
        tab, page, ctx = await _tab(folder, ix)
        keys = [i.key for i in tab.open_row_sheet(tab.view.rows[0]).items]
        assert not any("export" in k for k in keys)
    asyncio.run(scenario())


# ---- the gallery ----------------------------------------------------------------------------------------


def test_gallery_marks_gifs_and_exports_a_clip(tmp_path):
    folder = _gif_book(tmp_path)
    ix = _ix()

    async def scenario():
        from glossarion_mobile.ui.library.images_gallery import ImagesGallery

        u7 = ix._u7()
        _conn, session = u7._tb()._fake_session("android")
        files = _files()
        ctx = u7._tools_ctx(session.page, files=files)
        ctx._keepalive = (_conn, session)
        gallery = ImagesGallery(ctx, str(folder))
        gallery.images = ipc.gallery_images(ipc.open_progress(str(folder)))
        gif = next(i for i in gallery.images if i.media == "gif")
        assert gif.video.endswith("Glossarion_ch002_1.mp4")
        gallery.long_press(gif.id)
        assert gallery.export_button.visible and gallery.selected_clips() == [gif.video]
        await gallery.export_selected()
        viewer = gallery.open_viewer(gif)
        assert _find(viewer.sheet, "ixg-viewer-export-video").visible and _find(viewer.sheet, "ixg-viewer-export-gif").visible
        still = next(i for i in gallery.images if i.media == "image")
        plain = gallery.open_viewer(still)
        assert not _find(plain.sheet, "ixg-viewer-export-video").visible
        assert not _find(plain.sheet, "ixg-viewer-export-gif").visible
    asyncio.run(scenario())


# ---- the Video output mode's tiles mark their pick as chosen for GIFs (desktop Other Settings does the same) --------


def test_video_mode_tiles_mark_the_pick_as_chosen_for_gif_mode(tmp_path):
    ms = _load("_glossarion_ms_helpers_gif", "test_mobile_settings.py")

    async def scenario():
        from glossarion_mobile.ui.settings.schema_access import SchemaAccess
        from glossarion_mobile.ui.settings.tiles import make_tile

        schema = SchemaAccess()
        store = ms._memory_store(tmp_path, {}, schema)
        _conn, session = ms._fake_session("android")
        ctx = ms._ctx(store, schema, session.page)
        tile = make_tile(schema.spec(core.VIDEO_DURATION_KEY), ctx)
        assert tile.apply("60")
        config = store.snapshot()
        assert config[core.VIDEO_CHOSEN_KEY] == [core.VIDEO_DURATION_KEY]
        assert core.video_value(config, core.VIDEO_DURATION_KEY) == "60"   # not the GIF default of 5 s
        tile = make_tile(schema.spec(core.VIDEO_RESOLUTION_KEY), ctx)
        assert tile.apply("720p")
        config = store.snapshot()
        assert config[core.VIDEO_CHOSEN_KEY] == [core.VIDEO_DURATION_KEY, core.VIDEO_RESOLUTION_KEY]
        assert core.video_value(config, core.VIDEO_RESOLUTION_KEY) == "720p"
    asyncio.run(scenario())
